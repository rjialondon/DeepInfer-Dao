"""Compare the CPU V4 attention paths in an original checkout and the selected delivery."""
import argparse
import ast
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import sys
import tempfile
from unittest.mock import patch

import torch

# This script runs with -I and may live outside both project roots.
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "attention_checks"))
import cross_layer
import decoder
import forward
import gloo
import loader
import projection
import tensors

GROUPS = (projection, tensors, forward, cross_layer, decoder)
PRODUCTS = ("attn.py", "_attn_runtime.py", "_attn_driver.dao", "attn.dao")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# The index and expert comparisons use the original host on their predecessor
# side and the deadline-aware host (f88ffc8) on the delivered side.
ORIGINAL_HOST_SHA = "5fcafcf1f4fd2ad1e8cee22271a2409bf3b47128835520ba269a1f090282c677"
SHARED_HOST_SHA = "01e5dc748535071481754c2c9c34941e9124278a07f3c5b0a81947dbfc3c808c"


def check_retained_product(previous, name, actual):
    prior = sha(previous / name)
    if name == "_attn_runtime.py":
        if (prior, actual) != (ORIGINAL_HOST_SHA, SHARED_HOST_SHA):
            raise ValueError("Unexpected previous or delivered attention host")
    elif prior != actual:
        raise ValueError(f"Previous public delivery changed: {name}")


def digest(observations):
    encoded = json.dumps(observations, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def signatures(path):
    tree = ast.parse(path.read_bytes())
    methods = {}
    def signature(node):
        return {
            "parameters": ast.unparse(node.args),
            "returns": ast.unparse(node.returns) if node.returns else None,
            "decorators": [ast.unparse(decorator) for decorator in node.decorator_list],
        }
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            methods[node.name] = signature(node)
        if isinstance(node, ast.ClassDef):
            for method in node.body:
                if isinstance(method, ast.FunctionDef):
                    methods[f"{node.name}.{method.name}"] = signature(method)
    return methods


def observe(project, impl_dir, original):
    hits = Counter()
    calls = Counter()
    path = impl_dir / "attn.py"
    host = impl_dir / "_attn_runtime.py"
    host_file = None
    with loader.loaded(project, impl_dir, original) as api:
        if Path(api.__file__).resolve() != path:
            raise RuntimeError(f"Unexpected loaded attention module: {api.__file__}")
        runtime = sys.modules.get(loader.PACKAGE + "._attn_runtime")
        if runtime is not None:
            host_file = Path(runtime.__file__).resolve()
            if host_file != host:
                raise RuntimeError(f"Unexpected loaded attention runtime: {host_file}")
        def profile(frame, event, arg):
            if event != "call":
                return
            code = frame.f_code
            if code.co_filename == str(path):
                hits[code.co_qualname] += 1
            if host_file and code is runtime.invoke.__code__:
                calls[frame.f_locals["name"]] += 1

        previous = sys.getprofile()
        try:
            sys.setprofile(profile)
            results = {group.__name__: group.run(api) for group in GROUPS}
        finally:
            sys.setprofile(previous)
    return results, hits, calls, host_file


def launcher(work, executable):
    # Log each exec, including Gloo child processes, without altering the real furnace's arguments or pipes.
    log = work / "starts.jsonl"
    observer = work / "observe.py"
    observer.write_text(
        "import json, os, sys\n"
        f"with open({str(log)!r}, 'a', encoding='utf-8') as stream:\n"
        "    stream.write(json.dumps([sys.argv[1:], os.environ.get('DEEPINFER_TEST_ATTENTION_RANK')]) + '\\n')\n"
        f"os.execv({str(executable)!r}, [{str(executable)!r}, *sys.argv[1:]])\n"
    )
    wrapper = work / "furnace"
    wrapper.write_text(f"#!/bin/sh\nexec {shlex.quote(sys.executable)} -I -B {shlex.quote(str(observer))} \"$@\"\n")
    wrapper.chmod(0o755)
    return wrapper, log


def run(project, original, impl_dir, work):
    original_dir = original / loader.REL
    source = original_dir / "attn.py"
    if sha(source) != "706fcc314777d33b7ab8fc42b6e3dba93d9e821cff318f7f03ed90b1f24906c6":
        raise ValueError(f"Expected the public original attention implementation at {source}")
    support = [*loader.SUPPORT, loader.KINDEX, loader.BACKEND.replace(".", "/") + ".py"]
    source_sha = {name: sha(original / name) for name in support}
    fixed = (loader.decoder_reference.PATH, loader.decoder_reference.CROSS_PATH)
    if any(sha(project / name) != sign for name, sign in source_sha.items() if name not in fixed):
        raise ValueError("The attention caller, backend or CPU reference changed between the two checkouts")
    source_sha[str(loader.REL / "attn.py")] = sha(source)
    reference_path = original / loader.VENDOR
    source_sha[loader.VENDOR] = sha(reference_path)
    if (project / loader.VENDOR).is_file() and sha(project / loader.VENDOR) != source_sha[loader.VENDOR]:
        raise ValueError("The bundled FlashMLA reference changed between checkouts")
    runtime_sha = {name: sha(impl_dir / name) for name in PRODUCTS}
    if any(value != sha(project / loader.REL / name) for name, value in runtime_sha.items()):
        raise ValueError("Selected implementation resources differ from the public delivery")

    furnace = shutil.which(os.environ.get("DEEPINFER_DAO_FURNACE", ""))
    if furnace is None:
        raise RuntimeError("Set DEEPINFER_DAO_FURNACE to the executable for this platform")
    furnace = Path(furnace).resolve()
    wrapper, log = launcher(work, furnace)
    torch.set_num_threads(1)
    api_signatures = signatures(source)
    if signatures(impl_dir / "attn.py") != api_signatures:
        raise AssertionError("Attention entry-point signatures or decorators changed")
    required = set(api_signatures)
    with patch.dict(os.environ, {"DEEPINFER_DAO_FURNACE": str(wrapper),
                                 "DEEPINFER_TEST_FLASHMLA_REFERENCE": str(reference_path)}):
        expected, original_hits, original_calls, original_host = observe(original, original_dir, original)
        original_distributed = gloo.run(original, original_dir, original)
        if log.exists() or original_calls or original_host is not None:
            raise AssertionError("The original reference invoked a Dao runtime")
        actual, actual_hits, calls, host = observe(project, impl_dir, original)
        distributed = gloo.run(project, impl_dir, original)

    if len(required) != 29 or required - original_hits.keys() or required - actual_hits.keys() or set(calls) != required:
        raise AssertionError(f"Coverage mismatch, missing original/candidate/Dao: "
                             f"{required-original_hits.keys()}, {required-actual_hits.keys()}, {required-set(calls)}")
    groups = {}
    for name, expected_cases in expected.items():
        if expected_cases != actual[name]:
            different = [key for key in expected_cases if expected_cases[key] != actual[name].get(key)]
            raise AssertionError(f"Attention observations differ in {name}: {different}")
        groups[name] = {"count": len(expected_cases), "digest": digest(expected_cases)}
    if original_distributed != distributed:
        raise AssertionError("The two-rank Gloo inputs, gathered values, outputs or caches differ")
    driver = impl_dir / "_attn_driver.dao"
    records = [json.loads(line) for line in log.read_text().splitlines()]
    if any(args != [str(driver)] for args, rank in records):
        raise AssertionError(f"The furnace received a different driver: {records}")
    starts_by_process = Counter("local" if rank is None else f"rank-{rank}" for args, rank in records)
    if set(starts_by_process) != {"local", "rank-0", "rank-1"}:
        raise AssertionError(f"Missing furnace starts: {starts_by_process}")

    rank_results = []
    for rank in distributed["ranks"]:
        rank_results.append({
            "rank": rank["rank"],
            "sent_first_elements": [g["sent"]["data"][0][0][0] for g in rank["gathers"]],
            "main_cache_sha256": digest(rank["main_cache"]),
            "input_released_before_gather": rank["input_released_before_gather"],
            "draft_changed_slots": rank["draft_changed_slots"],
            "prefill_output": rank["prefill"]["data"],
        })
    examples = {key: {field: case[field] for field in ("core", "output", "kernel_heads", "index", "extra")}
                for key, case in expected["decoder"].items()}
    return {"verification_ok": True, "api_sha256": digest(api_signatures), "reference_path": str(reference_path), "called_methods": sorted(required), "groups": groups, "decoder_examples": examples,
            "gloo": {"backend": distributed["backend"], "world_size": distributed["world_size"], "ranks": rank_results,
                     "digest": digest(distributed)}, "source_sha256": source_sha, "runtime_sha256": runtime_sha,
            "furnace_sha256": sha(furnace),
            "execution": {"implementation_path": str(impl_dir / "attn.py"), "host_path": str(host),
                          "driver_path": str(driver), "driver_sha256": sha(driver), "furnace_path": str(furnace),
                          "furnace_sha256": sha(furnace), "furnace_starts": len(records),
                          "starts_by_process": dict(starts_by_process), "dao_calls": dict(sorted(calls.items()))}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, type=Path, help="candidate DeepInfer directory")
    parser.add_argument("--original", required=True, type=Path, help="original DeepInfer directory")
    parser.add_argument("--implementation-dir", type=Path, help="load attention programs from this installed v4_modules directory")
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    project = args.project.resolve()
    implementation = (args.implementation_dir or project / loader.REL).resolve()
    with tempfile.TemporaryDirectory(prefix="deepinfer-attn-") as tmp:
        report = run(project, args.original.resolve(), implementation, Path(tmp))
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
