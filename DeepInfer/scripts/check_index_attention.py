"""Compare the original sparse indexer, its public caller and their independent Dao replacements on CPU."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_attention import PRODUCTS as ATTENTION_PRODUCTS, digest, launcher, sha, signatures
from attention_checks import loader as attention_loader
from index_attention_checks import boundaries, decoder, fp4, loader, numerics

REL = loader.REL
INDEX_PRODUCTS = loader.PRODUCT
ORIGINAL_INDEX = "01eafdb37886e6b62be5a28bc6c51ca481f351426e94427d610287cbd35b0742"
ORIGINAL_ATTENTION = "706fcc314777d33b7ab8fc42b6e3dba93d9e821cff318f7f03ed90b1f24906c6"


def check_inputs(original, previous, project):
    support = set(attention_loader.SUPPORT) | set(fp4.FILES) | {
        attention_loader.BACKEND.replace(".", "/") + ".py", attention_loader.KINDEX, attention_loader.VENDOR,
        numerics.DG, numerics.MATH, numerics.CANDIDATES, numerics.SLOTS,
    }
    source = {name: sha(original / name) for name in sorted(support)}
    fixed = (attention_loader.decoder_reference.PATH, attention_loader.decoder_reference.CROSS_PATH)
    for root in (previous, project):
        for name, expected in source.items():
            path = (original if root == project and name in fixed else root) / name
            if name.startswith("vendor/") and not path.exists():
                continue
            if sha(path) != expected:
                raise ValueError(f"Dependency differs from the original: {path}")
    for name, sign in (("attn.py", ORIGINAL_ATTENTION), ("index_attn.py", ORIGINAL_INDEX)):
        path = REL / name
        if sha(original / path) != sign:
            raise ValueError(f"Unexpected original {path}")
        source[str(path)] = sign
    if sha(previous / REL / "index_attn.py") != ORIGINAL_INDEX:
        raise ValueError("Expected the original indexer in the previous public tree")
    runtime = {name: sha(project / REL / name) for name in (*ATTENTION_PRODUCTS, *INDEX_PRODUCTS)}
    for name in ATTENTION_PRODUCTS:
        if sha(previous / REL / name) != runtime[name]:
            raise ValueError(f"The previous attention delivery changed: {name}")
    return source, runtime


def observe(project, index_dir, attention_dir, original, work, *, dao_index, dao_attention, primary):
    hits = Counter()
    calls = Counter()
    index_py = index_dir / "index_attn.py"
    attention_py = attention_dir / "attn.py"
    index_driver = index_dir / "_index_attn_driver.dao"
    attention_driver = attention_dir / "_attn_driver.dao"
    host_path = None
    wrapper, log = launcher(work, Path(shutil.which(os.environ["DEEPINFER_DAO_FURNACE"])).resolve())
    with patch.dict(os.environ, {"DEEPINFER_DAO_FURNACE": str(wrapper),
                                 "DEEPINFER_TEST_FLASHMLA_REFERENCE": str(original / attention_loader.VENDOR)}):
        with loader.loaded(project, index_dir, attention_dir, original) as api:
            if Path(api.__file__).resolve() != index_py or Path(api._attention.__file__).resolve() != attention_py:
                raise AssertionError("The decoder loaded a different indexer or attention module")
            runtime = sys.modules.get(loader.PACKAGE + "._index_attn_runtime")
            attention_runtime = sys.modules.get(loader.PACKAGE + "._attn_runtime")
            if dao_index:
                host_path = Path(runtime.__file__).resolve()
                if host_path != index_dir / "_index_attn_runtime.py" or Path(runtime._host.__file__).resolve() != index_dir / "_attn_runtime.py":
                    raise AssertionError("Indexer runtime or shared host loaded from the wrong location")
            elif runtime is not None:
                raise AssertionError("The original indexer imported a Dao runtime")
            if dao_attention and Path(attention_runtime.__file__).resolve() != attention_dir / "_attn_runtime.py":
                raise AssertionError("Attention runtime loaded from the wrong location")
            def profile(frame, event, arg):
                if event != "call":
                    return
                code = frame.f_code
                if code.co_filename == str(index_py):
                    hits[code.co_qualname] += 1
                if runtime is not None and code is runtime.invoke.__code__:
                    calls[frame.f_locals["name"]] += 1

            prior = sys.getprofile()
            try:
                sys.setprofile(profile)
                observations = {}
                if primary:
                    observations["boundaries"] = boundaries.run(api)
                    observations["numerics"] = numerics.run(api)
                    observations["fp4"] = fp4.run(api)
                    observations["page_tail"] = numerics.page_tail(api)
                observations["decoder"] = decoder.run(api)
            finally:
                sys.setprofile(prior)
    records = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    paths = Counter(tuple(args) for args, _ in records)
    expected = set()
    if dao_attention:
        expected.add((str(attention_driver),))
    if dao_index:
        expected.add((str(index_driver),))
    if set(paths) != expected:
        raise AssertionError(f"Unexpected actual furnace drivers: {dict(paths)} vs {expected}")
    execution = {
        "index_path": str(index_py), "attention_path": str(attention_py), "index_host": str(host_path) if host_path else None,
        "attention_host": str(attention_dir / "_attn_runtime.py") if dao_attention else None,
        "index_driver": str(index_driver) if dao_index else None,
        "attention_driver": str(attention_driver) if dao_attention else None,
        "driver_sha256": {"index": sha(index_driver) if dao_index else None,
                          "attention": sha(attention_driver) if dao_attention else None},
        "driver_starts": {"index": paths[(str(index_driver),)], "attention": paths[(str(attention_driver),)]},
        "dao_calls": dict(sorted(calls.items())),
    }
    return observations, hits, calls, execution


def run(original, previous, project, work):
    source_sha, runtime_sha = check_inputs(original, previous, project)
    baseline_api = signatures(original / REL / "index_attn.py")
    if len(baseline_api) != 14 or baseline_api != signatures(project / REL / "index_attn.py"):
        raise AssertionError("The original indexer signatures or decorators changed")
    furnace = shutil.which(os.environ.get("DEEPINFER_DAO_FURNACE", ""))
    if furnace is None:
        raise RuntimeError("Set DEEPINFER_DAO_FURNACE to the platform's furnace executable")
    torch.set_num_threads(1)
    # The two business modules come from the named checkout even for mixed pairings.
    pairs = (
        ("attn=source/index=source", original, original, original, False, False, True),
        ("attn=dao/index=source", previous, previous, previous, True, False, True),
        ("attn=source/index=dao", project, original, project, False, True, False),
        ("attn=dao/index=dao", project, project, project, True, True, True),
    )
    expected = None
    execution = {}
    combinations = {}
    for label, tree, attention_root, index_root, dao_attention, dao_index, primary in pairs:
        folder = work / label
        folder.mkdir(parents=True)
        observations, hits, calls, execution[label] = observe(
            tree, index_root / REL, attention_root / REL, original, folder,
            dao_index=dao_index, dao_attention=dao_attention, primary=primary)
        if primary:
            if not baseline_api.keys() <= hits.keys() or (dao_index and calls.keys() != baseline_api.keys()):
                raise AssertionError(f"Incomplete index entry coverage at {label}: {hits.keys()}, {calls.keys()}")
        if expected is None:
            expected = observations
        for name, result in observations.items():
            if result != expected[name] or digest(result) != digest(expected[name]):
                different = [key for key in result.keys() | expected[name].keys() if result.get(key) != expected[name].get(key)]
                raise AssertionError(f"{label}: {name} differs in {different}")
        combinations[label] = digest(observations["decoder"])
    groups = {name: {"count": len(cases), "digest": digest(cases)} for name, cases in expected.items() if name != "page_tail"}
    examples = {}
    for name, case in expected["decoder"].items():
        stage = case["stages"][-1]
        examples[name] = {key: stage[key][0] for key in ("mqa_topk", "attention_indices", "core", "output")}
    return {
        "verification_ok": True, "called_methods": sorted(baseline_api), "api_sha256": digest(baseline_api),
        "groups": groups, "decoder_combinations": combinations, "decoder_examples": examples,
        "boundary_cases": expected["boundaries"],
        "partial_write": expected["numerics"]["second-chunk-error"], "page_tail": expected["page_tail"],
        "packed_cache_examples": expected["fp4"], "source_sha256": source_sha, "runtime_sha256": runtime_sha,
        "furnace_sha256": sha(Path(furnace).resolve()), "execution": execution,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", required=True, type=Path, help="original DeepInfer directory")
    parser.add_argument("--previous", required=True, type=Path, help="previous DeepInfer directory, containing the delivered Dao attention")
    parser.add_argument("--project", required=True, type=Path, help="candidate DeepInfer directory or relocated installation root")
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="deepinfer-index-attention-") as td:
        report = run(args.original.resolve(), args.previous.resolve(), args.project.resolve(), Path(td))
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
