"""Exercise DFlash and its target sampler from their original and delivered import paths."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import tempfile
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_model_metadata import METADATA, verify_delivery as verify_metadata
from check_attention import digest, launcher, sha, signatures
from attention_checks import loader as attn_loader
from mlp_checks import loader as mlp_loader, numerics as mlp_numerics
from target_sampling_checks import loader as target_loader, numerics as target_numerics, rounds as target_rounds
from dflash_checks import cache, construction, contexts, forward, loader, random_stream, rounds

GROUPS = {"cache": cache, "construction": construction, "forward": forward, "rounds": rounds,
          "random_stream": random_stream, "contexts": contexts}
BASELINE_MANIFEST = '77030341c1c6ffa0e0cd4c95f734fc220b6058bc53280bbd508516a6c33ee1a0'
PREVIOUS_RUNTIME = '9af53c318bcafad106978179d8f682a3ab700897770d728478cfd56ff8cd8061'
MODULES = {"dflash": loader.REL / "dflash.py", "target": loader.TARGET / "target_sampling.py",
           "attn": loader.MODEL / "attn.py", "mlp": loader.MODEL / "mlp.py"}
GENERATORS = {"ConfidenceHead.__init__._genexpr_68_32", "DFlash.__init__._genexpr_100_18"}
SOURCE_GENERATORS = {"ConfidenceHead.__init__.<genexpr>", "DFlash.__init__.<genexpr>"}
CALLER = loader.TARGET / "sampler.py"


def source_paths():
    paths = {*MODULES.values(), *loader.SUPPORT, *loader.CONSTANTS, *target_loader.SUPPORT,
             target_loader.BUCKET, target_loader.VERIFICATION, *target_rounds.FILES, *target_numerics.FILES,
             *attn_loader.SUPPORT, attn_loader.VENDOR, attn_loader.KINDEX,
             attn_loader.BACKEND.replace(".", "/") + ".py", *mlp_loader.SUPPORT, *mlp_numerics.FILES,
             "deepinfer/model_executor/model_metadata_utils.py", str(loader.MODEL / "mla_attn.py"),
             "deepinfer/model_executor/layers/tilelang_ops/cache_common.py",
             "deepinfer/model_executor/layers/tilelang_ops/store_kv_cache.py"}
    for suite in GROUPS.values():
        paths.update(getattr(suite, "FILES", ()))
        paths.update(getattr(suite, "EXTRA_FILES", ()))
    return sorted(set(map(str, paths)))


def check_inputs(project, original):
    verify_metadata(project)
    sources = {name: sha(original / name) for name in source_paths()}
    if digest(sources) != BASELINE_MANIFEST:
        raise ValueError("The reference manifest does not match the e52cbdd baseline")
    ref = loader.decoder_reference
    for name, expected in sources.items():
        if name in {METADATA, loader.PARAMS, target_loader.SAMPLER, target_loader.UTILS, target_loader.MASK, cache.RUNNER, cache.MODEL, cache.MODEL_OUTPUT, cache.YOCO, ref.PATH, ref.HC_PATH, ref.CROSS_PATH} or Path(name) in MODULES.values():
            continue
        if name.startswith("vendor/") and not (project / name).exists():
            continue
        if sha(project / name) != expected:
            raise ValueError(f"Dependency changed from the sealed reference: {name}")

    runtime = {}
    for role, rel in MODULES.items():
        stem = rel.stem
        for file in (rel.name, f"{stem}.dao", f"_{stem}_runtime.py", f"_{stem}_driver.dao"):
            path = rel.parent / file
            runtime[str(path)] = sha(project / path)
    retained = {name: value for name, value in runtime.items() if Path(name).parent != loader.REL}
    if digest(retained) != PREVIOUS_RUNTIME:
        raise ValueError("The target sampler, attention or expert delivery changed from 03250c1 with transport f88ffc8")
    return sources, runtime


def compare(label, expected, actual):
    if digest(expected) == digest(actual) and expected == actual:
        return
    keys = sorted(key for key in expected.keys() | actual.keys()
                  if key not in expected or key not in actual or digest(expected[key]) != digest(actual[key]))
    raise AssertionError(f"{label}: different results in {keys}")


def observe(project, original, dflash_root, target_root, full, furnace, work):
    roots = {"dflash": dflash_root, "target": target_root, "attn": project, "mlp": project}
    modules = {role: str(root / MODULES[role]) for role, root in roots.items()}
    by_module = {filename: role for role, filename in modules.items()}
    enabled = {role for role, root in roots.items() if root != original}
    execution = {field: dict.fromkeys(MODULES) for field in
                 ("module_paths", "host_paths", "shared_host_paths", "driver_paths")}
    hits = {role: Counter() for role in MODULES}
    calls = {role: Counter() for role in MODULES}
    work.mkdir()
    wrapped, log = launcher(work, furnace)
    settings = {"DEEPINFER_DAO_FURNACE": str(wrapped),
                "DEEPINFER_TEST_FLASHMLA_REFERENCE": str(original / attn_loader.VENDOR)}
    with patch.dict(os.environ, settings):
        with loader.loaded(project, original, dflash_project=dflash_root, target_project=target_root) as api:
            attached_hosts = {}
            for role, module in (("dflash", api), ("target", api._target)):
                if str(Path(module.__file__).resolve()) != modules[role]:
                    raise RuntimeError(f"Unexpected {role} module: {module.__file__}")
                if role in enabled:
                    host = sys.modules[module.__package__ + "._" + MODULES[role].stem + "_runtime"]
                    if module._dao_invoke is not host.invoke:
                        raise RuntimeError(f"{role} does not enter its own runtime")
                    attached_hosts[role] = vars(host)
            caller = str(Path(api._sampler.__file__).resolve())
            graph = str(Path(api._dflash_graph.__file__).resolve())
            if caller != str(original / CALLER) or graph != str(project / loader.GRAPH):
                raise RuntimeError(f"Unexpected caller or graph runner: {caller}, {graph}")
            execution.update(caller_path=caller, graph_path=graph, sampler_forward_calls=0)

            def profile(frame, event, arg):
                if event != "call":
                    return
                code = frame.f_code
                role = by_module.get(code.co_filename)
                if role is not None:
                    if frame.f_globals.get("__file__") == code.co_filename:
                        execution["module_paths"][role] = code.co_filename
                        hits[role][code.co_qualname.replace(".<locals>.", ".")] += 1
                if code.co_filename == caller and code.co_qualname == "Sampler.forward":
                    execution["sampler_forward_calls"] += 1
                if code.co_name != "invoke":
                    return
                namespace = frame.f_locals.get("namespace")
                if not isinstance(namespace, dict):
                    return
                role = by_module.get(namespace.get("__file__"))
                if role is None or getattr(namespace.get("_dao_invoke"), "__code__", None) is not code:
                    return
                calls[role][frame.f_locals["name"]] += 1
                if execution["host_paths"][role] is not None:
                    return
                host = attached_hosts.get(role, frame.f_globals)
                interpreter = vars(host["_host"]) if "_host" in host else host
                rel = MODULES[role]
                base = roots[role] / rel.parent
                for field, value, wanted in (
                    ("host_paths", host["__file__"], base / f"_{rel.stem}_runtime.py"),
                    ("shared_host_paths", interpreter["__file__"], roots[role] / loader.SHARED),
                    ("driver_paths", interpreter["_DRIVER"], base / f"_{rel.stem}_driver.dao"),
                ):
                    observed = Path(value).resolve()
                    if observed != wanted:
                        raise RuntimeError(f"Unexpected {role} {field}: {observed}, expected {wanted}")
                    execution[field][role] = str(observed)

            old = sys.getprofile()
            try:
                sys.setprofile(profile)
                suites = GROUPS if full else {"forward": forward, "rounds": rounds}
                result = {name: suite.run(api) for name, suite in suites.items()}
            finally:
                sys.setprofile(old)
        gloo = rounds.run_gloo(project, original, target_project=target_root) if full else None

    invoked = {role for role, entries in calls.items() if entries}
    if invoked != enabled:
        raise AssertionError(f"Wrong components entered Dao: {invoked}, expected {enabled}")
    if execution["module_paths"] != modules or not execution["sampler_forward_calls"]:
        raise AssertionError(f"Missing component or Sampler.forward call: {execution['module_paths']}")
    records = [json.loads(row) for row in log.read_text().splitlines()] if log.exists() else []
    starts = Counter((tuple(argv), rank) for argv, rank in records)
    expected = {((execution["driver_paths"][role],), None) for role in enabled}
    if full:
        expected.update(((execution["driver_paths"][role],), rank)
                        for role in enabled.intersection(("target", "dflash")) for rank in ("0", "1"))
    if set(starts) != expected:
        raise AssertionError(f"Unexpected furnace invocations {starts}; expected {expected}")
    execution["driver_starts"] = {role: sum(n for (argv, _), n in starts.items() if argv == (path,))
                                  for role, path in execution["driver_paths"].items()}
    execution["gloo_driver_starts"] = {
        role: {rank: starts[(execution["driver_paths"][role],), rank] for rank in ("0", "1")}
        for role in ("dflash", "target")}
    execution["dao_calls"] = {role: dict(sorted(values.items())) for role, values in calls.items()}
    return result, gloo, hits, execution


def run(project, original, work):
    sources, runtime = check_inputs(project, original)
    interface = signatures(original / MODULES["dflash"])
    if len(interface) != 14 or interface != signatures(project / MODULES["dflash"]):
        raise AssertionError("DFlash Python signatures or decorators changed")
    path = shutil.which(os.environ.get("DEEPINFER_DAO_FURNACE", ""))
    if not path:
        raise ValueError("Set DEEPINFER_DAO_FURNACE to the published Xianglu executable")
    furnace = Path(path).resolve()
    torch.set_num_threads(1)
    execution, combinations = {}, {}
    for draft, target in (("source", "source"), ("source", "dao"), ("dao", "source"), ("dao", "dao")):
        label = f"dflash={draft}/target={target}"
        full = draft == target
        tree = original if draft == target == "source" else project
        result, distributed, hits, observed = observe(
            tree, original, original if draft == "source" else project, original if target == "source" else project,
            full, furnace, work / (draft + "-" + target))
        execution[label] = observed
        if draft == target == "source":
            reference, gloo = result, distributed
            if not (interface.keys() | SOURCE_GENERATORS) <= hits["dflash"].keys():
                raise AssertionError(f"Missing original DFlash calls: {hits['dflash']}")
        if draft == target == "dao":
            invocations = observed["dao_calls"]["dflash"].keys()
            if not interface.keys() <= hits["dflash"].keys() or (interface.keys() | GENERATORS) != invocations:
                raise AssertionError(f"Missing Dao entry points: {observed['dao_calls']['dflash']}")
        for group, cases in result.items():
            compare(label + "/" + group, reference[group], cases)
        combinations[label] = digest({name: result[name] for name in ("forward", "rounds")})
        if full:
            compare(label + "/Gloo", gloo, distributed)
    if gloo["world_size"] != 2 or gloo["collective"] != "Gloo _broadcast_coalesced":
        raise ValueError("Missing real two-rank Gloo broadcast")
    target_rounds.verify_exchange(gloo["ranks"])
    return {
        "verification_ok": True,
        "environment": {"python": platform.python_version(), "platform": platform.platform(), "torch": str(torch.__version__)},
        "api_sha256": digest(interface), "called_methods": sorted(interface), "source_generators": sorted(SOURCE_GENERATORS),
        "dao_generators": sorted(GENERATORS), "dao_invocations": sorted(invocations),
        "source_sha256": sources, "runtime_sha256": runtime, "furnace_sha256": sha(furnace),
        "groups": {k: {"count": len(v), "digest": digest(v)} for k, v in reference.items()},
        "case_digests": {k: {name: digest(value) for name, value in suite.items()} for k, suite in reference.items()},
        "source_observations": reference, "gloo": gloo, "cross_target_sampling": combinations, "execution": execution,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list-sources", action="store_true", help="print relative source paths for the original comparison tree")
    parser.add_argument("--original", type=Path, help="DeepInfer reference files from e52cbdd")
    parser.add_argument("--project", type=Path, help="DeepInfer checkout or relocated package root")
    parser.add_argument("--report", type=Path, help="JSON output file")
    args = parser.parse_args()
    if args.list_sources:
        print("\n".join(source_paths()))
    else:
        if not all((args.original, args.project, args.report)):
            parser.error("--original, --project and --report are required")
        if not __debug__:
            parser.error("run with assertions enabled")
        with tempfile.TemporaryDirectory(prefix="deepinfer-dflash-") as directory:
            data = run(args.project.resolve(), args.original.resolve(), Path(directory))
        args.report.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
