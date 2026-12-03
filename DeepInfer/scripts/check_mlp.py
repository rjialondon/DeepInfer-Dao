"""Compare all three V4 decoder components and the public MoE replacement on CPU."""
import argparse
from collections import Counter
from itertools import product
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
from check_index_attention import INDEX_PRODUCTS, ORIGINAL_ATTENTION, ORIGINAL_INDEX
from attention_checks import loader as attention_loader
from index_attention_checks import fp4, loader as index_loader, numerics as index_numerics
from mlp_checks import chain, construction, distributed, gate, loader, numerics, weights

REL = loader.REL
GROUPS = {"gate": gate, "weights": weights, "numerics": numerics, "distributed": distributed,
          "construction": construction}
ORIGINAL_MLP = "200acdcb0b8e1f08ab4d2ba62b1d42166f96dbe1edb32faa6a22ffbe5359c467"
MODULES = {"attn": "attn", "index": "index_attn", "mlp": "mlp"}
DECODER = loader.DECODER.replace(".", "/") + ".py"


def check_inputs(original, previous, project):
    support = set(attention_loader.SUPPORT) | set(fp4.FILES) | set(loader.SUPPORT) | set(weights.FILES) | set(numerics.FILES) | {
        attention_loader.BACKEND.replace(".", "/") + ".py", attention_loader.KINDEX, attention_loader.VENDOR,
        index_numerics.DG, index_numerics.MATH, index_numerics.CANDIDATES, index_numerics.SLOTS,
        distributed.EP_REFERENCE, "vendor/DeepEP/deep_ep/utils/math.py",
        "deepinfer/model_executor/layers/layernorm.py", str(REL / "hc.py"),
    }
    source = {name: sha(original / name) for name in sorted(support)}
    ref = attention_loader.decoder_reference
    fixed = (ref.PATH, ref.HC_PATH, ref.CROSS_PATH)
    for root in (previous, project):
        for name, expected in source.items():
            path = (original if root == project and name in fixed else root) / name
            if name.startswith("vendor/") and not path.exists():
                continue  # Installed wheels take the test references from the original checkout.
            if sha(path) != expected:
                raise ValueError(f"Dependency differs from the original: {path}")
    for name, expected in (("mlp.py", ORIGINAL_MLP), ("attn.py", ORIGINAL_ATTENTION),
                           ("index_attn.py", ORIGINAL_INDEX)):
        path = REL / name
        if sha(original / path) != expected:
            raise ValueError(f"Unexpected original {path}")
        source[str(path)] = expected
    if sha(previous / REL / "mlp.py") != ORIGINAL_MLP:
        raise ValueError("Expected the original expert layer in the previous public checkout")
    retained = (*ATTENTION_PRODUCTS, *INDEX_PRODUCTS)
    runtime = {name: sha(project / REL / name) for name in (*retained, *loader.PRODUCT)}
    for name in retained:
        if sha(previous / REL / name) != runtime[name]:
            raise ValueError(f"Previous public delivery changed: {name}")
    return source, runtime


def check_module(role, module, directory, dao, execution):
    name = MODULES[role]
    path = Path(module.__file__).resolve()
    if path != directory / (name + ".py"):
        raise AssertionError(f"Unexpected {role} module: {path}")
    execution["module_paths"][role] = str(path)
    runtime = sys.modules.get(loader.PACKAGE + "._" + name + "_runtime")
    if not dao:
        if runtime is not None:
            raise AssertionError(f"Original {role} loaded a Dao runtime: {runtime}")
        return None
    host = Path(runtime.__file__).resolve()
    interpreter = getattr(runtime, "_host", runtime)
    shared = Path(interpreter.__file__).resolve()
    if host != directory / ("_" + name + "_runtime.py") or shared != directory / "_attn_runtime.py":
        raise AssertionError(f"Wrong {role} host: {host}, shared interpreter: {shared}")
    driver = interpreter._DRIVER.resolve()
    if driver != directory / ("_" + name + "_driver.dao"):
        raise AssertionError(f"Wrong {role} driver: {driver}")
    execution["host_paths"][role] = str(host)
    execution["shared_host_paths"][role] = str(shared)
    execution["driver_paths"][role] = str(driver)
    execution["driver_sha256"][role] = sha(driver)
    return runtime


def record_starts(log, execution, gloo):
    records = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    expected = {path for path in execution["driver_paths"].values() if path}
    starts = Counter(tuple(args) for args, _ in records)
    if set(starts) != {(path,) for path in expected}:
        raise AssertionError(f"Unexpected furnace starts: {starts}, expected paths: {expected}")
    for role, path in execution["driver_paths"].items():
        execution["driver_starts"][role] = starts[(path,)]
    by_rank = Counter((rank, tuple(args)) for args, rank in records if rank is not None)
    mlp = execution["driver_paths"]["mlp"]
    expected_ranks = {(rank, (mlp,)) for rank in ("0", "1")} if gloo and mlp else set()
    if set(by_rank) != expected_ranks:
        raise AssertionError(f"Wrong rank, expert driver or Gloo worker launch: {by_rank}")
    execution["gloo_driver_starts"] = {rank: by_rank[rank, (mlp,)] for rank in ("0", "1")}


def observe(tree, directories, enabled, original, furnace, work, primary):
    counts, calls = Counter(), Counter()
    execution = {field: dict.fromkeys(MODULES) for field in (
        "driver_paths", "driver_sha256", "host_paths", "shared_host_paths", "module_paths", "driver_starts")}
    wrapper, log = launcher(work, furnace)
    settings = {"DEEPINFER_DAO_FURNACE": str(wrapper),
                "DEEPINFER_TEST_FLASHMLA_REFERENCE": str(original / attention_loader.VENDOR)}
    with patch.dict(os.environ, settings):
        with loader.loaded(tree, directories["mlp"], original) as api:
            mlp = check_module("mlp", api, directories["mlp"], enabled["mlp"], execution)
            if Path(api._fixture_decoder_layer.__file__).resolve() != original / DECODER:
                raise AssertionError("The original decoder caller loaded from another tree")
            mlp_path = execution["module_paths"]["mlp"]
            def profile(frame, event, arg):
                if event == "call":
                    code = frame.f_code
                    if code.co_filename == mlp_path:
                        counts[code.co_qualname] += 1
                    if mlp and code is mlp.invoke.__code__:
                        calls[frame.f_locals["name"]] += 1
            prior = sys.getprofile()
            try:
                sys.setprofile(profile)
                observations = {name: module.run(api) for name, module in GROUPS.items()} if primary else {}
                with index_loader.loaded(tree, directories["index"], directories["attn"], original) as idx:
                    attn = check_module("attn", idx._attention, directories["attn"], enabled["attn"], execution)
                    index = check_module("index", idx, directories["index"], enabled["index"], execution)
                    interpreters = [getattr(rt, "_host", rt) for rt in (attn, index, mlp) if rt]
                    if len(set(interpreters)) != len(interpreters):
                        raise AssertionError("Decoder components shared a live Dao interpreter")
                    if sha(Path(idx._attention._fixture_decoder_layer.__file__)) != sha(original / DECODER):
                        raise AssertionError("Decoder fixture differs from the fixed reference")
                    observations["decoder"] = chain.run(api, idx)
            finally:
                sys.setprofile(prior)
        if primary:
            observations["gloo"] = distributed.run_gloo(tree, directories["mlp"], original)
    execution["dao_calls"] = dict(sorted(calls.items()))
    record_starts(log, execution, primary)
    return observations, counts, calls, execution


def compare(label, name, reference, result):
    if reference != result or digest(reference) != digest(result):
        keys = [key for key in reference.keys() | result.keys()
                if reference.get(key) != result.get(key) or digest(reference.get(key)) != digest(result.get(key))]
        raise AssertionError(f"{label}: {name} differs in {keys}")


def run(original, previous, project, work):
    source, runtime = check_inputs(original, previous, project)
    api = signatures(original / REL / "mlp.py")
    if len(api) != 22 or api != signatures(project / REL / "mlp.py"):
        raise AssertionError("The expert layer signatures or decorators changed")
    furnace = shutil.which(os.environ.get("DEEPINFER_DAO_FURNACE", ""))
    if furnace is None:
        raise RuntimeError("Set DEEPINFER_DAO_FURNACE to the selected furnace executable")
    torch.set_num_threads(1)
    execution, combinations = {}, {}
    expected = None
    for flags in product((False, True), repeat=3):
        enabled = dict(zip(MODULES, flags, strict=True))
        original_run = not any(flags)
        previous_run = flags == (True, True, False)
        primary = original_run or previous_run or all(flags)
        tree = original if original_run else previous if previous_run else project
        dirs = {role: (tree if dao or previous_run else original) / REL for role, dao in enabled.items()}
        label = "/".join(f"{role}={'dao' if dao else 'source'}" for role, dao in enabled.items())
        folder = work / label
        folder.mkdir(parents=True)
        result, counts, calls, execution[label] = observe(
            tree, dirs, enabled, original, Path(furnace).resolve(), folder, primary)
        if primary and (api.keys() - counts.keys() or (enabled["mlp"] and calls.keys() != api.keys())):
            raise AssertionError(f"{label}: missing expert entries {api.keys() - counts.keys()}, Dao calls {calls}")
        if expected is None:
            expected = result
        for name, value in result.items():
            compare(label, name, expected[name], value)
        combinations[label] = digest(result["decoder"])
    gloo = expected.pop("gloo")
    examples = {name: stages[-1] for name, stages in expected["decoder"].items()}
    groups = {name: {"count": len(cases), "digest": digest(cases)} for name, cases in expected.items()}
    case_digests = {name: {case: digest(value) for case, value in cases.items()} for name, cases in expected.items()}
    return {
        "verification_ok": True, "api_sha256": digest(api), "called_methods": sorted(api),
        "groups": groups, "case_digests": case_digests, "source_observations": expected,
        "decoder_combinations": combinations, "decoder_examples": examples,
        "single_weight": expected["numerics"]["bf16/down-projection-one-weight"],
        "gloo": gloo, "source_sha256": source, "runtime_sha256": runtime,
        "execution": execution, "furnace_sha256": sha(Path(furnace).resolve()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", required=True, type=Path, help="original DeepInfer directory")
    parser.add_argument("--previous", required=True, type=Path, help="previous public checkout with Dao attention and index")
    parser.add_argument("--project", required=True, type=Path, help="candidate DeepInfer tree or relocated installation root")
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="deepinfer-mlp-") as td:
        report = run(args.original.resolve(), args.previous.resolve(), args.project.resolve(), Path(td))
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
