"""Compare DeepSeek at its original model and scheduler entry points on CPU."""
import argparse
from collections import Counter
from contextlib import contextmanager
import itertools
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import tempfile
from unittest.mock import patch

import numpy
import safetensors
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_model_metadata import METADATA, verify_delivery as verify_metadata
from check_attention import digest, launcher, sha, signatures
from check_model_runner import Calls as RunnerCalls, MODULES as PREVIOUS_MODULES
from check_worker import BASELINE, compare, count_starts, read_starts, starts_report
from deepseek_checks import backbone, distributed, experts, host, layers, loader, mirror, stack, weights
from dflash_checks import loader as draft_loader, rounds as draft_rounds
from model_runner_checks import loader as runner_loader, native
from target_sampling_checks import loader as target_loader, rounds as target_rounds
from worker_checks import loader as worker_loader


PREDECESSOR = "223b25914f67dc536ccfa48fe98a7d9c20d208cc"
BASELINE_MANIFEST = "64553715daa465eb544a60dac1fefaa870d1ff1f55f2c7acb210267068a7b396"
RETAINED_MANIFEST = "af256ac1a4482c14a2d9c5ce8e379de9206b3568f0018118a7d8a24465aabc84"
MODEL = loader.REL / "deepseek.py"
V4 = loader.REL / "v4_modules"
LOWER = {"attn": V4 / "attn.py", "index": V4 / "index_attn.py", "mlp": V4 / "mlp.py"}
MODULES = {**PREVIOUS_MODULES, "deepseek": MODEL, **LOWER}
GENERATORS = {"DeepseekModel._init_yoco._genexpr_137_26", "DeepseekForCausalLM._init_eplb._genexpr_362_21"}
SOURCE_GENERATORS = {name.rsplit(".", 1)[0] + ".<genexpr>" for name in GENERATORS}
CALLBACK = "DeepseekForCausalLM.sample._moe_lb_post_func"
INLINE = "DeepseekForCausalLM._init_eplb.expert_comm_weights"
CLEANUP = "DeepseekForCausalLM.simulated_moe_imbalance.__finally__"


def source_paths():
    paths = {*MODULES.values(), *loader.SUPPORT, *runner_loader.SUPPORT, *runner_loader.SELECTIONS, draft_rounds.COPY,
             *worker_loader.SUPPORT, *draft_loader.SUPPORT, *draft_loader.CONSTANTS, *target_loader.SUPPORT,
             target_loader.BUCKET, target_loader.VERIFICATION, *native.FILES, *weights.FILES, *backbone.FILES,
             *layers.FILES, *experts.FILES, *mirror.FILES, *stack.FILES, *target_rounds.FILES}
    for name in ("cuda/random_sampling", "random_sampling", "sum_smaller_probs", "fused_sample"):
        paths.add(target_rounds.OPS + name + ".py")
    return sorted(set(map(str, paths)))


def products():
    return sorted({str(rel.parent / name) for rel in MODULES.values() for name in
                   (rel.name, rel.stem + ".dao", "_" + rel.stem + "_runtime.py", "_" + rel.stem + "_driver.dao")})


def check_inputs(project, original, native_source):
    verify_metadata(project)
    weights.verify_vision(project)
    sources = {name: sha(original / name) for name in source_paths()}
    if digest(sources) != BASELINE_MANIFEST:
        raise ValueError(f"The reference manifest differs from {BASELINE}")
    ref = draft_loader.decoder_reference
    replaced = {METADATA, runner_loader.LAYER_UTILS, runner_loader.MODEL_OUTPUT, runner_loader.DECODE_PERF_CACHE, draft_loader.PARAMS, *target_loader.VARIANTS, *map(str, MODULES.values()), ref.PATH, loader.draft_cache.YOCO, ref.HC_PATH, ref.CROSS_PATH,
                str(loader.HF_WEIGHTS), str(loader.HF_NAMES), str(loader.HF_LOADING),
                "deepinfer/model_executor/eplb/policy.py", "deepinfer/model_config_loader.py", weights.PROCESSOR,
                *weights.VISION_MODULES}
    for path, expected in sources.items():
        if path.startswith("vendor/") or path in native.BASELINE_ABI or path in replaced:
            continue
        root = native_source if path.startswith("csrc/") else project
        if sha(root / path) != expected:
            raise ValueError(f"Dependency differs from the reference: {path}")
    runtime = {name: sha(project / name) for name in products()}
    retained = {k: v for k, v in runtime.items() if Path(k).parent != loader.REL}
    if digest(retained) != RETAINED_MANIFEST:
        raise ValueError(f"A previously delivered runtime differs from {PREDECESSOR} with transport f88ffc8 and Dao b076cdb214d3")
    return sources, runtime


class Calls(RunnerCalls):
    modules = MODULES

    def __init__(self, execution, model, sampling, full, original):
        self.roots = {"worker": execution, "model_runner": execution, "deepseek": model,
                      "dflash": sampling, "target": sampling}
        if full:
            self.roots.update(dict.fromkeys(LOWER, model))
        self.expected = {role: str(root / MODULES[role]) for role, root in self.roots.items()}
        self.by_file = {path: role for role, path in self.expected.items()}
        self.hits = {role: Counter() for role in self.roots}
        self.dispatches = {role: Counter() for role in self.roots}
        self.paths = {key: dict.fromkeys(self.roots) for key in
                      ("module_paths", "host_paths", "shared_host_paths", "driver_paths")}
        self.hosts = {}
        self.lower_hosts = {str(model / rel.parent / f"_{rel.stem}_runtime.py"): role for role, rel in LOWER.items()}
        self.caller_paths = {}
        self.callers = {}
        for root, rel, methods in (
            (execution, MODULES["worker"], ("execute_model_step", "flush_inflight_reqs")),
            (execution, MODULES["model_runner"], ("execute_main_model", "execute_sample", "post_process")),
            (model, MODEL, ("forward", "sample")),
            (original, target_loader.SAMPLER, ("forward",)),
        ):
            names = {name: f"{rel}::{name}" for name in methods}
            self.caller_paths[str(root / rel)] = names
            self.callers.update(dict.fromkeys(names.values(), 0))

    def profile(self, frame, event, arg):
        if event == "return" and frame.f_code.co_name == "<module>":
            # A nested lower-layer fixture temporarily replaces entries in sys.modules.
            role = self.lower_hosts.get(frame.f_code.co_filename)
            module = sys.modules.get(frame.f_globals.get("__name__")) if role else None
            if module is not None and module.__dict__ is frame.f_globals:
                self.hosts[role] = module
        if event == "call":
            super().profile(frame, event, arg)

    @contextmanager
    def tracking(self, api):
        for role, module in (("worker", api._worker), ("model_runner", api._runner),
                             ("deepseek", api), ("dflash", api._dflash), ("target", api._target)):
            if hasattr(module, "_dao_invoke"):
                self.hosts[role] = sys.modules[module.__package__ + "._" + MODULES[role].stem + "_runtime"]
        previous = sys.getprofile()
        try:
            sys.setprofile(self.profile)
            yield
        finally:
            sys.setprofile(previous)


def observe(project, original, execution, model, sampling, extension, furnace, work):
    work.mkdir()
    wrapper, log = launcher(work, furnace)
    full = execution == model == sampling
    calls = Calls(execution, model, sampling, full, original)
    roots = dict(execution_project=execution, model_project=model, sampling_project=sampling)
    observations, pairs, pair_starts = {}, {}, {}
    # Compare exact spawn counts across installs without timing-dependent idle expiration.
    with patch.dict(os.environ, {"DEEPINFER_DAO_FURNACE": str(wrapper), "DEEPINFER_DAO_SEGMENT_IDLE_MS": "0"}):
        if full:
            for name, suite in (("weights", weights), ("host", host), ("backbone", backbone),
                                ("layers", layers), ("experts", experts)):
                with loader.loaded(project, original, **roots) as api, calls.tracking(api):
                    result = suite.run(api)
                    if name == "host":
                        if not result["verification_ok"]:
                            raise AssertionError("DeepSeek host contract failed")
                        result = result["cases"]
                    observations[name] = result
        with loader.loaded(project, original, native=extension, **roots) as api, calls.tracking(api):
            observations["stack"] = stack.run(api, extension)
        if full:
            for name in ("experts", "mirror"):
                offset = len(read_starts(log))
                pair = distributed.run_pair(name, project, original, model, execution, sampling)
                if pair["world_size"] != 2 or len(pair["ranks"]) != 2:
                    raise AssertionError(f"Expected two communicating ranks: {name}")
                starts = count_starts(read_starts(log)[offset:])
                expected = Counter()
                if model != original:
                    for rank in ("0", "1"):
                        expected[((calls.paths["driver_paths"]["deepseek"],), rank)] = 2
                        if name == "experts":
                            expected[((calls.paths["driver_paths"]["mlp"],), rank)] = 1
                if starts != expected:
                    raise AssertionError(f"Unexpected {name} rank, driver path or launch count: {starts}")
                pair_starts[name] = starts_report(starts)
                pairs[name] = pair
    required = ()
    if full and project != original:
        required = tuple((project / rel).with_suffix(".dao") for rel in weights.VISION_MODULES)
    return observations, pairs, calls.summarize(log, original, pair_starts, required_drivers=required)


def run(project, original, native_source, work):
    sources, runtime = check_inputs(project, original, native_source)
    methods = signatures(original / MODEL)
    if len(methods) != 16 or signatures(project / MODEL) != methods:
        raise ValueError("The DeepSeek signatures or decorators changed")
    binary = shutil.which(os.environ.get("DEEPINFER_DAO_FURNACE", ""))
    if binary is None:
        raise ValueError("Set DEEPINFER_DAO_FURNACE to the published Xianglu executable")
    furnace = Path(binary).resolve()
    stamp = sha(furnace)
    torch.set_num_threads(1)
    extension = native.load_binary(native.build(original, work / "native", native_source=native_source))
    cross, executions = {}, {}
    for versions in itertools.product(("source", "dao"), repeat=3):
        label = "/".join(f"{role}={version}" for role, version in zip(("execution", "deepseek", "sampling"), versions))
        roots = [original if version == "source" else project for version in versions]
        selected = original if versions == ("source",) * 3 else project
        results, pairs, calls = observe(selected, original, *roots, extension, furnace, work / "-".join(versions))
        executions[label] = calls
        if versions == ("source",) * 3:
            reference, gloo = results, pairs
            required = methods.keys() | SOURCE_GENERATORS | {CALLBACK, INLINE}
            if not required <= calls["facade_calls"]["deepseek"].keys():
                raise AssertionError(f"Missing original DeepSeek calls: {required - calls['facade_calls']['deepseek'].keys()}")
        if versions == ("dao",) * 3:
            dispatched = calls["dao_calls"]["deepseek"].keys()
            if not methods.keys() <= calls["facade_calls"]["deepseek"].keys() or dispatched != methods.keys() | GENERATORS | {CALLBACK, CLEANUP}:
                raise AssertionError(f"Unexpected DeepSeek facade or Dao dispatch: {dispatched}")
        for key, result in results.items():
            compare(label + "/" + key, reference[key], result)
        for key, pair in pairs.items():
            compare(label + "/" + key, gloo[key], pair)
        cross[label] = digest(results["stack"])
    if (sources, runtime) != check_inputs(project, original, native_source) or sha(furnace) != stamp:
        raise ValueError("A reference, product or furnace changed during the comparison")
    hf_weights = weights.compare_weight_loaders(project, original, names_project=project)
    return {
        "verification_ok": True, "source_commit": BASELINE, "previous_commit": PREDECESSOR,
        "environment": {"python": platform.python_version(), "platform": platform.platform(), "torch": str(torch.__version__),
                        "numpy": numpy.__version__, "safetensors": safetensors.__version__, "cuda_available": torch.cuda.is_available()},
        "api_sha256": digest(methods), "called_methods": sorted(methods), "dao_invocations": sorted(dispatched),
        "source_generators": sorted(SOURCE_GENERATORS), "dao_generators": sorted(GENERATORS),
        "source_nested_helpers": sorted((CALLBACK, INLINE)), "dao_cleanup": CLEANUP,
        "source_sha256": sources, "runtime_sha256": runtime, "furnace_sha256": stamp,
        "groups": {name: {"count": len(group), "digest": digest(group)} for name, group in reference.items()},
        "case_digests": {name: {case: digest(value) for case, value in group.items()} for name, group in reference.items()},
        "hf_weights": hf_weights,
        "hf_loading": weights.compare_loading(project, original, hf_weights["source_observations"]),
        "hf_names": weights.compare_names(project, original),
        "source_observations": reference, "cross_stack": cross, "gloo": gloo, "execution": executions,
        "native": {"baseline_abi": sorted(native.BASELINE_ABI), "delivered_files": sorted(native.DELIVERED_FILES),
                   "original": str(original), "native_source": str(native_source)},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list-sources", action="store_true", help="print required reference paths from the repository baseline")
    parser.add_argument("--project", type=Path, help="checkout or installed wheel containing deepinfer/")
    parser.add_argument("--original", type=Path, help="fixed reference files from the e52cbdd baseline")
    parser.add_argument("--native-source", type=Path, help="checkout or unpacked source distribution for native inputs")
    parser.add_argument("--report", type=Path, help="write the evidence as JSON")
    args = parser.parse_args()
    if args.list_sources:
        print("\n".join(source_paths()))
    else:
        if not all((args.project, args.original, args.report)) or not __debug__:
            parser.error("enable assertions and supply --project, --original and --report")
        with tempfile.TemporaryDirectory(prefix="deepinfer-deepseek-") as temp:
            result = run(args.project.resolve(), args.original.resolve(), (args.native_source or args.project).resolve(), Path(temp))
        args.report.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
