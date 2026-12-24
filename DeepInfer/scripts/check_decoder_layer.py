"""Compare the DeepSeek and DFlash decoder layers at their CPU model and scheduling entry points."""

import argparse
import itertools
import json
import os
import platform
import shutil
import sys
import tempfile
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy
import safetensors
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_deepseek as previous
from check_model_metadata import METADATA, verify_delivery as verify_metadata
from check_attention import digest, launcher, sha, signatures
from check_worker import BASELINE, compare, count_starts, read_starts, starts_report
from check_worker import Calls as WorkerCalls
from decoder_layer_checks import backbone, construction, distributed, draft, interface, loader, mirror, stack
from model_runner_checks import native

PREDECESSOR = "e8a2f8239fcaece9626b9f6d95526460dec454ab"
BASELINE_MANIFEST = "4268ad0f3d3f178fad49f4298f60a3a0c795f2680df877677f49429ce7936439"
RETAINED_MANIFEST = "86c90a59829986bba043060a9d87955fa7aec35c6d69903d8d0dcdbc8cbad631"
DECODER = loader.REL / "decoder_layer.py"
MODULES = {**previous.MODULES, "decoder": DECODER}
SOURCE_LAMBDA = "DeepseekDecoderLayer.forward.<lambda>"
DAO_LAMBDA = "DeepseekDecoderLayer.forward._lambda_114_82"


def source_paths():
    paths = {
        *previous.source_paths(),
        *loader.SUPPORT,
        *backbone.FILES,
        *draft.FILES,
        *mirror.FILES,
        *stack.FILES,
        *construction.EXTRA_FILES,
        "deepinfer/model_executor/layers/tilelang_ops/store_kv_cache.py",
        str(loader.REL / "v4_modules/mla_attn.py"),
    }
    return sorted(set(map(str, paths)))


def check_inputs(project, original, native_source):
    verify_metadata(project)
    previous.weights.verify_vision(project)
    sources = {name: sha(original / name) for name in source_paths()}
    if digest(sources) != BASELINE_MANIFEST:
        raise ValueError(f"Reference files differ from {BASELINE}")
    ref = previous.draft_loader.decoder_reference
    replaced = {METADATA, previous.runner_loader.LAYER_UTILS, previous.runner_loader.MODEL_OUTPUT, previous.runner_loader.DECODE_PERF_CACHE, previous.draft_loader.PARAMS, *previous.target_loader.VARIANTS, *map(str, MODULES.values()), previous.loader.draft_cache.YOCO, ref.HC_PATH, ref.CROSS_PATH,
                str(previous.loader.HF_WEIGHTS), str(previous.loader.HF_NAMES), str(previous.loader.HF_LOADING),
                "deepinfer/model_executor/eplb/policy.py", "deepinfer/model_config_loader.py", previous.weights.PROCESSOR,
                *previous.weights.VISION_MODULES}
    for name, expected in sources.items():
        if name in replaced or name in native.BASELINE_ABI or name.startswith("vendor/"):
            continue
        root = native_source if name.startswith("csrc/") else project
        if sha(root / name) != expected:
            raise ValueError(f"Installed dependency differs from the baseline: {name}")
    retained = {name: sha(project / name) for name in previous.products()}
    if digest(retained) != RETAINED_MANIFEST:
        raise ValueError(f"Retained model, layer, runner or sampling component differs from {PREDECESSOR} with transport f88ffc8 and Dao b076cdb214d3")
    runtime = {**retained, **{str(loader.REL / name): sha(project / loader.REL / name) for name in loader.PRODUCT}}
    return sources, dict(sorted(runtime.items()))


class Calls(WorkerCalls):
    modules = MODULES

    def __init__(self, roots):
        self.roots = roots
        self.expected = {role: str(root / MODULES[role]) for role, root in roots.items()}
        self.by_file = {path: role for role, path in self.expected.items()}
        self.hits = {role: Counter() for role in roots}
        self.dispatches = {role: Counter() for role in roots}
        self.paths = {
            key: dict.fromkeys(roots) for key in ("module_paths", "host_paths", "shared_host_paths", "driver_paths")
        }
        self.hosts = {}
        self.caller_paths = {}
        self.runtimes = {
            str(root / rel.parent / f"_{rel.stem}_runtime.py"): role
            for role, root in roots.items()
            for rel in (MODULES[role],)
        }

    def profile(self, frame, event, arg):
        # The nested attention/expert fixtures temporarily install distinct module objects at the same import name.
        if event == "return" and frame.f_code.co_name == "<module>":
            role = self.runtimes.get(frame.f_code.co_filename)
            module = sys.modules.get(frame.f_globals.get("__name__")) if role else None
            if module is not None and module.__dict__ is frame.f_globals:
                self.hosts[role] = module
        if event == "call" and frame.f_code.co_name != "<module>":
            super().profile(frame, event, arg)

    @contextmanager
    def tracking(self, api):
        deep = api._deepseek
        modules = dict(
            worker=deep._worker,
            model_runner=deep._runner,
            decoder=api,
            deepseek=deep,
            dflash=deep._dflash,
            target=deep._target,
        )
        for role, module in modules.items():
            if role in self.roots and hasattr(module, "_dao_invoke"):
                self.hosts[role] = sys.modules[module.__package__ + "._" + MODULES[role].stem + "_runtime"]
        old_profile = sys.getprofile()
        try:
            sys.setprofile(self.profile)
            yield
        finally:
            sys.setprofile(old_profile)

    def evidence(self, original, log, rank_starts=()):
        enabled = {role for role, root in self.roots.items() if root != original}
        if self.paths["module_paths"] != self.expected:
            raise AssertionError(
                f"Missing calls from selected package roots: {self.paths['module_paths']} versus {self.expected}"
            )
        if {role for role, counts in self.dispatches.items() if counts} != enabled:
            raise AssertionError(f"Expected Dao calls for {enabled}, observed {self.dispatches}")
        starts = count_starts(read_starts(log))
        expected = {((self.paths["driver_paths"][role],), None) for role in enabled}
        expected.update((tuple(row["argv"]), row["rank"]) for row in rank_starts)
        if set(starts) != expected:
            raise AssertionError(f"Unexpected furnace starts: {starts}, expected {expected}")
        return {
            **self.paths,
            "facade_calls": self.hits,
            "dao_calls": self.dispatches,
            "driver_starts": starts_report(starts),
            "mirror_driver_starts": list(rank_starts),
        }


def mirror_pair(project, original, selected, log):
    offset = len(read_starts(log))
    pair = distributed.run_pair(project, original, selected, selected)
    if pair["world_size"] != 2 or len(pair["ranks"]) != 2:
        raise AssertionError("Expected two ranks for mirrored prefill")
    counts = count_starts(read_starts(log)[offset:])
    expected = Counter()
    if selected != original:
        for rank in ("0", "1"):
            for role, launches in (("deepseek", 2), ("decoder", 2)):
                rel = MODULES[role]
                expected[((str(selected / rel.parent / f"_{rel.stem}_driver.dao"),), rank)] = launches
    if counts != expected:
        raise AssertionError(f"Unexpected mirror driver starts: {counts}, expected {expected}")
    return pair, starts_report(counts)


def full(selected, original, extension, furnace, work):
    work.mkdir()
    wrapper, log = launcher(work, furnace)
    calls = Calls(dict.fromkeys(MODULES, selected))
    results = {}
    with patch.dict(os.environ, DEEPINFER_DAO_FURNACE=str(wrapper)):
        for name, probe in (
            ("interface", interface.run),
            ("construction", construction.run),
            ("backbone", lambda api: backbone.run(api, selected, replay=True)),
            ("draft", lambda api: draft.run(api, selected)),
            ("stack", lambda api: stack.run(api, extension)),
        ):
            with (
                loader.loaded(selected, original, native=extension if name == "stack" else None) as api,
                calls.tracking(api),
            ):
                results[name] = probe(api)
        pair, rank_starts = mirror_pair(selected, original, selected, log)
    return results, pair, calls.evidence(original, log, rank_starts)


def predecessor_stack(project, original, extension, furnace, work):
    # Reproduce the previous public stack by restoring only the original decoder.
    work.mkdir()
    wrapper, log = launcher(work, furnace)
    roles = dict.fromkeys(("worker", "model_runner", "deepseek", "dflash", "target"), project)
    calls = Calls({**roles, "decoder": original})
    with (
        patch.dict(os.environ, DEEPINFER_DAO_FURNACE=str(wrapper)),
        loader.loaded(project, original, decoder_project=original, native=extension) as api,
        calls.tracking(api),
    ):
        result = stack.run(api, extension)
    return result, calls.evidence(original, log)


def matrix(kind, project, original, furnace, work):
    caller = "deepseek" if kind == "main" else "dflash"
    lower_roles = ("attn", "index", "mlp") if kind == "main" else ("attn", "mlp")
    digests, traces = {}, {}
    for versions in itertools.product(("source", "dao"), repeat=3):
        upper, decoder, lower = [original if version == "source" else project for version in versions]
        selected = original if versions == ("source",) * 3 else project
        # Other imported callers are kept at their original version while these three variables change.
        calls = Calls({caller: upper, "decoder": decoder, **dict.fromkeys(lower_roles, lower)})
        path = work / (kind + "-" + "-".join(versions))
        path.mkdir()
        wrapper, log = launcher(path, furnace)
        label = "/".join(
            f"{role}={version}" for role, version in zip((caller, "decoder", "lower"), versions, strict=True)
        )
        with (
            patch.dict(os.environ, DEEPINFER_DAO_FURNACE=str(wrapper)),
            loader.loaded(
                selected,
                original,
                model_project=upper if kind == "main" else original,
                execution_project=original,
                sampling_project=original,
                decoder_project=decoder,
                dflash_project=upper if kind == "draft" else original,
            ) as api,
            calls.tracking(api),
        ):
            if kind == "main":
                result = backbone.run(api, lower, replay=True)
            else:
                result = draft.cross(api, lower)
        if versions == ("source",) * 3:
            reference = result
        compare(kind + "/" + label, reference, result)
        digests[label], traces[kind + "/" + label] = digest(result), calls.evidence(original, log)
    return digests, traces


def yoco_check(project, original):
    """Compare YOCO at the original DeepSeek and decoder call sites, including its nested dispatches."""
    rel = Path(previous.loader.draft_cache.YOCO)
    methods = signatures(original / rel)
    if sha(original / rel) != "84f271da8c02c0050d9a4a7f6652c5bdcf8f3918fa1024af1bb2f7dc8584965b":
        raise ValueError("Unexpected original YOCO module")
    if len(methods) != 6 or signatures(project / rel) != methods:
        raise ValueError("The YOCO signatures differ from the original")
    resources = ("yoco.py", "yoco.dao", "_yoco_runtime.py", "_yoco_driver.dao")
    runtime_hashes = {name: sha(project / rel.parent / name) for name in resources}
    trace = {}
    torch.set_num_threads(1)
    for label, callers, selected in (("source", original, original), ("previous", project, original), ("dao", project, project)):
        with loader.loaded(callers, original, yoco_project=selected) as decoder:
            deep = decoder._deepseek
            yoco = sys.modules["deepinfer.model_executor.models.v4_modules.yoco"]
            assert Path(yoco.__file__).resolve() == selected / rel
            assert deep.yoco_enabled is decoder.yoco_enabled is yoco.yoco_enabled
            assert decoder.compact_yoco_boundary is yoco.compact_yoco_boundary
            hits, dispatches = Counter(), Counter()
            invoke = getattr(yoco, "_dao_invoke", None)
            assert (invoke is not None) == (label == "dao")
            if invoke is not None:
                host = sys.modules[yoco.__package__ + "._yoco_runtime"]
                assert Path(host.__file__).resolve() == project / rel.parent / "_yoco_runtime.py"
                assert host._host._DRIVER.resolve() == project / rel.parent / "_yoco_driver.dao"
            def profile(frame, event, arg):
                if event != "call":
                    return
                if frame.f_code.co_filename == yoco.__file__:
                    hits[frame.f_code.co_qualname.replace(".<locals>.", ".")] += 1
                if invoke is not None and frame.f_code is invoke.__code__ and frame.f_locals.get("namespace") is vars(yoco):
                    dispatches[frame.f_locals["name"]] += 1
            prior_profile = sys.getprofile()
            try:
                sys.setprofile(profile)
                result = {
                    "decoder": construction.run(decoder),
                    "model": previous.backbone.dflash_cases(deep),
                }
            finally:
                sys.setprofile(prior_profile)
        if label == "source":
            reference = result
        else:
            compare("YOCO/" + label, reference, result)
        trace[label] = {"called": sorted(hits), "dispatches": dict(sorted(dispatches.items()))}
    local = {"gather_hc_lazy._g", "yoco_shared_hidden_required.consumes_shared_hidden"}
    required = set(methods) | local
    assert required | {"yoco_shared_hidden_required.<genexpr>"} <= set(trace["source"]["called"])
    assert required | {"yoco_shared_hidden_required._genexpr_48_14"} == set(trace["dao"]["dispatches"])
    executable = shutil.which(os.environ["DEEPINFER_DAO_FURNACE"])
    return {
        "verification_ok": True, "source_sha256": sha(original / rel), "runtime_sha256": runtime_hashes,
        "furnace_sha256": sha(Path(executable)), "trace": trace, "observations": reference,
    }


def run(project, original, native_source, work):
    sources, products = check_inputs(project, original, native_source)
    methods = signatures(original / DECODER)
    if len(methods) != 7 or signatures(project / DECODER) != methods:
        raise ValueError("Decoder method signatures or decorators changed")
    found = shutil.which(os.environ.get("DEEPINFER_DAO_FURNACE", ""))
    if not found:
        raise ValueError("Set DEEPINFER_DAO_FURNACE to the published Xianglu executable")
    furnace = Path(found).resolve()
    stamp = sha(furnace)
    torch.set_num_threads(1)
    extension = native.load_binary(native.build(original, work / "native", native_source=native_source))
    reference, gloo, source_calls = full(original, original, extension, furnace, work / "full-source")
    actual, dao_gloo, dao_calls = full(project, original, extension, furnace, work / "full-dao")
    previous_stack, previous_calls = predecessor_stack(project, original, extension, furnace, work / "previous-stack")
    compare("previous-stack", previous_stack, actual["stack"])
    for name, value in reference.items():
        compare("full/" + name, value, actual[name])
    compare("mirror", gloo, dao_gloo)
    required = methods.keys() | {SOURCE_LAMBDA}
    observed = source_calls["facade_calls"]["decoder"].keys()
    dispatched = dao_calls["dao_calls"]["decoder"].keys()
    if (
        not required <= observed
        or not methods.keys() <= dao_calls["facade_calls"]["decoder"].keys()
        or dispatched != methods.keys() | {DAO_LAMBDA}
    ):
        raise AssertionError(
            f"Unexpected decoder source methods, facade calls, or Dao dispatch: {observed}, {dispatched}"
        )
    main_cross, main_traces = matrix("main", project, original, furnace, work)
    draft_cross, draft_traces = matrix("draft", project, original, furnace, work)
    if (sources, products) != check_inputs(project, original, native_source) or sha(furnace) != stamp:
        raise ValueError("Reference, product or furnace changed during verification")
    return {
        "verification_ok": True,
        "yoco": yoco_check(project, original),
        "source_commit": BASELINE,
        "previous_commit": PREDECESSOR,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": str(torch.__version__),
            "numpy": numpy.__version__,
            "safetensors": safetensors.__version__,
            "cuda_available": torch.cuda.is_available(),
        },
        "api_sha256": digest(methods),
        "called_methods": sorted(methods),
        "source_lambda": SOURCE_LAMBDA,
        "dao_invocations": sorted(dispatched),
        "source_sha256": sources,
        "runtime_sha256": products,
        "furnace_sha256": stamp,
        "groups": {name: {"count": len(group), "digest": digest(group)} for name, group in reference.items()},
        "case_digests": {
            name: {case: digest(value) for case, value in group.items()} for name, group in reference.items()
        },
        "source_observations": reference,
        "predecessor_stack_sha256": digest(previous_stack),
        "main_cross_stack": main_cross,
        "draft_cross_stack": draft_cross,
        "gloo": {"mirror": gloo},
        "execution": {
            "full=source": source_calls,
            "full=dao": dao_calls,
            "stack=predecessor": previous_calls,
            **main_traces,
            **draft_traces,
        },
        "native": {
            "baseline_abi": sorted(native.BASELINE_ABI),
            "delivered_files": sorted(native.DELIVERED_FILES),
            "original": str(original),
            "native_source": str(native_source),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hc-only", action="store_true", help="compare the HC mixin and head in their decoder and model callers")
    parser.add_argument("--yoco-only", action="store_true", help="run the YOCO dependency comparison on its own")
    parser.add_argument("--list-sources", action="store_true", help="print paths needed from the e52cbdd baseline")
    parser.add_argument("--project", type=Path, help="checkout or installed wheel containing deepinfer/")
    parser.add_argument("--original", type=Path, help="reference files from baseline e52cbdd")
    parser.add_argument("--native-source", type=Path, help="checkout or unpacked source distribution for native inputs")
    parser.add_argument("--report", type=Path, help="output JSON report")
    args = parser.parse_args()
    if args.list_sources:
        print("\n".join(source_paths()))
    else:
        if not all((args.project, args.original, args.report)) or not __debug__:
            parser.error("enable assertions and supply --project, --original and --report")
        with tempfile.TemporaryDirectory(prefix="deepinfer-decoder-") as temp:
            project, original = args.project.resolve(), args.original.resolve()
            if args.hc_only:
                from decoder_layer_checks import hc
                result = hc.compare(project, original)
            elif args.yoco_only:
                result = yoco_check(project, original)
            else:
                result = run(project, original, (args.native_source or args.project).resolve(), Path(temp))
        args.report.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
