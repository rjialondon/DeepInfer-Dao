"""Compare the ModelRunner in the checkout or installed wheel with its original CPU call paths."""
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
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_model_metadata import METADATA, verify_delivery as verify_metadata
from check_attention import digest, launcher, sha, signatures
from check_worker import (BASELINE, Calls as WorkerCalls, MODULES as WORKER_MODULES, compare,
                          count_starts, products as worker_products, read_starts, starts_report)
from dflash_checks import cache as draft_cache, loader as draft_loader, rounds as draft_rounds
from model_runner_checks import construction, graph, host, ipc, loader, native, stack, v4
from target_sampling_checks import loader as target_loader, rounds as target_rounds
from worker_checks import feedback, loader as worker_loader


PREDECESSOR = "51e194b3dc192deea341360b6c9cbb2b34ba742f"
BASELINE_MANIFEST = "e28e219ea70ce6469d222f3c53a202195f3e780b550a2ccd2586e65bbea9d32b"
RETAINED_MANIFEST = "40ac47969a77499d2a053e264897663067d6974d3455cf43b457f3f9e6e5801b"
RUNNER = loader.REL / "model_runner.py"
MODULES = {**WORKER_MODULES, "model_runner": RUNNER}
DAO_GENERATORS = {"ModelRunner._prepare_input_driver._genexpr_187_25",
                  "ModelRunner._build_prompt_profile_seq_lens._genexpr_423_18"}
SOURCE_GENERATORS = {name.rsplit(".", 1)[0] + ".<genexpr>" for name in DAO_GENERATORS}


def source_paths():
    paths = {*MODULES.values(), *loader.SUPPORT, *loader.SELECTIONS, *worker_loader.SUPPORT, *native.FILES,
             *construction.FILES, *graph.FILES, *ipc.FILES, *v4.FILES, *stack.FILES,
             *draft_loader.CONSTANTS, *draft_loader.SUPPORT, *target_loader.SUPPORT,
             target_loader.BUCKET, target_loader.VERIFICATION, draft_rounds.COPY, *target_rounds.FILES}
    for name in ("cuda/random_sampling", "random_sampling", "sum_smaller_probs", "fused_sample"):
        paths.add(target_rounds.OPS + name + ".py")
    return sorted(set(map(str, paths)))


def check_inputs(project, original, native_source):
    verify_metadata(project)
    sources = {name: sha(original / name) for name in source_paths()}
    if digest(sources) != BASELINE_MANIFEST:
        raise ValueError(f"Original source manifest differs from {BASELINE}")
    ref = draft_loader.decoder_reference
    replaced = {METADATA, stack.CONFIG, loader.LAYER_UTILS, loader.MODEL_OUTPUT, loader.DECODE_PERF_CACHE, loader.PARAMS, *target_loader.VARIANTS, *map(str, MODULES.values()), feedback.CAUSAL, draft_cache.YOCO, ref.PATH, ref.HC_PATH, ref.CROSS_PATH}
    for path, expected in sources.items():
        if path.startswith("csrc/"):
            if path in native.DELIVERED_FILES and sha(native_source / path) != expected:
                raise ValueError(f"Native input source differs from the baseline: {path}")
        elif path not in replaced and sha(project / path) != expected:
            raise ValueError(f"The installed Python dependency differs from the baseline: {path}")
    retained = {path: sha(project / path) for path in worker_products()}
    if digest(retained) != RETAINED_MANIFEST:
        raise ValueError(f"Worker, DFlash, target sampling or the shared host differs from {PREDECESSOR} with transport f88ffc8 and Dao b076cdb214d3")
    products = {str(loader.REL / name): sha(project / loader.REL / name) for name in loader.PRODUCT}
    return sources, retained | products


class Calls(WorkerCalls):
    modules = MODULES

    def __init__(self, worker, runner, sampling, original):
        self.roots = {"worker": worker, "model_runner": runner, "dflash": sampling, "target": sampling}
        self.expected = {role: str(self.roots[role] / rel) for role, rel in MODULES.items()}
        self.by_file = {path: role for role, path in self.expected.items()}
        self.hits = {role: Counter() for role in MODULES}
        self.dispatches = {role: Counter() for role in MODULES}
        self.paths = {key: dict.fromkeys(MODULES) for key in
                      ("module_paths", "host_paths", "shared_host_paths", "driver_paths")}
        self.hosts = {}
        self.caller_paths = {}
        self.callers = {}
        for root, rel, names in (
            (worker, WORKER_MODULES["worker"], ("execute_model_step", "flush_inflight_reqs")),
            (runner, RUNNER, ("load_model", "execute_main_model", "execute_sample", "post_process")),
            (original, feedback.CAUSAL, ("forward", "sample")),
            (original, target_loader.SAMPLER, ("forward",)),
        ):
            methods = {name: f"{rel}::{name}" for name in names}
            self.caller_paths[str(root / rel)] = methods
            self.callers.update(dict.fromkeys(methods.values(), 0))

    @contextmanager
    def tracking(self, api):
        self.attach_worker(api._worker)
        if hasattr(api, "_dao_invoke"):
            self.hosts["model_runner"] = sys.modules[api.__package__ + "._model_runner_runtime"]
        previous = sys.getprofile()
        try:
            sys.setprofile(self.profile)
            yield
        finally:
            sys.setprofile(previous)

    def summarize(self, log, original, pair_starts, *, required_drivers=()):
        enabled = {role for role, root in self.roots.items() if root != original}
        if self.paths["module_paths"] != self.expected or not all(self.callers.values()):
            raise AssertionError(f"Expected the selected modules and their production calls: {self.paths}, {self.callers}")
        if {role for role, counts in self.dispatches.items() if counts} != enabled:
            raise AssertionError(f"Expected Dao calls for {enabled}, observed {self.dispatches}")
        runs = count_starts(read_starts(log))
        expected = {((self.paths["driver_paths"][role],), None) for role in enabled}
        expected.update(((str(path),), None) for path in required_drivers)
        for starts in pair_starts.values():
            expected.update((tuple(row["argv"]), row["rank"]) for row in starts)
        if set(runs) != expected:
            raise AssertionError(f"Unexpected furnace launches: {runs}, expected {expected}")
        return {**self.paths, "facade_calls": self.hits, "dao_calls": self.dispatches,
                "caller_calls": self.callers, "caller_paths": sorted(self.caller_paths),
                "driver_starts": starts_report(runs), "transport_driver_starts": pair_starts}


def run_pair(name, pair, log, calls, original):
    offset = len(read_starts(log))
    observed = pair()
    if observed["world_size"] != 2 or len(observed["ranks"]) != 2:
        raise AssertionError(f"Expected two Gloo ranks for {name}")
    starts = count_starts(read_starts(log)[offset:])
    driver = calls.paths["driver_paths"]["model_runner"]
    expected = set() if calls.roots["model_runner"] == original else {((driver,), rank) for rank in ("0", "1")}
    if set(starts) != expected:
        raise AssertionError(f"Unexpected {name} rank or furnace path: {starts}")
    return observed, starts_report(starts)


def observe(project, original, worker, runner, sampling, extension, library, furnace, work):
    work.mkdir()
    wrapped, log = launcher(work, furnace)
    calls = Calls(worker, runner, sampling, original)
    roots = dict(worker_project=worker, runner_project=runner, sampling_project=sampling)
    results, pairs, pair_starts = {}, {}, {}
    full = worker == runner == sampling
    with patch.dict(os.environ, {"DEEPINFER_DAO_FURNACE": str(wrapped)}):
        if full:
            for name, suite, needs_native in (("construction", construction.run, True), ("graph", graph.run, False),
                                              ("host", host.run, False), ("inputs", ipc.run, True), ("v4", v4.run, True)):
                with loader.loaded(project, original, native=extension if needs_native else None, **roots) as api, calls.tracking(api):
                    observation = suite(api, extension) if name in ("inputs", "v4") else suite(api)
                    if name == "host":
                        if not observation["verification_ok"]:
                            raise AssertionError("Host contract checks failed")
                        observation = observation["cases"]
                    results[name] = observation
        with loader.loaded(project, original, native=extension, **roots) as api, calls.tracking(api):
            results["stack"] = stack.run(api, extension)
            if full:
                results["zero_attention"] = stack.zero_attention(api, extension)
        if full:
            for name, pair in (("inputs", lambda: ipc.run_gloo(project, original, worker, runner, sampling, library)),
                               ("profiles", lambda: graph.run_gloo(project, original, worker, runner, sampling))):
                pairs[name], pair_starts[name] = run_pair(name, pair, log, calls, original)
    return results, pairs, calls.summarize(log, original, pair_starts)


def run(project, original, native_source, work):
    sources, runtime = check_inputs(project, original, native_source)
    methods = signatures(original / RUNNER)
    if len(methods) != 21 or signatures(project / RUNNER) != methods:
        raise ValueError("ModelRunner method signatures or decorators changed")
    found = shutil.which(os.environ.get("DEEPINFER_DAO_FURNACE", ""))
    if found is None:
        raise ValueError("Set DEEPINFER_DAO_FURNACE to the published Xianglu executable")
    furnace = Path(found).resolve()
    furnace_sha = sha(furnace)
    torch.set_num_threads(1)
    library = native.build(original, work / "native", native_source=native_source)
    extension = native.load_binary(library)
    cross, execution = {}, {}
    for versions in itertools.product(("source", "dao"), repeat=3):
        label = "/".join(f"{role}={version}" for role, version in zip(("worker", "model_runner", "sampling"), versions))
        roots = [original if version == "source" else project for version in versions]
        results, pairs, calls = observe(project, original, *roots, extension, library, furnace, work / "-".join(versions))
        execution[label] = calls
        if versions == ("source",) * 3:
            reference, gloo = results, pairs
            if not (methods.keys() | SOURCE_GENERATORS) <= calls["facade_calls"]["model_runner"].keys():
                raise AssertionError("Missing original ModelRunner method or generator calls")
        if versions == ("dao",) * 3:
            dispatches = calls["dao_calls"]["model_runner"].keys()
            if not methods.keys() <= calls["facade_calls"]["model_runner"].keys() or dispatches != methods.keys() | DAO_GENERATORS:
                raise AssertionError(f"Missing ModelRunner facade or Dao dispatch: {dispatches}")
        for key, result in results.items():
            compare(label + "/" + key, reference[key], result)
        for key, pair in pairs.items():
            compare(label + "/" + key, gloo[key], pair)
        cross[label] = digest(results["stack"])
    if (sources, runtime) != check_inputs(project, original, native_source) or sha(furnace) != furnace_sha:
        raise ValueError("A reference, product or furnace changed during validation")
    return {
        "verification_ok": True, "source_commit": BASELINE, "previous_commit": PREDECESSOR,
        "environment": {"python": platform.python_version(), "platform": platform.platform(), "torch": str(torch.__version__),
                        "numpy": numpy.__version__, "cuda_available": torch.cuda.is_available()},
        "api_sha256": digest(methods), "called_methods": sorted(methods), "source_generators": sorted(SOURCE_GENERATORS),
        "dao_generators": sorted(DAO_GENERATORS), "dao_invocations": sorted(dispatches),
        "source_sha256": sources, "runtime_sha256": runtime, "furnace_sha256": furnace_sha,
        "groups": {name: {"count": len(group), "digest": digest(group)} for name, group in reference.items()},
        "case_digests": {name: {case: digest(values) for case, values in group.items()} for name, group in reference.items()},
        "source_observations": reference, "cross_stack": cross, "gloo": gloo, "execution": execution,
        "native": {"baseline_abi": sorted(native.BASELINE_ABI), "delivered_files": sorted(native.DELIVERED_FILES),
                   "original": str(original), "native_source": str(native_source)},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list-sources", action="store_true", help="print the required paths relative to original")
    parser.add_argument("--original", type=Path, help="fixed reference files from the e52cbdd baseline")
    parser.add_argument("--project", type=Path, help="checkout or installed wheel directory containing deepinfer/")
    parser.add_argument("--native-source", type=Path, help="checkout or extracted sdist for native extension sources")
    parser.add_argument("--report", type=Path, help="where to write the JSON observations and signatures")
    args = parser.parse_args()
    if args.list_sources:
        print("\n".join(source_paths()))
    else:
        if not all((args.original, args.project, args.report)) or not __debug__:
            parser.error("run with assertions enabled and supply --original, --project and --report")
        with tempfile.TemporaryDirectory(prefix="deepinfer-model-runner-") as directory:
            report = run(args.project.resolve(), args.original.resolve(), (args.native_source or args.project).resolve(), Path(directory))
        args.report.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
