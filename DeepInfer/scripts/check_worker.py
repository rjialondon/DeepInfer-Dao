"""Compare the original and delivered Worker at its CPU engine and sampling entry points."""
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

import numpy
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_attention import digest, launcher, sha, signatures
from dflash_checks import loader as draft_loader, rounds as draft_rounds
from target_sampling_checks import loader as target_loader, rounds as target_rounds
from worker_checks import construction, engine, feedback, host, loader, native, retry, ring, zos


BASELINE = "e52cbddcc2450e04804bb551eaa28ef675ab6871"
PREDECESSOR = "cb060e1078160d6319fbe9370b831f55eb491536"
BASELINE_MANIFEST = "86982062c58f46a1bfe368557780b33d2363e99997a950f802777c9e5956bbf6"
SAMPLING_MANIFEST = "907344f349b6d6d76db482ce103c32587ab2e85e3da19cbc9bfe95f1a9928acd"
MODULES = {"worker": loader.REL / "worker.py", "dflash": draft_loader.REL / "dflash.py",
           "target": target_loader.REL / "target_sampling.py"}
SOURCE_GEN = "Worker.execute_model_step.<genexpr>"
DAO_GEN = "Worker.execute_model_step._genexpr_118_25"


def source_paths():
    # Source used to load production callers, extract CPU kernel oracles and compile both extensions.
    paths = {*MODULES.values(), *loader.SUPPORT, *engine.FILES, *feedback.FILES, *zos.EXTRA_FILES,
             *native.SAMPLER_FILES, *native.EXTRA_FILES, *ring.FILES,
             *draft_loader.CONSTANTS, *draft_loader.SUPPORT, *target_loader.SUPPORT,
             target_loader.BUCKET, target_loader.VERIFICATION, draft_rounds.COPY, target_rounds.UTIL,
             target_rounds.STORE, target_rounds.COMM, target_rounds.PREPARE, target_rounds.MASK}
    for name in ("common", "cuda/random_sampling", "random_sampling", "sampler", "sum_smaller_probs", "fused_sample"):
        paths.add(target_rounds.OPS + name + ".py")
    return sorted(set(map(str, paths)))


def products():
    result = {str(draft_loader.SHARED)}
    for rel in MODULES.values():
        for name in (rel.name, rel.stem + ".dao", f"_{rel.stem}_runtime.py", f"_{rel.stem}_driver.dao"):
            result.add(str(rel.parent / name))
    return sorted(result)


def check_inputs(project, original, ring_source):
    sources = {name: sha(original / name) for name in source_paths()}
    if digest(sources) != BASELINE_MANIFEST:
        raise ValueError(f"Original source manifest differs from {BASELINE}")
    replaced = {draft_loader.PARAMS, target_loader.SAMPLER, target_loader.UTILS, target_loader.MASK, *map(str, MODULES.values()), feedback.RUNNER, feedback.CAUSAL, draft_loader.decoder_reference.PATH, draft_loader.decoder_reference.HC_PATH}
    for name, expected in sources.items():
        # Native ZOS fixtures use the original scheduling ABI, also for the installed-wheel run.
        if name.startswith("csrc/"):
            if name in ring.FILES and sha(ring_source / name) != expected:
                raise ValueError(f"Native ring source differs from the original: {name}")
        elif name not in replaced and sha(project / name) != expected:
            raise ValueError(f"Installed Python dependency differs from the original: {name}")
    runtime = {name: sha(project / name) for name in products()}
    retained = {name: sign for name, sign in runtime.items() if Path(name).parent != loader.REL}
    if digest(retained) != SAMPLING_MANIFEST:
        raise ValueError(f"The retained DFlash, TargetSampling or shared runtime differs from {PREDECESSOR} with transport f88ffc8")
    return sources, runtime


def compare(label, expected, actual):
    if expected == actual and digest(expected) == digest(actual):
        return
    differing = []
    if isinstance(expected, dict) and isinstance(actual, dict):
        differing = sorted(key for key in expected.keys() | actual.keys()
                           if key not in expected or key not in actual or digest(expected[key]) != digest(actual[key]))
    raise AssertionError(f"{label} differs from the original run: {differing}")


def read_starts(log):
    return [json.loads(row) for row in log.read_text().splitlines()] if log.exists() else []


def count_starts(records):
    return Counter((tuple(argv), rank) for argv, rank in records)


def starts_report(counts):
    return [{"argv": list(argv), "rank": rank, "count": count}
            for (argv, rank), count in counts.items()]


class Calls:
    modules = MODULES

    def __init__(self, worker_root, sampling_root, original):
        self.roots = {"worker": worker_root, "dflash": sampling_root, "target": sampling_root}
        self.expected = {role: str(self.roots[role] / rel) for role, rel in MODULES.items()}
        self.by_file = {path: role for role, path in self.expected.items()}
        self.hits = {role: Counter() for role in MODULES}
        self.dispatches = {role: Counter() for role in MODULES}
        self.paths = {key: dict.fromkeys(MODULES) for key in
                      ("module_paths", "host_paths", "shared_host_paths", "driver_paths")}
        self.hosts = {}
        self.callers = {}
        self.caller_paths = {}
        for root, relative, names in (
            (worker_root, engine.ENGINE, ("step", "_run_workers", "flush_inflight_reqs")),
            (worker_root, engine.OFFLINE, ("_run_engine",)),
            (original, feedback.RUNNER, ("execute_main_model", "execute_sample", "post_process")),
            (original, feedback.CAUSAL, ("forward", "sample")),
            (original, target_loader.SAMPLER, ("forward",)),
        ):
            path = str(root / relative)
            self.caller_paths[path] = {name: relative + "::" + name for name in names}
            self.callers.update({key: 0 for key in self.caller_paths[path].values()})

    def attach_worker(self, api):
        if hasattr(api, "_dao_invoke"):
            self.hosts["worker"] = sys.modules[api.__package__ + "._worker_runtime"]

    def profile(self, frame, event, arg):
        if event != "call":
            return
        code = frame.f_code
        filename = code.co_filename
        if filename in self.caller_paths:
            caller = self.caller_paths[filename].get(code.co_name)
            if caller is not None:
                self.callers[caller] += 1
        role = self.by_file.get(filename)
        if role and frame.f_globals.get("__file__") == filename:
            self.paths["module_paths"][role] = filename
            self.hits[role][code.co_qualname.replace(".<locals>.", ".")] += 1
        if code.co_name != "invoke":
            return
        namespace = frame.f_locals.get("namespace")
        if not isinstance(namespace, dict) or getattr(namespace.get("_dao_invoke"), "__code__", None) is not code:
            return
        role = self.by_file.get(namespace.get("__file__"))
        if role is None:
            return
        self.dispatches[role][frame.f_locals["name"]] += 1
        if self.paths["host_paths"][role] is not None:
            return
        rel = self.modules[role]
        root = self.roots[role]
        runtime = self.hosts.get(role) or sys.modules[namespace["__package__"] + "._" + rel.stem + "_runtime"]
        if runtime.invoke is not namespace["_dao_invoke"]:
            raise AssertionError(f"Wrong host bound to {role}")
        interpreter = getattr(runtime, "_host", runtime)
        for field, value, relative in (
            ("host_paths", runtime.__file__, rel.parent / f"_{rel.stem}_runtime.py"),
            ("shared_host_paths", interpreter.__file__, draft_loader.SHARED),
            ("driver_paths", interpreter._DRIVER, rel.parent / f"_{rel.stem}_driver.dao"),
        ):
            observed = Path(value).resolve()
            if observed != root / relative:
                raise AssertionError(f"Unexpected {role} {field}: {observed}")
            self.paths[field][role] = str(observed)

    def report(self, log, enabled, full):
        if self.paths["module_paths"] != self.expected:
            raise AssertionError(f"Missing facade calls: {self.paths['module_paths']}")
        required = self.callers if full else {key for key in self.callers if
                                              not key.startswith((engine.ENGINE, engine.OFFLINE))}
        if any(not self.callers[key] for key in required):
            raise AssertionError(f"Missing production caller: {self.callers}")
        actual = {role for role, counts in self.dispatches.items() if counts}
        if actual != enabled:
            raise AssertionError(f"Expected Dao calls for {enabled}, observed {actual}")
        runs = count_starts(read_starts(log))
        expected = {((self.paths["driver_paths"][role],), None) for role in enabled}
        if full and "worker" in enabled:
            expected.update(((self.paths["driver_paths"]["worker"],), rank) for rank in ("0", "1"))
        if set(runs) != expected:
            raise AssertionError(f"Unexpected furnace launches: {runs}; expected {expected}")
        return {**self.paths, "facade_calls": self.hits, "dao_calls": self.dispatches,
                "caller_calls": self.callers, "caller_paths": sorted(self.caller_paths),
                "driver_starts": starts_report(runs)}


def observe(project, original, worker_root, sampling_root, extension, library, furnace, work, full):
    work.mkdir()
    wrapped, log = launcher(work, furnace)
    calls = Calls(worker_root, sampling_root, original)
    roots = dict(worker_project=worker_root, sampling_project=sampling_root)
    results, pairs, pair_starts = {}, {}, {}
    with patch.dict(os.environ, {"DEEPINFER_DAO_FURNACE": str(wrapped)}):
        if full:
            with loader.loaded(project, original, **roots) as api:
                calls.attach_worker(api)
                previous = sys.getprofile()
                try:
                    sys.setprofile(calls.profile)
                    results["construction"] = construction.run(api)
                    results["engine"] = engine.run(api)
                    interface = host.run(api)
                    assert interface["verification_ok"] is True
                    results["host"] = interface["cases"]
                    results["retry"] = {"deferred_sample_failure_and_flush": retry.run(api)}
                finally:
                    sys.setprofile(previous)
        with loader.loaded(project, original, **roots, native=extension) as api:
            calls.attach_worker(api)
            previous = sys.getprofile()
            try:
                sys.setprofile(calls.profile)
                if full:
                    results["zos"] = zos.run(api, extension)
                results["feedback"] = feedback.exercise(api, extension)
            finally:
                sys.setprofile(previous)
        if full:
            for name, binary in (("gloo", None), ("posix_ring", library)):
                offset = len(read_starts(log))
                pair = engine.run_pair(project, original, **roots, ring_library=binary)
                if pair["world_size"] != len(pair["ranks"]) or pair["world_size"] != 2:
                    raise AssertionError(f"Expected two communicating workers for {name}")
                engine.verify_exchange(pair["ranks"])
                pairs[name] = pair
                starts = count_starts(read_starts(log)[offset:])
                expected = {((calls.paths["driver_paths"]["worker"],), rank) for rank in ("0", "1")}
                if set(starts) != (expected if worker_root != original else set()):
                    raise AssertionError(f"Unexpected {name} rank or furnace path: {starts}")
                pair_starts[name] = starts_report(starts)
    enabled = {role for role, root in calls.roots.items() if root != original}
    observed = calls.report(log, enabled, full)
    observed["transport_driver_starts"] = pair_starts
    return results, pairs, observed


def run(project, original, ring_source, work):
    sources, runtime = check_inputs(project, original, ring_source)
    interface = signatures(original / MODULES["worker"])
    if len(interface) != 5 or signatures(project / MODULES["worker"]) != interface:
        raise ValueError("Worker method signatures or decorators changed")
    found = shutil.which(os.environ.get("DEEPINFER_DAO_FURNACE", ""))
    if found is None:
        raise ValueError("Set DEEPINFER_DAO_FURNACE to the published Xianglu executable")
    furnace = Path(found).resolve()
    furnace_sha = sha(furnace)
    torch.set_num_threads(1)
    extension = native.load_binary(native.build(original, work / "zos"))
    library = ring.compile_cpp(ring_source, work / "ring")
    execution, cross = {}, {}
    for worker, sampling in (("source", "source"), ("source", "dao"), ("dao", "source"), ("dao", "dao")):
        full = worker == sampling
        label = f"worker={worker}/sampling={sampling}"
        selected = original if worker == sampling == "source" else project
        results, pairs, observed = observe(
            selected, original, original if worker == "source" else project, original if sampling == "source" else project,
            extension, library, furnace, work / (worker + "-" + sampling), full)
        execution[label] = observed
        if worker == sampling == "source":
            reference, distributed = results, pairs
            if not (interface.keys() | {SOURCE_GEN}) <= observed["facade_calls"]["worker"].keys():
                raise AssertionError("Missing original Worker method or generator")
        if worker == sampling == "dao":
            invocations = observed["dao_calls"]["worker"].keys()
            if not interface.keys() <= observed["facade_calls"]["worker"].keys() or invocations != interface.keys() | {DAO_GEN}:
                raise AssertionError(f"Missing Worker facade or Dao dispatch: {observed['dao_calls']['worker']}")
        for key, result in results.items():
            compare(label + "/" + key, reference[key], result)
        for key, pair in pairs.items():
            compare(label + "/" + key, distributed[key], pair)
        cross[label] = digest(results["feedback"])
    if (sources, runtime) != check_inputs(project, original, ring_source) or sha(furnace) != furnace_sha:
        raise ValueError("The source, package or furnace changed during verification")
    return {
        "verification_ok": True, "source_commit": BASELINE, "previous_commit": PREDECESSOR,
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "torch": str(torch.__version__), "numpy": numpy.__version__, "cuda_available": torch.cuda.is_available()},
        "api_sha256": digest(interface), "called_methods": sorted(interface),
        "source_generators": [SOURCE_GEN], "dao_generators": [DAO_GEN], "dao_invocations": sorted(invocations),
        "source_sha256": sources, "runtime_sha256": runtime, "furnace_sha256": furnace_sha,
        "groups": {group: {"count": len(cases), "digest": digest(cases)} for group, cases in reference.items()},
        "case_digests": {group: {name: digest(value) for name, value in cases.items()} for group, cases in reference.items()},
        "source_observations": reference, "cross_sampling": cross, "execution": execution, **distributed,
        "native": {"zos_source": str(original), "ring_source": str(ring_source),
                   "zos_sources": sorted(set(native.SAMPLER_FILES) | set(native.EXTRA_FILES)), "ring_sources": list(ring.FILES)},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list-sources", action="store_true", help="print the required paths relative to original")
    parser.add_argument("--original", type=Path, help="reference files from the e52cbdd baseline")
    parser.add_argument("--project", type=Path, help="checkout or installed wheel directory containing deepinfer/")
    parser.add_argument("--native-source", type=Path, help="checkout or unpacked sdist containing the POSIX ring source")
    parser.add_argument("--report", type=Path, help="output JSON report")
    args = parser.parse_args()
    if args.list_sources:
        print("\n".join(source_paths()))
    else:
        if not all((args.project, args.original, args.report)) or not __debug__:
            parser.error("run with assertions enabled and supply --project, --original and --report")
        with tempfile.TemporaryDirectory(prefix="deepinfer-worker-") as directory:
            report = run(args.project.resolve(), args.original.resolve(), (args.native_source or args.project).resolve(),
                         Path(directory))
        args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
