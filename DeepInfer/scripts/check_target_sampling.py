"""Compare the original target sampler with the Dao checkout or a relocated installation on CPU."""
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
from check_attention import SHARED_HOST_SHA, digest, launcher, sha, signatures
from check_process_output import verify_delivery
from target_sampling_checks import buffers, loader, native, numerics, prefill, rounds

GROUPS = {"buffers": buffers, "numerics": numerics, "prefill": prefill, "rounds": rounds}
SAMPLING = loader.REL / "target_sampling.py"
CALLER = loader.REL / "sampler.py"
GRAPH = Path("deepinfer/worker/target_sampling_cuda_graph_runner.py")
ENGINE = Path("csrc/engine")
CALLBACKS = {"TargetSampling._prefill._prefill_post_func", "TargetSampling._decode._decode_post_func"}

# Hash the path -> SHA-256 map to identify the 34 reference files from e52cbdd.
ORIGINAL_MANIFEST = "d11ae382767521d535cd36de109be2f5fb04346420088f1eb467dddb7800b2ad"


def check_inputs(original, project, cpp_root):
    dependencies = {str(SAMPLING), *loader.SUPPORT, loader.BUCKET, loader.VERIFICATION}
    for group in (*GROUPS.values(), native):
        dependencies.update(group.FILES)
    source = {key: sha(original / key) for key in sorted(dependencies)}
    if digest(source) != ORIGINAL_MANIFEST:
        raise ValueError("The reference files do not match the e52cbdd baseline")
    verify_delivery(cpp_root)
    for name, expected in source.items():
        if name in {prefill.OUTPUT, loader.MASK, loader.UTILS, loader.SAMPLER, str(SAMPLING), str(ENGINE / "sequence.hpp"), *native.SEALED_INPUTS, rounds.DFLASH, rounds.POST}:
            continue
        path = (cpp_root if name.startswith("csrc/") else project) / name
        if sha(path) != expected:
            raise ValueError(f"Original dependency changed: {path}")
    runtime_paths = [loader.REL / name for name in loader.PRODUCT] + [loader.SHARED, *loader.MASK_PRODUCT]
    runtime = {str(path): sha(project / path) for path in runtime_paths}
    if runtime[str(loader.SHARED)] != SHARED_HOST_SHA:
        raise ValueError("The published attention transport has changed")

    native_sources = {name: sha((original if name in native.SEALED_INPUTS else cpp_root) / name)
                      for name in sorted(set(native.FILES) | set(native.SEQUENCE_FILES))}
    sequence_driver = native.sequence_driver(project)
    sequence_programs = {}
    for name in ("sequence.dao", "_sequence_driver.dao"):
        program = sequence_driver.with_name(name)
        sequence_programs[name] = sha(program)
        if sequence_programs[name] != native_sources[str(ENGINE / name)]:
            raise ValueError(f"Sequence program differs from its source distribution: {program}")
    return source, runtime, native_sources, sequence_programs, sequence_driver


def same(group, reference, result):
    if reference == result and digest(reference) == digest(result):
        return
    changed = sorted(str(k) for k in reference.keys() | result.keys()
                     if k not in reference or k not in result or digest(reference[k]) != digest(result[k]))
    raise ValueError(f"{group} differs from the original in {changed}")


def observe_groups(project, original, dao):
    hits, calls = Counter(), Counter()
    execution = {"host_path": None, "shared_host_path": None, "driver_path": None}
    with loader.loaded(project, original, mask_project=project) as api:
        def verify_path(field, actual, expected):
            if Path(actual).resolve() != expected:
                raise RuntimeError(f"Unexpected {field}: {actual}, expected {expected}")
            execution[field] = str(expected)

        verify_path("module_path", api.__file__, project / SAMPLING)
        verify_path("caller_path", api._sampler.__file__, original / CALLER)
        verify_path("graph_path", api._graph.__file__, project / GRAPH)
        runtime = sys.modules.get(loader.PACKAGE + "._target_sampling_runtime")
        if dao:
            verify_path("host_path", runtime.__file__, project / loader.REL / "_target_sampling_runtime.py")
            verify_path("shared_host_path", runtime._host.__file__, project / loader.SHARED)
            verify_path("driver_path", runtime._host._DRIVER, project / loader.REL / "_target_sampling_driver.dao")
            mask = sys.modules["deepinfer.structure_output._mask_runtime"]
            verify_path("mask_driver_path", mask._host._DRIVER, project / loader.MASK_DRIVER)
            if api._dao_invoke is not runtime.invoke:
                raise RuntimeError("The target sampler does not call its own host")
        elif runtime is not None:
            raise RuntimeError("The baseline sampler loaded a Dao host")
        caller_hits = 0

        def profile(frame, event, arg):
            nonlocal caller_hits
            if event != "call":
                return
            code = frame.f_code
            if code.co_filename == execution["module_path"]:
                hits[code.co_qualname.replace(".<locals>.", ".")] += 1
            if code.co_filename == execution["caller_path"] and code.co_qualname == "Sampler.forward":
                caller_hits += 1
            if runtime and code is runtime.invoke.__code__ and frame.f_locals.get("namespace") is api.__dict__:
                calls[frame.f_locals["name"]] += 1

        previous_profile = sys.getprofile()
        try:
            sys.setprofile(profile)
            observations = {name: suite.run(api) for name, suite in GROUPS.items()}
        finally:
            sys.setprofile(previous_profile)
    if not caller_hits:
        raise RuntimeError("The original Sampler.forward was never called")
    execution["sampler_forward_calls"] = caller_hits
    execution["dao_calls"] = dict(sorted(calls.items()))
    return observations, hits, calls, execution


def read_starts(log):
    entries = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    return Counter((tuple(args), role) for args, role in entries)


def record_starts(log, execution, dao):
    starts = read_starts(log)
    sampling = (execution["driver_path"],)
    expected = {(sampling, None), (sampling, "0"), (sampling, "1")} if dao else set()
    if dao:
        expected.update(((execution["mask_driver_path"],), rank) for rank in (None, "0", "1"))
    if starts.keys() != expected:
        raise RuntimeError(f"Unexpected furnace launches: {starts}, expected {expected}")
    execution["driver_starts"] = sum(count for (args, rank), count in starts.items() if args == sampling)
    execution["gloo_driver_starts"] = {rank: starts[sampling, rank] for rank in ("0", "1")}


def observe(project, original, furnace, work, dao):
    work.mkdir()
    wrapper, log = launcher(work, furnace)
    with patch.dict(os.environ, {"DEEPINFER_DAO_FURNACE": str(wrapper)}):
        groups, hits, calls, execution = observe_groups(project, original, dao)
        gloo = rounds.run_gloo(project, original)
    record_starts(log, execution, dao)
    return groups, gloo, hits, calls, execution


def native_matrix(project, original, cpp_root, furnace, work, sampling_driver, sequence_driver):
    """Build each native input producer once. Feed its actual pybind objects into both samplers."""
    baseline = None
    combinations, execution = {}, {}
    seq_path = str(sequence_driver)
    for seq, tree, cpp in (("source", original, original), ("dao", project, cpp_root)):
        directory = work / ("native-" + seq)
        directory.mkdir()
        wrapper, log = launcher(directory, furnace)
        with patch.dict(os.environ, {"DEEPINFER_DAO_FURNACE": str(wrapper)}):
            results = native.run(tree, original, cpp_root=cpp, sampler_projects=(original, project))
        starts = read_starts(log)
        expected_starts = set()
        for sampler in ("source", "dao"):
            label = f"sequence={seq}/sampler={sampler}"
            row = results[sampler]
            if baseline is None:
                baseline = row
            same(label, baseline, row)
            combinations[label] = digest(row)
            if sampler == "dao":
                expected_starts.add(((sampling_driver,), sampler))
                expected_starts.add(((str(project / loader.MASK_DRIVER),), sampler))
            if seq == "dao":
                expected_starts.add(((seq_path,), sampler))
            execution[label] = {
                "driver_path": sampling_driver if sampler == "dao" else None,
                "driver_starts": starts[(sampling_driver,), sampler],
                "sequence_driver_path": seq_path if seq == "dao" else None,
                "sequence_driver_starts": starts[(seq_path,), sampler],
            }
        if starts.keys() != expected_starts:
            raise RuntimeError(f"Unexpected launches in native sequence={seq}: {starts}, expected {expected_starts}")
    return baseline, combinations, execution


def run(project, original, cpp_root, work):
    source, runtime, native_sources, sequence_runtime, sequence_driver = check_inputs(original, project, cpp_root)
    interface = signatures(original / SAMPLING)
    if len(interface) != 14 or interface != signatures(project / SAMPLING):
        raise ValueError("The target sampler interface changed")
    furnace = shutil.which(os.environ.get("DEEPINFER_DAO_FURNACE", ""))
    if not furnace:
        raise RuntimeError("Set DEEPINFER_DAO_FURNACE to the published Xianglu executable")
    furnace = Path(furnace).resolve()
    torch.set_num_threads(1)
    reference, source_gloo, source_hits, _, source_execution = observe(
        original, original, furnace, work / "source", False)
    candidate, dao_gloo, dao_hits, calls, dao_execution = observe(
        project, original, furnace, work / "dao", True)
    required = set(interface) | CALLBACKS
    if required - source_hits.keys() or interface.keys() - dao_hits.keys() or required != calls.keys():
        raise AssertionError(f"Source, facade or Dao entry coverage differs: {source_hits}, {dao_hits}, {calls}")
    if source_execution["sampler_forward_calls"] != dao_execution["sampler_forward_calls"]:
        raise AssertionError("Sampler.forward call counts differ")
    for group in reference:
        same(group, reference[group], candidate[group])
    reference["native"], combinations, native_execution = native_matrix(
        project, original, cpp_root, furnace, work, dao_execution["driver_path"], sequence_driver)
    for mode, record in (("source", source_execution), ("dao", dao_execution)):
        pair = native_execution[f"sequence={mode}/sampler={mode}"]
        record["driver_starts"] += pair["driver_starts"]
        record["sequence_driver_path"] = pair["sequence_driver_path"]
        record["sequence_driver_starts"] = pair["sequence_driver_starts"]
    same("Gloo", source_gloo, dao_gloo)
    if source_gloo["world_size"] != 2 or len(source_gloo["ranks"]) != 2:
        raise AssertionError("Expected two Gloo ranks")
    return {
        "verification_ok": True,
        "environment": {"python": platform.python_version(), "platform": platform.platform(), "torch": torch.__version__},
        "called_methods": sorted(interface), "api_sha256": digest(interface),
        "source_callbacks": sorted(CALLBACKS & source_hits.keys()), "dao_callbacks": sorted(CALLBACKS & calls.keys()),
        "dao_invocations": sorted(calls),
        "groups": {k: {"count": len(v), "digest": digest(v)} for k, v in reference.items()},
        "case_digests": {k: {case: digest(value) for case, value in suite.items()} for k, suite in reference.items()},
        "source_observations": reference, "native_combinations": combinations, "gloo": source_gloo,
        "source_sha256": source, "runtime_sha256": runtime, "native_source_sha256": native_sources,
        "sequence_runtime_sha256": sequence_runtime, "furnace_sha256": sha(furnace),
        "execution": {"source": source_execution, "dao": dao_execution, "native_matrix": native_execution},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True, help="DeepInfer tree or relocated package root")
    parser.add_argument("--original", type=Path, required=True, help="DeepInfer reference files from e52cbdd")
    parser.add_argument("--native-source", type=Path, help="unpacked source distribution when testing an installation")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="deepinfer-target-sampling-") as directory:
        result = run(args.project.resolve(), args.original.resolve(),
                     (args.native_source or args.project).resolve(), Path(directory))
    args.report.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
