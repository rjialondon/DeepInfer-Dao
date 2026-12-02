"""Compare the checkout's native scheduler and sequence using upstream tests and fixed sampling inputs."""
import argparse
import ast
from collections import Counter
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch


TEST = "tests/engine/test_prefill_zos.py"
SEQUENCE_TEST = "tests/engine/test_sequence.py"
SAMPLER = "deepinfer/model_executor/layers/tilelang_ops/sampler.py"
ENGINE = Path("csrc/engine")
PROGRAMS = {
    "scheduler": ("_scheduler_driver.dao", "_scheduler_native.dao", "scheduler.dao"),
    "sequence": ("_sequence_driver.dao", "sequence.dao"),
}
UNITS = (
    "input_metadata/block_load_plan.cpp", "input_metadata/prepare_tensor_input_base.cpp",
    "zos.cpp", "block_allocator.cpp", "pybind_sequence.cpp", "pybind_scheduler.cpp",
)
CUDA_LEAF = """#pragma once
#include <torch/extension.h>
inline c10::DeviceType get_default_device() { throw std::logic_error("device selection in CPU test"); }
namespace deepinfer::cuda::utils {
inline int get_current_stream() { throw std::logic_error("device stream in CPU test"); }
struct MemcpyBatch {
    explicit MemcpyBatch(size_t) {}
    void add(void*, const void*, size_t) { throw std::logic_error("device copy in CPU test"); }
    void submit(int) { throw std::logic_error("device copy in CPU test"); }
};
}
"""
DARWIN_MUTEX = """
#define PTHREAD_ERRORCHECK_MUTEX_INITIALIZER_NP PTHREAD_ERRORCHECK_MUTEX_INITIALIZER
inline int pthread_mutex_clocklock(pthread_mutex_t *mutex, clockid_t clock, const timespec *deadline) {
    for (;;) {
        int err = pthread_mutex_trylock(mutex);
        if (err != EBUSY) return err;
        timespec now{}, tick{0, 1000000};
        if (clock_gettime(clock, &now) != 0) return errno;
        if (now.tv_sec > deadline->tv_sec || (now.tv_sec == deadline->tv_sec && now.tv_nsec >= deadline->tv_nsec))
            return ETIMEDOUT;
        nanosleep(&tick, nullptr);
    }
}
"""


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(project, work):
    sources = {}
    def copy(relative):
        target = work / relative
        if target.exists():
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        if relative == Path("csrc/cuda_utils.hpp"):
            target.write_text(CUDA_LEAF)
            return
        path = project / relative
        sources[str(relative)] = digest(path)
        text = path.read_text()
        if relative == Path("csrc/utils/object_pool.hpp"):
            text = text.replace("p.cast<T *>()", "p.template cast<T *>()")
        if sys.platform == "darwin" and relative == Path("csrc/utils/lockable.hpp"):
            text = text.replace("namespace deepinfer {", DARWIN_MUTEX + "\nnamespace deepinfer {", 1)
        target.write_text(text)
        for dep in re.findall(r'^\s*#include\s*"([^"]+)"', text, re.M):
            copy((path.parent / dep).resolve().relative_to(project))

    for name in UNITS:
        copy(ENGINE / name)
    for names in PROGRAMS.values():
        if not (project / ENGINE / names[0]).is_file():
            continue
        for name in names:
            sources[str(ENGINE/name)] = digest(project / ENGINE / name)
            shutil.copyfile(project / ENGINE / name, work / ENGINE / name)

    cpp = work / "bindings.cpp"
    cpp.write_text('#include <numeric>\n#include <unordered_map>\n'
                   + "".join(f'#include "csrc/engine/{name}"\n' for name in UNITS)
                   + 'PYBIND11_MODULE(_C, m) { auto engine = m.def_submodule("engine");\n'
                     'deepinfer::engine::pybind_engine_sequence(engine);\n'
                     'deepinfer::engine::pybind_engine_scheduler(engine);\n'
                     'engine.def("_test_golden_window", [](const SequenceMetadata &m){return m.golden_token;}); }\n')
    pkg = Path(torch.__file__).resolve().parent
    compiler = shlex.split(os.environ.get("CXX","c++"))
    args = [*compiler, "-std=c++20", "-O0", "-g0", "-shared", "-fPIC", "-fvisibility=hidden",
            "-I"+sysconfig.get_path("include"), "-I"+str(pkg/"include"),
            "-I"+str(pkg/"include/torch/csrc/api/include")]
    if sys.platform == "darwin":
        args.extend(["-undefined","dynamic_lookup"])
    else:
        args.append(f"-D_GLIBCXX_USE_CXX11_ABI={int(torch.compiled_with_cxx11_abi())}")
    binary = work / ("_C"+sysconfig.get_config_var("EXT_SUFFIX"))
    subprocess.run([*args, str(cpp), "-o", str(binary), "-L"+str(pkg/"lib"),
                    "-Wl,-rpath,"+str(pkg/"lib"), "-ltorch_python", "-ltorch", "-ltorch_cpu", "-lc10"],
                   cwd=work, check=True)
    return sources


def trajectory(engine):
    from deepinfer.sampling_params import SamplingParams
    import torch.distributed as dist

    os.environ["DEEPINFER_USE_NEXTN_DECODE"] = "0"
    config = SimpleNamespace(max_model_len=64, runtime_max_model_len=80, max_num_batched_tokens=8,
                             max_num_seqs=4, stop_preempted_request=False, chunked_prefill=True,
                             engine_type=0, prefill_attempt_interval=1, prefill_any_attempt_interval=1,
                             mtp_dp_sync_algorithm="disable")
    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        group = dist.distributed_c10d._get_default_group()
        pool = engine.SequenceMetadataPool()
        sched = engine.Scheduler(4,engine.BlockManager(16),None,2,group,config,0,0,128,None,[],1,128,False)
        free_start = sched.get_num_free_gpu_blocks()
        sequences = []
        for idx, prompt, limit in ((1,[10,11,12],1),(2,[20,21],8)):
            params = SamplingParams(max_tokens=limit, ignore_eos=False)
            params.eos_id = 2
            ids = np.array(prompt,dtype=np.int32)
            seq = engine.Sequence(idx,ids,ids,None,4,str(idx),"cpu",params,0.0,[])
            sched.add_sequence(seq)
            sequences.append(seq)
        steps = []
        prescribed = {1:[51],2:[61,62,2]}
        while sched.has_unfinished_seqs():
            if len(steps) >= 5:
                raise RuntimeError("scheduler failed to drain the two requests")
            rows, out = sched.schedule(pool)
            metadata = [(m.seq_id,m.seqlen_q,m.seqlen_k) for m in rows]
            tokens = [prescribed[m.seq_id][len(steps)] for m in rows]
            # LLMEngine.pre_sampler_sync hands each reported completion to finalize_seq.
            before_release = sched.get_num_free_gpu_blocks()
            for finished in out.finished_seqs:
                sched.free_seq(finished)
            ids = torch.tensor(tokens,dtype=torch.int32)
            engine.process_MTPInfo(out,False,torch.empty((len(rows),0),dtype=torch.int32),None)
            _, counts = sched.process_outputs(out,ids[:0],ids,None)
            steps.append({"metadata":metadata,"prompt":out.prompt_run,"fed_tokens":tokens,
                          "pushed":counts.tolist(),"finished":[s.seq_id for s in out.finished_seqs],
                          "statuses":[s.status.name for s in sequences],
                          "before_release":before_release,"free":sched.get_num_free_gpu_blocks()})
            pool.release(rows)
        completed = [s.data.get_token_ids()[s.get_prompt_len():] for s in sequences]
        if completed != [[51],[61,62,2]] or sched.get_num_free_gpu_blocks() != free_start:
            raise RuntimeError(f"unexpected committed tokens or unreleased blocks: {completed}, {steps}")
        return {"steps":steps,"generated":completed,"free_initial":free_start,"free_final":sched.get_num_free_gpu_blocks()}
    finally:
        dist.destroy_process_group()


def acceptance_reference(project):
    # This reference function is pure Torch. Importing the kernel module itself also loads TileLang.
    path = project / SAMPLER
    tree = ast.parse(path.read_text(), filename=str(path))
    func, = [item for item in tree.body if isinstance(item, ast.FunctionDef) and item.name == "get_accept_result_ref"]
    module = ast.Module(body=[func], type_ignores=[])
    namespace = {"torch": torch}
    exec(compile(module, str(path), "exec"), namespace)
    return namespace[func.name]


def draft_probe(engine, group, reference, middle_token):
    from deepinfer.sampling_params import SamplingParams

    pool = engine.SequenceMetadataPool()
    cfg = SimpleNamespace(max_model_len=64, runtime_max_model_len=80, max_num_batched_tokens=16,
                          max_num_seqs=4, stop_preempted_request=False, chunked_prefill=True, engine_type=0,
                          prefill_attempt_interval=1, prefill_any_attempt_interval=1, mtp_dp_sync_algorithm="disable")
    scheduler = engine.Scheduler(4, engine.BlockManager(32), None, 2, group, cfg, 0, 0, 128, None, [], 1, 128, False)
    requests = {}
    for key, prompt, golden in ((1, [1, 2, 3, 4], [11, 21, middle_token, 23, 24, 25, 26]),
                                (2, [7, 8], [12, 31, 32, 33, 34, 35, 36])):
        ids = np.array(prompt, dtype=np.int32)
        params = SamplingParams(max_tokens=12, ignore_eos=True, seq_seed=456 + key)
        params.eos_id = 2
        seq = engine.Sequence(key, ids, ids, None, 4, str(key), "cpu", params, 0.0, golden)
        scheduler.add_sequence(seq)
        requests[key] = seq

    rows, out = scheduler.schedule(pool)
    assert out.prompt_run and {m.seq_id for m in rows} == {1, 2}
    drafts = {1: [21, 22], 2: [31, 32]}
    def ids(values):
        return torch.tensor(values, dtype=torch.int32)
    first = ids([engine._test_golden_window(m)[0] for m in rows])
    engine.process_MTPInfo(out, True, ids([drafts[m.seq_id] for m in rows]), None)
    assert scheduler.process_outputs(out, ids([]), first, None)[1].tolist() == [1, 1]
    pool.release(rows)

    rows, out = scheduler.schedule(pool)
    assert not out.prompt_run and len(rows) == 2 and all(m.seqlen_q == 3 for m in rows)
    windows = [engine._test_golden_window(m) for m in rows]
    # prepare_sample.cpp consumes at most seqlen_q entries of each native lookahead window.
    golden = ids([token for m, window in zip(rows, windows, strict=True) for token in window[:m.seqlen_q]])
    proposed = ids([token for m in rows for token in [*m.last_next_n_token, -1]])
    owners = torch.repeat_interleave(torch.arange(len(rows)), 3)
    offsets = torch.arange(len(rows)) * 3
    verify = torch.arange(len(golden)) - offsets[owners] < 2
    actual, accepted, terminal, _ = reference(torch.zeros_like(verify), golden, proposed,
                                              torch.zeros_like(golden), verify, offsets, owners, num_steps=2)
    accepted_ids = torch.where(accepted, actual, -1)
    next_drafts = {1: [24, 25], 2: [34, 35]}
    engine.process_MTPInfo(out, True, ids([next_drafts[m.seq_id] for m in rows]), None)
    pushed = scheduler.process_outputs(out, accepted_ids, actual[terminal].contiguous(), None)[1].tolist()
    snapshots = {}
    for m, window, count in zip(rows, windows, pushed, strict=True):
        seq = requests[m.seq_id]
        snapshots[m.seq_id] = {"golden": window, "accepted": seq.last_accepted_token, "pushed": count,
                               "tokens": seq.data.get_token_ids()[seq.get_prompt_len():],
                               "cached": seq.num_cached_tokens, "inflight": seq.total_inflight_tokens}
    pool.release(rows)
    rows, out = scheduler.schedule(pool)
    for m in rows:
        snapshots[m.seq_id]["next"] = {"golden": engine._test_golden_window(m), "q": m.seqlen_q, "k": m.seqlen_k,
                                       "input_tokens": [m.last_output_token, *m.last_next_n_token],
                                       "accepted": m.last_accepted_token}
    pool.release(rows)
    assert snapshots[1]["tokens"] == ([11, 21, 22, 23] if middle_token == 22 else [11, 21, 77])
    assert snapshots[2]["tokens"] == [12, 31, 32, 33]
    return snapshots


def sequence_trajectory(engine, project):
    import torch.distributed as dist

    reference = acceptance_reference(project)
    os.environ["DEEPINFER_USE_NEXTN_DECODE"] = "2"
    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        group = dist.distributed_c10d._get_default_group()
        base = draft_probe(engine, group, reference, 22)
        changed = draft_probe(engine, group, reference, 77)
        assert base[1]["accepted"] == [21, 22] and changed[1]["accepted"] == [21]
        assert base[1]["next"]["input_tokens"] == [23, 24, 25] and changed[1]["next"]["input_tokens"] == [77, 24, 25]
        assert base[2] == changed[2]
        return {"baseline": base, "changed_golden": changed}
    finally:
        dist.destroy_process_group()


def run(project, mode, work, driver, sequence_mode, sequence_driver):
    sources = build(project, work)
    if sequence_mode is None:
        sequence_mode = "dao" if (project / ENGINE / PROGRAMS["sequence"][0]).is_file() else "source"
    modes = {"scheduler": mode, "sequence": sequence_mode}
    overrides = {"scheduler": driver, "sequence": sequence_driver}
    for role, path in overrides.items():
        env = f"DEEPINFER_DAO_{role.upper()}_DRIVER"
        if path is None:
            os.environ.pop(env, None)
        else:
            os.environ[env] = str(path.resolve())
    # Each invocation records the actual driver and execs the unchanged furnace with the same descriptors.
    log = work/"starts"
    wrapper = work/"furnace-observer"
    real = os.environ.get("DEEPINFER_DAO_FURNACE")
    if "dao" in modes.values() and not real:
        raise RuntimeError("Set DEEPINFER_DAO_FURNACE to the platform's public furnace executable")
    furnace = str(Path(real).resolve()) if real else ""
    wrapper.write_text("#!/usr/bin/env python3\nimport os, sys\n"
                       + f"with open({str(log)!r}, 'a') as f: print(sys.argv[1], file=f)\n"
                       + f"os.execv({furnace!r}, [{furnace!r}, *sys.argv[1:]])\n")
    wrapper.chmod(0o755)
    os.environ["DEEPINFER_DAO_FURNACE"] = str(wrapper)
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    sys.path.insert(0, str(project))
    if sys.platform == "darwin":
        # The upstream Linux initializer needs sched_getaffinity; use its own envs and SamplingParams.
        top = ModuleType("deepinfer")
        top.__path__ = [str(project/"deepinfer")]
        sys.modules["deepinfer"] = top
        top.envs = importlib.import_module("deepinfer.environ").envs
    else:
        top = importlib.import_module("deepinfer")
    top.__path__.insert(0, str(work))
    engine = importlib.import_module("deepinfer._C.engine")
    tests = [TEST, SEQUENCE_TEST]
    outcomes = {}
    for test in tests:
        name = Path(test).name
        shutil.copyfile(project / test, work / name)
        outcomes[name] = {}

    class Recorder:
        def pytest_runtest_logreport(self, report):
            if report.when == "call":
                path, test_name = report.nodeid.split("::", 1)
                outcomes[Path(path).name][test_name] = report.outcome

    os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    code = pytest.main(["-q", "-p", "no:cacheprovider", "--rootdir", str(work),
                        *(str(work / name) for name in outcomes)], plugins=[Recorder()])
    cases, sequence_cases = (outcomes[Path(test).name] for test in tests)
    if code or len(cases) != 6 or len(sequence_cases) != 24 or set((*cases.values(), *sequence_cases.values())) != {"passed"}:
        raise RuntimeError(f"native regression failed: pytest={code}, cases={outcomes}")
    requests = trajectory(engine)
    draft_results = sequence_trajectory(engine, project)
    starts = Counter(Path(line).resolve() for line in log.read_text().splitlines()) if log.exists() else Counter()
    observed = {}
    driver_hashes = {}
    for role, names in PROGRAMS.items():
        paths = [path for path in starts if path.name == names[0]]
        observed[role] = sum(starts[path] for path in paths)
        if bool(paths) != (modes[role] == "dao"):
            raise RuntimeError(f"{role}: expected {modes[role]}, observed {observed[role]} furnace starts")
        driver_hashes[role] = None
        for path in paths:
            if overrides[role] is not None and path != overrides[role].resolve():
                raise RuntimeError(f"expected installed driver {overrides[role]}, observed {path}")
            for name in names:
                if digest(path.parent / name) != sources[str(ENGINE / name)]:
                    raise RuntimeError(f"unexpected {role} module: {path.parent / name}")
            driver_hashes[role] = digest(path)
        header = ENGINE / (role + ".hpp")
        if digest(work / header) != sources[str(header)]:
            raise RuntimeError(f"compiled {header} differs from its source")
    if sum(starts.values()) != sum(observed.values()):
        raise RuntimeError(f"unexpected furnace entry point among {list(starts)}")
    return {"mode":mode, "sequence_mode":sequence_mode, "torch":torch.__version__, "cases":cases,
            "sequence_cases":sequence_cases, "trajectory":requests, "sequence_trajectory":draft_results,
            "sources_sha256":sources, "test_sha256":digest(project / TEST),
            "sequence_test_sha256":digest(project / SEQUENCE_TEST), "sampler_reference_sha256":digest(project / SAMPLER),
            "furnace_starts":sum(starts.values()), "driver_starts":observed, "driver_sha256":driver_hashes,
            "furnace_sha256":digest(Path(furnace)) if starts else None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project",type=Path,required=True,help="DeepInfer source directory")
    parser.add_argument("--expect",choices=("source","dao"),required=True)
    parser.add_argument("--expect-sequence", choices=("source","dao"), help="expected sequence implementation (default: detect from checkout)")
    parser.add_argument("--sequence-driver", type=Path, help="exercise the installed sequence driver")
    parser.add_argument("--driver",type=Path,help="exercise the installed driver instead of source discovery")
    parser.add_argument("--report",type=Path,required=True)
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    with tempfile.TemporaryDirectory(prefix="deepinfer-scheduler-test-",dir="/tmp") as folder:
        report = run(args.project.resolve(),args.expect,Path(folder).resolve(),args.driver,
                     args.expect_sequence,args.sequence_driver)
    args.report.write_text(json.dumps(report,indent=2)+"\n")
