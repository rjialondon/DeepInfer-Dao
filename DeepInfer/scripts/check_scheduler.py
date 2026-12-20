"""Compare the checkout's native scheduler and sequence using upstream tests and fixed sampling inputs."""
import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import runpy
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
    "process_output": ("process_output.dao",),
    "scheduler": ("_scheduler_driver.dao", "_scheduler_native.dao", "scheduler.dao"),
    "block_allocator": ("_block_allocator_driver.dao", "block_allocator.dao"),
    "block_manager": ("_block_manager_driver.dao", "block_manager.dao", "mtp_varlen.dao"),
    "sequence": ("_sequence_driver.dao", "sequence.dao"),
    "mtp": ("_mtp_driver.dao", "mtp_varlen.dao", "_mtp_host.py"),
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

    # The candidate may be compiled in a temporary tree without importing
    # deepinfer.__init__, so also preserve the driver's source-relative path.
    for filename in ("prepare_tensor_input_base.dao", "_prepare_tensor_input_base_driver.dao"):
        relative = ENGINE / "input_metadata" / filename
        if (project / relative).is_file():
            sources[str(relative)] = digest(project / relative)
            shutil.copyfile(project / relative, work / relative)

    cpp = work / "bindings.cpp"
    cpp.write_text('#include <numeric>\n#include <unordered_map>\n'
                   + "".join(f'#include "csrc/engine/{name}"\n' for name in UNITS)
                   + 'PYBIND11_MODULE(_C, m) { auto engine = m.def_submodule("engine");\n'
                     'deepinfer::engine::pybind_engine_sequence(engine);\n'
                     'deepinfer::engine::pybind_engine_scheduler(engine);\n'
                     'engine.def("_test_history", [](const SequenceMetadata &m){return m.prompt_logprobs;});\n'
                     'engine.def("_test_advance", [](SequenceMetadata &m, int k){m.seqlen_k = k;});\n'
                     'engine.def("_test_block_table", [](const Sequence &s){return s.cache.block_table;});\n'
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


def allocator_contention(engine, group, config, allocator):
    from deepinfer.sampling_params import SamplingParams

    manager = engine.BlockManager(4, allocator)
    scheduler = engine.Scheduler(4, manager, None, 2, group, config, 0, 0, 128, None, [], 1, 128, False)
    params = SamplingParams(max_tokens=2)
    params.eos_id = 2

    def request(seq_id, length):
        ids = np.arange(length, dtype=np.int32)
        return engine.Sequence(seq_id, ids, ids, None, 4, str(seq_id), "cpu", params, 0.0, [])

    first, second = request(1, 9), request(2, 5)
    assert scheduler.try_allocate_seq(first)
    first_blocks = engine._test_block_table(first)
    assert sorted(first_blocks) == [1, 2, 3] and scheduler.get_num_free_gpu_blocks() == 0
    assert not scheduler.try_allocate_seq(second) and engine._test_block_table(second) == []
    with pytest.raises(RuntimeError, match="insufficient free blocks") as exhausted:
        manager.allocate_nolock(1)
    manager.pin_blocks(first_blocks[:1])
    scheduler.free_seq(first)
    assert manager.get_num_free_blocks() == 2 and engine._test_block_table(first) == []
    assert scheduler.try_allocate_seq(second)
    second_blocks = engine._test_block_table(second)
    assert sorted(second_blocks) == sorted(first_blocks[1:]) and manager.get_num_free_blocks() == 0
    manager.unpin_blocks(first_blocks[:1])
    tail = manager.allocate_next_nolock(second_blocks[-1])
    assert tail == first_blocks[0] and manager.get_num_free_blocks() == 0
    scheduler.free_seq(second)
    manager.unpin_blocks([tail])
    manager.reset()
    assert manager.get_num_free_blocks() == 3
    return {"first_blocks": first_blocks, "second_blocks": second_blocks, "next": tail,
            "exhausted_error": str(exhausted.value).splitlines()[0], "restored": manager.get_num_free_blocks()}


def dual_pool_requests(engine, group, config, strategy):
    from deepinfer.sampling_params import SamplingParams

    data = engine.BlockManager(6, strategy)
    states = engine.BlockManager(2)
    scheduler = engine.Scheduler(4, data, states, 2, group, config, 0, 0, 128, None, [], 1, 128, False)
    params = SamplingParams(max_tokens=2)
    params.eos_id = 2

    def request(seq_id, length):
        ids = np.arange(length, dtype=np.int32)
        return engine.Sequence(seq_id, ids, ids, None, 4, str(seq_id), "cpu", params, 0.0, [])

    def available():
        return [data.get_num_free_blocks(), states.get_num_free_blocks()]

    first, second = request(11, 9), request(12, 5)
    assert scheduler.try_allocate_seq(first)
    blocks = engine._test_block_table(first)
    state = first.state_id
    assert len(blocks) == 3 and state == 1 and available() == [2, 0]
    data.pin_blocks([blocks[1]])
    states.pin_blocks([state])
    assert not scheduler.try_allocate_seq(second)
    assert engine._test_block_table(second) == [] and second.state_id == -1
    before = available()
    scheduler.free_seq(first)
    assert available() == [4, 0] and not scheduler.try_allocate_seq(second)
    assert engine._test_block_table(second) == [] and second.state_id == -1
    blocked = available()
    with pytest.raises(RuntimeError, match="can never allocate 6 blocks") as oversized:
        scheduler.try_allocate_seq(request(13, 21))
    assert available() == blocked
    states.unpin_blocks([state])
    assert scheduler.try_allocate_seq(second)
    retried = engine._test_block_table(second)
    assert len(retried) == 2 and blocks[1] not in retried
    assert second.state_id == state and available() == [2, 0]
    data.unpin_blocks([blocks[1]])
    scheduler.free_seq(second)
    data.reset()
    states.reset()
    assert available() == [5, 1]
    return {"first_blocks": blocks, "held_data": blocks[1], "held_state": state,
            "before_release": before, "after_release": blocked,
            "oversized": str(oversized.value).splitlines()[0],
            "retry_blocks": retried, "retry_state": second.state_id, "restored": available()}


def trajectory(engine, allocator):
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
        contention = allocator_contention(engine, group, config, allocator)
        sched = engine.Scheduler(4,engine.BlockManager(16, allocator),None,2,group,config,0,0,128,None,[],1,128,False)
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
        requests = {"steps":steps,"generated":completed,"free_initial":free_start,"free_final":sched.get_num_free_gpu_blocks()}
        # Each policy gets a fresh native thread so a per-thread manager session
        # can be observed independently for this two-pool call chain.
        with ThreadPoolExecutor(max_workers=1) as worker:
            manager = worker.submit(dual_pool_requests, engine, group, config, allocator).result()
        return {"contention": contention, "requests": requests}, manager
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


def mtp_trajectory(engine):
    from deepinfer.sampling_params import SamplingParams
    import torch.distributed as dist

    os.environ["DEEPINFER_USE_NEXTN_DECODE"] = "2"
    config = SimpleNamespace(max_model_len=64, runtime_max_model_len=80, max_num_batched_tokens=16,
                             max_num_seqs=4, stop_preempted_request=False, chunked_prefill=True, engine_type=0,
                             prefill_attempt_interval=1, prefill_any_attempt_interval=1, mtp_dp_sync_algorithm="disable")
    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        group = dist.distributed_c10d._get_default_group()
        pool = engine.SequenceMetadataPool()
        scheduler = engine.Scheduler(4, engine.BlockManager(32), None, 2, group, config, 0, 0, 128, None, [], 1, 128, False)
        curve = [(2, 1.0), (3, 1.8), (6, 6.0)]
        scheduler.decode_perf_curve = curve
        assert [size for size, _ in scheduler.decode_perf_curve] == [2, 3, 6]
        for key, prompt in ((1, [1, 2, 3]), (2, [7, 8])):
            params = SamplingParams(max_tokens=20, ignore_eos=True, seq_seed=456 + key)
            params.eos_id = 2
            tokens = np.array(prompt, dtype=np.int32)
            scheduler.add_sequence(engine.Sequence(key, tokens, tokens, None, 4, str(key), "cpu", params, 0.0, []))

        rates = {1: [0.5, 0.25], 2: [0.75, 0.5]}
        steps = {}
        def step(name, flipped=False):
            rows, out = scheduler.schedule(pool)
            assert out.prompt_run == (name == "prefill")
            assert {m.seq_id for m in rows} == {1, 2}
            feedback = [rates[3 - m.seq_id if flipped else m.seq_id] for m in rows]
            proposal = [[10*m.seq_id + 1, 10*m.seq_id + 2] for m in rows]
            sample = torch.tensor([10*m.seq_id for m in rows], dtype=torch.int32)
            engine.process_MTPInfo(out, True, torch.tensor(proposal, dtype=torch.int32),
                                   torch.tensor(feedback, dtype=torch.float32))
            pushed = scheduler.process_outputs(out, sample[:0], sample, None)[1].tolist()
            steps[name] = {"q_by_request": {str(m.seq_id): m.seqlen_q for m in rows},
                           "feedback_by_request": {str(m.seq_id): row for m, row in zip(rows, feedback, strict=True)},
                           "batched_tokens": out.num_batched_tokens, "pushed": pushed}
            pool.release(rows)

        step("prefill")
        step("first_decode")
        step("cold")
        for _ in range(5):
            scheduler.update_mtp_runtime(2, 2, 1.0, 50.0)
        step("high_sampler_cost")
        for _ in range(10):
            scheduler.update_mtp_runtime(2, 2, 101.0, 50.0)
        step("high_forward_cost", flipped=True)
        step("swapped_confidence", flipped=True)
        expected = {"cold": {"1": 1, "2": 1}, "high_sampler_cost": {"1": 3, "2": 3},
                    "high_forward_cost": {"1": 1, "2": 2}, "swapped_confidence": {"1": 2, "2": 1}}
        for name, lengths in expected.items():
            assert steps[name]["q_by_request"] == lengths, (name, steps)
        return {"curve": scheduler.decode_perf_curve, "steps": steps}
    finally:
        dist.destroy_process_group()


def observe_host(work):
    # The public native header spawns python3 -I -B /absolute/path/to/_mtp_host.py.
    # Preserve its interpreter and arguments while recording the actual script before exec.
    observer = work / "host-observer"
    observer.mkdir()
    starts = observer / "starts"
    python = shutil.which("python3")
    shim = observer / "python3"
    shim.write_text(f"#!{sys.executable}\nimport os, sys\nfrom pathlib import Path\n"
                    "if len(sys.argv) == 4 and sys.argv[1:3] == ['-I', '-B'] and Path(sys.argv[3]).name == '_mtp_host.py':\n"
                    f"    with open({str(starts)!r}, 'a') as f: print(sys.argv[3], file=f)\n"
                    f"os.execv({python!r}, [{python!r}, *sys.argv[1:]])\n")
    shim.chmod(0o755)
    os.environ["PATH"] = str(observer) + os.pathsep + os.environ["PATH"]
    return starts


def run(project, mode, work, driver, sequence_mode, sequence_driver, mtp_mode, mtp_host,
        allocator_mode, allocator_driver, manager_mode, manager_driver, native_source, installed):
    sources = build(native_source, work)
    if sequence_mode is None:
        sequence_mode = "dao" if (project / ENGINE / PROGRAMS["sequence"][0]).is_file() else "source"
    if mtp_mode is None:
        mtp_mode = "dao" if (project / ENGINE / PROGRAMS["mtp"][0]).is_file() else "source"
    if allocator_mode is None:
        allocator_mode = "dao" if (native_source / ENGINE / PROGRAMS["block_allocator"][0]).is_file() else "source"
    if manager_mode is None:
        manager_mode = "dao" if (native_source / ENGINE / PROGRAMS["block_manager"][0]).is_file() else "source"
    modes = {"scheduler": mode, "sequence": sequence_mode, "mtp": mtp_mode,
             "block_allocator": allocator_mode, "block_manager": manager_mode}
    modes["process_output"] = "dao" if (native_source / ENGINE / "process_output.dao").is_file() else "source"
    overrides = {"process_output": None, "scheduler": driver, "sequence": sequence_driver, "block_allocator": allocator_driver, "block_manager": manager_driver}
    for role, path in overrides.items():
        env = f"DEEPINFER_DAO_{role.upper()}_DRIVER"
        if path is None:
            os.environ.pop(env, None)
        else:
            os.environ[env] = str(path.resolve())
    if mtp_host is None:
        os.environ.pop("DEEPINFER_DAO_MTP_HOST", None)
    else:
        os.environ["DEEPINFER_DAO_MTP_HOST"] = str(mtp_host.resolve())
    host_log = observe_host(work)
    # Each invocation records the actual driver and execs the unchanged furnace with the same descriptors.
    log = work/"starts"
    wrapper = work/"furnace-observer"
    python_root = installed or project
    params_path = python_root / "deepinfer/sampling_params.py"
    params_driver = params_path.with_name("_sampling_params_driver.dao")
    real = os.environ.get("DEEPINFER_DAO_FURNACE")
    if not real and ("dao" in modes.values() or params_driver.is_file()):
        raise RuntimeError("Set DEEPINFER_DAO_FURNACE to the platform's public furnace executable")
    furnace = str(Path(real).resolve()) if real else ""
    wrapper.write_text("#!/usr/bin/env python3\nimport os, sys\n"
                       + f"with open({str(log)!r}, 'a') as f: print(sys.argv[1], file=f)\n"
                       + f"os.execv({furnace!r}, [{furnace!r}, *sys.argv[1:]])\n")
    wrapper.chmod(0o755)
    os.environ["DEEPINFER_DAO_FURNACE"] = str(wrapper)
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    sys.path.insert(0, str(python_root))
    if installed is not None:
        if sys.platform == "darwin" and not hasattr(os, "sched_getaffinity"):
            os.sched_getaffinity = lambda pid: {0}
        top = importlib.import_module("deepinfer")
        if Path(top.__file__).resolve() != installed / "deepinfer/__init__.py":
            raise RuntimeError(f"Python imported the wrong installation: {top.__file__}")
    elif sys.platform == "darwin":
        # The upstream Linux initializer needs sched_getaffinity; use its own envs and SamplingParams.
        top = ModuleType("deepinfer")
        top.__path__ = [str(project/"deepinfer")]
        sys.modules["deepinfer"] = top
        top.envs = importlib.import_module("deepinfer.environ").envs
    else:
        top = importlib.import_module("deepinfer")
    top.__path__.insert(0, str(work))
    engine = importlib.import_module("deepinfer._C.engine")
    params = importlib.import_module("deepinfer.sampling_params")
    assert Path(params.__file__).resolve() == params_path
    assert hasattr(params, "_dao_invoke") == params_driver.is_file()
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
    def launches(role):
        lines = log.read_text().splitlines() if log.exists() else []
        return [Path(line).resolve() for line in lines if Path(line).name == PROGRAMS[role][0]]

    allocator_results, manager_results = {}, {}
    strategy_starts = {role: {} for role in ("block_allocator", "block_manager")}
    for strategy in ("freelist", "buddy"):
        before = {role: len(launches(role)) for role in strategy_starts}
        allocator_results[strategy], manager_results[strategy] = trajectory(engine, strategy)
        for role, counts in strategy_starts.items():
            counts[strategy] = len(launches(role)) - before[role]
            if bool(counts[strategy]) != (modes[role] == "dao"):
                raise RuntimeError(f"{strategy}: unexpected {role} starts {counts[strategy]}")
    prompt_checks = runpy.run_path(str(Path(__file__).with_name("check_process_output.py")))
    prompt = prompt_checks["observe"](engine)
    prompt["caller"] = prompt_checks["post_process"](engine, python_root)
    draft_results = sequence_trajectory(engine, project)
    mtp_results = mtp_trajectory(engine)
    distributed_check = Path(__file__).with_name("check_mtp_distributed.py")
    distributed = runpy.run_path(str(distributed_check))["run_distributed"](python_root, work)
    starts = Counter(Path(line).resolve() for line in log.read_text().splitlines()) if log.exists() else Counter()
    observed = {}
    driver_hashes = {}
    relative_host = ENGINE / "_mtp_host.py"
    configured = os.environ.get("DEEPINFER_DAO_MTP_HOST")
    expected_host = Path(configured).resolve() if configured else work / relative_host
    allowed_hosts = {mtp_host.resolve()} if mtp_host is not None else {project / relative_host, work / relative_host}
    if mtp_mode == "dao" and expected_host not in allowed_hosts:
        raise RuntimeError(f"MTP host configuration points outside the selected source or installation: {expected_host}")
    host_paths = [Path(line).resolve() for line in host_log.read_text().splitlines()] if host_log.exists() else []
    if bool(host_paths) != (mtp_mode == "dao") or any(path != expected_host for path in host_paths):
        raise RuntimeError(f"unexpected native MTP host(s): {host_paths}, mode={mtp_mode}, expected={expected_host}")
    host_hash = digest(expected_host) if host_paths else None
    if host_paths and host_hash != sources[str(ENGINE / "_mtp_host.py")]:
        raise RuntimeError("executed MTP host differs from checkout")
    overrides["mtp"] = expected_host.with_name("_mtp_driver.dao")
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
        if role == "block_allocator":
            unit = ENGINE / "block_allocator.cpp"
            if digest(work / unit) != sources[str(unit)]:
                raise RuntimeError(f"compiled {unit} differs from its source")
        header = ENGINE / ("mtp_varlen.hpp" if role == "mtp" else role + ".hpp")
        if digest(work / header) != sources[str(header)]:
            raise RuntimeError(f"compiled {header} differs from its source")
    actual_paths = {}
    for role in (*strategy_starts, "process_output"):
        paths = sorted(set(launches(role)))
        relative = ENGINE / PROGRAMS[role][0]
        allowed = ({overrides[role].resolve()} if overrides[role] is not None
                   else {work / relative, project / relative, native_source / relative})
        if installed is not None and overrides[role] is None:
            allowed = {installed / "deepinfer/_dao" / relative.name}
        if any(path not in allowed for path in paths):
            raise RuntimeError(f"{role} driver came from outside the selected build: {paths}")
        actual_paths[role] = list(map(str, paths))
    # Simulate the host closing its reply channel while determining the last chunk.
    for path in actual_paths["process_output"]:
        eof = subprocess.run([furnace, path], cwd=work, text=True, capture_output=True, timeout=30,
                             input='["update_prompt_logprobs",1,1,1]\n[0]\n[1]\n')
        if eof.returncode or eof.stderr or [json.loads(line) for line in eof.stdout.splitlines()] != [[1, 0], [2, 0], [4, 0]]:
            raise RuntimeError(f"prompt callback EOF: {eof!r}")
    params_starts = starts[params_driver]
    if bool(params_starts) != hasattr(params, "_dao_invoke"):
        raise RuntimeError(f"Unexpected SamplingParams launches for {params_path}: {params_starts}")
    runner_driver = python_root / "deepinfer/worker/_model_runner_driver.dao"
    runner_starts = starts[runner_driver.resolve()]
    if bool(runner_starts) != runner_driver.is_file():
        raise RuntimeError(f"Unexpected ModelRunner launches for {runner_driver}: {runner_starts}")
    if sum(starts.values()) != sum(observed.values()) + params_starts + runner_starts:
        raise RuntimeError(f"unexpected furnace entry point among {list(starts)}")
    if len(host_paths) != observed["mtp"]:
        raise RuntimeError(f"MTP hosts and furnace launches disagree: {len(host_paths)} and {observed['mtp']}")
    return {"runner_driver_starts": runner_starts,
            "prompt_trajectory": prompt, "process_output_driver_paths": actual_paths["process_output"],
            "sampling_params": {"module_sha256": digest(params_path), "driver_starts": params_starts,
                                "driver_sha256": digest(params_driver) if params_starts else None},
            "mtp_distributed": distributed, "mtp_mode": mtp_mode, "mtp_trajectory": mtp_results, "mtp_host_starts": len(host_paths),
            "mtp_host_sha256": host_hash, "mode":mode, "sequence_mode":sequence_mode, "torch":torch.__version__, "cases":cases,
            "allocator_starts_by_strategy": strategy_starts["block_allocator"], "allocator_driver_paths": actual_paths["block_allocator"],
            "manager_starts_by_strategy": strategy_starts["block_manager"], "manager_driver_paths": actual_paths["block_manager"],
            "manager_mode": manager_mode, "manager_trajectory": manager_results,
            "allocator_mode": allocator_mode, "allocator_trajectory": allocator_results,
            "sequence_cases":sequence_cases, "trajectory":allocator_results["freelist"]["requests"], "sequence_trajectory":draft_results,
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
    parser.add_argument("--expect-allocator", choices=("source", "dao"), help="expected block allocator implementation (default: detect)")
    parser.add_argument("--allocator-driver", type=Path, help="exercise the installed block allocator driver")
    parser.add_argument("--expect-manager", choices=("source", "dao"), help="expected block manager implementation (default: detect)")
    parser.add_argument("--manager-driver", type=Path, help="exercise the installed block manager driver")
    parser.add_argument("--installed", type=Path, help="import the relocated package with its own default driver paths")
    parser.add_argument("--native-source", type=Path, help="C++ and Dao source directory (default: --project)")
    parser.add_argument("--expect-mtp", choices=("source", "dao"), help="expected MTP implementation (default: detect from checkout)")
    parser.add_argument("--mtp-host", type=Path, help="exercise the installed _mtp_host.py and its adjacent Dao modules")
    parser.add_argument("--driver",type=Path,help="exercise the installed driver instead of source discovery")
    parser.add_argument("--report",type=Path,required=True)
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    with tempfile.TemporaryDirectory(prefix="deepinfer-scheduler-test-",dir="/tmp") as folder:
        report = run(args.project.resolve(),args.expect,Path(folder).resolve(),args.driver,
                     args.expect_sequence,args.sequence_driver,args.expect_mtp,args.mtp_host,
                     args.expect_allocator,args.allocator_driver,args.expect_manager,args.manager_driver,
                     (args.native_source or args.project).resolve(), args.installed.resolve() if args.installed else None)
    args.report.write_text(json.dumps(report,indent=2)+"\n")
