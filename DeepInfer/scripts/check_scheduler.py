"""Build the checkout's scheduler bindings on CPU and run its prefill/overlap regression tests."""
import argparse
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
ENGINE = Path("csrc/engine")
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
    driver = project / ENGINE / "_scheduler_driver.dao"
    if driver.is_file():
        for name in ("_scheduler_driver.dao", "_scheduler_native.dao", "scheduler.dao"):
            sources[str(ENGINE/name)] = digest(project / ENGINE / name)
            shutil.copyfile(project / ENGINE / name, work / ENGINE / name)

    cpp = work / "bindings.cpp"
    cpp.write_text('#include <numeric>\n#include <unordered_map>\n'
                   + "".join(f'#include "csrc/engine/{name}"\n' for name in UNITS)
                   + 'PYBIND11_MODULE(_C, m) { auto engine = m.def_submodule("engine");\n'
                     'deepinfer::engine::pybind_engine_sequence(engine);\n'
                     'deepinfer::engine::pybind_engine_scheduler(engine); }\n')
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


def run(project, mode, work, driver):
    sources = build(project, work)
    if driver is not None:
        os.environ["DEEPINFER_DAO_SCHEDULER_DRIVER"] = str(driver.resolve())
    else:
        os.environ.pop("DEEPINFER_DAO_SCHEDULER_DRIVER", None)
    # Each invocation records the actual driver and execs the unchanged furnace with the same descriptors.
    log = work/"starts"
    wrapper = work/"furnace-observer"
    real = os.environ.get("DEEPINFER_DAO_FURNACE")
    if mode == "dao" and not real:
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
    test = work/Path(TEST).name
    shutil.copyfile(project/TEST, test)
    cases = {}
    class Recorder:
        def pytest_runtest_logreport(self, report):
            if report.when == "call":
                cases[report.nodeid.rsplit("::",1)[-1]] = report.outcome
    os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    code = pytest.main(["-q", "-p", "no:cacheprovider", "--rootdir", str(work),str(test)], plugins=[Recorder()])
    if code or len(cases) != 6 or set(cases.values()) != {"passed"}:
        raise RuntimeError(f"scheduler regression failed: pytest={code}, cases={cases}")
    requests = trajectory(engine)
    starts = log.read_text().splitlines() if log.exists() else []
    if bool(starts) != (mode == "dao"):
        raise RuntimeError(f"expected {mode} scheduler; observed {len(starts)} furnace starts")
    if starts:
        for path in set(starts):
            driver_path = Path(path)
            if driver is not None and driver_path.resolve() != driver.resolve():
                raise RuntimeError(f"expected installed driver {driver}, observed {path}")
            if driver_path.name != "_scheduler_driver.dao":
                raise RuntimeError(f"unexpected furnace entry point: {path}")
            for name in ("_scheduler_driver.dao","_scheduler_native.dao","scheduler.dao"):
                if digest(driver_path.parent/name) != sources[str(ENGINE/name)]:
                    raise RuntimeError(f"unexpected scheduler module: {driver_path.parent/name}")
    if digest(work/ENGINE/"scheduler.hpp") != sources[str(ENGINE/"scheduler.hpp")]:
        raise RuntimeError("compiled header differs from its source")
    return {"mode":mode,"torch":torch.__version__,"cases":cases,"trajectory":requests,"sources_sha256":sources,
            "test_sha256":digest(test),"furnace_starts":len(starts),
            "furnace_sha256":digest(Path(furnace)) if starts else None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project",type=Path,required=True,help="DeepInfer source directory")
    parser.add_argument("--expect",choices=("source","dao"),required=True)
    parser.add_argument("--driver",type=Path,help="exercise the installed driver instead of source discovery")
    parser.add_argument("--report",type=Path,required=True)
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    with tempfile.TemporaryDirectory(prefix="deepinfer-scheduler-test-",dir="/tmp") as folder:
        report = run(args.project.resolve(),args.expect,Path(folder).resolve(),args.driver)
    args.report.write_text(json.dumps(report,indent=2)+"\n")
