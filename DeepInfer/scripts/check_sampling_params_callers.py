"""Compare request admission through the selected SamplingParams and a native CPU scheduler."""
import argparse
import ast
from collections import Counter
from contextlib import ExitStack
import copy
import importlib
import itertools
import json
import logging
import os
from pathlib import Path
import random
import shutil
import sys
import tempfile
from types import MethodType, ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist

PARAMS = Path("deepinfer/sampling_params.py")
LLM = Path("deepinfer/entrypoints/llm.py")
ENGINE = Path("deepinfer/engine/llm_engine.py")
ENV = Path("deepinfer/environ.py")
ORIGINAL_SHA = {
    PARAMS: "aaed11220f7c724c25f372d27b4b42e95be8bcdc1f0ef3ff2fb58478758153f7",
    LLM: "8f198fa239efa9cba350602b3d568759a5f6b91e4c717ec61e500c15ed0df004",
    ENGINE: "3ce932c13858116eca7169bf4f4ef4dae573d3a82997f3e8c83d3591fc3c881c",
    ENV: "eac5345abee8bf52db44ebf0a239ec29343218ac7cfc434c3ee56d3a30780feb",
}


def methods(path, owner, names, namespace):
    tree = ast.parse(path.read_bytes())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == owner)
    chosen = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in chosen} == set(names)
    exec(compile("from __future__ import annotations\n" + ast.unparse(ast.Module(chosen, [])),
                 str(path), "exec"), namespace)
    return {name: namespace[name] for name in names}


def snapshot(params):
    fields = ("temperature", "top_p", "top_k", "max_tokens", "prompt_logprobs", "top_logprobs",
              "seq_seed", "eos_id", "ignore_eos", "golden_token_ids")
    return {name: getattr(params, name) for name in fields}


def drain(native, scheduler, responses):
    """Feed controlled token IDs at the model boundary and run the real scheduler to completion."""
    pool = native.SequenceMetadataPool()
    offsets = Counter()
    steps = []
    while scheduler.has_unfinished_seqs():
        assert len(steps) < 10, "native queue did not drain"
        rows, batch = scheduler.schedule(pool)
        feeds, metadata = [], []
        for row in rows:
            request = row.request_id
            feeds.append(responses[request][offsets[request]])
            offsets[request] += 1
            metadata.append({"request": request, "seq": row.seq_id, "q": row.seqlen_q, "k": row.seqlen_k,
                             "params": snapshot(row.sampling_params)})
        for seq in batch.finished_seqs:
            scheduler.free_seq(seq)
        tokens = torch.tensor(feeds, dtype=torch.int32)
        native.process_MTPInfo(batch, False, torch.empty((len(rows), 0), dtype=torch.int32), None)
        _, counts = scheduler.process_outputs(batch, tokens[:0], tokens, None)
        steps.append({"rows": metadata, "prefill": batch.prompt_run, "fed": feeds,
                      "returned": counts.tolist(), "finished": [s.request_id for s in batch.finished_seqs]})
        pool.release(rows)
    assert scheduler.get_num_free_gpu_blocks() == 15 and scheduler.get_num_unfinished_seqs() == 0
    return steps


def run_requests(root, native, group, params, draws):
    clock = SimpleNamespace(perf_counter=lambda: 5.0)
    timer = SimpleNamespace(record=lambda label: lambda func: func)
    engine_methods = methods(root / ENGINE, "LLMEngine", ("add_request",), {
        "SamplingParams": params, "Sequence": native.Sequence, "SequenceStatus": native.SequenceStatus,
        "time": clock, "logger": logging.getLogger("sampling-params-verification"), "copy": copy.copy,
        "cpu_timer": timer,
    })
    llm_methods = methods(root / LLM, "LLM", ("generate", "_add_request"), {
        "SamplingParams": params, "np": np, "copy": copy,
    })
    config = SimpleNamespace(max_model_len=64, runtime_max_model_len=80, max_num_batched_tokens=8,
                             max_num_seqs=4, stop_preempted_request=False, chunked_prefill=True,
                             engine_type=0, prefill_attempt_interval=1, prefill_any_attempt_interval=1,
                             mtp_dp_sync_algorithm="disable")

    def new_engine():
        scheduler = native.Scheduler(4, native.BlockManager(16, "freelist"), None, 2, group, config,
                                     0, 0, 128, None, [], 1, 128, False)
        engine = SimpleNamespace(eos_id=2, yoco_prefill_truncation_mode="off",
                                 multi_modal_processor=None, seq_counter=itertools.count(1),
                                 model_config=SimpleNamespace(get_vocab_size=lambda: 64, use_compressed_tokenizer=False),
                                 cache_config=SimpleNamespace(block_size=4), scheduler=scheduler)
        engine.add_request = MethodType(engine_methods["add_request"], engine)
        return engine

    engine = new_engine()
    def add(key, options, ids=(8, 9), *, enqueue=True):
        return engine.add_request("client", key, options, np.asarray(ids, dtype=np.int32), enqueue=enqueue)

    failures = {}
    for name, options, ids, expected in (
        ("bad_top_k", {"temperature": 0, "top_k": 0}, [8], ValueError),
        ("bad_seed", {"top_k": 0, "seq_seed": "5"}, [8], TypeError),
        ("empty_tokens", None, [], ValueError),
    ):
        previous = len(draws)
        try:
            add(name, options, ids)
        except expected as exc:
            failures[name] = [type(exc).__name__, str(exc), len(draws) - previous]
        else:
            raise AssertionError(name)
        assert engine.scheduler.get_num_unfinished_seqs() == 0
    assert failures["bad_top_k"][2] == 1 and "top_k" in failures["bad_top_k"][1]
    assert failures["bad_seed"][2] == 0 and failures["empty_tokens"][2] == 1
    assert add("outside_vocab", {"seq_seed": 0}, [64]) is None
    assert engine.scheduler.get_num_unfinished_seqs() == 0

    engine.yoco_prefill_truncation_mode = "compact"
    shared = params(temperature=1e-5, top_p=0.5, top_k=8, seq_seed=0, prompt_logprobs=True, golden_token_ids=[11, 13])
    held = add("held", shared, enqueue=False)
    held_info = snapshot(held.sampling_params)
    assert held.sampling_params is not shared and held.sampling_params.golden_token_ids is shared.golden_token_ids
    assert not shared.prompt_logprobs and shared.eos_id == 2 and held_info["top_k"] == 8
    assert engine.scheduler.get_num_unfinished_seqs() == 0

    engine.yoco_prefill_truncation_mode = "off"
    greedy = add("greedy", {"temperature": 0, "top_k": None, "max_tokens": 0, "seq_seed": -1})
    default = add("default", None)
    assert [held.seq_id, greedy.seq_id, default.seq_id] == [2, 3, 4]
    greedy_fields = snapshot(greedy.sampling_params)
    assert greedy_fields["seq_seed"] == 2**64 - 1 and greedy_fields["max_tokens"] == 1
    assert greedy_fields["temperature"] == 1e-5 and greedy_fields["top_k"] == -1
    assert default.sampling_params.seq_seed == draws[-1]
    assert engine.scheduler.get_num_unfinished_seqs() == 2
    steps = drain(native, engine.scheduler, {"greedy": [51], "default": [61, 2]})
    statuses = {seq.request_id: seq.status.name for seq in (greedy, default)}
    assert statuses == {"greedy": "FINISHED_LENGTH_CAPPED", "default": "FINISHED_STOPPED"}
    assert greedy.data.get_token_ids()[2:] == [51] and default.data.get_token_ids()[2:] == [61, 2]

    generated = {}
    for mode in ("default", "shared"):
        engine = new_engine()
        engine.yoco_prefill_truncation_mode = "compact"
        instance = SimpleNamespace(llm_engine=engine, request_counter=itertools.count())
        instance._add_request = MethodType(llm_methods["_add_request"], instance)
        # LLM.generate's ordinary admission calls run unmodified. Supply the CPU scheduler instead of a model worker.
        instance._run_engine = lambda use_tqdm: drain(native, engine.scheduler, {"0": [2], "1": [2]})
        p = None if mode == "default" else params(seq_seed=0, prompt_logprobs=True)
        before = len(draws)
        batch = llm_methods["generate"](instance, sampling_params=p, prompt_token_ids=[[8], [9, 10]], use_tqdm=False)
        admitted = [row for step in batch for row in step["rows"]]
        assert [row["request"] for row in admitted] == ["0", "1"]
        expected_seed = draws[-1] if mode == "default" else 0
        assert all(row["params"]["seq_seed"] == expected_seed for row in admitted)
        assert all(not row["params"]["prompt_logprobs"] and row["params"]["eos_id"] == 2 for row in admitted)
        assert len(draws) - before == int(mode == "default")
        if p is not None:
            assert p.prompt_logprobs is True and p.eos_id == 0
        generated[mode] = {"batch": batch, "random_draws": len(draws) - before,
                           "caller_params": None if p is None else snapshot(p)}
    return {"engine_failures": failures, "vocabulary_drop_before_next_seq": held.seq_id, "held": held_info,
            "greedy_repr": repr(greedy.sampling_params), "native_steps": steps, "native_statuses": statuses,
            "generate": generated, "random_draws": draws}


def observe(root, original, native_dir, work, furnace):
    from check_attention import launcher
    work.mkdir()
    wrapper, log = launcher(work, furnace)
    calls, draws = Counter(), []
    generator = random.Random(707)
    def draw(n):
        assert n == 64
        draws.append(generator.getrandbits(n))
        return draws[-1]

    # Keep the bound C++ extension across the two selections. Resolve fresh Python modules from each tree.
    for key in tuple(sys.modules):
        if key.startswith("deepinfer.") and not key.startswith("deepinfer._C"):
            del sys.modules[key]
    top = ModuleType("deepinfer")
    top.__path__ = [str(native_dir), str(root / "deepinfer")]
    sys.modules["deepinfer"] = top
    top.envs = importlib.import_module("deepinfer.environ").envs
    native = importlib.import_module("deepinfer._C.engine")
    with ExitStack() as stack:
        stack.enter_context(patch.dict(os.environ, DEEPINFER_DAO_FURNACE=str(wrapper),
                                       DEEPINFER_USE_NEXTN_DECODE="0", DEEPINFER_MAX_TOP_LOGPROBS="8"))
        module = importlib.import_module("deepinfer.sampling_params")
        path = Path(module.__file__).resolve()
        assert path == root / PARAMS
        driver = root / "deepinfer/_sampling_params_driver.dao"
        if root != original:
            host = sys.modules["deepinfer._sampling_params_runtime"]
            assert module._dao_invoke is host.invoke and Path(host.__file__).resolve() == driver.with_name("_sampling_params_runtime.py")
            assert Path(host._host._DRIVER).resolve() == driver and path.with_suffix(".dao").is_file()
            stack.callback(host._host._close_sessions)
            def counted(namespace, name, arguments):
                calls[name] += 1
                return host.invoke(namespace, name, arguments)
            stack.enter_context(patch.object(module, "_dao_invoke", counted))
        stack.enter_context(patch.object(random, "getrandbits", draw))
        group = dist.distributed_c10d._get_default_group()
        data = run_requests(root, native, group, module.SamplingParams, draws)
    starts = [json.loads(line)[0] for line in log.read_text().splitlines()] if log.exists() else []
    if root == original:
        assert not starts and not calls and not hasattr(module, "_dao_invoke")
    else:
        assert starts and all(args == [str(driver)] for args in starts)
        assert set(calls) == {"SamplingParams.__init__", "SamplingParams._make_seed",
                              "SamplingParams._verify_args", "SamplingParams.__repr__"}
    return data, {"module_path": str(path), "dao_calls": calls, "driver_starts": len(starts),
                  "driver_path": str(driver) if starts else None}


def check(project, original, work, native_dir=None):
    from check_attention import digest, sha
    from check_scheduler import build
    for name, fingerprint in ORIGINAL_SHA.items():
        assert sha(original / name) == fingerprint
        if name != PARAMS:
            assert sha(project / name) == fingerprint
    furnace = shutil.which(os.environ.get("DEEPINFER_DAO_FURNACE", ""))
    if not furnace:
        raise ValueError("Set DEEPINFER_DAO_FURNACE to the published furnace")
    if native_dir is None:
        native_dir = work / "native"
        build(original, native_dir)
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        baseline, base_calls = observe(original, original, native_dir, work/"sealed", Path(furnace))
        actual, calls = observe(project, original, native_dir, work/"delivered", Path(furnace))
    finally:
        dist.destroy_process_group()
    assert baseline == actual
    products = [PARAMS, PARAMS.with_suffix(".dao"), Path("deepinfer/_sampling_params_runtime.py"),
                Path("deepinfer/_sampling_params_driver.dao")]
    return {"verification_ok":True, "observations": actual, "observations_sha256":digest(actual),
            "execution":{"sealed":base_calls, "delivered":calls},
            "source_sha256":{str(k):v for k,v in ORIGINAL_SHA.items()},
            "runtime_sha256":{str(path):sha(project/path) for path in products},
            "furnace_sha256":sha(Path(furnace)), "python":sys.version.split()[0], "torch":str(torch.__version__)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", required=True, type=Path)
    p.add_argument("--original", required=True, type=Path)
    p.add_argument("--report", required=True, type=Path)
    p.add_argument("--checks", type=Path, default=Path(__file__).resolve().parent)
    args = p.parse_args()
    sys.path.insert(0, str(args.checks.resolve()))
    with tempfile.TemporaryDirectory(prefix="sampling-params-callers-", dir="/tmp") as folder:
        result = check(args.project.resolve(), args.original.resolve(), Path(folder))
    args.report.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
