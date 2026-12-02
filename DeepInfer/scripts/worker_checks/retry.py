"""当前步采样失败后，再从 Worker.flush_inflight_reqs 观察旧状态和延后回收队列。"""
import ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch


def caller_method(api, path, cls, name):
    tree = ast.parse(path.read_bytes())
    owner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
    fn = next(n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == name)
    future = ast.parse("from __future__ import annotations").body[0]
    namespace = dict(np=np, torch=torch, cpu_timer=api.cpu_timer, cuda_timer=api.cuda_timer,
                     envs=api.envs, EngineType=api.EngineType)
    exec(compile(ast.Module([future, fn], []), str(path), "exec"), namespace)
    return namespace[name]


def run(api):
    events = []
    seq = SimpleNamespace(request_id="old", seqlen_q=1)
    sched = SimpleNamespace(prompt_run=False, num_batched_tokens=1)
    engine_file = api._worker_root / "deepinfer/engine/llm_engine.py"
    deferred = SimpleNamespace(sequence_metadata_to_release=[])
    deferred.collect_sequence_metadata = MethodType(
        caller_method(api, engine_file, "DeferredRelease", "collect_sequence_metadata"), deferred)
    def process(output, scheduler):
        assert scheduler is sched
        events.append("process-old-output")
        return np.array([47], dtype=np.uint64), lambda: None
    engine = SimpleNamespace(_process_model_outputs=process, post_process_model_outputs=lambda: None,
                             engine_type=api.EngineType.NORMAL, deferred_release=deferred)
    post = MethodType(caller_method(api, engine_file, "LLMEngine", "post_process"), engine)
    class Event:
        def __init__(self, **kwargs):
            self.recorded = False
        def record(self):
            self.recorded = True
        def synchronize(self):
            assert self.recorded
            events.append("sync-old")
    class Runner:
        is_driver_worker = True
        post_process = caller_method(api, api._sealed_root / "deepinfer/worker/model_runner.py", "ModelRunner", "post_process")
        def execute_main_model(self, *args, **kwargs):
            return SimpleNamespace(graph_size=0, input_metadata=None, model_output=object())
        def execute_sample(self, seqs, *args, **kw):
            if seqs[0] is seq:
                return api._sequence.SamplerOutput(post_funcs=[lambda: events.append("old-post-func")])
            raise RuntimeError("injected current-step sampling failure")
    owner = api.Worker.__new__(api.Worker)
    owner.is_driver_worker, owner.prev_step_state, owner.nextn = True, None, 0
    owner.model_runner, owner.gpu_cache = Runner(), None
    owner.step, owner.gc_interval_step = 0, 100
    owner.engine_callbacks = api.EngineCallbacks(post, lambda outputs: None)
    with patch.object(api.envs, "DEEPINFER_ZERO_OVERHEAD_SCHEDULING", True), \
            patch.object(torch.cuda, "Event", Event):
        assert not len(owner.execute_model_step(False, False, [seq], sched))
        prev = owner.prev_step_state
        assert not events and prev.seq_metadata_list[0] is seq
        try:
            owner.execute_model_step(True, False, [SimpleNamespace(request_id="current", seqlen_q=1)], sched)
        except RuntimeError as error:
            assert error.args == ("injected current-step sampling failure",)
        else:
            raise AssertionError("expected current step to fail")
        assert owner.prev_step_state is prev and deferred.sequence_metadata_to_release == [seq]
        first = events.copy()
        result = owner.flush_inflight_reqs()
        assert owner.prev_step_state is None and result.tolist() == [47]
        assert len(deferred.sequence_metadata_to_release) == 2 and all(it is seq for it in deferred.sequence_metadata_to_release)
        assert not len(owner.flush_inflight_reqs())
    assert events == ["sync-old", "old-post-func", "process-old-output", "sync-old", "process-old-output"]
    return {"input": {"ZOS": True, "old": "decode", "current": "prompt", "injected": "execute_sample"},
            "old_state_retained_after_error": True, "before_flush": first, "after_flush": events,
            "old_model_post_func_calls": 1, "engine_process_calls": 2, "identical_objects_queued": 2,
            "flush_outputs": [47], "second_flush_outputs": []}
