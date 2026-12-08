"""Run the real engine postprocessing, offline consumer and deferred pool release on CPU."""
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from worker_checks.engine import Event, Timer, definitions

ENGINE = "deepinfer/engine/llm_engine.py"
ENGINE_TYPE = "deepinfer/engine/engine_type.py"
OFFLINE = "deepinfer/entrypoints/llm.py"
SAMPLER_OUTPUT = "deepinfer/sequence.py"
STATS = "deepinfer/engine/stats_logger.py"
SCHEDULER = "csrc/engine/scheduler.hpp"
SCHEDULER_UTILS = "csrc/engine/utils.hpp"

CALLER_SCHEDULER_BINDING = r"""
    py::class_<OutputCallerScheduler>(engine, "OutputCallerScheduler", py::module_local())
        .def(py::init<int, int>())
        .def("process_outputs", &OutputCallerScheduler::process_outputs)
        .def_readonly("free_mtp_info_slots", &OutputCallerScheduler::free_mtp_info_slots);
"""

FIELDS = (
    "request_id", "prompt_len", "token_id", "finish_reason", "finished", "max_num_batched_tokens",
    "token_logprobs", "nextn_logprobs", "sum_smaller_probs", "top_logprobs", "top_token_ids",
    "prompt_logprobs", "num_output_tokens", "draft_tok", "accept_tok", "confidence_score",
)
FLOAT_FIELDS = {"token_logprobs", "nextn_logprobs", "sum_smaller_probs", "top_logprobs", "prompt_logprobs",
                "confidence_score"}


SOURCE_SIGNATURE = "e852e3b79569c4dc8a08d77ad0f02058df90f560525f3c3f1d9a50feac2edc20"


def sources():
    return [ENGINE, ENGINE_TYPE, OFFLINE, SAMPLER_OUTPUT, STATS, SCHEDULER, SCHEDULER_UTILS]


def caller_scheduler_fragment(original):
    from worker_checks.native import between

    scheduler = (original / SCHEDULER).read_text()
    utils = (original / SCHEDULER_UTILS).read_text()
    # Execute the sealed function bodies, feeding a single CPU rank's fixture state.
    # The real Scheduler's unrelated queueing, networking, and allocation setup are omitted.
    formatting = between(utils, "#define SPRINT_VARS", "inline int get_nextn_from_env")
    release = between(scheduler, "    void release_mtp_info_slot", "    int64_t get_num_used_mtp_info_slots")
    mapping = between(scheduler, "    int map_engram(int token_id)", "    /// block_table")
    process = between(scheduler, "    py::tuple process_outputs(", "    void set_schedulable")
    return f"""
{formatting}
struct OutputCallerScheduler {{
    int nextn;
    int eos_token_id;
    int max_num_seqs = 16;
    int max_model_len = 256;
    EngineType engine_type = EngineType::NORMAL;
    int64_t _prefill_inflight_step_id = 0;
    std::deque<SequencePtr> _prefill_inflight, running, waiting;
    std::vector<int> free_mtp_info_slots, engram_lookup_table;
    OutputCallerScheduler(int width, int eos) : nextn(width), eos_token_id(eos) {{}}
    static double get_timestamp_ms() {{ return 1024.0; }}
{release}
{mapping}
{process}
}};
#undef SPRINT_VARS
"""


def _load(project, relative, name):
    spec = importlib.util.spec_from_file_location(name, project / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    assert Path(module.__file__).resolve() == (project / relative).resolve()
    return module


def _float32(value):
    return struct.pack(">f", value).hex()


def _encode(key, value):
    if key not in FLOAT_FIELDS or value is None:
        return value
    if isinstance(value, list):
        return [_float32(v) for v in value]
    return _float32(value)


def _record(output):
    return {name: _encode(name, getattr(output, name)) for name in FIELDS}


def _raw(lib, pointer):
    return {name: _encode(name, getattr(lib.RequestOutput, "get_" + name)(pointer))
            for name in FIELDS if name != "max_num_batched_tokens"}


def _configure(lib, n, prompt, *, slot=0, topk=0, initial_draft=(), current_confidence=(), max_tokens=64,
               status=1, cache=None, outputs=()):
    params = SimpleNamespace(temperature=1., top_p=1., top_k=1, seq_seed=7, top_logprobs=topk, prompt_logprobs=False,
                             first_n_token_no_eos=0, eos_id=21, ignore_eos=False, max_tokens=max_tokens)
    seq = lib.make_sequence(n, list(prompt), slot, params, None, list(initial_draft),
                            len(prompt) - 1 if cache is None else cache)
    lib.configure_output(seq, status, topk, [], list(outputs), current_confidence=list(current_confidence))
    lib.set_pending(seq, False)
    return seq


def _decoding(lib, sequence, torch, first_draft):
    a = _configure(lib, 202, [3, 4], slot=1, topk=2, initial_draft=[41, 42], current_confidence=[.5, .25])
    b = _configure(lib, 101, [7, 8], slot=2, topk=1, initial_draft=[43, 44],
                   current_confidence=[.75, .125], max_tokens=1)
    ignored = _configure(lib, 303, [9, 10], status=6, cache=0)
    scheduled = lib.schedule_outputs([a, b], ignored=[ignored], qs=[3, 2])
    f32 = torch.float32
    i32 = torch.int32
    out = sequence.SamplerOutput()
    out.sampled_token = sequence.SampledInfo(
        token_ids=torch.tensor([91, 81], dtype=i32),
        token_logprobs=torch.tensor([-0., -.5], dtype=f32),
        topk_tokens=sequence.DeepInferTopkInfo(
            topk=2, logps=torch.tensor([[-0., -100.], [-float("inf"), -.75]], dtype=f32),
            tokens=torch.tensor([[91, 92], [81, 82]], dtype=i32)),
        sum_smaller_probs=torch.tensor([0.25, 0.5], dtype=f32),
    )
    out.verified_tokens = sequence.SampledInfo(
        is_verified_token=True,
        token_ids=torch.tensor([first_draft, 22, -1, -1, -1], dtype=i32),
        token_logprobs=torch.tensor([-float("inf"), -.125, -9., -8., -7.], dtype=f32),
        topk_tokens=sequence.DeepInferTopkInfo(
            topk=2, logps=torch.tensor([[-1., -float("inf")], [-.5, -.75], [0., 0.], [0., 0.], [0., 0.]],
                                      dtype=f32),
            tokens=torch.tensor([[first_draft, 62], [22, 64], [0, 0], [0, 0], [0, 0]], dtype=i32)),
        sum_smaller_probs=torch.tensor([.0625, .125, .25, .5, .75], dtype=f32),
    )
    out.accepted_token_last_logprobs = torch.tensor([-10000., -.75, -.25, 0., 0.], dtype=f32)
    out.first_token_positions = torch.tensor([0, 3], dtype=i32)
    out.predict_tokens = sequence.MTPPredictInfo(
        token_ids=torch.tensor([[61, 62], [63, 64]], dtype=i32),
        confidence_rates=torch.tensor([[.875, .75], [.3125, .625]], dtype=f32),
    )
    return scheduled, (a, b, ignored), out


def _prompt(lib, sequence, torch):
    seq = _configure(lib, 404, [2, 3, 4], topk=0, max_tokens=1, cache=0)
    # Completion stats include a prior request whose tokens have already been committed.
    previous = _configure(lib, 405, [13, 14], status=4, outputs=[31, 32, 33], cache=0)
    scheduled = lib.schedule_outputs([seq], prompt=True, qs=[3], finished=[previous])
    out = sequence.SamplerOutput()
    out.sampled_token = sequence.SampledInfo(
        token_ids=torch.tensor([71], dtype=torch.int32), token_logprobs=torch.tensor([-3.], dtype=torch.float32))
    out.prompt_logprobs = [[-float("inf"), -.25]]
    return scheduled, (seq,), out


def _observe(lib, project, sequence, engine_types, first_draft):
    import numpy as np
    import torch

    envs = SimpleNamespace(DEEPINFER_USE_NEXTN_DECODE=2)
    ns = dict(torch=torch, np=np, defaultdict=defaultdict, cpu_timer=Timer(), envs=envs, dataclass=dataclass,
              EngineType=engine_types.EngineType, SamplerOutput=sequence.SamplerOutput, RequestOutput=lib.RequestOutput,
              get_finished_seqs_info=lib.get_finished_seqs_info, process_MTPInfo=lib.process_MTPInfo,
              time=SimpleNamespace(perf_counter=lambda: 3.25), build_request_outputs=lib.build_request_outputs,
              free_deferred_pool_handles=lambda: None)
    definitions(project, STATS, None, ["StepStats"], ns)
    definitions(project, ENGINE, None, ["DeferredRelease"], ns)
    definitions(project, ENGINE, "LLMEngine", ["_process_model_outputs"], ns)
    definitions(project, OFFLINE, "LLM", ["_run_engine"], ns)
    assert Path(ns["_process_model_outputs"].__wrapped__.__code__.co_filename).resolve() == project / ENGINE

    class Engine:
        _process_model_outputs = ns["_process_model_outputs"]
        engine_type = engine_types.EngineType.NORMAL
        scheduler_config = SimpleNamespace(max_num_batched_tokens=80)
        multi_modal_processor = None
        log_stats = True

        def __init__(self):
            self.stats, self.raw_rows, self.handles, self.states = [], [], [], []
            self.scheduler = lib.OutputCallerScheduler(2, 21)
            self.num_finished_completion = 0
            self.finished_payload = []
            self.generate_step = 0
            self.stats_logger = SimpleNamespace(log_step=self.stats.append)
            self.request_output_pool = lib.RequestOutputPool()
            with patch.object(torch.cuda, "Event", Event):
                self.deferred = ns["DeferredRelease"](None, self.request_output_pool, None, None)

        def get_nextn_pad_token_ids(self):
            return torch.empty(0, dtype=torch.int32)

        def has_unfinished_requests(self):
            return self.generate_step < 2

        def step(self):
            self.generate_step += 1
            if self.generate_step == 1:
                case = _decoding(lib, sequence, torch, first_draft)
            else:
                envs.DEEPINFER_USE_NEXTN_DECODE = 0
                case = _prompt(lib, sequence, torch)
            return self.consume(*case)

        def flush_inflight_reqs(self):
            return self.consume(lib.schedule_outputs([]), (), None)

        def consume(self, scheduler_outputs, seqs, sample):
            self.deferred.release()
            handles, log_stats = self._process_model_outputs(sample, scheduler_outputs)
            assert handles.dtype == np.dtype("uint64") and handles.ndim == 1
            before = len(self.stats)
            log_stats()
            assert len(self.stats) == before + 1
            self.raw_rows.append([_raw(lib, int(handle)) for handle in handles])
            self.handles.append(handles.tolist())
            self.states.append([lib.output_state(seq) for seq in seqs])
            self.deferred.collect_request_outputs(handles)
            return handles

    # Each run has a fresh real RequestOutputPool and actual Offline clone consumer.
    engine = Engine()
    offline = SimpleNamespace(llm_engine=engine, decode_sequence=False)
    decoded = ns["_run_engine"](offline, use_tqdm=False)
    by_id = {group[0].request_id: [_record(output) for output in group] for group in decoded}
    assert list(by_id) == ["101", "202", "303", "404"]
    assert [[row["token_id"] for row in step] for step in engine.raw_rows] == (
        [[20, 22, 91, 81, 10], [71], []] if first_draft == 20 else [[21, 81, 10], [71], []]
    )
    assert len(engine.handles[1]) == 1 and engine.handles[1][0] == engine.handles[0][-1]
    assert not len(engine.deferred.request_outputs_to_release)
    # The by-id clones are inspected after the pool has reallocated and released their original slots.
    assert [row["token_id"] for row in by_id["202"]] == ([20, 22, 91] if first_draft == 20 else [21])
    for step in engine.raw_rows:
        for raw in step:
            records = [value for value in by_id[raw["request_id"]] if value["token_id"] == raw["token_id"]]
            assert len(records) == 1 and records[0] == raw | {"max_num_batched_tokens": 80}
    final = by_id["202"][-1]
    assert final["finish_reason"] == ("" if first_draft == 20 else "stop")
    assert final["finished"] is (first_draft == 21)
    assert final["draft_tok"] == final["accept_tok"] == 3
    assert final["confidence_score"] == [_float32(.5), _float32(.25)]
    assert by_id["101"][0]["finish_reason"] == "length"
    assert by_id["303"][0]["finish_reason"] == "prompt_length_exceeded"
    assert by_id["404"][0]["prompt_logprobs"] == [_float32(-9999.), _float32(-.25)]
    assert engine.finished_payload == [(3.25, (1, 3, 2, 9), 2)]
    assert engine.num_finished_completion == 1
    stats = [{"is_prompt": s.prompt_run, "batch": s.num_batched_tokens, "requests": s.num_seqs,
              "first_token_latency_rows": len(s.first_token_latencies)} for s in engine.stats]
    assert stats == [
        {"is_prompt": False, "batch": 5, "requests": 2, "first_token_latency_rows": 1 + int(first_draft == 21)},
        {"is_prompt": True, "batch": 3, "requests": 1, "first_token_latency_rows": 1},
        {"is_prompt": False, "batch": 0, "requests": 0, "first_token_latency_rows": 0},
    ]
    return {"raw_rows": engine.raw_rows, "cloned_requests": by_id, "deferred_slot_reused": True,
            "native_sequence_states": engine.states, "native_slots_released": engine.scheduler.free_mtp_info_slots,
            "finished_payload": engine.finished_payload, "step_stats": stats}


def observe_callers(lib, original, project):
    original, project = Path(original).resolve(), Path(project).resolve()
    source_hashes = {name: hashlib.sha256((original / name).read_bytes()).hexdigest() for name in sources()}
    signature = hashlib.sha256(json.dumps(source_hashes, sort_keys=True).encode()).hexdigest()
    assert signature == SOURCE_SIGNATURE, "sealed caller sources changed"
    engine = ModuleType("deepinfer._C.engine")
    for name in ("Sequence", "SequenceMetadata"):
        setattr(engine, name, getattr(lib, name))
    # These three re-exports are not used by the selected real SamplerOutput implementation.
    engine.SequenceData = engine.SequenceStatus = None
    engine.PLACEHOLDER_REQUEST_ID = "placeholder"
    with patch.dict(sys.modules, {engine.__name__: engine}):
        sequence = _load(project, SAMPLER_OUTPUT, "_request_outputs_sequence")
        engine_type = _load(project, ENGINE_TYPE, "_request_outputs_engine_type")
        results = {name: _observe(lib, project, sequence, engine_type, draft)
                   for name, draft in (("continue_first_request", 20), ("stop_on_first_draft", 21))}
    for key in ("101", "303", "404"):
        assert results["continue_first_request"]["cloned_requests"][key] == results["stop_on_first_draft"]["cloned_requests"][key]
    return results
