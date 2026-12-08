"""Compare the native RequestOutput builder, pool and Python callers with the sealed CPU source."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile

SCRIPT = Path(__file__).resolve()
ENGINE = Path("csrc/engine")
SOURCE = ENGINE / "outputs.hpp"
TRANSPORT = ENGINE / "_sequence_transport.hpp"
SOURCE_SHA = "9ef2f5a37dd07b03fe7fac7f92cbbf1dfc056ff4a0c0fbb9b7a384149f71bf6f"
DRIVER = "_outputs_driver.dao"
PROGRAM = "outputs.dao"
CALLER_SCRIPT = SCRIPT.with_name("check_request_outputs_callers.py")

CPP_BINDINGS = """
    engine.def("schedule_outputs", [](std::vector<SequencePtr> seqs, std::vector<SequencePtr> ignored, bool prompt,
                                       std::optional<std::vector<int>> qs, std::vector<SequencePtr> finished) {
        static const std::vector<int> no_copies;
        std::vector<int> q = qs.value_or(std::vector<int>(seqs.size(), 1));
        int total_q = std::accumulate(q.begin(), q.end(), 0);
        return std::make_unique<SchedulerOutputs>(std::move(seqs), prompt, total_q, std::move(finished),
            std::move(ignored), std::move(q), 0, no_copies, no_copies, no_copies);
    }, py::arg("seqs"), py::arg("ignored")=std::vector<SequencePtr>{}, py::arg("prompt")=false,
       py::arg("qs")=py::none(), py::arg("finished")=std::vector<SequencePtr>{});
    engine.def("configure_output", [](Sequence &seq, int status, int topk, std::vector<float> confidence,
                                       const std::vector<int> &output_ids, std::optional<std::string> request_id,
                                       std::vector<float> current_confidence) {
        seq.schedule.status = static_cast<SequenceStatus>(status);
        seq.generation.sampling.top_logprobs = topk;
        seq.mtp.prev_confidence_raw = std::move(confidence);
        seq.mtp.confidence_raw = std::move(current_confidence);
        for (int id : output_ids) seq.append_token_id(id);
        if (request_id) seq.request.request_id = *request_id;
    }, py::arg("seq"), py::arg("status"), py::arg("topk"), py::arg("confidence"), py::arg("output_ids"),
       py::arg("request_id")=py::none(), py::arg("current_confidence")=std::vector<float>{});
    engine.def("output_state", [](const Sequence &seq) {
        return py::make_tuple(seq.get_prompt_len(), seq.get_output_len(), static_cast<int>(seq.schedule.status),
                              seq.mtp.confidence_raw, seq.mtp.prev_confidence_raw, seq.mtp.draft_tokens, seq.mtp.process_cnt);
    });
    engine.def("output_capacity", []() { return RequestOutputPool::max_size; });
    engine.def("output_prompt_state", [](SchedulerOutputs &schedule, const torch::Tensor &tokens,
            const torch::Tensor &logps, const py::array_t<int> &pushed,
            std::optional<std::vector<std::optional<PromptLogprobs>>> prompt_logprobs, RequestOutputPool *pool) {
        std::string error;
        py::array_t<uint64_t> ptrs;
        try {
            ptrs = build_request_outputs(schedule, 71, tokens, logps, {}, {}, {}, {}, {}, {}, {}, {}, {},
                pushed, prompt_logprobs, pool);
        } catch (const c10::Error &failure) {
            error = failure.what_without_backtrace();
        }
        return py::make_tuple(std::move(ptrs), std::move(prompt_logprobs), error);
    });
"""

FLOAT_FIELDS = {"token_logprobs", "nextn_logprobs", "sum_smaller_probs"}
FLOAT_LIST_FIELDS = {"top_logprobs", "prompt_logprobs", "confidence_score"}
VALUE_FIELDS = (
    "request_id", "prompt_len", "token_id", "finish_reason", "finished",
    "token_logprobs", "nextn_logprobs", "sum_smaller_probs", "top_logprobs",
    "top_token_ids", "prompt_logprobs", "num_output_tokens", "draft_tok", "accept_tok", "confidence_score",
)


def require(condition, details):
    if not condition:
        raise AssertionError(details)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def native_sources():
    import check_flops_callers
    return sorted(set(check_flops_callers.sources()) | {str(SOURCE)})


def sources():
    import check_request_outputs_callers
    return sorted(set(native_sources()) | set(check_request_outputs_callers.sources()))


def build(original, native_source, work, candidate):
    from worker_checks import native
    from check_request_outputs_callers import CALLER_SCHEDULER_BINDING, caller_scheduler_fragment

    inputs = work / "inputs"
    build_dir = work / "build"
    for name in native_sources():
        dest = inputs / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original / name, dest)
    header = (native_source if candidate else original) / SOURCE
    dest = build_dir / SOURCE
    dest.parent.mkdir(parents=True)
    shutil.copyfile(header, dest)
    (dest.parent / "scheduler.hpp").write_text("#pragma once\n")
    if candidate:
        require(digest(header) != SOURCE_SHA, "candidate is the untouched output header")
        shutil.copyfile(native_source / TRANSPORT, build_dir / TRANSPORT)
    source = (original / ENGINE / "scheduler.hpp").read_text()
    process_mtp = native.between(source, "inline void process_MTPInfo(", "inline py::tuple clone_and_zero_states_and_blocks(")
    engine_type = native.between(source, "enum class EngineType", "struct SchedulerOutputs {")
    finished_stats = source[source.index("inline std::tuple<int, int, int, int64_t> get_finished_seqs_info("):]
    require(finished_stats.rstrip().endswith("}"), "finished statistics end")
    output_bindings = (original / ENGINE / "pybind_output.cpp").read_text()
    output_bindings = native.between(output_bindings, "#define DEF_OUTPUT_FIELD", "    py::enum_<YocoPrefillTruncationMode>")
    scheduler_bindings = (original / ENGINE / "pybind_scheduler.cpp").read_text()
    mtp_binding = native.between(scheduler_bindings, '    engine.def("process_MTPInfo"', '    engine.def("clone_and_zero_states_and_blocks"')
    finished_binding = native.between(scheduler_bindings, '    engine.def("get_finished_seqs_info"', "\n}")
    cpp = native.CPP
    include_at = "SCHEDULER_OUTPUTS"
    require(cpp.count(include_at) == 1, include_at)
    cpp = cpp.replace(include_at, include_at + '\n#include "csrc/engine/outputs.hpp"\n' + process_mtp + finished_stats + engine_type + caller_scheduler_fragment(original))
    bind_at = '    engine.def("make_sequence",'
    require(cpp.count(bind_at) == 1, bind_at)
    cpp = cpp.replace(bind_at, output_bindings + mtp_binding + finished_binding + CPP_BINDINGS + CALLER_SCHEDULER_BINDING + bind_at)
    return native.load_binary(native.build(inputs, build_dir, fragment=cpp))


def bits(value):
    return struct.pack(">f", value).hex()


def ptr_value(lib, ptr):
    item = lib.RequestOutput.clone(ptr)
    result = {"max_num_batched_tokens": item.max_num_batched_tokens}
    for field in VALUE_FIELDS:
        cloned = getattr(item, field)
        raw = getattr(lib.RequestOutput, "get_" + field)(ptr)
        if field in FLOAT_FIELDS:
            cloned, raw = bits(cloned), bits(raw)
        elif field in FLOAT_LIST_FIELDS:
            cloned = None if cloned is None else [bits(x) for x in cloned]
            raw = None if raw is None else [bits(x) for x in raw]
        require(raw == cloned, (field, raw, cloned))
        result[field] = raw
    return result


def message(exc):
    first = str(exc).splitlines()[0]
    first = first.split("] Check failed: ", 1)[-1]
    if first in ("bad_optional_access", "bad optional access"):
        return "bad optional access"
    return first


def compare_error(rows, name, call, expected):
    try:
        call()
    except (RuntimeError, ValueError, IndexError, TypeError) as failure:
        actual = message(failure)
        require(expected in actual, (name, expected, actual))
        rows[name] = {"error": type(failure).__name__, "message": actual}
    else:
        raise AssertionError((name, "unexpected success"))


def observe(lib):
    import numpy as np
    import torch
    from worker_checks.native import make_seq

    rows = {}
    cap = lib.output_capacity()
    require(cap == 10_000, cap)
    pool = lib.RequestOutputPool()
    nan = struct.unpack(">f", bytes.fromhex("7fc12345"))[0]
    small = struct.unpack(">f", bytes.fromhex("00000001"))[0]
    floor = -9999.0

    def it(values):
        return torch.tensor(values, dtype=torch.int32)

    def ft(values):
        return torch.tensor(values, dtype=torch.float32)

    def seq(sid, *, status=1, top=0, confidence=(), output=(301, 302, 303, 304), rid=None):
        s = make_seq(lib, sid)
        lib.configure_output(s, status, top, list(confidence), list(output), rid)
        return s

    def call(sched, pushed, use_pool=None, **fields):
        fields.setdefault("token_ids", it([900 + i for i in range(len(pushed))]))
        fields.setdefault("token_logprobs", ft([-2.5] * len(pushed)))
        return lib.build_request_outputs(
            sched, 138, fields["token_ids"], fields["token_logprobs"],
            fields.get("top_logprobs"), fields.get("top_token_ids"), fields.get("sum_smaller_probs"),
            fields.get("accepted_token_ids"), fields.get("accepted_token_logprobs"),
            fields.get("accepted_top_logprobs"), fields.get("accepted_top_token_ids"),
            fields.get("accepted_sum_smaller_probs"), fields.get("accepted_token_last_logprobs"),
            np.asarray(pushed, dtype=np.int32), fields.get("prompt_logprobs"), use_pool if use_pool is not None else pool,
            first_token_positions_=fields.get("first_token_positions"),
        )

    def record(name, sched, pushed, expected=None, **fields):
        ptrs = call(sched, pushed, **fields)
        require(ptrs.dtype == np.dtype("uint64") and ptrs.ndim == 1, (name, ptrs.dtype, ptrs.shape))
        try:
            values = [ptr_value(lib, int(p)) for p in ptrs]
            if expected is not None:
                require([v["token_id"] for v in values] == expected, (name, values))
            rows[name] = values
            return values
        finally:
            pool.release(ptrs)

    record("empty", lib.schedule_outputs([]), [], [])
    empty = lib.schedule_outputs([])
    record("ignored-only", lib.schedule_outputs([], [seq(9, status=6, output=())]), [], [3])
    a, b, c = seq(81, status=3, top=2, confidence=[0.01, -0.0, nan], rid="请求 β"), seq(19), seq(33, status=6)
    ordinary = record("plain.reordered-and-ignored", lib.schedule_outputs([b, a], [c]), [0, 1], [901, 304],
                      token_logprobs=ft([-0.0, nan]), top_logprobs=ft([[-2., -3.], [-10000., small]]),
                      top_token_ids=it([[61, 62], [71, 72]]), sum_smaller_probs=ft([1.0, -0.0]),
                      prompt_logprobs=[None, [float("-inf"), -0.0, small, nan, float("inf")]])
    require([x["request_id"] for x in ordinary] == ["请求 β", "33"], "UTF-8 request and ignored order")
    require(ordinary[0]["token_logprobs"] == "7fc12345", "quiet NaN payload")
    require(ordinary[0]["prompt_logprobs"] == [bits(floor), "80000000", "00000001", "7fc12345", "7f800000"],
            "prompt clamping keeps surviving float32 bits")
    for status in range(10):
        record(f"status.{status}", lib.schedule_outputs([seq(status, status=status)]), [1], [900])
    record("plain.zero-pushed", lib.schedule_outputs([a]), [0], [], token_ids=it([-1]))
    record("plain.negative-pushed", lib.schedule_outputs([a]), [-1], [])
    record("plain.unusual-target-minus-one-is-emitted", lib.schedule_outputs([a]), [1], [-1], token_ids=it([-1]))
    record("plain.zero-numel-noncontiguous-token-source", lib.schedule_outputs([]), [], [], token_ids=it([])[::2])

    accepted = dict(
        accepted_token_ids=it([101, 102, -1, 111, -1, 112, 113, -1, -1]),
        accepted_token_logprobs=ft([-0.0, -10000., nan, nan, -1., -2., -3., small, -0.0]),
        first_token_positions=it([0, 3, 8]),
        token_ids=it([201, 202, 203]),
        top_logprobs=ft([[-9999.5, -1.], [small, -0.0], [nan, float("inf")]]),
        top_token_ids=it([[7, 8], [9, 10], [11, 12]]),
        sum_smaller_probs=ft([0.0625, -0.0, 1.]),
        accepted_top_logprobs=ft([[nan, -100000.], [-0., float("-inf")], [0., 0.],
                                  [-0., small], [0., 0.], [0., 0.], [0., 0.], [0., 0.], [0., 0.]]),
        accepted_top_token_ids=it([[10+i, 20+i] for i in range(9)]),
        accepted_token_last_logprobs=ft([-1., float("-inf"), 0., -0., small, -1., -3., 0., 0.]),
        accepted_sum_smaller_probs=ft([small, -0., 0., 1., -1., 0., 0., 0., 0.]),
        prompt_logprobs=[[-7.], [-8.], [-9.]],
    )
    first = seq(71, status=3, top=2, confidence=[0.125, 0.75])
    second = seq(72, status=4, top=1, confidence=[1.0])
    third = seq(73, status=1, top=0)
    sched = lib.schedule_outputs([first, second, third], [seq(74, status=8, output=(401,))])
    values = record("draft.stop-before-golden", sched, [2, 2, 1], [101, 102, 111, 202, 203, 401], **accepted)
    require([x["num_output_tokens"] for x in values] == [3, 4, 3, 4, 4, 2], "output counts across rows")
    require([x["finish_reason"] for x in values[:5]] == ["", "stop", "", "length", ""], "finish only on final emission")
    require([(x["draft_tok"], x["accept_tok"]) for x in values[:5]] == [(0, 0), (3, 3), (0, 0), (5, 2), (1, 1)],
            "golden statistics on each last emitted token")
    require(values[1]["confidence_score"] == [bits(0.125), bits(0.75)] and values[0]["confidence_score"] is None,
            "confidence is attached to last emitted token")
    require(values[1]["prompt_logprobs"] == [] and values[3]["prompt_logprobs"] == [bits(-8.)], "prompt values attach to target")
    record("draft.truncated-one-but-count-all", sched, [1, 1, 0], [101, 111, 401], **accepted)
    record("draft.all-accepted-then-target", sched, [3, 2, 1], [101, 102, 201, 111, 202, 203, 401], **accepted)
    record("draft.none-pushed", sched, [0, -1, 0], [401], **accepted)
    minimal_draft = {k: accepted[k] for k in ("accepted_token_ids", "accepted_token_logprobs", "first_token_positions")}
    record("draft.optional-arrays-unset", sched, [3, 1, 1], [101, 102, 900, 111, 902, 401], **minimal_draft)
    accepted_without_normal_top = {k: v for k, v in accepted.items() if k not in ("top_logprobs", "top_token_ids")}
    record("draft.accepted-top-without-normal-stride", sched, [3, 2, 1], [101, 102, 201, 111, 202, 203, 401],
           **accepted_without_normal_top)
    record("draft.zero-width", lib.schedule_outputs([a]), [1], [900], accepted_token_ids=it([]),
           accepted_token_logprobs=ft([]), first_token_positions=it([]))
    record("draft.negative-separation-defined-no-read", lib.schedule_outputs([b, b]), [1, 1], [900, 901],
           accepted_token_ids=it([-1, -1]), accepted_token_logprobs=ft([0., 0.]), first_token_positions=it([1, 1]))
    record("draft.strided-positions-raw-first-elements", lib.schedule_outputs([b, b]), [2, 1], [31, 900, 901],
           accepted_token_ids=it([31, -1, -1]), accepted_token_logprobs=ft([0., 0., 0.]),
           first_token_positions=it([0, 2, 1, 1])[::2])
    record("draft.rank-two-uses-leading-length", lib.schedule_outputs([b]), [2], [31, 900],
           accepted_token_ids=it([[31], [-1]]), accepted_token_logprobs=ft([[0.], [0.]]), first_token_positions=it([0]))
    record("draft.noncontiguous-target-ids-use-raw-prefix", lib.schedule_outputs([b, b]), [1, 1], [17, 19],
           token_ids=it([17, 19, 23, 29])[::2])

    fields = dict(accepted_token_ids=it([-1, -1]), accepted_token_logprobs=ft([0., 0.]), first_token_positions=it([0]),
                  top_logprobs=ft([[0., 1.]]), top_token_ids=it([[0, 1]]))
    errored = [
        ("token-stride-first", {"token_logprobs": ft([0., 1., 2., 3.])[::2], "token_ids": ft([1.])}, "token_logprobs.is_contiguous"),
        ("token-id-dtype", {"token_ids": ft([1.])}, "Int"),
        ("token-logprob-dtype", {"token_logprobs": it([1])}, "Float"),
        ("top-partner-before-top-contiguity", {"top_logprobs": ft([[0., 0., 0., 0.]])[:, ::2], "top_token_ids": None}, "bad optional access"),
        ("top-contiguity", {"top_logprobs": ft([[0., 0., 0., 0.]])[:, ::2]}, "top_logprobs.is_contiguous"),
        ("top-id-contiguity", {"top_token_ids": it([[0, 1, 2, 3]])[:, ::2]}, "top_token_ids.is_contiguous"),
        ("top-shape-before-accepted-partner", {"top_token_ids": it([[0]]), "accepted_token_logprobs": None}, "top_logprobs.sizes()"),
        ("top-value-dtype", {"top_logprobs": it([[0, 1]])}, "Float"),
        ("top-id-dtype", {"top_token_ids": ft([[0., 1.]])}, "Int"),
        ("top-rank", {"top_logprobs": ft([0.]), "top_token_ids": it([1])}, "Dimension out of range"),
        ("sum-stride", {"sum_smaller_probs": ft([0., 1., 2., 3.])[::2]}, "sum_smaller_probs.is_contiguous"),
        ("sum-dtype", {"sum_smaller_probs": it([0])}, "Float"),
        ("accepted-partner", {"accepted_token_logprobs": None}, "bad optional access"),
        ("accepted-stride", {"accepted_token_ids": it([1, 2, 3, 4])[::2]}, "accepted_token_ids.is_contiguous"),
        ("accepted-logprob-stride", {"accepted_token_logprobs": ft([0., 1., 2., 3.])[::2]}, "accepted_token_logprobs.is_contiguous"),
        ("accepted-shape-before-offsets", {"accepted_token_logprobs": ft([0.]), "first_token_positions": None}, "accepted_token_ids.sizes()"),
        ("accepted-dtype", {"accepted_token_ids": ft([1., 2.])}, "Int"),
        ("accepted-logprob-dtype", {"accepted_token_logprobs": it([1, 2])}, "Float"),
        ("accepted-missing-offsets-before-top", {"first_token_positions": None, "accepted_top_logprobs": ft([[0.]])}, "first_token_positions_ is required"),
        ("accepted-offset-dtype", {"first_token_positions": ft([0.])}, "Int"),
        ("accepted-top-partner", {"accepted_top_logprobs": ft([[0.]])}, "bad optional access"),
        ("accepted-top-stride", {"accepted_top_logprobs": ft([[0., 1., 2., 3.]])[:, ::2], "accepted_top_token_ids": it([[1,2]])}, "accepted_top_logprobs.is_contiguous"),
        ("accepted-top-id-stride", {"accepted_top_logprobs": ft([[0., 1.]]), "accepted_top_token_ids": it([[1,2,3,4]])[:, ::2]}, "accepted_top_token_ids.is_contiguous"),
        ("accepted-top-shape", {"accepted_top_logprobs": ft([[0.]]), "accepted_top_token_ids": it([[1,2]])}, "accepted_top_logprobs.sizes()"),
        ("accepted-top-dtype", {"accepted_top_logprobs": it([[0]]), "accepted_top_token_ids": it([[1]])}, "Float"),
        ("accepted-top-id-dtype", {"accepted_top_logprobs": ft([[0.]]), "accepted_top_token_ids": ft([[1.]])}, "Int"),
        ("accepted-sum-stride", {"accepted_sum_smaller_probs": ft([0., 1., 2., 3.])[::2]}, "accepted_sum_smaller_probs.is_contiguous"),
        ("accepted-sum-dtype", {"accepted_sum_smaller_probs": it([0, 1])}, "Float"),
        ("accepted-last-stride", {"accepted_token_last_logprobs": ft([0., 1., 2., 3.])[::2]}, "accepted_token_last_logprobs.is_contiguous"),
        ("accepted-last-dtype", {"accepted_token_last_logprobs": it([0, 1])}, "Float"),
        ("pushed-count", {"token_logprobs": ft([0., 1.])}, "num_real_seqs == pushed_tokens_before_finish_size"),
        ("append-gap", {"accepted_token_ids": None}, "appended_tokens == pushed_tokens"),
    ]
    for label, overrides, hint in errored:
        compare_error(rows, "error." + label, lambda: call(lib.schedule_outputs([a]), [2], **(fields | overrides)), hint)
    compare_error(rows, "error.empty-accepted-requires-offsets",
                  lambda: call(empty, [], accepted_token_ids=it([]), accepted_token_logprobs=ft([])), "first_token_positions_ is required")
    record("accepted-unset-skips-invalid-companions", lib.schedule_outputs([b]), [1], [900],
           accepted_token_logprobs=it([1]), first_token_positions=ft([1.]), accepted_top_logprobs=it([[0]]))
    record("normal-top-unset-skips-invalid-partner", lib.schedule_outputs([b]), [1], [900], top_token_ids=ft([[0.]]))

    # The optional prompt vector is passed by C++ reference. Observe its clamping
    # and moves before crossing a Python conversion boundary.
    prompt_records = [[float("-inf"), -0.], None, [-10003., small]]
    for name, pushed, logps in (("success", [1, 0], [0., 0.]), ("first-error", [2, 0], [0., 0.]),
                                ("later-error", [1, 2], [0., 0.]), ("length-first", [1, 0], [0.])):
        local = lib.RequestOutputPool()
        sched = lib.schedule_outputs([b, b])
        # Discover the first pointer so it can be destroyed if an exception
        # follows its construction and the original does not return its pointer.
        first_ptr = call(lib.schedule_outputs([b]), [1], use_pool=local)
        local.release(first_ptr)
        ptrs, remaining, failure = lib.output_prompt_state(sched, it([1, 2]), ft(logps),
                np.asarray(pushed, dtype=np.int32), prompt_records, local)
        formatted = [None if vec is None else [bits(v) for v in vec] for vec in remaining]
        rows["prompt-reference." + name] = {"remaining": formatted, "error": failure.splitlines()[0] if failure else "",
                                           "returned": [ptr_value(lib, int(ptr)) for ptr in ptrs]}
        if name == "later-error":
            rows["prompt-reference." + name]["retained_output"] = ptr_value(lib, int(first_ptr[0]))
            local.release(first_ptr)
        else:
            local.release(ptrs)
        if name == "success":
            require(formatted == [[], None, [bits(floor), bits(small)]], formatted)
        if name == "length-first":
            require(formatted[0][0] == "ff800000", formatted)

    def allocate(pool, n, offset=0):
        return call(lib.schedule_outputs([], [seq(42, status=6, output=(100+offset,))] * n), [], use_pool=pool)

    local = lib.RequestOutputPool()
    pointers = allocate(local, 3)
    saved = lib.RequestOutput.clone(int(pointers[0]))
    local.release(pointers[[2, 0]].copy())
    reused = allocate(local, 2, 11)
    require(reused.tolist() == pointers[[0, 2]].tolist(), "LIFO release order")
    require(saved.token_id == 100 and lib.RequestOutput.get_token_id(int(reused[0])) == 111, "clone survives reuse")
    rows["pool.release-and-clone"] = {"same_addresses": True, "copied_token": saved.token_id,
                                      "reused": [ptr_value(lib, int(p)) for p in reused]}
    local.release(reused)
    local.release(pointers[1:2].copy())

    local = lib.RequestOutputPool()
    all_ptrs = allocate(local, cap)
    require(len(np.unique(all_ptrs)) == cap, "pool capacity does not alias live pointers")
    compare_error(rows, "pool.at-capacity", lambda: allocate(local, 1), "RequestOutputPool exhausted (max_size=10000)")
    returned = all_ptrs[[0, cap - 1, 7]].copy()
    local.release(returned)
    # An overflowing batch may have consumed a valid prefix before throwing.
    compare_error(rows, "pool.overflows-after-live-prefix", lambda: allocate(local, 4, 1), "RequestOutputPool exhausted")
    require([lib.RequestOutput.get_token_id(int(p)) for p in returned] == [101] * 3, "partial allocated prefix")
    local.release(returned)
    retry = allocate(local, 3, 2)
    require(retry.tolist() == returned[::-1].tolist(), "retry exact LIFO order")
    rows["pool.capacity-and-retry"] = {"capacity": cap, "reused_in_reverse_release_order": True,
                                     "retry_token": lib.RequestOutput.get_token_id(int(retry[-1]))}
    keep = np.ones(cap, dtype=bool)
    keep[[0, cap-1, 7]] = False
    local.release(retry)
    local.release(all_ptrs[keep])
    return rows


def resource_folder(project):
    source = project / ENGINE
    return source if (source / DRIVER).is_file() else project / "deepinfer/_dao"


def run(args, work, candidate):
    project = args.project if candidate else args.original
    report = work / "observations.json"
    launcher = work / "furnace"
    log = work / "furnace.starts"
    cmd = [sys.executable, "-I", "-B", str(SCRIPT), "--original", str(args.original), "--project", str(project),
           "--native-source", str(args.native_source), "--child", str(work), "--report", str(report)]
    launch = "exec " + shlex.quote(str(args.furnace)) + ' "$@"' if candidate else "exit 1"
    launcher.write_text('#!/bin/sh\nprintf "%s\\n" "$1" >> ' + shlex.quote(str(log)) + "\n" + launch + "\n")
    launcher.chmod(0o700)
    env = dict(os.environ, DEEPINFER_DAO_FURNACE=str(launcher))
    if candidate:
        cmd.append("--candidate")
        env["DEEPINFER_DAO_OUTPUTS_DRIVER"] = str(resource_folder(project) / DRIVER)
    subprocess.run(cmd, cwd=work, env=env, check=True, timeout=600)
    paths = [Path(p).resolve() for p in log.read_text().splitlines()] if log.exists() else []
    if candidate:
        require(resource_folder(project) / DRIVER in paths, (project, paths))
        require(all(p.is_relative_to(project) for p in paths), ("driver outside candidate", paths))
    else:
        require(not paths, ("sealed path launched furnace", paths))
    return json.loads(report.read_text()), dict(Counter(p.name for p in paths))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "project", "native-source", "furnace", "canon", "report", "child"):
        cli.add_argument("--" + name, type=Path)
    cli.add_argument("--candidate", action="store_true", help=argparse.SUPPRESS)
    cli.add_argument("--list-sources", action="store_true")
    sys.path.insert(0, str(SCRIPT.parent))
    args = cli.parse_args()
    if args.list_sources:
        print("\n".join(sources()))
        return
    if args.original is None or args.report is None:
        cli.error("supply --original and --report")
    args.original = args.original.resolve()
    args.native_source = (args.native_source or args.project or args.original).resolve()
    if args.child:
        import torch
        from check_request_outputs_callers import observe_callers

        torch.set_num_threads(1)
        lib = build(args.original, args.native_source, args.child, args.candidate)
        actual = dict(rows=observe(lib), callers=observe_callers(lib, args.original, args.project.resolve()))
        args.report.write_text(json.dumps(actual, sort_keys=True, allow_nan=False))
        return
    require(digest(args.original / SOURCE) == SOURCE_SHA, "frozen output source hash")
    with tempfile.TemporaryDirectory(prefix="deepinfer-request-outputs-") as directory:
        root = Path(directory).resolve()
        work = root / "sealed"
        work.mkdir()
        sealed, starts = run(args, work, False)
        result = dict(**sealed, cases=len(sealed["rows"]), caller_cases=len(sealed["callers"]),
                      sources_sha256={path: digest(args.original / path) for path in sources()},
                      script_sha256=digest(SCRIPT), caller_script_sha256=digest(CALLER_SCRIPT), sealed_furnace_starts=starts)
        if args.project:
            args.project = args.project.resolve()
            args.furnace = Path(args.furnace or os.environ["DEEPINFER_DAO_FURNACE"]).resolve()
            work = root / "candidate"
            work.mkdir()
            actual, starts = run(args, work, True)
            for section in ("rows", "callers"):
                require(actual[section].keys() == sealed[section].keys(), (section, "case names"))
                for key, expected in sealed[section].items():
                    require(expected == actual[section][key], (section, key, expected, actual[section][key]))
            resources = resource_folder(args.project)
            products = [args.native_source / p for p in (SOURCE, TRANSPORT)]
            products.extend(resources / p for p in (DRIVER, PROGRAM))
            result.update(verification_ok=True, furnace_starts=starts, project_root=str(args.project),
                          native_source=str(args.native_source), driver_path=str(resources / DRIVER),
                          furnace_sha256=digest(args.furnace), product_sha256={p.name: digest(p) for p in products})
        if args.canon:
            result["canon_sha256"] = digest(args.canon)
    args.report.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("cases", "caller_cases", "verification_ok", "furnace_starts") if k in result}))


if __name__ == "__main__":
    main()
