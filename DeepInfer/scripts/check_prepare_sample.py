"""Compare the sealed and delivered native sampler-input and structured-output producers on CPU."""
import argparse
import ast
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace

SCRIPT = Path(__file__).resolve()
ENGINE = Path("csrc/engine")
SOURCE = ENGINE / "prepare_sample.cpp"
FLOPS = ENGINE / "flops_estimator.hpp"
TRANSPORT = ENGINE / "_sequence_transport.hpp"
SO_TEST = "tests/engine/test_prefill_so.py"
SO_TEST_SHA256 = "8bbc2327abd4710859ba40b5764634c55e6536a0d4b88abac0ff74a378b7afde"
DRIVERS = {"PREPARE_SAMPLE": "_prepare_sample_driver.dao", "FLOPS_ESTIMATOR": "_flops_estimator_driver.dao"}
PROGRAMS = ("prepare_sample.dao", "flops_estimator.dao")


def check(condition, detail):
    if not condition:
        raise AssertionError(detail)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs():
    import check_flops_callers
    import check_prepare_sample_callers
    return sorted(set(check_flops_callers.sources()) | set(check_prepare_sample_callers.sources()) | {SO_TEST})


CPP_BINDINGS = r"""
    engine.def("attach_metrics", [](SchedulerOutputs& out, py::object meta, std::string mode, int keep) {
        out.flops_estimator = std::make_shared<FlopsEstimator>(meta, mode, keep);
    });
    engine.def("reset_metrics", [](SchedulerOutputs& out) { out.flops_estimator.reset(); });
    engine.def("set_swa", [](SequenceMetadata& seq, int start) { seq.swa_valid_start = start; });
    engine.def("set_golden", [](SequenceMetadata& seq, std::optional<std::vector<int64_t>> values) {
        seq.golden_token = std::move(values);
    });
    engine.def("set_slots", [](SequenceMetadata& seq, int read, int write) {
        seq.mtp_info_read_slot = read;
        seq.mtp_info_write_slot = write;
    });
    engine.def("drop_prompt", [](SequenceMetadata& seq) { seq.prompt_tokens = nullptr; });
    engine.def("append_output", [](Sequence& seq, int token) { seq.append_token_id(token); });
    engine.def("copy_batches", []() { return observed_copy_batches; });
"""


def build(original, native_source, work, candidate):
    import check_flops_callers
    from worker_checks import native
    fixture = work / "fixture"
    build_dir = work / "build"
    for name in check_flops_callers.sources():
        dest = fixture / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        source_root = native_source if candidate and Path(name) == FLOPS else original
        shutil.copyfile(source_root / name, dest)
    # The worker fixture ordinarily pastes a producer after its first namespace.
    # Include the whole file, including all production includes, in this test.
    actual = (native_source if candidate else original) / SOURCE
    dest = build_dir / SOURCE
    dest.parent.mkdir(parents=True)
    shutil.copyfile(actual, dest)
    (fixture / SOURCE).write_text('namespace {}\n#include "csrc/engine/prepare_sample.cpp"\n')
    # The fixture has already provided these headers' CPU boundary or original
    # SchedulerOutputs declaration before the producer's include site.
    for name in ("csrc/copy_streams.hpp", "csrc/engine/utils.hpp", "csrc/engine/scheduler.hpp",
                 "csrc/engine/input_metadata/prepare_tensor_input.hpp"):
        dest = build_dir / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("#pragma once\n")
    if candidate:
        shutil.copyfile(native_source / TRANSPORT, build_dir / TRANSPORT)
        check(digest(actual) != digest(original / SOURCE), "sealed prepare_sample.cpp in candidate")
        check(digest(fixture / FLOPS) != digest(original / FLOPS), "sealed FLOPs header in candidate")
    marker = '    engine.def("make_sequence",'
    check(native.CPP.count(marker) == 1, "worker native fixture changed")
    fragment = native.CPP.replace(marker, CPP_BINDINGS + marker)
    boundary = "Tensors to_device(const Tensors &sources) {"
    check(fragment.count(boundary) == 1, "CPU transfer boundary changed")
    fragment = fragment.replace(boundary, """static std::vector<std::vector<torch::Tensor>> observed_copy_batches;
    Tensors to_device(const Tensors &sources) {
        observed_copy_batches.push_back(sources);""")
    fragment = fragment.replace("return observed_copy_batches;", "return deepinfer::copy_streams::observed_copy_batches;")
    binary = native.build(fixture, build_dir, fragment=fragment)
    return native.load_binary(binary)


def tensor_value(tensor):
    import torch
    if tensor is None:
        return None
    check(tensor.device.type == "cpu", tensor.device)
    # Present the actual float32 bit patterns, including signed zero and subnormals.
    values = tensor.view(torch.int32) if tensor.dtype == torch.float32 else tensor
    if tensor.numel() > 128:
        flat = values.flatten()
        payload = {"raw_sha256": hashlib.sha256(flat.view(torch.uint8).numpy().tobytes()).hexdigest(),
                   "first": flat[:4].tolist(), "last": flat[-4:].tolist()}
    else:
        payload = values.tolist()
    return [str(tensor.dtype).removeprefix("torch."), list(tensor.shape), payload]


def upstream_checks(lib, original, row):
    # Load the exact two test bodies. Supply native objects with a live Sequence
    # owner in the CPU fixture and omit the suite's GPU pytest marker.
    source = original / SO_TEST
    check(digest(source) == SO_TEST_SHA256, "upstream CPU oracle changed")
    parsed = ast.parse(source.read_text(), filename=str(source))
    names = {"test_prefill_sampling_indices", "test_so_rows_follow_request_order"}
    functions = [node for node in parsed.body if isinstance(node, ast.FunctionDef) and node.name in names]
    check({node.name for node in functions} == names, "upstream test functions moved")
    for node in functions:
        node.decorator_list = []
    namespace = {"native": lib}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), "exec"), namespace)
    results = {}
    for name in sorted(names):
        items = [row(q=4, k=4, tokens=(3,4,5,6), ignore=True) for _ in range(4)]
        items[1].so_status = 1
        namespace[name](items)
        results["upstream." + name] = "passed"
    return results


def observe(lib, original):
    from check_flops_callers import metadata as model_metadata
    rows = {}
    metrics = lib.schedule([], [])
    lib.attach_metrics(metrics, model_metadata(), "off", 4)

    def metric_bits():
        return [struct.pack(">d", value).hex() for value in (metrics.attn_tflops, metrics.total_tflops)]

    def row(*, prompt=True, q=2, k=3, tokens=(101, 102, 103), logs=False, seed=2**64-1,
            top_k=-1, top_p=1-2**-25, temperature=-0., first=0, eos=17, ignore=False,
            draft=(), read=1, write=2, golden=None, append=(), swa=0, null_prompt=False, with_owner=False):
        params = SimpleNamespace(temperature=temperature, top_p=top_p, top_k=top_k, seq_seed=seed,
                                 top_logprobs=2, prompt_logprobs=logs, first_n_token_no_eos=first,
                                 eos_id=eos, ignore_eos=ignore, max_tokens=16)
        seq = lib.make_sequence(3, list(tokens), write, params, None, list(draft), max(0, k - q))
        for token in append:
            lib.append_output(seq, token)
        item = lib.metadata(seq, prompt, q, k)
        lib.set_slots(item, read, write)
        lib.set_golden(item, golden)
        lib.set_swa(item, swa)
        if null_prompt:
            lib.drop_prompt(item)
        return (item, seq) if with_owner else item

    def run(name, entries, width=0, mode="OFF", keep=4, expect=None, *, with_metrics=True):
        prior = len(lib.copy_batches())
        try:
            result = lib.prepare_sampler_inputs(entries, width, getattr(lib.YocoPrefillTruncationMode, mode),
                                                keep, metrics if with_metrics else None)
        except (RuntimeError, TypeError) as error:
            raw = str(error).splitlines()[0]
            message = raw.split("] Check failed: ", 1)[-1]
            check(expect is not None and expect in message, (name, expect, raw))
            check(len(lib.copy_batches()) == prior, (name, "transferred despite failure"))
            rows[name] = {"exception": type(error).__name__, "message": message, "metrics": metric_bits()}
            return
        check(expect is None, (name, "unexpected success", expect))
        driver = result.driver
        values = {}
        copies = []
        def take(key, tensor):
            values[key] = tensor_value(tensor)
            if tensor is not None:
                copies.append(tensor)
        take("selected", result.selected_token_indices)
        take("selected_prompt", result.selected_prompt_indices)
        take("positions", driver.kernel.sample_positions)
        take("temperature", driver.kernel.logits.temperatures)
        take("top_p", driver.kernel.logits.top_ps)
        take("top_k", driver.kernel.logits.top_ks)
        take("seeds", driver.kernel.seq_seeds)
        take("golden", driver.golden_output)
        values["has_prefill"] = driver.prefill is not None
        values["has_decode"] = result.decode is not None
        values["has_speculative"] = driver.speculative is not None
        if driver.prefill is not None:
            prefill = driver.prefill
            prob = prefill.prompt_logprobs
            values.update(prompt_lens=prob.prompt_logprobs_lens, enabled=prob.enabled,
                          suppression=prefill.eos_suppression_rows, eos=prefill.eos_token_ids)
            take("prompt_tokens", prob.prompt_tokens)
            take("prompt_temperature", prob.logits.temperatures)
            take("prompt_top_p", prob.logits.top_ps)
            take("prompt_top_k", prob.logits.top_ks)
        if result.decode is not None:
            take("first_position", result.decode.mtp_first_token_positions)
            take("decode_q", result.decode.mtp_seqlens_q)
        if driver.speculative is not None:
            spec = driver.speculative
            values["width"] = spec.nextn_tokens
            take("read_rows", spec.mtp_info_read_rows)
            take("write_slots", spec.mtp_info_write_slots)
            take("stop_tokens", spec.stop_token_ids)
        batches = lib.copy_batches()
        check(len(batches) == prior + 1, name)
        copied = batches[-1]
        check(len(copied) == len(copies), (name, "transfer count"))
        for source, dest in zip(copied, copies):
            check(tensor_value(source) == tensor_value(dest), (name, "transfer order or bytes"))
            check(source.numel() == 0 or source.data_ptr() != dest.data_ptr(), (name, "aliased transfer"))
        values["transfer_count"] = len(copied)
        values["metrics"] = metric_bits()
        rows[name] = values

    lo, hi = -2**31, 2**31-1
    p = row
    def d(**kw):
        return row(prompt=False, **kw)
    run("prefill.upstream_indices", [p(q=4,k=4,tokens=(3,4,5,6)) for _ in range(4)])
    check(rows["prefill.upstream_indices"]["selected"][2] == [3,7,11,15], "upstream test_prefill_so")
    run("prefill.chunk_logprobs_and_eos", [
        p(q=2,k=3,tokens=(11,12,13,14,15),logs=True,first=1,eos=lo,temperature=1.25,seed=0),
        p(q=3,k=4,tokens=(21,22,23,24),logs=True,first=1,eos=hi,golden=[hi, hi+1]),
        p(q=1,k=1,tokens=(31,),logs=True,first=1,eos=lo,top_k=hi,temperature=2**-149),
        p(q=2,k=3,golden=[],first=2,eos=hi+1),
    ], width=7)
    mixed = rows["prefill.chunk_logprobs_and_eos"]
    check(mixed["selected"][2] == [1,4,5,7] and mixed["selected_prompt"][2] == [0,1,2,3]
          and mixed["prompt_tokens"][2] == [13,14,23,24] and mixed["eos"] == [hi,lo]
          and mixed["golden"][2] == [-1,hi,-1,-1], mixed)
    borrowed, seq = p(q=3, k=3, tokens=(21,22,23), logs=True, first=1, with_owner=True)
    run("prefill.borrowed_before", [borrowed])
    lib.append_output(seq, 33)
    run("prefill.borrowed_after", [borrowed])
    for key, indices, tokens, suppression in (("before",[0,1],[22,23],[0]), ("after",[0,1,2],[22,23,33],[])):
        seen = rows["prefill.borrowed_"+key]
        check((seen["selected_prompt"][2], seen["prompt_tokens"][2], seen["suppression"]) ==
              (indices, tokens, suppression), ("same borrowed metadata after sequence mutation", key, seen))
    run("prefill.evade_eos_after_output", [p(k=4,tokens=(4,5,6),append=(7,),first=1,eos=hi+1)])
    check(not rows["prefill.evade_eos_after_output"]["suppression"], "EOS after output")
    entries = [p(q=4,k=4,tokens=tuple(range(9))), p(q=3,k=8,tokens=tuple(range(9))), p(q=1,k=1,tokens=(8,))]
    for mode in ("OFF","MASK","COMPACT"):
        run("prefill.layout."+mode, entries, mode=mode, keep=3)
    check(rows["prefill.layout.COMPACT"]["selected"][2] == [0,2,3], "at least one row per compacted chunk")
    run("prefill.compact_boundary", [p(q=3,k=5,tokens=tuple(range(n))) for n in (5,6,7,8,9)], mode="COMPACT", keep=3)
    # The direct C++ ABI accepts synthetic k beyond the owning sequence here.
    # The subtraction can overflow signed int. Compare against the compiler's
    # actual result on each platform; only assert concrete values for defined inputs.
    for label, keep_tokens in (("above_int_min", 6), ("at_int_min", 7),
                               ("below_int_min", 8), ("max_keep", hi)):
        key = "prefill.compact_int32." + label
        run(key, [p(q=3, k=hi)], mode="COMPACT", keep=keep_tokens, with_metrics=False)
        rows[key]["input"] = {"q": 3, "k": hi, "data_length": 3, "keep": keep_tokens}
        if keep_tokens <= 7:
            check(rows[key]["selected"][2] == [2], key)
    long_tokens = tuple(range(32768))
    positions = [32766, 32767, 32768]
    run("prefill.compact_long_position", [p(q=3, k=k, tokens=long_tokens) for k in positions],
        mode="COMPACT", keep=3)
    tail = rows["prefill.compact_long_position"]
    check(tail["positions"][2] == positions and tail["selected"][2] == [0, 2, 5], "real long prefill chunks")
    run("prefill.no_estimator", [p(logs=True,first=1)], with_metrics=False)
    run("prefill.no_prompt_view_without_logprobs", [p(null_prompt=True,first=0)])
    run("prefill.empty_golden", [p(golden=[])])
    run("prefill.golden_int32_ends", [p(golden=[lo]),p(golden=[hi])])
    run("prefill.ignored_extra_golden", [p(golden=[21,2**63-1])])
    run("decode.no_drafts", [d(q=3,k=9,golden=[hi,hi+1]), d(q=1,k=4,seed=2**63)])
    run("decode.width_one", [d(q=2,k=5,draft=(1,),read=3,write=4,golden=[1,2]),
                             d(q=1,k=9,draft=(2,),read=2,write=0,golden=[])], 1)
    run("decode.varlen", [d(q=3,k=9,draft=(1,2),read=4,write=9,eos=lo,golden=[17,18]),
                          d(q=1,k=4,draft=(3,4),read=3,write=0,eos=2**63-1,ignore=True),
                          d(q=2,k=11,draft=(5,6),read=1,write=2,eos=hi,golden=[lo,hi,hi+1])], 2)
    spec = rows["decode.varlen"]
    check(spec["read_rows"][2] == [8,9,0,0,2,0] and spec["write_slots"][2] == [9,0,2]
          and spec["positions"][2] == [7,4,10] and spec["stop_tokens"][2] == [[lo,-1],[-1,-1],[hi,-1]]
          and spec["golden"][2] == [17,18,-1,-1,lo,hi], spec)
    wide = dict(q=1025, k=1029, draft=tuple(range(1024)), read=1, write=2)
    run("decode.golden_crosses_1024", [d(**wide, golden=list(range(1025)))], 1024)
    check(rows["decode.golden_crosses_1024"]["golden"][2]["last"] == [1021,1022,1023,1024],
          "second verification span")
    run("error.golden_in_second_span", [d(**wide, golden=[0]*1024 + [2**63-1])], 1024,
        expect="cannot be represented as int32")
    run("decode.no_tokens_fresh_rows", [d(q=1,k=3,draft=(9,8),read=0,write=0)], 2)
    run("decode.compact_requires_keep_even_for_decode", [d()], mode="COMPACT", keep=0, expect="yoco_prefill_keep_tokens")
    # First-pass failures preserve the last published FLOPs. Second-pass failures
    # publish valid batch metrics and stop before any CPU/device transfer.
    saved = metric_bits()
    run("error.empty_beats_width", [], -1, mode="COMPACT", keep=0, expect="at least one sequence")
    run("error.negative_width_beats_null", [None], -1, expect="max_mtp_tokens")
    run("error.first_null_beats_compaction", [None], mode="COMPACT", keep=0, expect="nullptr")
    run("error.bad_keep", [p()], mode="COMPACT", keep=-1, expect="yoco_prefill_keep_tokens")
    run("error.later_null", [p(),None], expect="nullptr")
    run("error.mixed_before_length", [p(),d(q=0,k=0)], expect="Mixed prefill and decode")
    run("error.q_zero", [d(q=0,k=1)], expect="Invalid sequence lengths")
    run("error.k_below_q", [p(q=4,k=2,logs=True,null_prompt=True)], expect="Invalid sequence lengths")
    run("error.null_prompt", [p(logs=True,null_prompt=True)], expect="prompt_tokens")
    run("error.short_prompt", [p(q=2,k=4,tokens=(1,2),logs=True)], expect="prompt_tokens", with_metrics=False)
    check(metric_bits() == saved, "metrics were partially published")
    # A FLOPs failure for row zero precedes validation in the following row.
    run("error.flops_before_next_row", [p(swa=99),d(q=0)], expect="invalid SWA valid start")
    check(metric_bits() == saved, "metrics changed on estimator failure")
    run("control.after_publication", [p(q=1,k=1,tokens=(9,))])
    published = metric_bits()
    run("error.compact_with_logs", [p(q=1,k=1,tokens=(9,),logs=True,first=1,eos=hi+1)], mode="COMPACT",
        expect="prompt_logprobs is incompatible")
    check(metric_bits() == published, "metrics absent on compaction failure")
    for label, value in (("low",lo-1),("high",hi+1),("int64_min",-2**63),("int64_max",2**63-1)):
        run("error.prefill_eos."+label, [p(first=1,eos=value)], expect="cannot be represented as int32")
        run("error.spec_eos."+label, [d(draft=(2,),eos=value)], 1, expect="cannot be represented as int32")
        run("error.golden."+label, [p(golden=[value])], expect="cannot be represented as int32")
    run("error.drafts_without_spec", [d(draft=(1,))], expect="draft_tokens.empty()")
    run("error.wrong_fixed_width", [d(q=4,k=5,draft=(1,),read=-1)], 2, expect="fixed per-request width")
    run("error.q_above_width", [d(q=4,k=5,draft=(1,2),read=-1)], 2, expect="nextn_token_cnt + 1")
    run("error.read_before_write", [d(draft=(1,),read=-2,write=-3)], 1, expect="mtp_info_read_slot")
    run("error.write_before_eos", [d(draft=(1,),write=-3,eos=hi+1)], 1, expect="mtp_info_write_slot")
    run("error.later_row_before_golden", [d(draft=(3,),golden=[hi+1]),d(draft=())], 1, expect="fixed per-request width")
    run("recovery", [d(draft=(8,),read=0,write=0)], 1)
    check(rows["recovery"]["read_rows"][2] == [0,0], "recovery after malformed input")

    def so(name, items):
        result = lib.prepare_so_rows(items)
        if result is None:
            rows[name] = None
        else:
            active, statuses = result
            check(type(result) is tuple and type(active) is list and type(statuses) is list, name)
            check(all(type(pair) is tuple and pair[1] is items[pair[0]] for pair in active), name)
            rows[name] = {"active": [pair[0] for pair in active], "statuses": statuses}
    a,b,c = p(),d(q=3),p()
    a.so_status, b.so_status, c.so_status = lo, hi, 0
    so("so.empty", [])
    so("so.no_positive", [c,a])
    so("so.identity_repeat", [a,b,c,b])
    check(rows["so.identity_repeat"] == {"active":[1,3],"statuses":[lo,hi,0,hi]}, "request rows and object identity")
    wide_items = [a] * 1024 + [b] + [c] * 1022 + [b,b,a]
    key = "so.crosses_two_1024_boundaries"
    so(key, wide_items)
    record = rows[key]
    expected_statuses = [item.so_status for item in wide_items]
    check(record["active"] == [1024,2047,2048] and record["statuses"] == expected_statuses, key)
    record["status_count"] = len(record["statuses"])
    record["status_sha256"] = hashlib.sha256(b"".join(struct.pack(">i", n) for n in record.pop("statuses"))).hexdigest()
    for index, (first, bad) in enumerate(((b, object()), (b, None), (a,123))):
        try:
            lib.prepare_so_rows([first,bad])
        except (RuntimeError, TypeError) as error:
            # pybind11 may include the address of the offending object in debug builds.
            message = re.sub(r"0x[0-9a-fA-F]+", "<addr>", str(error))
            rows["so.bad_cast."+str(index)] = {"exception":type(error).__name__, "message":message}
        else:
            raise AssertionError("invalid pybind cast accepted")
    b.so_status = -1
    so("so.recovery", [a,b,c])
    check(rows["so.recovery"] is None, "no positive statuses")
    rows.update(upstream_checks(lib, original, p))
    return rows


def resource_folder(project):
    return project / ENGINE if (project / ENGINE / DRIVERS["PREPARE_SAMPLE"]).is_file() else project / "deepinfer/_dao"


def run_child(args, work, project, candidate):
    report = work / "result.json"
    cmd = [sys.executable, "-I", "-B", str(SCRIPT), "--child", str(work), "--original", str(args.original),
           "--project", str(project), "--native-source", str(args.native_source), "--report", str(report)]
    env = os.environ.copy()
    log = work / "starts"
    launcher = work / "furnace"
    launcher.write_text('#!/bin/sh\nprintf "%s\\n" "$1" >> ' + shlex.quote(str(log)) +
                        ('\nexec ' + shlex.quote(str(args.furnace)) + ' "$@"\n' if candidate else '\nexit 1\n'))
    launcher.chmod(0o700)
    env["DEEPINFER_DAO_FURNACE"] = str(launcher)
    if candidate:
        cmd.append("--candidate")
        for name, driver in DRIVERS.items():
            env["DEEPINFER_DAO_"+name+"_DRIVER"] = str(resource_folder(project) / driver)
    subprocess.run(cmd, cwd=work, env=env, check=True, timeout=650)
    paths = [Path(p).resolve() for p in log.read_text().splitlines()] if log.exists() else []
    if candidate:
        for driver in DRIVERS.values():
            check(resource_folder(project) / driver in paths, (driver, paths))
        for path in paths:
            check(path.is_relative_to(project), ("unexpected driver outside candidate", path, project))
    else:
        check(not paths, ("unexpected furnace in sealed run", paths))
    return json.loads(report.read_bytes()), dict(Counter(path.name for path in paths))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "project", "native-source", "furnace", "canon", "report", "child"):
        parser.add_argument("--"+name, type=Path)
    parser.add_argument("--list-sources", action="store_true")
    parser.add_argument("--candidate", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    sys.path.insert(0, str(SCRIPT.parent))
    if args.list_sources:
        print("\n".join(inputs()))
        return
    if not args.original or not args.report:
        parser.error("--original and --report are required")
    args.original = args.original.resolve()
    args.native_source = (args.native_source or args.project or args.original).resolve()
    if args.child:
        import torch
        import check_prepare_sample_callers
        torch.set_num_threads(1)
        lib = build(args.original, args.native_source, args.child, args.candidate)
        rows = observe(lib, args.original)
        callers = check_prepare_sample_callers.observe_callers(lib, args.original, args.project.resolve())
        args.report.write_text(json.dumps({"rows":rows,"callers":callers}, allow_nan=False, sort_keys=True))
        return
    import check_flops_callers
    source_hashes = {p: digest(args.original / p) for p in inputs()}
    native_hashes = {p:source_hashes[p] for p in check_flops_callers.sources()}
    signature = hashlib.sha256(json.dumps(native_hashes, sort_keys=True).encode()).hexdigest()
    check(signature == check_flops_callers.SOURCE_SIGNATURE, "sealed native reference changed")
    with tempfile.TemporaryDirectory(prefix="deepinfer-prepare-sample-") as tmp:
        root = Path(tmp)
        work = root / "sealed"
        work.mkdir()
        sealed, starts = run_child(args, work, args.original, False)
        result = dict(**sealed, cases=len(sealed["rows"]), caller_cases=len(sealed["callers"]),
                      sources_sha256=source_hashes, script_sha256=digest(SCRIPT),
                      caller_script_sha256=digest(SCRIPT.with_name("check_prepare_sample_callers.py")),
                      sealed_furnace_starts=starts)
        if args.project:
            args.project = args.project.resolve()
            args.furnace = Path(args.furnace or os.environ["DEEPINFER_DAO_FURNACE"]).resolve()
            work = root / "candidate"
            work.mkdir()
            delivered, starts = run_child(args, work, args.project, True)
            for section, records in sealed.items():
                check(delivered[section].keys() == records.keys(), (section, "case names"))
                for name, expected in records.items():
                    check(expected == delivered[section][name], (section, name, expected, delivered[section][name]))
            resources = resource_folder(args.project)
            product = [args.native_source / path for path in (SOURCE, FLOPS, TRANSPORT)]
            product += [resources/name for name in (*DRIVERS.values(), *PROGRAMS)]
            result.update(verification_ok=True, furnace_starts=starts, project_root=str(args.project),
                          native_source=str(args.native_source), driver_path=str(resources / DRIVERS["PREPARE_SAMPLE"]),
                          furnace_sha256=digest(args.furnace), product_sha256={p.name:digest(p) for p in product})
        if args.canon:
            result["canon_sha256"] = digest(args.canon)
    args.report.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    print(json.dumps({k:result[k] for k in ("cases","caller_cases","verification_ok","furnace_starts") if k in result}))


if __name__ == "__main__":
    main()
