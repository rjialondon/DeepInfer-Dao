"""Compare FLOPs actually published by the native sampler input producer on CPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace

SCRIPT = Path(__file__).resolve()
ENGINE = Path("csrc/engine")
HEADER = ENGINE / "flops_estimator.hpp"
TRANSPORT = ENGINE / "_sequence_transport.hpp"
DRIVER = "_flops_estimator_driver.dao"
PROGRAM = "flops_estimator.dao"
SOURCE_SIGNATURE = "f1ed402b08c60d127bd05c25f7081b18fc0c3228ff0bcc80a664bca0ba706e9b"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, details):
    if not condition:
        raise AssertionError(details)


def sources():
    # This is the set used by the worker fixture to build the sealed sampler and
    # real SequenceMetadata/SchedulerOutputs types. Its public path list is also
    # used to prepare sparse CI snapshots without importing torch.
    engine = (
        "prepare_sample.cpp", "prepare_sample.hpp", "sequence.hpp", "pybind_output.cpp",
        "input_metadata/prepare_tensor_input.hpp", "flops_estimator.hpp",
        "zos.cpp", "process_output.hpp", "scheduler.hpp", "pybind_scheduler.cpp", "pybind_sequence.cpp",
    )
    return sorted([str(ENGINE / p) for p in engine] + ["csrc/utils/object_pool.hpp"])


def metadata():
    shared = SimpleNamespace(index_candidate_blocks=[0, 2, 0], index_candidate_block_size=[1, 3, 1],
                             is_kv_source_list=[True, True, True], is_index_source_list=[False, True, False],
                             is_index_k_source_list=[False, True, False])
    return SimpleNamespace(n_layer=3, n_prefill_layer=1, n_embed=48, n_head=4, q_lora_rank=17, q_head_dim=8,
                           o_head_dim=13, n_wv_group=2, window_size=5, shared_layer_metadata=shared,
                           kv_compress_ratio_list=[1, 2, 4], topk_tokens=[0, 4, 0], index_attn_num_heads=[0, 3, 0],
                           index_attn_head_dim=[0, 7, 0], has_packed_kv_list=[True]*3, use_swa_list=[True]*3,
                           indexer_use_kproj_list=[False, True, False], moe_intermediate_size=32, moe_top_k=2,
                           n_shared_experts=1, n_routed_experts=7, hc_enabled=True, hc_shifted=True, hc_mult=2,
                           engram_cfg={"n_embed_per_ngram": [7, 11], "engram_layer_ids": [0, 2]}, vocab_size=113)


def build(original, native_source, folder, candidate):
    from worker_checks import native
    fixture = folder / "inputs"
    build_dir = folder / "build"
    for name in sources():
        selected = original / name
        if candidate and name in {str(HEADER), str(ENGINE / "prepare_sample.cpp")}:
            selected = native_source / name
            if name != str(HEADER):
                require(selected.read_bytes() == (original / name).read_bytes(), name)
        target = fixture / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(selected, target)
    if candidate:
        require((fixture / HEADER).read_bytes() != (original / HEADER).read_bytes(), "sealed estimator in candidate")
        target = build_dir / TRANSPORT
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(native_source / TRANSPORT, target)
    marker = '    engine.def("make_sequence",'
    require(native.CPP.count(marker) == 1, "worker native fixture")
    # Preserve the original scheduler and sampler bindings. Expose only the two
    # pieces of state a real schedule would populate before reaching the sampler.
    extra = '''
    engine.def("attach_metrics", [](SchedulerOutputs& out, py::object meta, std::string mode, int keep) {
        out.flops_estimator = std::make_shared<FlopsEstimator>(meta, mode, keep);
    });
    engine.def("drop_metrics", [](SchedulerOutputs& out) { out.flops_estimator.reset(); });
    engine.def("set_swa", [](SequenceMetadata& seq, int start) { seq.swa_valid_start = start; });
'''
    binary = native.build(fixture, build_dir, fragment=native.CPP.replace(marker, extra + marker))
    return native.load_binary(binary)


def observe(lib):
    import torch
    from worker_checks.native import make_seq
    keep = 4
    model = metadata()
    prefill = [(4, 8, 15, 0), (5, 12, 14, 3)]
    decode = [(3, 12, 12, 0), (2, 7, 7, 0)]
    answers = {}
    def row(values, prompt, index):
        q, k, length, start = values
        seq = make_seq(lib, index + 1, tokens=range(1, length + 1), cache=max(0, k - q))
        meta = lib.metadata(seq, prompt, q, k)
        lib.set_swa(meta, start)
        return meta
    def current(out):
        return [struct.pack(">d", v).hex() for v in (out.attn_tflops, out.total_tflops)]
    def succeeded(result, out):
        return {
            "metric_bits": current(out), "selected": result.selected_token_indices.tolist(),
            "sample_positions": result.driver.kernel.sample_positions.tolist(),
            "decode_q": None if result.decode is None else result.decode.mtp_seqlens_q.tolist(),
            "counts": [round(out.attn_tflops * 1e12), round(out.total_tflops * 1e12)],
        }

    def run(label, out, values, prompt, mode, *, width=0, mixed=False, failure=None):
        entries = [row(values[i], prompt if not mixed or i == 0 else not prompt, i) for i in range(len(values))]
        try:
            result = lib.prepare_sampler_inputs(entries, width, getattr(lib.YocoPrefillTruncationMode, mode.upper()),
                                                keep, out)
        except RuntimeError as error:
            message = str(error).splitlines()[0]
            require(failure is not None and failure in message, (label, message))
            # C10 prefixes failed comparisons with a per-run timestamp and build location.
            # Keep the original diagnostic after the prefix and the visible counters.
            detail = message.split("] Check failed: ", 1)[-1]
            answers[label] = {"exception": type(error).__name__, "message": detail, "metric_bits": current(out)}
        else:
            require(failure is None, label)
            answers[label] = succeeded(result, out)

    for mode in ("off", "mask", "compact"):
        out = lib.schedule([], [])
        lib.attach_metrics(out, model, mode, keep)
        for i, one in enumerate(prefill):
            run(f"{mode}.prompt.{i}", out, [one], True, mode)
        run(f"{mode}.prompt.batch", out, prefill, True, mode)
        expected_sum = [sum(pair) for pair in zip(*(answers[f"{mode}.prompt.{i}"]["counts"] for i in range(2)))]
        require(answers[f"{mode}.prompt.batch"]["counts"] == expected_sum, "per-sequence aggregation")
        run(f"{mode}.decode.batch", out, decode, False, mode)
        run(f"{mode}.repeat.prompt", out, prefill, True, mode)
        require(answers[f"{mode}.prompt.batch"] == answers[f"{mode}.repeat.prompt"], "fields overwritten on reuse")
        if mode == "compact":
            # This second row fails before the aggregate is published.
            run("compact.invalid_swa_second", out, [decode[0], (2, 7, 7, 6)], True, mode,
                failure="invalid SWA valid start")
            require(current(out) == answers["compact.prompt.batch"]["metric_bits"], "premature metric publication")
            run("compact.mixed", out, prefill, True, mode, mixed=True, failure="Mixed prefill and decode batches")
            require(current(out) == answers["compact.prompt.batch"]["metric_bits"], "mixed batch partially published")
            # This width/draft mismatch is detected after both counters have been published.
            run("compact.late_sampling_failure", out, decode, False, mode, width=2,
                failure="last_next_n_token must use the fixed per-request width")
            require(current(out) == answers["compact.decode.batch"]["metric_bits"], "unset metrics after late failure")
            run("compact.recovered", out, prefill, True, mode)
            lib.drop_metrics(out)
            run("metrics_disabled", out, decode, False, mode)
            require(current(out) == answers["compact.prompt.batch"]["metric_bits"], "stats disabled wrote metrics")
    require(len({tuple(answers[s+".prompt.batch"]["metric_bits"]) for s in ("off", "mask", "compact")}) == 3,
            "mode did not change prefill FLOPs")
    require(len({tuple(answers[s+".decode.batch"]["metric_bits"]) for s in ("off", "mask", "compact")}) == 1,
            "decode changed by prefill mode")

    # The optimistic scheduling step allocates four decode rows. Real ZOS
    # correction reassigns two rows to the second request without changing
    # that total. The sampler must charge their new q/k lengths.
    seqs = [make_seq(lib, i + 11, tokens=range(1, 21), slot=i + 1, cache=cache, draft=[70, 71])
            for i, cache in enumerate([1, 16])]
    optimistic = [3, 1]
    entries = [lib.metadata(s, False, q, q + s.cache_len) for s, q in zip(seqs, optimistic)]
    sched = lib.schedule(seqs, optimistic)
    lib.attach_metrics(sched, model, "off", keep)
    def sample(label):
        result = lib.prepare_sampler_inputs(entries, 2, lib.YocoPrefillTruncationMode.OFF, keep, sched)
        answers[label] = succeeded(result, sched) | {
            "scheduler_q": sched.seqlens_q,
            "native_qk": [[m.seqlen_q, m.seqlen_k] for m in entries],
        }
    sample("zos.optimistic")
    sched.update_metadata_for_sampling_zos(entries, torch.tensor([1, 3], dtype=torch.int32),
                                          torch.tensor([0, 1], dtype=torch.int32), 2)
    sample("zos.corrected")
    before, after = answers["zos.optimistic"], answers["zos.corrected"]
    require(before["native_qk"] == [[3, 4], [1, 17]] and after["native_qk"] == [[1, 2], [3, 19]], "q/k correction")
    require(before["selected"] == after["selected"] and before["metric_bits"] != after["metric_bits"],
            "same row count must expose changed attention workload")
    return answers


def run_child(args, work, candidate, driver=None):
    output = work / "report.json"
    cmd = [sys.executable, "-I", "-B", str(SCRIPT), "--original", str(args.original),
           "--native-source", str(args.native_source or args.original), "--child", str(work), "--report", str(output)]
    env = os.environ.copy()
    if candidate:
        cmd += ["--candidate"]
        log = work / "starts.txt"
        launcher = work / "furnace"
        launcher.write_text('#!/bin/sh\nprintf "%s\\n" "$1" >> ' + shlex.quote(str(log)) +
                            '\nexec ' + shlex.quote(str(args.furnace)) + ' "$@"\n')
        launcher.chmod(0o700)
        env.update(DEEPINFER_DAO_FURNACE=str(launcher), DEEPINFER_DAO_FLOPS_ESTIMATOR_DRIVER=str(driver))
    subprocess.run(cmd, cwd=work, env=env, check=True, timeout=600)
    starts = 0
    if candidate:
        paths = log.read_text().splitlines()
        require(paths and all(Path(p).resolve() == driver for p in paths), ("unexpected driver", paths))
        starts = len(paths)
    return json.loads(output.read_bytes()), starts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("original", "project", "native-source", "furnace", "canon", "report", "child"):
        parser.add_argument("--"+option, type=Path)
    parser.add_argument("--list-sources", action="store_true")
    parser.add_argument("--candidate", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.list_sources:
        print("\n".join(sources()))
        return
    if not args.original or not args.report:
        parser.error("--original and --report are required")
    args.original = args.original.resolve()
    args.native_source = (args.native_source or args.project or args.original).resolve()
    if args.child:
        sys.path.insert(0, str(SCRIPT.parent))
        rows = observe(build(args.original, args.native_source, args.child, args.candidate))
        args.report.write_text(json.dumps(rows, sort_keys=True, allow_nan=False))
        return
    source_hashes = {p: digest(args.original / p) for p in sources()}
    signature = hashlib.sha256(json.dumps(source_hashes, sort_keys=True).encode()).hexdigest()
    require(signature == SOURCE_SIGNATURE, "sealed sampler, sequence or estimator has changed")
    with tempfile.TemporaryDirectory(prefix="deepinfer-flops-callers-") as temporary:
        root = Path(temporary)
        work = root / "sealed"
        work.mkdir()
        rows, _ = run_child(args, work, False)
        report = dict(cases=len(rows), rows=rows, sources_sha256=source_hashes, script_sha256=digest(SCRIPT))
        if args.project:
            args.project = args.project.resolve()
            args.furnace = Path(args.furnace or os.environ["DEEPINFER_DAO_FURNACE"]).resolve()
            resources = (args.project / ENGINE if (args.project / ENGINE / DRIVER).is_file() else
                         args.project / "deepinfer/_dao")
            driver = (resources / DRIVER).resolve()
            work = root / "candidate"
            work.mkdir()
            actual, starts = run_child(args, work, True, driver)
            require(actual == rows, {k:(v, actual.get(k)) for k,v in rows.items() if actual.get(k)!=v})
            report.update(verification_ok=True, furnace_starts=starts, furnace_sha256=digest(args.furnace),
                          project_root=str(args.project), native_source=str(args.native_source), driver_path=str(driver),
                          product_sha256={name:digest(file) for name,file in (
                              (HEADER.name,args.native_source/HEADER), (TRANSPORT.name,args.native_source/TRANSPORT),
                              (DRIVER,driver), (PROGRAM,resources/PROGRAM))})
        if args.canon:
            report["canon_sha256"] = digest(args.canon)
    args.report.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    print(json.dumps({k:report[k] for k in ("cases", "verification_ok", "furnace_starts") if k in report}))


if __name__ == "__main__":
    main()
