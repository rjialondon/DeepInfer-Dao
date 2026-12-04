"""Compare ZOS request matching, decode inputs and sampling metadata with the frozen CPU source."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

SCRIPT = Path(__file__).resolve()
ENGINE = Path("csrc/engine")
SOURCE = ENGINE / "zos.cpp"
PRODUCER = ENGINE / "prepare_sample.cpp"
FLOPS = ENGINE / "flops_estimator.hpp"
TRANSPORT = ENGINE / "_sequence_transport.hpp"
DRIVERS = {"ZOS": "_zos_driver.dao", "PREPARE_SAMPLE": "_prepare_sample_driver.dao",
           "FLOPS_ESTIMATOR": "_flops_estimator_driver.dao"}


def check(condition, detail):
    if not condition:
        raise AssertionError(detail)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def native_sources():
    import check_flops_callers
    base = ENGINE / "input_metadata"
    return sorted(set(check_flops_callers.sources()) | {str(ENGINE / "zos.hpp")} | {
        str(base / name) for name in ("block_load_plan.hpp", "block_load_plan.cpp", "prepare_tensor_input_base.cpp",
                                      "prepare_tensor_input_v4.cpp")})


def sources():
    import check_zos_callers
    return sorted(set(native_sources()) | set(check_zos_callers.sources()))


def build(original, native_source, work, candidate):
    from model_runner_checks.native import extend_v4
    from worker_checks import native
    fixture = work / "inputs"
    build_dir = work / "build"
    for name in native_sources():
        dest = fixture / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        source = native_source if candidate and Path(name) == FLOPS else original
        shutil.copyfile(source / name, dest)
    actual = native_source if candidate else original
    for name in (SOURCE, PRODUCER, ENGINE / "zos.hpp"):
        dest = build_dir / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(actual / name, dest)
    if candidate:
        for name in (SOURCE, PRODUCER, FLOPS):
            check(digest(actual / name) != digest(original / name), ("candidate is sealed", name))
        shutil.copyfile(actual / TRANSPORT, build_dir / TRANSPORT)
    # Use complete source files, with real includes for SequenceMetadata, PrepareArgs,
    # the Engram lookup and the copy/refresh call sites. The existing Worker CPU fixture
    # supplies SchedulerOutputs and replaces device copies with CPU clones.
    for name in ("csrc/copy_streams.hpp", "csrc/engine/utils.hpp", "csrc/engine/scheduler.hpp"):
        (build_dir / name).write_text("#pragma once\n")
    (fixture / PRODUCER).write_text('namespace {}\n#include "csrc/engine/prepare_sample.cpp"\n')
    fragment = extend_v4(original, build_dir, native.CPP)
    partial = "namespace deepinfer::engine {\nPREPARE_ZOS\nUPDATE_ZOS\n}"
    check(fragment.count(partial) == 1, "Worker fixture ZOS inclusion changed")
    fragment = fragment.replace(partial, '#if 0\n' + partial + '\n#endif\n#include "csrc/engine/zos.cpp"')
    seq_bindings = (original / ENGINE / "pybind_sequence.cpp").read_text()
    decode_binding = native.between(seq_bindings, 'engine.def("prepare_decode_zos_inputs"', '    engine.def(\n')
    fragment = fragment.replace("PREPARE_BINDING", "PREPARE_BINDING\n" + decode_binding)
    marker = '    engine.def("make_sequence",'
    check(fragment.count(marker) == 1, marker)
    fragment = fragment.replace(marker, """
    engine.def("configure", [](Sequence &s, std::vector<int> blocks, std::vector<int> compressed, int state_id) {
        s.cache.block_table = std::move(blocks);
        s.input.compressed_tokens = SequenceData(std::move(compressed));
        s.cache.state_id = state_id;
    });
    engine.def("set_placeholder", [](SequenceMetadata &m, bool placeholder) { m.is_placeholder = placeholder; });
    engine.def("attach_metrics", [](SchedulerOutputs& out, py::object meta, std::string mode, int keep) {
        out.flops_estimator = std::make_shared<FlopsEstimator>(meta, mode, keep);
    });
""" + marker)
    binary = native.build(fixture, build_dir, fragment=fragment)
    return native.load_binary(binary)


def observe(lib, candidate):
    import torch
    from check_prepare_sample import tensor_value
    from worker_checks.native import make_seq
    rows = {}
    low, high = -(2**31), 2**31-1

    def tensor(values):
        return torch.tensor(values, dtype=torch.int32)

    def row(sid=1, *, q=2, k=4, blocks=(31,32,33), tokens=(2,5,7,9), compressed=(13,14,15,16),
            draft=(4,7), placeholder=False, state=12, slot=1):
        seq = make_seq(lib, sid, tokens=tokens, draft=draft, cache=2, slot=slot)
        lib.configure(seq, list(blocks), list(compressed), state)
        meta = lib.metadata(seq, False, q, k)
        lib.set_placeholder(meta, placeholder)
        return seq, meta

    def error(name, call, hint):
        try:
            call()
        except (RuntimeError, ValueError, IndexError, OverflowError, TypeError) as exc:
            text = str(exc).splitlines()[0]
            # c10 prefixes this macro with a timestamp and C++ source line.
            text = text.split("] Check failed: ", 1)[-1]
            check(hint in text, (name, hint, text))
            rows[name] = {"error": type(exc).__name__, "message": text}
            return
        raise AssertionError((name, "unexpected success"))

    def mapped(name, current, previous, pad, width, expected=None):
        result = lib.prepare_zos_inputs(current, previous, pad, width)
        record = [*(tensor_value(item) for item in result[:3]), result[3]]
        rows["map." + name] = record
        if expected is not None:
            check(([t.tolist() if t is not None else None for t in result[:3]] + [result[3]]) == expected, name)
        return record

    max_id = 2**63-1
    keys = [-(2**63), -1, 0, 2**53, 2**53+1, max_id-1, max_id]
    metas = [row(key, q=2+i, k=10+i)[1] for i,key in enumerate(keys)]
    a,b,c = metas[:3]
    prev_ph = row(0, placeholder=True)[1]
    current_ph = row(-1, placeholder=True)[1]
    mapped("empty", [], [], 0, 0, [None,None,None,False])
    mapped("padding_without_overlap", [], metas, 63, -1, [None,None,None,False])
    mapped("different_ids", [a], [b], 1, 1, [None,None,None,False])
    mapped("all_prev_placeholder", [c], [prev_ph], 2, 2, [None,None,None,False])
    mapped("same_duplicates_use_position", [a,a,b], [a,a,b], 5, 1, [[0,1,2,-1,-1],[2,2,3,1,1],[8,8,8,1,1],True])
    mapped("fallback_duplicate_uses_last", [b,a,a], [a,a,b], 3, 0, [[2,1,1],[3,2,2],[11,10,10],True])
    mapped("current_placeholder_matches_real", [current_ph], [b], 1, 0, [[0],[2],[4],True])
    mapped("previous_placeholder_does_not_shadow", [c,a], [c,prev_ph], 2, 1, [[0,-1],[4,2],[8,8],True])
    mapped("same_full_int64", metas, metas, 7, 0, [list(range(7)),list(range(2,9)),list(range(10,17)),True])
    for width in (-1,0,1,3):
        mapped("reordered_int64_" + str(width), metas[::-1], metas, 11, width,
               [list(reversed(range(7)))+[-1]*4,list(range(8,1,-1))+[1]*4,
                ([8]*7 if width>0 else list(range(16,9,-1)))+[1]*4,True])
    wide = [metas[i%7] for i in range(1086)]
    mapped("long_fallback_duplicates", wide[::-1], wide[:-1], 1091, 2)
    overflow = row(111, q=2,k=low)[1]
    mapped("int32_previous_k", [overflow], [overflow], 1, 1)
    error("map.short_padding", lambda: lib.prepare_zos_inputs(metas, [], 6, 3), "n_seq_with_padding")
    error("map.negative_padding", lambda: lib.prepare_zos_inputs([], [], -1, 3), "n_seq_with_padding")

    def decode(items, remap=None, *, block=4, blocks=3, width=3, ratio=1, ngram=0, need=True, pad=-29,
               sentinel=-91):
        args = lib.PrepareArgs()
        args.seq_metadata_list = items
        args.max_num_blocks, args.block_size = blocks, block
        args.max_ngram_size, args.engram_compressed_pad_token, args.image_sentinel = ngram, pad, sentinel
        return lib.prepare_decode_zos_inputs(args, remap, need, width, ratio)

    fields = ("q", "k", "cu_q", "state", "placeholder", "block_offsets", "block_tables", "input_ids",
              "fresh_ids", "ngram_ids", "window", "curr_fresh", "total_q")

    def observe_decode(name, items, remap=None, *, ignored_current=False, **kwargs):
        result = decode(items, remap, **kwargs)
        check(len(result)==len(fields), name)
        record = {}
        for key, value in zip(fields,result):
            if key == "total_q":
                record[key] = value
            elif key=="curr_fresh" and ignored_current:
                # A defined, zero-width window can have a null data pointer. The
                # sealed producer then leaves curr_fresh storage unwritten.
                check(value is not None and value.dtype==torch.int32 and list(value.shape)==[len(items),1], name)
                if candidate:
                    check(value.tolist()==[[kwargs.get("pad",-29)]]*len(items), "candidate fills padding")
                record[key] = {"dtype":"int32", "shape":list(value.shape), "compared":"shape only"}
            else:
                record[key] = tensor_value(value)
        rows["decode." + name] = record
        return result

    a=row(1, q=3, k=4, blocks=(4,8,12), compressed=(9,-91,12), state=7)[1]
    b=row(2, q=1, k=2, blocks=(21,22), tokens=(8,10,12), compressed=(55,), draft=(6,7), state=-9)[1]
    ph=row(3, q=1,k=1,blocks=(-4,),tokens=(27,),compressed=(),draft=(),placeholder=True,state=0)[1]
    observe_decode("empty_off", [])
    observe_decode("empty_remap", [], tensor([]), ngram=3, need=False)
    table = [100+i for i in range(16)]
    for table_name, lookup in (("raw",[]),("lookup",table)):
        lib.set_engram_lookup_table(lookup)
        for m in (None, tensor([-1,0]), tensor([2147483647,-3]), tensor([-1,-2])):
            tag = "packed" if m is None else "_".join(map(str,m.tolist()))
            result = observe_decode(table_name+"."+tag, [a,b], m, ngram=4, need=(m is None), ratio=2)
            if m is None:
                check(result[7].tolist()==[5,4,7,10], "packed tokens")
                check(result[9][0].tolist()==[12,-29,-29,-29], "image barrier")
            elif m[0]<0:
                check(result[8][0].tolist()==[5,4,7], "fresh drafts")
        observe_decode(table_name+".padded_placeholder", [a,b,ph], tensor([7,-1,-1]), ngram=3)
        # For max_ngram_size == 0, remap positions are purely sign flags even
        # if sequence data or the cached token index cannot be used.
        observe_decode(table_name+".matched_invalid_token_start", [row(1,k=0)[1]], tensor([0]), ngram=0)
    lib.set_engram_lookup_table([])
    observe_decode("ngram_one_empty_draft", [row(1,q=1,k=2,draft=())[1]], tensor([-1]),
                   ngram=1, width=1, ignored_current=True)
    mode = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    fill = torch.utils.deterministic.fill_uninitialized_memory
    try:
        torch.use_deterministic_algorithms(True)
        torch.utils.deterministic.fill_uninitialized_memory = True
        items = [row(idx,q=1,k=1,draft=(),compressed=(),placeholder=idx==2)[1] for idx in range(3)]
        result = observe_decode("zero_width_window_allocator_fill",items,tensor([-1,2,-1]),ngram=1,width=1)
        check(result[10].shape==(3,0) and result[11].tolist()==[[high],[high],[high]], "allocator fill")
    finally:
        torch.utils.deterministic.fill_uninitialized_memory = fill
        torch.use_deterministic_algorithms(mode, warn_only=warn)
    observe_decode("ngram_one_two_slots", [a,b], tensor([1,-1]), ngram=1)
    observe_decode("wide_history", [a,b], tensor([1,-1]), ngram=16)
    observe_decode("placeholder_without_overlap", [row(2,q=1,k=1,blocks=[-4],tokens=[27],placeholder=True)[1]], ngram=2)
    observe_decode("overlap_skips_query_check_on_matched", [row(9,q=4,k=6)[1]], tensor([0]), width=3)
    observe_decode("zero_blocks_after_compression", [row(1,q=1,k=1,blocks=())[1]], width=1, ratio=4)
    for k in (3,4,5,7,8,9):
        # Use matched rows so the logical page positions need no token allocation.
        observe_decode("block_boundary_"+str(k), [row(8,q=2,k=k)[1]], tensor([0]), ratio=2)
    large_q = [row(i,q=high,k=high,blocks=(i,))[1] for i in range(2)]
    # Keep this integer-width boundary safe even if a future implementation
    # mistakenly requests billions of elements. Dispatch intercepts the allocation.
    from math import prod
    from torch.utils._python_dispatch import TorchDispatchMode

    class LimitAllocation(TorchDispatchMode):
        def __torch_dispatch__(self, op, types, args=(), kwargs=None):
            if op == torch.ops.aten.empty.memory_format and prod(args[0]) > 1_000_000:
                raise AssertionError(("unexpected large allocation", args[0]))
            return op(*args, **(kwargs or {}))

    with LimitAllocation():
        error("decode.window_int32_size", lambda:decode([ph],tensor([0]),width=3,ngram=high),
              "negative dimension")
    for r in (0,1):
        tmp = [row(13,q=1,k=high,blocks=(9,))[1]]
        error("decode.max_k_int_boundary_"+str(r), lambda r=r: decode(tmp,tensor([r]),width=2), "max_k")
    error("decode.total_q_limit", lambda: decode(large_q,tensor([0,1]),width=1), "total_q")
    for name, kw, hint in (("block",{"block":0},"block_size"), ("max_blocks",{"blocks":0},"max_num_blocks"),
                           ("width",{"width":0},"max_seqlen_q"), ("ngram",{"ngram":-1},"max_ngram_size"),
                           ("ratio",{"ratio":0},"block_table_compress_ratio"),
                           ("divisibility",{"ratio":3},"block_table_compress_ratio")):
        error("decode.invalid_"+name,lambda kw=kw:decode([],**kw),hint)
    error("decode.max_blocks",lambda:decode([row(1,q=2,k=8)[1]],blocks=1), "max_num_blocks")
    error("decode.missing_pages",lambda:decode([row(1,q=2,k=8,blocks=())[1]]),"block_table.size")
    error("decode.missing_placeholder_page",lambda:decode([row(1,placeholder=True,blocks=())[1]]),"block_table.size")
    error("decode.negative_bound",lambda:decode([row(1,q=8,k=1)[1]]),"max_k")
    error("decode.zero_q",lambda:decode([row(1,q=0,k=1)[1]]),"seqlen_q")
    error("decode.large_packed_q",lambda:decode([row(1,q=4,k=5)[1]]),"seqlen_q")
    error("decode.bad_token_start",lambda:decode([row(1,q=3,k=2)[1]]),"token_start")
    error("decode.token_start_past_end",lambda:decode([row(1,q=1,k=5)[1]]),"token_start")
    error("decode.packed_short_drafts",lambda:decode([row(1,q=3,k=4,draft=(4,))[1]]),"draft_tokens.size")
    error("decode.packed_empty_compressed",lambda:decode([row(1,compressed=())[1]],ngram=1),"compressed.empty()")
    for name, m, hint in (("device",torch.empty(2,device="meta",dtype=torch.int32),"device"),
                          ("dtype",torch.tensor([0,1],dtype=torch.long),"scalar_type"),
                          ("stride",tensor([0,0,1,1])[::2],"contiguous"),
                          ("rank",tensor([[0,1]]),"dim"), ("length",tensor([0]),"numel")):
        error("decode.remap_"+name,lambda m=m:decode([a,b],m),hint)
    error("decode.block_before_remap_dtype",lambda:decode([row(1,blocks=())[1]],torch.tensor([0])),"block_table.size")
    for flag in (-1,0):
        error("decode.short_overlap_drafts_"+str(flag),lambda:decode([row(1,q=1,k=2,draft=())[1]],tensor([flag])),"draft_tokens.size")
        error("decode.empty_overlap_compressed_"+str(flag),lambda:decode([row(1,compressed=())[1]],tensor([flag]),ngram=3),
              "compressed.empty()")
        lib.set_engram_lookup_table([0,1,2])
        for bad in (-1,3):
            error(f"decode.lookup_{flag}_{bad}",lambda bad=bad:decode([row(1,draft=(1,bad))[1]],tensor([flag]),ngram=2),"token_id")
        lib.set_engram_lookup_table([])

    def snapshot(schedule, seqs, metadata, matcher):
        return dict(lengths=schedule.seqlens_q, pending=[s.pending for s in seqs],
                    metadata=[dict(id=m.seq_id,q=m.seqlen_q,k=m.seqlen_k,read=m.read_slot,write=m.write_slot,
                                   last=m.last_output_token,so=m.so_status,matched=m.so_matcher is matcher,
                                   golden=m.golden,accepted=m.last_accepted_token,draft=m.last_next_n_token) for m in metadata])

    def bundle(ids=(400,401), initial=(2,2)):
        owned = [row(k, slot=i+4) for i,k in enumerate(ids)]
        seqs = [v[0] for v in owned]
        metadata = [v[1] for v in owned]
        sched = lib.schedule(seqs,list(initial),False)
        marker = object()
        for i,seq in enumerate(seqs):
            lib.feedback(seq,9+i,4+i,75+i,[6,8],[1],[3,4,5,6,7],2,marker,[])
        return sched,seqs,metadata,marker

    for tag, qs, remap in (("remap_mask",tensor([3,1]),tensor([0,-1])),
                           ("flat_rank2",tensor([[3,1,88]]),tensor([[1],[-1],[77]])),
                           ("negative_and_zero_q",tensor([-1,0]),tensor([0,-9])),
                           ("int32_add",tensor([high,1]),tensor([-1,0]))):
        sched,seqs,metadata,marker=bundle()
        sched.update_metadata_for_sampling_zos(metadata,qs,remap,2)
        rows["update."+tag]=snapshot(sched,seqs,metadata,marker)
    sched,seqs,metadata,marker=bundle(initial=(2,2))
    wrong=row(220)[1]
    error("update.second_id",lambda:sched.update_metadata_for_sampling_zos([metadata[0],wrong],tensor([3,1]),tensor([0,0]),2),
          "seq_id")
    partial=snapshot(sched,seqs,metadata,marker)
    check(partial["lengths"]==[3,2] and partial["pending"]==[False,True] and metadata[0].read_slot==4,"partial second ID")
    rows["update.partial_second_id"]=partial
    sched.update_metadata_for_sampling_zos(metadata,tensor([3,1]),tensor([0,0]),2)
    rows["update.retry_second_id"]=snapshot(sched,seqs,metadata,marker)
    check([m.read_slot for m in metadata]==[0,5] and [m.write_slot for m in metadata]==[4,5],"retry consumes slot twice")
    for tag, qs, mp, keep, hint in (
        ("schedule_count",tensor([]),tensor([]),1,"scheduled_seqs.size"),
        ("noncpu_q",torch.empty(2,device="meta",dtype=torch.int32),tensor([1,1]),2,"device"),
        ("noncpu_remap",tensor([1,1]),torch.empty(2,device="meta",dtype=torch.int32),2,"device"),
        ("q_dtype",torch.tensor([1,1],dtype=torch.float32),tensor([]),2,"scalar_type"),
        ("remap_dtype",tensor([1,2]),torch.tensor([0,1],dtype=torch.long),2,"scalar_type"),
        ("q_stride",tensor([3,4,5,6])[::2],tensor([1,1]),2,"contiguous"),
        ("remap_stride",tensor([2,3]),tensor([3,4,5,6])[::2],2,"contiguous"),
        ("short_q",tensor([1]),tensor([0,1]),2,"numel"),
        ("short_remap",tensor([1,2]),tensor([0]),2,"numel"),
    ):
        sched,seqs,metadata,marker=bundle()
        before=snapshot(sched,seqs,metadata,marker)
        error("update."+tag,lambda:sched.update_metadata_for_sampling_zos(metadata[:keep],qs,mp,2),hint)
        after=snapshot(sched,seqs,metadata,marker)
        check(before==after,tag)
    sched=lib.schedule([],[],False)
    sched.update_metadata_for_sampling_zos([],tensor([]),tensor([]),0)
    rows["update.empty"]=sched.seqlens_q
    # Updating a length-zero vector to two requests is observable even when the
    # second request fails validation before refresh.
    sched,seqs,metadata,marker=bundle(initial=())
    error("update.resize_before_mismatch",lambda:sched.update_metadata_for_sampling_zos([metadata[0],wrong],tensor([1,2]),tensor([-1,-1]),0),"seq_id")
    rows["update.resized_state"]=snapshot(sched,seqs,metadata,marker)
    return rows


def resource_folder(project):
    source = project / ENGINE
    return source if (source / DRIVERS["ZOS"]).is_file() else project / "deepinfer/_dao"


def child(args, work, candidate):
    project = args.project if candidate else args.original
    cmd = [sys.executable, "-I", "-B", str(SCRIPT), "--child", str(work),
           "--original", str(args.original), "--project", str(project), "--native-source", str(args.native_source),
           "--report", str(work / "rows.json")]
    starts = work / "starts"
    launcher = work / "furnace"
    launch = "exec " + shlex.quote(str(args.furnace)) + ' "$@"' if candidate else "exit 1"
    launcher.write_text('#!/bin/sh\nprintf "%s\\n" "$1" >> ' + shlex.quote(str(starts)) + "\n" + launch + "\n")
    launcher.chmod(0o700)
    env = dict(os.environ, DEEPINFER_DAO_FURNACE=str(launcher))
    if candidate:
        cmd.append("--candidate")
        for name, driver in DRIVERS.items():
            env["DEEPINFER_DAO_"+name+"_DRIVER"] = str(resource_folder(project) / driver)
    subprocess.run(cmd, cwd=work, env=env, check=True, timeout=700)
    paths = [Path(line).resolve() for line in starts.read_text().splitlines()] if starts.exists() else []
    if candidate:
        check(all(path.is_relative_to(project) for path in paths), ("driver outside project",paths,project))
        for name in ("ZOS", "PREPARE_SAMPLE"):
            check(resource_folder(project) / DRIVERS[name] in paths, (name, paths))
    else:
        check(not paths, ("furnace called by sealed stack",paths))
    return json.loads((work / "rows.json").read_bytes()), dict(Counter(p.name for p in paths))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "project", "native-source", "furnace", "canon", "report", "child"):
        parser.add_argument("--"+name, type=Path)
    parser.add_argument("--candidate", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--list-sources", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(SCRIPT.parent))
    if args.list_sources:
        print("\n".join(sources()))
        return
    if args.original is None or args.report is None:
        parser.error("--original and --report are required")
    args.original = args.original.resolve()
    args.native_source = (args.native_source or args.project or args.original).resolve()
    if args.child:
        import torch
        from check_zos_callers import observe_callers
        torch.set_num_threads(1)
        lib = build(args.original, args.native_source, args.child, args.candidate)
        direct = observe(lib, args.candidate)
        callers = observe_callers(lib, args.original, args.project.resolve())
        args.report.write_text(json.dumps(dict(rows=direct, callers=callers), sort_keys=True, allow_nan=False))
        return
    hashes = {path:digest(args.original / path) for path in sources()}
    native_hash = hashlib.sha256(json.dumps({p:hashes[p] for p in native_sources()},sort_keys=True).encode()).hexdigest()
    check(native_hash == "775cce3942b02d1301f1898c6e8b6959a99f52e368a1e17253c17b477630a271", "native baseline changed")
    with tempfile.TemporaryDirectory(prefix="deepinfer-zos-") as root:
        work = Path(root) / "sealed"
        work.mkdir()
        sealed, starts = child(args, work, False)
        result = dict(**sealed, cases=len(sealed["rows"]), caller_cases=len(sealed["callers"]), sources_sha256=hashes,
                      script_sha256=digest(SCRIPT), caller_script_sha256=digest(SCRIPT.with_name("check_zos_callers.py")),
                      sealed_furnace_starts=starts)
        if args.project:
            args.project = args.project.resolve()
            args.furnace = Path(args.furnace or os.environ["DEEPINFER_DAO_FURNACE"]).resolve()
            work = Path(root) / "candidate"
            work.mkdir()
            actual, starts = child(args, work, True)
            for section in ("rows", "callers"):
                check(actual[section].keys()==sealed[section].keys(),(section,"case names"))
                for key, expected in sealed[section].items():
                    check(expected==actual[section][key],(section,key,expected,actual[section][key]))
            resources = resource_folder(args.project)
            files = [args.native_source / p for p in (SOURCE, PRODUCER, FLOPS, TRANSPORT)]
            files.extend(resources / p for p in (*DRIVERS.values(),"zos.dao","prepare_sample.dao","flops_estimator.dao"))
            result.update(verification_ok=True, furnace_starts=starts, project_root=str(args.project),
                          native_source=str(args.native_source), driver_path=str(resources / DRIVERS["ZOS"]),
                          furnace_sha256=digest(args.furnace), product_sha256={p.name:digest(p) for p in files})
        if args.canon:
            result["canon_sha256"] = digest(args.canon)
    args.report.write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)+"\n")
    print(json.dumps({k:result[k] for k in ("cases","caller_cases","verification_ok","furnace_starts") if k in result}))


if __name__ == "__main__":
    main()
