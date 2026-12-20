"""Compare the sealed and Dao native tensor-input base in real CPU ATen storage."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import shlex
import shutil
import subprocess
import sys
import tempfile

SCRIPT = Path(__file__).resolve()
ENGINE = Path("csrc/engine")
BASE = ENGINE / "input_metadata"
SOURCE = BASE / "prepare_tensor_input_base.cpp"
TRANSPORT = ENGINE / "_sequence_transport.hpp"
SOURCE_SHA = "e4c4e6069598ab1065263b734ae10cba41542f507b2dc834fc2a5b07a5aad69c"
DRIVER = "_prepare_tensor_input_base_driver.dao"
PROGRAM = "prepare_tensor_input_base.dao"
DRIVER_ENV = "DEEPINFER_DAO_PREPARE_TENSOR_INPUT_BASE_DRIVER"
CALLER_SCRIPT = SCRIPT.with_name("check_tensor_input_base_callers.py")

CPP_BINDINGS = r"""
    engine.def("configure_base", [](Sequence& seq, std::vector<int> blocks, std::vector<int> compressed, int state_id) {
        seq.cache.block_table = std::move(blocks);
        seq.input.compressed_tokens = SequenceData(std::move(compressed));
        seq.cache.state_id = state_id;
    });
    engine.def("set_placeholder", [](SequenceMetadata& m, bool placeholder) { m.is_placeholder = placeholder; });
    engine.def("get_engram_lookup_table", &get_engram_lookup_table);
    engine.def("fill_engram_row", [](torch::Tensor out, int pos, const std::vector<int>& compressed,
                    const std::vector<int>& drafts, const std::vector<int>& lookup, int width, int pad, int image) {
        fill_engram_row(out.mutable_data_ptr<int32_t>(), pos, compressed, drafts, lookup, width, pad, image);
    });
    engine.def("alias_engram_row", [](const std::string& storage, int offset, int pos, std::vector<int> compressed,
                    std::vector<int> drafts, std::vector<int> lookup, int width, int pad, int image) {
        auto& target = storage == "compressed" ? compressed : storage == "drafts" ? drafts : lookup;
        TORCH_CHECK(offset >= 0 && width >= 0 && offset + width <= target.size());
        fill_engram_row(target.data() + offset, pos, compressed, drafts, lookup, width, pad, image);
        return py::make_tuple(compressed, drafts, lookup);
    });
    engine.def("make_paged_block_load_plan", [](const PrepareArgs& args, int ratio) {
        const auto plan = make_paged_block_load_plan(args, ratio);
        return py::make_tuple(plan.segments, plan.total_k);
    });
    engine.def("allocated_options", [](torch::Tensor prototype) {
        auto result = torch::empty({0}, pinned(prototype.scalar_type()));
        return result;
    });
    engine.def("get_or_create_tensor", [](const py::dict& d, bool has_out, const py::str& name,
                    const std::vector<int64_t>& shape, torch::Tensor prototype) {
        return get_or_create_tensor(d, has_out, name, shape, prototype.scalar_type());
    });
    engine.def("prepare_prompt_base", &prepare_prompt_base);
    engine.def("prepare_decode_base", &prepare_decode_base);
    engine.def("fill_positions", &fill_positions);
    engine.def("fill_ngram_token_ids", &fill_ngram_token_ids);
    engine.def("fill_decode_context_lens", &fill_decode_context_lens);
    engine.def("fill_decode_block_tables", &fill_decode_block_tables);
    engine.def("fill_decode_query_indices", &fill_decode_query_indices);
"""


def require(condition, detail):
    if not condition:
        raise AssertionError(detail)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def native_sources():
    from check_flops_callers import sources as worker_sources

    return sorted(set(worker_sources()) | {
        str(BASE / name) for name in ("block_load_plan.hpp", "block_load_plan.cpp",
                                     "prepare_tensor_input_v4.cpp", SOURCE.name)
    })


def sources():
    from check_tensor_input_base_callers import sources as caller_sources

    return sorted(set(native_sources()) | set(caller_sources()))


def build(original, native_source, work, candidate, *, v4_source=None, extra_bindings=""):
    from model_runner_checks.native import extend_v4
    from worker_checks import native

    build_dir = work / "build"
    fragment = extend_v4(original, build_dir, native.CPP)
    if v4_source is not None:
        shutil.copyfile(v4_source, build_dir / BASE / "prepare_tensor_input_v4.cpp")
    if candidate or v4_source is not None:
        shutil.copyfile(native_source / TRANSPORT, build_dir / TRANSPORT)
    if candidate:
        current = native_source / SOURCE
        require(digest(current) != SOURCE_SHA, "candidate is the untouched tensor-input base")
        code = current.read_text()
        require(code.count(".pinned_memory(true)") == 1, "CPU allocator fixture anchor moved")
        (build_dir / SOURCE).write_text(code.replace(".pinned_memory(true)", ".pinned_memory(false)"))
    binding = (original / ENGINE / "pybind_sequence.cpp").read_text()
    sequence_data = native.between(binding, 'py::class_<SequenceData>(engine, "SequenceData")', "    auto sequence =")
    sequence_data = sequence_data.replace('"SequenceData")', '"SequenceData", py::module_local())', 1)
    start = 'py::class_<SequenceMetadata>(engine, "SequenceMetadata")'
    ctor = binding.split(start, 1)[1].split('.def_property_readonly("request_id"', 1)[0]
    metadata = r"""
        .def_readonly("state_id", &SequenceMetadata::state_id)
        .def_property_readonly("block_table", [](const SequenceMetadata& m) { return m.block_table; })
        .def_property_readonly("raw_tokens", [](const SequenceMetadata& m) { return m.seq_data->token_ids; })
        .def_property_readonly("compressed_tokens", [](const SequenceMetadata& m) { return m.compressed_seq_data->token_ids; })
    """
    fragment = fragment.replace('    py::class_<Sequence,SequencePtr>', sequence_data + '    py::class_<Sequence,SequencePtr>')
    fragment = fragment.replace("        META_PROPERTIES", metadata + ctor + "        META_PROPERTIES")
    fragment = fragment.replace('    engine.def("make_sequence",', CPP_BINDINGS + extra_bindings + '    engine.def("make_sequence",')
    return native.load_binary(native.build(original, build_dir, fragment=fragment))


def error_text(exc):
    return str(exc).splitlines()[0].split("] Check failed: ", 1)[-1]


def observe(lib):
    import torch
    from check_prepare_sample import tensor_value
    from worker_checks.native import make_seq

    rows = {}
    pad, mark, untouched = -51, -7, -371
    low, high = -(2**31), 2**31 - 1

    def values(d):
        return {key: tensor_value(val) if isinstance(val, torch.Tensor) else val for key, val in d.items()}

    def item(sid, *, raw, compressed=None, q, k, is_prompt=False, drafts=(), blocks=(), placeholder=False):
        seq = make_seq(lib, sid, tokens=raw, draft=drafts, cache=0)
        lib.configure_base(seq, list(blocks), list(raw if compressed is None else compressed), sid + 21)
        meta = lib.metadata(seq, is_prompt, q, k)
        lib.set_placeholder(meta, placeholder)
        return meta

    def args(seqs, *, prompt=False, force=False, width=0, block_size=4, max_blocks=4, out=None,
             padding=pad, sentinel=mark):
        config = lib.PrepareArgs()
        config.seq_metadata_list = seqs
        config.is_prompt = prompt
        config.force_load_balance = force
        config.max_ngram_size = width
        config.engram_compressed_pad_token = padding
        config.image_sentinel = sentinel
        config.block_size = block_size
        config.max_num_blocks = max_blocks
        config.out = out
        return config

    def fault(label, func, hint, state=None, exception=None):
        try:
            func()
        except (RuntimeError, KeyError, TypeError, ValueError, IndexError) as exc:
            message = error_text(exc)
            require(hint in message and (exception is None or type(exc).__name__ == exception),
                    (label, hint, exception, type(exc).__name__, message))
            result = {"error": type(exc).__name__, "message": message}
            if state is not None:
                result["state"] = values(state)
            rows[label] = result
            return
        raise AssertionError((label, "unexpected success"))

    for dtype in (torch.int32, torch.bool, torch.float32, torch.int64):
        proto = torch.empty(0, dtype=dtype)
        allocated = lib.allocated_options(proto)
        require(allocated.device.type == "cpu" and allocated.dtype == dtype and not allocated.is_pinned(), dtype)
        rows[f"pinned-fixture.{dtype}"] = tensor_value(allocated)

    i32 = torch.empty(0, dtype=torch.int32)
    for has_out in (False, True):
        key = "input-裁"
        original = torch.tensor([[11, 12], [21, 22]], dtype=torch.int32).t()
        target = {key: original, "unchanged": 13}
        actual = lib.get_or_create_tensor(target, has_out, key, [2, 2], i32)
        require((actual.data_ptr() == original.data_ptr()) == has_out, has_out)
        require(target[key].data_ptr() == actual.data_ptr(), has_out)
        if not has_out:
            actual.fill_(71)
        rows[f"tensor.create.{has_out}"] = [values(target), list(actual.stride())]
    for shape in ([], [0], [2, 0], [0, 2, 3]):
        d = {}
        tensor = lib.get_or_create_tensor(d, False, "new", shape, i32)
        tensor.fill_(97)
        rows[f"tensor.shape.{shape}"] = values(d)
    fault("tensor.reuse-shape", lambda: lib.get_or_create_tensor({"x":torch.zeros(2)}, True, "x", [3], i32),
          "vs expected size")
    fault("tensor.reuse-type", lambda: lib.get_or_create_tensor({"x":torch.zeros(2)}, True, "x", [2], i32),
          "ret.scalar_type() == dtype")
    fault("tensor.reuse-missing", lambda: lib.get_or_create_tensor({}, True, "x", [1], i32), "x", exception="KeyError")
    fault("tensor.create-negative", lambda: lib.get_or_create_tensor({}, False, "x", [-1], i32), "negative dimension")

    table = [67, 71, mark, 79, high]
    changes = []
    for lookup in ([],table,[]):
        lib.set_engram_lookup_table(lookup)
        changes.append(lib.get_engram_lookup_table())
    rows["lookup.replaced"] = changes
    for lookup in ([],table):
        lib.set_engram_lookup_table(lookup)
        require(lib.get_engram_lookup_table() == lookup, "lookup copy")
        for index, (pos, compressed, drafts, width, pad_value, image) in enumerate((
            (-1, [1,2], [], 5, pad, mark),
            (0, [high], [], 5, low, mark),
            (2, [11,mark,13], [], 5, pad, mark),
            (3, [17,18,19], [2,1], 6, pad, mark),
            (4, [17,18,mark], [1,4], 7, pad, mark),
            (1, [], [4,3], 3, pad, mark),
            (0, [5], [], 0, pad, mark),
            (0, [5], [], -1, pad, mark),
            (3, [1,2,3,4], [], 3, pad, pad),
        )):
            result = torch.full((max(width, 0)+2,), untouched, dtype=torch.int32)
            lib.fill_engram_row(result, pos, compressed, drafts, lookup, width, pad_value, image)
            require(result[-2:].tolist() == [untouched, untouched], (pos, width))
            rows[f"engram.row.{bool(lookup)}.{index}"] = tensor_value(result)

    alias_inputs = [
        ("compressed",0,1,[11,22,33],[],[],2,[22,22,33]),
        ("compressed",0,1,[mark,22,33],[],[],3,[22,22,pad]),
        ("compressed",0,1,[11,mark,33],[],[],3,[pad,pad,pad]),
        ("drafts",0,3,[7,8],[1,2,3],[10,0,2,30],2,[2,2,3]),
        ("lookup",0,1,[],[0,1],[91,81,71,61],2,[81,81,71,61]),
    ]
    for index,(storage,offset,pos,compressed,drafts,lookup,width,expected) in enumerate(alias_inputs):
        result = lib.alias_engram_row(storage,offset,pos,compressed,drafts,lookup,width,pad,mark)
        selected = {"compressed":0,"drafts":1,"lookup":2}[storage]
        require(result[selected] == expected, (storage,result,expected))
        rows[f"engram.aliased.{index}"] = result

    prompt = [
        item(1, raw=[10,11,12,13,14], q=2, k=3, is_prompt=True, blocks=(30,31)),
        item(2, raw=[20,21,high], q=1, k=3, is_prompt=True, blocks=(40,)),
        item(3, raw=[30], q=0, k=1, is_prompt=True, blocks=(50,)),
    ]
    decode = [
        item(4, raw=[10,11,12], compressed=[101,mark,103], q=3, k=5, drafts=[1,2,3], blocks=(70,71,72)),
        item(5, raw=[20,21,low,23], compressed=[201,202,203,204], q=1, k=4, blocks=(80,81), placeholder=True),
        item(6, raw=[high], compressed=[301], q=1, k=1, blocks=(90,)),
    ]

    def reuse(seq_count, width, *, seed=untouched, table_width=4):
        return {"gate_force_random": torch.zeros(seq_count, dtype=torch.bool),
                "input_ids": torch.full((seq_count,), seed, dtype=torch.int32),
                "positions": torch.full((seq_count,), seed, dtype=torch.int32),
                "ngram_token_ids": torch.full((seq_count, width), seed, dtype=torch.int32),
                "valid_token_mask": torch.zeros(seq_count, dtype=torch.bool),
                "context_lens": torch.full((seq_count,), seed, dtype=torch.int32),
                "query_indices": torch.full((seq_count,), seed, dtype=torch.int32),
                "block_tables": torch.full((seq_count, table_width), seed, dtype=torch.int32),
                "preserved": "na"}

    for force in (False, True):
        p = lib.prepare_prompt_base(args(prompt, prompt=True, force=force))
        require(list(p) == ["gate_force_random","input_ids","total_q"], list(p))
        require(p["input_ids"].tolist() == [11,12,high] and p["total_q"] == 3, p)
        rows[f"prompt.fresh.{force}"] = values(p)
    for prompt_rows in ([], [prompt[-1]], prompt[:2]):
        saved = len(prompt_rows)
        count = sum(m.seqlen_q for m in prompt_rows)
        out = reuse(count, 0)
        prior_pointers = {k: v.data_ptr() for k,v in out.items() if isinstance(v, torch.Tensor)}
        result = lib.prepare_prompt_base(args(prompt_rows,prompt=True,out=out,force=True))
        require(result is out and result["total_q"] == count, saved)
        require(all(result[k].data_ptr() == v for k,v in prior_pointers.items()), "prompt reused buffers")
        rows[f"prompt.reuse.{saved}"] = values(result)

    for width in (-3, 0, 1, 4):
        for lookup in ([], table):
            lib.set_engram_lookup_table(lookup)
            result = lib.prepare_decode_base(args(decode,width=width,force=True))
            require(("ngram_token_ids" in result) == (width > 0), width)
            require(result["input_ids"].tolist() == [12,1,2,23,high], width)
            require(result["positions"].tolist() == [2,3,4,3,0], width)
            require(result["valid_token_mask"].tolist() == [True,True,True,False,True], width)
            rows[f"decode.fresh.{width}.{bool(lookup)}"] = values(result)

    for metas in (decode, decode[::-1]):
        out = reuse(5, 5)
        inputs = args(metas,width=5,out=out,force=True)
        old = dict(out)
        result = lib.prepare_decode_base(inputs)
        lib.fill_decode_context_lens(inputs, result)
        lib.fill_decode_query_indices(inputs, result)
        lib.fill_decode_block_tables(inputs,result,2)
        require(result is out and all(result[k] is v for k,v in old.items()), "decode supplied buffer changed")
        rows[f"decode.reuse.order-{metas[0].seq_id}"] = values(result)
    lib.set_engram_lookup_table([])

    # Match the native linear writes into a supplied storage view and support
    # separate output fields backed by the same tensor, in the source write order.
    aliased = reuse(5, 2)
    aliased["positions"] = aliased["input_ids"]
    aliased["valid_token_mask"] = aliased["gate_force_random"]
    lib.prepare_decode_base(args(decode, width=2, force=True, out=aliased))
    require(aliased["input_ids"].tolist() == [2,3,4,3,0], aliased)
    require(aliased["gate_force_random"].tolist() == [True,True,True,False,True], aliased)
    rows["decode.aliased-output-fields"] = values(aliased)
    strided_backing = torch.full((11,), untouched, dtype=torch.int32)
    strided = reuse(5, 0)
    strided["positions"] = strided_backing[1:10:2]
    require(tuple(strided["positions"].stride()) == (2,), "fixture requires a stride-two view")
    lib.fill_positions(args(decode,out=strided),strided)
    require(strided_backing.tolist() == [untouched,2,3,4,3,0]+[untouched]*5, strided_backing)
    rows["positions.strided-view"] = [tensor_value(strided["positions"]),tensor_value(strided_backing)]

    # Fresh block tables leave the unused suffix unwritten. Read only the initialized prefix.
    stored = {}
    lib.fill_decode_block_tables(args(decode),stored,1)
    actual = stored["block_tables"]
    counts = [2,2,2,1,1]
    rows["block-table.allocated-prefix"] = [
        str(actual.dtype), list(actual.shape), [row[:count].tolist() for row,count in zip(actual,counts,strict=True)]
    ]
    for ratio in (-2, -1, 1, 2, 3, 4, 6):
        # Decode table uses truncating division of block_size; no divisibility assertion.
        buffers = reuse(5,0,table_width=5)
        lib.fill_decode_block_tables(args(decode,block_size=8,max_blocks=5,out=buffers), buffers, ratio)
        rows[f"block-table.reuse.{ratio}"] = values({"block_tables":buffers["block_tables"]})
    out = {}
    empty = args([], width=0)
    lib.fill_ngram_token_ids(empty,out)
    lib.fill_positions(empty,out)
    lib.fill_decode_context_lens(empty,out)
    lib.fill_decode_block_tables(empty,out,1)
    lib.fill_decode_query_indices(empty,out)
    rows["helpers.empty"] = values(out)
    out = {}
    fixture = args(decode,width=1)
    lib.fill_ngram_token_ids(fixture,out)
    lib.fill_positions(fixture,out)
    lib.fill_decode_context_lens(fixture,out)
    lib.fill_decode_query_indices(fixture,out)
    rows["helpers.mixed"] = values(out)

    # A failed later request exposes earlier writes, including the golden value
    # written before the draft length check. Distinct sentinels expose any eager fill.
    first,_,_ = decode
    truncated = item(7,raw=[71,72],q=3,k=4,drafts=(3,))
    wrong_len = item(8,raw=[81,82],q=1,k=3)
    wrong_prompt = item(9,raw=[91,92],q=1,k=3,is_prompt=True)
    fields = {
        "decode.draft-short": ([first,truncated], "int(p_seq->mtp.draft_tokens.size()) >= seqlen_q_draft", False, 6),
        "decode.golden-length": ([first,wrong_len], "int(token_ids.size()) - 1 + p_seq->seqlen_q == p_seq->seqlen_k", False, 4),
        "prompt.input-short": ([prompt[0],wrong_prompt], "int(token_ids.size()) >= p_seq->seqlen_k", True, 3),
    }
    for label,(metas,hint,is_prompt,total) in fields.items():
        target = reuse(total,0)
        api = lib.prepare_prompt_base if is_prompt else lib.prepare_decode_base
        fault(label,lambda:api(args(metas,prompt=is_prompt,out=target,force=True)),hint,target)
    fault("decode.empty",lambda:lib.prepare_decode_base(args([])),"n_seq > 0")
    for field in ("gate_force_random","input_ids","positions","ngram_token_ids","valid_token_mask"):
        target = reuse(5,3)
        target[field] = torch.zeros(9,dtype=target[field].dtype)
        fault(f"decode.wrong-buffer-shape.{field}",lambda:lib.prepare_decode_base(args(decode,width=3,out=target,force=True)),
              "vs expected size",target)
    for field in ("gate_force_random","input_ids","positions","ngram_token_ids","valid_token_mask",
                  "context_lens","block_tables","query_indices"):
        target = reuse(5,3)
        target[field] = target[field].to(torch.float32)
        fns = {"context_lens":lib.fill_decode_context_lens,"query_indices":lib.fill_decode_query_indices,
               "block_tables":lambda a,d:lib.fill_decode_block_tables(a,d,1)}
        fixture=args(decode,width=3,out=target,force=True)
        call=(lambda:fns[field](fixture,target)) if field in fns else (lambda:lib.prepare_decode_base(fixture))
        fault(f"helpers.wrong-buffer-dtype.{field}",call,"ret.scalar_type() == dtype",target)
    for field in ("gate_force_random","input_ids","positions","ngram_token_ids","valid_token_mask"):
        target=reuse(5,3)
        del target[field]
        fault(f"decode.missing-buffer.{field}",lambda:lib.prepare_decode_base(args(decode,width=3,out=target,force=True)),
              field,target,exception="KeyError")

    short_blocks=item(10,raw=[1,2,3,4,5],q=1,k=5,blocks=(98,))
    for max_blocks in (1,3):
        target=reuse(2,0,table_width=max_blocks)
        fixture=args([decode[-1],short_blocks],max_blocks=max_blocks,out=target)
        fault(f"block-table.partial.{max_blocks}",lambda:lib.fill_decode_block_tables(fixture,target,1),
              "num_blocks <= max_num_blocks",target)
        require(target["block_tables"][0,0].item()==90 and (target["block_tables"][1] == untouched).all().item(),target)

    for seqs in ([], decode, decode[::-1], [prompt[2],decode[-1]]):
        for ratio in (1,2,4):
            result, total = lib.make_paged_block_load_plan(args(seqs),ratio)
            rows[f"paged.{len(seqs)}.{seqs[0].seq_id if seqs else '-'}:{ratio}"] = [tensor_value(result), total]
    for ratio in (-1,0,3,5):
        hint="compress_ratio > 0" if ratio<=0 else "args.block_size % compress_ratio == 0"
        fault(f"paged.bad-ratio.{ratio}",lambda:lib.make_paged_block_load_plan(args(decode),ratio),hint)
    fault("paged.bad-block-size",lambda:lib.make_paged_block_load_plan(args(decode,block_size=0),1),
          "source_block_size_ > 0")
    fault("paged.table-too-short",lambda:lib.make_paged_block_load_plan(args([decode[-1],short_blocks]),1),
          "token_end <= static_cast<int64_t>(block_table.size()) * source_block_size_")
    negative=item(11,raw=[7,8],q=1,k=-2,blocks=(98,))
    fault("paged.negative-token-end",lambda:lib.make_paged_block_load_plan(args([negative]),1),"token_end >= token_begin")

    rng=random.Random(18491)
    for case in range(12):
        lookup=[rng.randrange(100,180) for _ in range(10)]
        lookup[2]=mark
        lib.set_engram_lookup_table(lookup)
        batch=[]
        count=0
        for request in range(1+rng.randrange(6)):
            n=1+rng.randrange(9)
            q=1+rng.randrange(4)
            k=n+q-1
            count+=q
            raw=[rng.randrange(low,high+1) for _ in range(n)]
            compressed=[rng.choice((mark,*range(101,118))) for _ in range(n)]
            drafts=[rng.randrange(10) for _ in range(q-1)]
            batch.append(item(case*9+request+20,raw=raw,compressed=compressed,drafts=drafts,q=q,k=k,
                              blocks=tuple(range(41,45)),placeholder=request%2==0))
        width=1+rng.randrange(7)
        saved=reuse(count,width)
        fixture=args(batch,width=width,force=case%2==1,out=saved)
        lib.prepare_decode_base(fixture)
        lib.fill_decode_context_lens(fixture,saved)
        lib.fill_decode_query_indices(fixture,saved)
        lib.fill_decode_block_tables(fixture,saved,2)
        rows[f"random.{case}"] = values(saved)
    lib.set_engram_lookup_table([])
    return rows


def resource_folder(project):
    source = project / BASE
    return source if (source / DRIVER).is_file() else project / "deepinfer/_dao/input_metadata"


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
        env[DRIVER_ENV] = str(resource_folder(project) / DRIVER)
    subprocess.run(cmd, cwd=work, env=env, check=True, timeout=600)
    paths = [Path(p).resolve() for p in log.read_text().splitlines()] if log.exists() else []
    if candidate:
        require(resource_folder(project) / DRIVER in paths, (project, paths))
        require(project / "deepinfer/model_executor/model_metadata_utils.dao" in paths, paths)
        require(all(p.is_relative_to(project) for p in paths), ("driver outside candidate", paths))
    else:
        require(not paths, ("sealed path launched furnace", paths))
    return json.loads(report.read_text()), dict(Counter(p.name for p in paths))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "project", "native-source", "furnace", "canon", "report", "child"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--list-sources", action="store_true")
    parser.add_argument("--candidate", action="store_true", help=argparse.SUPPRESS)
    sys.path.insert(0, str(SCRIPT.parent))
    args = parser.parse_args()
    if args.list_sources:
        print("\n".join(sources()))
        return
    if args.original is None or args.report is None:
        parser.error("supply --original and --report")
    args.original = args.original.resolve()
    args.native_source = (args.native_source or args.project or args.original).resolve()
    if args.child:
        import torch
        from check_tensor_input_base_callers import observe_callers

        torch.set_num_threads(1)
        lib = build(args.original, args.native_source, args.child, args.candidate)
        actual = dict(rows=observe(lib), callers=observe_callers(lib, args.original, args.project.resolve()))
        args.report.write_text(json.dumps(actual, sort_keys=True, allow_nan=False))
        return
    require(digest(args.original / SOURCE) == SOURCE_SHA, "frozen tensor-input base hash")
    with tempfile.TemporaryDirectory(prefix="deepinfer-tensor-base-") as directory:
        root = Path(directory).resolve()
        work = root / "sealed"
        work.mkdir()
        sealed, starts = run(args, work, False)
        result = dict(**sealed, cases=len(sealed["rows"]), caller_cases=len(sealed["callers"]),
                      sources_sha256={path:digest(args.original/path) for path in sources()},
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
                    require(expected == actual[section][key], (section,key,expected,actual[section][key]))
            resources = resource_folder(args.project)
            products = [args.native_source / p for p in (SOURCE, TRANSPORT)]
            products.extend(resources / p for p in (DRIVER, PROGRAM))
            result.update(verification_ok=True, furnace_starts=starts, project_root=str(args.project),
                          native_source=str(args.native_source), driver_path=str(resources/DRIVER),
                          furnace_sha256=digest(args.furnace), product_sha256={p.name:digest(p) for p in products})
        if args.canon:
            result["canon_sha256"] = digest(args.canon)
    args.report.write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)+"\n")
    print(json.dumps({k:result[k] for k in ("cases","caller_cases","verification_ok","furnace_starts") if k in result}))


if __name__ == "__main__":
    main()
