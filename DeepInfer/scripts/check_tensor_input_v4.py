"""Compare the native V4 prefill and decode producers in real CPU ATen storage."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import shlex
import subprocess
import sys
import tempfile

SCRIPT = Path(__file__).resolve()
BASE = Path("csrc/engine/input_metadata")
SOURCE = BASE / "prepare_tensor_input_v4.cpp"
SOURCE_SHA = "ee6c6459c817556eaffdb40bbbfe50f3e58845a8981ead654f6cd03e0d5e56f2"
DRIVER = "_prepare_tensor_input_v4_driver.dao"
PROGRAMS = ("prepare_tensor_input_v4.dao", "_prepare_tensor_input_v4_prompt.dao", "_prepare_tensor_input_v4_yoco.dao", DRIVER)
DRIVER_ENV = "DEEPINFER_DAO_PREPARE_TENSOR_INPUT_V4_DRIVER"
CALLER = SCRIPT.with_name("check_tensor_input_v4_callers.py")
BASE_FIXTURE = SCRIPT.with_name("check_tensor_input_base.py")
PROBE_BINDING = """
    engine.def("set_v4_valid_start", [](SequenceMetadata &m, int start) { m.swa_valid_start = start; });
"""
PAD, IMAGE, OLD = -877, -7, -381


def require(condition, detail):
    if not condition:
        raise AssertionError(detail)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def sources():
    from check_tensor_input_base import native_sources
    from check_tensor_input_v4_callers import sources as caller_sources
    return sorted(set(native_sources()) | set(caller_sources()) | {str(SOURCE)})


def build(original, native_source, work, stack):
    from check_tensor_input_base import build as build_base
    candidate = native_source / SOURCE if stack != "sealed" else None
    if candidate is not None:
        require(digest(candidate) != SOURCE_SHA, "candidate is the untouched V4 file")
    return build_base(original, native_source, work, stack == "v4+base",
                      v4_source=candidate, extra_bindings=PROBE_BINDING)


def make_row(lib, label, q, k, *, prompt, ahead=0, blocks=None, drafts=None,
             compressed=None, valid=0, placeholder=False):
    from worker_checks.native import make_seq
    length = k + ahead if prompt else k - q + 1
    raw = list(range(label * 50 + 11, label * 50 + 11 + length))
    if compressed is None:
        compressed = [100 + i for i in range(length)]
    draft = tuple(2 + i for i in range(max(0, q - 1))) if drafts is None else drafts
    block_ids = list(range(label * 20 + 1, label * 20 + 17)) if blocks is None else list(blocks)
    owner = make_seq(lib, label, tokens=raw, draft=draft, slot=label, cache=max(k-q, 0))
    lib.configure_base(owner, block_ids, list(compressed), label + 2)
    meta = lib.metadata(owner, prompt, q, k)
    lib.set_v4_valid_start(meta, valid)
    lib.set_placeholder(meta, placeholder)
    return meta


def arguments(lib, rows, *, prompt, cp=1, width=0, dense=(2, 1), sparse=(2,), out=None,
              block=4, max_blocks=4, ring=8, window=3, mode="OFF", keep=4, back=0, force=False):
    args = lib.PrepareArgs()
    args.seq_metadata_list = rows
    args.is_prompt = prompt
    args.cp_size = cp
    args.block_size = block
    args.max_num_blocks = max_blocks
    args.swa_block_size = ring
    args.window_size = window
    args.max_ngram_size = width
    args.engram_compressed_pad_token = PAD
    args.image_sentinel = IMAGE
    args.dense_compress_ratios = list(dense)
    args.sparse_compress_ratios = list(sparse)
    args.yoco_prefill_truncation_mode = getattr(lib.YocoPrefillTruncationMode, mode)
    args.yoco_prefill_keep_tokens = keep
    args.max_backtracking_tokens = back
    args.force_load_balance = force
    args.out = out
    return args


def observation(value):
    import torch
    if isinstance(value, torch.Tensor):
        # Upstream intentionally leaves unused columns of freshly allocated decode
        # block tables unwritten. The CPU fixture selects ATen deterministic fill
        # before both runs, so those columns are checked as known allocator values.
        return {"dtype": str(value.dtype), "shape": list(value.shape), "stride": list(value.stride()),
                "values": value.tolist()}
    if isinstance(value, dict):
        return {"items": [[name, observation(data)] for name, data in value.items()]}
    if isinstance(value, (tuple, list)):
        return {"type": type(value).__name__, "items": [observation(item) for item in value]}
    return value


def observed_leaves(mapping, prefix=""):
    import torch
    for name, data in mapping.items():
        path = prefix + name
        if isinstance(data, torch.Tensor):
            yield path, data
        elif isinstance(data, dict):
            yield from observed_leaves(data, path + ".")


def capture_reuse(out):
    return {name: (value,value.data_ptr()) for name, value in observed_leaves(out)}


def reuse_record(before, result):
    current = dict(observed_leaves(result))
    return {name: type(current.get(name)).__name__ == "Tensor" and current[name] is old and current[name].data_ptr() == pointer
            for name, (old,pointer) in before.items()}


def observe(lib):
    import torch
    from check_tensor_input_base import error_text
    rows = {}

    def store(name, result):
        require(name not in rows, ("duplicate case",name))
        rows[name] = observation(result)

    def expect_error(name, operation, expected, out=None):
        try:
            operation()
        except (RuntimeError, ValueError, IndexError, KeyError, TypeError, OverflowError) as error:
            first = error_text(error)
            require(expected in first, (name,expected,first))
            record = {"class": type(error).__name__, "first_line": first}
            if out is not None:
                record["after_writes"] = observation(out)
            store(name, record)
        else:
            raise AssertionError((name,"accepted invalid input"))

    lib.set_engram_lookup_table([710, 711, IMAGE, 713, 714, 715, 716, 717, 718, 719])
    s3 = make_row(lib, 3, 3, 7, prompt=True, ahead=8, valid=3, blocks=[3, 31, 7],
                  compressed=[101, 102, IMAGE, 104, 105, 106, 107])
    s4 = make_row(lib, 4, 2, 4, prompt=True, ahead=0, valid=0, blocks=[54, 76],
                  compressed=[201, 202, 203, 204])
    prompt = [s3,s4]
    try:
        reference = lib.prepare_prompt_v4(arguments(lib,prompt,prompt=True,width=3,force=True))
        require(reference["positions"].tolist() == [4,5,6,2,3],reference["positions"])
        require(reference["cp_mirror_len"] == 6 and reference["cp_layout_compress_ratio"] == 2, reference)
        require(reference["cu_seqlens_q"].tolist()==[0,3,5] and reference["cu_seqlens_k"].tolist()==[0,7,11],reference)
        require(reference["cu_compressed_seqlens_q"]["2"].tolist()==[0,1,2],reference)
        require(reference["positions_c"]["2"].tolist()==[4,2] and reference["slot_mapping_store_ca"]["2"].tolist()==[62,109],reference)
        require(reference["prefill_ngram_tokens"].tolist()==[IMAGE,104,105,106,107,201,202,203,204],reference)
        store("prompt.public.dp.sealed-contract",reference)

        cp2 = lib.prepare_prompt_v4(arguments(lib,prompt,prompt=True,cp=2,width=3,force=True))
        require(cp2["positions"] is None and cp2["slot_mapping_store_swa"] is None and cp2["kv_swa_full_index_pivots"] is None,cp2)
        require(cp2["cp_mirror_len"] == 8 and cp2["cp_compress_qlens"]==(3,2),cp2)
        require(cp2["cp_prefill_seq_info"].tolist()==[[3,0,0],[0,0,1]] and cp2["cp_prefill_store_blocks"].tolist()==[31,54],cp2)
        require(cp2["positions_c"]=={"1":None,"2":None} and cp2["ks"]=={"2":None},cp2)
        store("prompt.public.cp2.deferred-contract",cp2)

        for cp in (1,2,3,5):
            for mode in ("OFF","MASK","COMPACT"):
                for dense,sparse,label in (((1,),(),"r1"),((2,),(2,1,2),"r2"),((),(),"empty")):
                    a=arguments(lib,prompt,prompt=True,cp=cp,width=2,mode=mode,dense=dense,sparse=sparse,keep=6,back=2)
                    record=lib.prepare_prompt_v4(a)
                    if mode=="MASK":
                        require("yoco_mask_swa_index_pivots" in record,record)
                    if mode=="COMPACT":
                        require(record["yoco_consumer_query_indices"].tolist()==[2,3,4],record)
                        require(record["yoco_consumer_slot_mapping_store_swa"].tolist()[0]==-1,record)
                    store(f"prompt.matrix.{cp}.{mode}.{label}",record)

        for delta in (0,1,2,5,11):
            first=make_row(lib,5,5,11,prompt=True,ahead=delta,valid=6,blocks=(9,8,7))
            later=make_row(lib,6,1,1,prompt=True,ahead=0,valid=0,blocks=(4,))
            for mode in ("MASK","COMPACT"):
                store(f"prompt.clip-boundary.{delta}.{mode}",
                    lib.prepare_prompt_v4(arguments(lib,[first,later],prompt=True,cp=2,width=1,mode=mode,keep=3)))
        zero = make_row(lib,7,0,4,prompt=True,blocks=[30],valid=4)
        store("prompt.empty.ratio-pads",lib.prepare_prompt_v4(arguments(lib,[],prompt=True)))
        store("prompt.zero-query-mixed",lib.prepare_prompt_v4(arguments(lib,[zero,s4],prompt=True,cp=3)))
        store("prompt.zero-window.cp",lib.prepare_prompt_v4(arguments(lib,prompt,prompt=True,cp=2,window=0,ring=0)))
        fallback = make_row(lib,8,4,5,prompt=True,compressed=[101,102,103],drafts=(2,3),valid=0)
        packed = lib.prepare_prompt_v4(arguments(lib,[fallback],prompt=True,width=4))
        require(packed["prefill_ngram_tokens"].tolist()==[PAD,PAD,101,102,103,IMAGE,713],packed)
        store("prompt.prefill-engram.padding-and-lookup-fallback",packed)

        decode = [
            make_row(lib,9,3,7,prompt=False,valid=3,blocks=[17,81,15,16],compressed=[100,101,IMAGE,103,104]),
            make_row(lib,10,1,3,prompt=False,valid=0,placeholder=True,blocks=[65,31,17,32]),
        ]
        dargs=arguments(lib,decode,prompt=False,width=3,force=True)
        decoded=lib.prepare_decode_v4(dargs)
        require(decoded["positions"].tolist()==[4,5,6,2] and decoded["context_lens"].tolist()==[5,6,7,3],decoded)
        require(decoded["query_indices"].tolist()==[0,0,0,998244353] and decoded["valid_token_mask"].tolist()==[True,True,True,False],decoded)
        require(decoded["positions_c"]["2"].tolist()==[0,4,0,0] and decoded["slot_mapping_store_ca"]["2"].tolist()==[-1,162,-1,-1],decoded)
        require(decoded["ngram_token_ids"].tolist()==[[104,103,PAD],[PAD,PAD,PAD],[713,PAD,PAD],[102,101,100]],decoded)
        assert decoded["block_tables"].tolist()==[[17,81,2147483647,2147483647]]*3+[[65,2147483647,2147483647,2147483647]]
        store("decode.public.speculative-placeholder",decoded)
        for dense,sparse,name in (((1,),(),"dense"),((),(2,),"sparse"),((4,1,4),(4,2),"mixed4"),
                                  ((4,),(4,),"only4"),((2,1,2),(1,2,1),"duplicates")):
            for batch,label in ((decode,"asc"),(decode[::-1],"desc")):
                cfg=arguments(lib,batch,prompt=False,width=2,dense=dense,sparse=sparse,block=8,max_blocks=3,cp=3,ring=5,window=4)
                store(f"decode.ratios.{name}.{label}",lib.prepare_decode_v4(cfg))

        for n in (1,2,4):
            some = make_row(lib,11,1,n,prompt=False,blocks=[9,10,11,12])
            # Dense-empty but sparse-present still validates and produces a sparse klen.
            store(f"decode.exact-cycle.{n}",lib.prepare_decode_v4(arguments(lib,[some],prompt=False,dense=(),sparse=(n,),block=8,window=0)))

        # C++ truncates toward zero with a negative compressed block size.
        # These rows only address page zero and stay within the original buffer.
        negative_block = [make_row(lib,17,2,3,prompt=False,blocks=[7]),
                          make_row(lib,18,2,5,prompt=False,blocks=[11])]
        signed = lib.prepare_decode_v4(arguments(lib,negative_block,prompt=False,dense=(2,),
                                                  sparse=(2,),block=-4,max_blocks=2))
        require(signed["positions_c"]["2"].tolist()==[0,0,2,0],signed)
        require(signed["slot_mapping_store_ca"]["2"].tolist()==[-14,-1,-21,-1],signed)
        require(signed["kv_ca_index_offset_len"]["2"].tolist()==[[0,1],[-4,1],[-8,2],[-12,2]],signed)
        require(signed["block_tables"].tolist()==[[7,2147483647],[7,2147483647],
                                                 [2147483647,2147483647],[2147483647,2147483647]],signed)
        store("decode.signed-compressed-block-size.page-zero",signed)

        for ratio,block,expected in ((0,4,"n > 0"),(-2,4,"n > 0"),(3,12,"n & (n - 1)"),
                                     (2,3,"block_size % n"),(4,8,"supports ratios 1 and 2")):
            a=arguments(lib,prompt,prompt=True,dense=(ratio,),sparse=(),block=block)
            expect_error(f"error.prompt.bad-ratio.{ratio}.{block}",lambda:lib.prepare_prompt_v4(a),expected)
        for ratio,block,expected in ((0,4,"n > 0"),(-2,4,"n > 0"),(3,12,"n & (n - 1)"),(2,3,"block_size % n")):
            a=arguments(lib,decode,prompt=False,dense=(ratio,),sparse=(),block=block)
            expect_error(f"error.decode.bad-ratio.{ratio}.{block}",lambda:lib.prepare_decode_v4(a),expected)

        a=arguments(lib,[],prompt=False,dense=(),sparse=())
        expect_error("error.decode.empty-ratios-first",lambda:lib.prepare_decode_v4(a),"both empty")
        a=arguments(lib,[],prompt=False)
        expect_error("error.decode.empty-batch",lambda:lib.prepare_decode_v4(a),"n_seq > 0")
        a=arguments(lib,[zero],prompt=True,cp=2)
        expect_error("error.prompt.cp-no-queries",lambda:lib.prepare_prompt_v4(a),"Full CP prefill requires at least one query token")
        for w,s,needle in ((-1,8,"window_size >= 0"),(9,8,"swa_block_size >= window_size"),(0,8,"swa section2 empty")):
            a=arguments(lib,prompt,prompt=True,window=w,ring=s)
            expect_error(f"error.prompt.swa.{w}.{s}",lambda:lib.prepare_prompt_v4(a),needle)
        for keep,back,needle in ((0,0,"keep_tokens > 0"),(2,0,"DEEPINFER_YOCO_PREFILL_KEEP_TOKENS must be >="),
                                 (4,2,"DEEPINFER_YOCO_PREFILL_KEEP_TOKENS must be >=")):
            for mode in ("MASK","COMPACT"):
                a=arguments(lib,prompt,prompt=True,mode=mode,keep=keep,back=back)
                expect_error(f"error.prompt.yoco.{mode}.{keep}.{back}",lambda:lib.prepare_prompt_v4(a),needle)
        negative=make_row(lib,12,1,5,prompt=True,valid=-1)
        past=make_row(lib,13,1,5,prompt=True,valid=5)
        short=make_row(lib,14,2,5,prompt=True,valid=0,blocks=[5])
        insufficient=make_row(lib,15,2,5,prompt=True,compressed=[1,2,3],drafts=())
        for seq,cp,width,name,needle in ((negative,1,0,"swa-valid-negative","swa_valid_start >= 0"),
                                        (negative,2,0,"cp-valid-negative","swa_valid_start >= 0"),
                                        (past,1,0,"swa-valid-past-start","valid_start <= q_start"),
                                        (past,2,0,"cp-valid-past-start","swa_valid_start <= q_start"),
                                        (short,2,0,"cp-short-store-pages","b < static_cast<int32_t>(seq->block_table.size())"),
                                        (insufficient,1,3,"engram-draft-missing","draft_idx >= 0")):
            a=arguments(lib,[seq],prompt=True,cp=cp,width=width)
            expect_error(f"error.prompt.{name}",lambda:lib.prepare_prompt_v4(a),needle)
        a=arguments(lib,decode,prompt=False,max_blocks=1)
        expect_error("error.decode.block-limit",lambda:lib.prepare_decode_v4(a),"num_blocks <= max_num_blocks")
        wide=make_row(lib,16,1,2,prompt=False,blocks=[0])
        a=arguments(lib,[wide],prompt=False,dense=(1,),sparse=(),block=1<<30,max_blocks=4)
        expect_error("error.decode.ca-int32-limit",lambda:lib.prepare_decode_v4(a),"kv_ca_index offset overflows int32")

        p_out=lib.prepare_prompt_v4(arguments(lib,prompt,prompt=True,width=3))
        p_out["positions"].fill_(OLD)
        p_out["positions_c"]["2"].fill_(OLD)
        original=capture_reuse(p_out)
        same=lib.prepare_prompt_v4(arguments(lib,prompt[::-1],prompt=True,width=3,out=p_out,force=True))
        reused=reuse_record(original,same)
        require(same is p_out and all(reused[l] for l in ("positions","positions_c.2","state_block_idx","slot_mapping_store_swa")),reused)
        require(same["positions"].tolist()==[2,3,4,5,6],same)
        store("prompt.out.reorders-with-native-tensors",({"same_dict":same is p_out,"reused_leaves":reused},same))

        fresh=lambda: lib.prepare_decode_v4(arguments(lib,decode,prompt=False,width=3))
        out=fresh()
        out["block_tables"].fill_(OLD)
        tracked=capture_reuse(out)
        done=lib.prepare_decode_v4(arguments(lib,decode[::-1],prompt=False,width=3,out=out))
        reused=reuse_record(tracked,done)
        require(done is out and all(reused.values()),reused)
        require(done["block_tables"].tolist()==[[65,OLD,OLD,OLD]]+[[17,81,OLD,OLD]]*3,done)
        store("decode.out.reuses-all-addresses.keeps-unwritten-columns",({"same_dict": done is out,"reused_leaves":reused},done))

        # The original writes compressed position and cache slot interleaved.
        # A one-element overlap detects changing this order to two flat copies.
        out=fresh()
        shared=torch.full((5,),OLD,dtype=torch.int32)
        out["positions_c"]["1"]=shared[:-1]
        out["slot_mapping_store_ca"]["1"]=shared[1:]
        tracked=capture_reuse(out)
        same=lib.prepare_decode_v4(arguments(lib,decode,prompt=False,width=3,out=out))
        require(shared.tolist()==[4,5,6,2,262],shared)
        require(all(reuse_record(tracked,same).values()),"shared views replaced")
        store("decode.out.aliased-compressed-position-and-slot",(shared,same))

        def failure_fixture():
            out=fresh()
            out["input_ids"].fill_(OLD)
            out["positions_c"]["1"].fill_(OLD)
            out["slot_mapping_store_ca"]["1"].fill_(OLD)
            return out

        out=failure_fixture()
        del out["slot_mapping_store_ca"]["2"]
        a=arguments(lib,decode,prompt=False,width=3,out=out)
        expect_error("error.decode.partial-missing-second-slot",lambda:lib.prepare_decode_v4(a),"2",out)
        require(out["input_ids"].tolist()!=[OLD]*4 and out["positions_c"]["1"].tolist()!=[OLD]*4,out)
        out=failure_fixture()
        out["positions_c"]["1"]=torch.full((3,),OLD,dtype=torch.int32)
        a=arguments(lib,decode,prompt=False,width=3,out=out)
        expect_error("error.decode.partial-position-shape",lambda:lib.prepare_decode_v4(a),"vs expected size",out)
        out=failure_fixture()
        out["kv_swa_index_offset_len"]=torch.ones((4,2),dtype=torch.float32)
        a=arguments(lib,decode,prompt=False,width=3,out=out)
        expect_error("error.decode.partial-swa-dtype",lambda:lib.prepare_decode_v4(a),"ret.scalar_type() == dtype",out)
        out=failure_fixture()
        out["positions_c"]=[]
        a=arguments(lib,decode,prompt=False,width=3,out=out)
        expect_error("error.decode.partial-nested-dict-type",lambda:lib.prepare_decode_v4(a),"'1'",out)

        for fixture in range(10):
            rng=random.Random(55801+fixture)
            cp=rng.choice((1,2,4))
            pr=[]
            dr=[]
            for i in range(rng.randrange(1,5)):
                q=rng.randrange(1,6)
                k=q+rng.randrange(0,12)
                start=rng.randrange(0,k-q+1)
                ahead=rng.randrange(0,12)
                pr.append(make_row(lib,20+fixture*5+i,q,k,prompt=True,valid=start,ahead=ahead))
                dr.append(make_row(lib,20+fixture*5+i,q,k,prompt=False,valid=start,placeholder=i%3==1))
            mode=rng.choice(("OFF","MASK","COMPACT"))
            eng=rng.choice((0,1,4))
            store(f"prompt.deterministic-random.{fixture}",lib.prepare_prompt_v4(arguments(
                lib,pr,prompt=True,cp=cp,width=eng,block=8,mode=mode,keep=8,force=fixture%2==0)))
            store(f"decode.deterministic-random.{fixture}",lib.prepare_decode_v4(arguments(
                lib,dr,prompt=False,width=eng,block=8,window=4,dense=(4,1),sparse=(2,4))))
    finally:
        lib.set_engram_lookup_table([])
    return rows


def resource_folder(project):
    source = project / BASE
    return source if (source / DRIVER).is_file() else project / "deepinfer/_dao/input_metadata"


def run(args, work, stack):
    from check_tensor_input_base import DRIVER as BASE_DRIVER, DRIVER_ENV as BASE_ENV

    sealed = stack == "sealed"
    project = args.original if sealed else args.project
    report = work / "observations.json"
    launcher = work / "furnace"
    log = work / "furnace.starts"
    command = [sys.executable, "-I", "-B", str(SCRIPT), "--original", str(args.original),
               "--project", str(project), "--native-source", str(args.native_source),
               "--child", str(work), "--stack", stack, "--report", str(report)]
    launch = "exit 1" if sealed else "exec " + shlex.quote(str(args.furnace)) + ' "$@"'
    launcher.write_text('#!/bin/sh\nprintf "%s\\n" "$1" >> ' + shlex.quote(str(log)) + "\n" + launch + "\n")
    launcher.chmod(0o700)
    env = dict(os.environ, DEEPINFER_DAO_FURNACE=str(launcher))
    env.pop(DRIVER_ENV, None)
    env.pop(BASE_ENV, None)
    expected = set()
    if not sealed:
        resources = resource_folder(project)
        expected.add(resources / DRIVER)
        expected.add(project / "deepinfer/model_executor/model_metadata_utils.dao")
        env[DRIVER_ENV] = str(resources / DRIVER)
        if stack == "v4+base":
            expected.add(resources / BASE_DRIVER)
            env[BASE_ENV] = str(resources / BASE_DRIVER)
    subprocess.run(command,cwd=work,env=env,check=True,timeout=600)
    paths = [Path(p).resolve() for p in log.read_text().splitlines()] if log.exists() else []
    require(set(paths)==expected,("unexpected native driver execution",stack, paths, expected))
    return json.loads(report.read_text()), dict(Counter(p.name for p in paths))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for flag in ("original","project","native-source","furnace","canon","report","child"):
        parser.add_argument("--"+flag,type=Path)
    parser.add_argument("--list-sources",action="store_true")
    parser.add_argument("--v4-only",action="store_true",help="isolate the V4 Dao while using the sealed tensor-input base")
    parser.add_argument("--stack",choices=("sealed","v4-only","v4+base"),help=argparse.SUPPRESS)
    args=parser.parse_args()
    sys.path.insert(0,str(SCRIPT.parent))
    if args.list_sources:
        print("\n".join(sources()))
        return
    if args.original is None or args.report is None:
        parser.error("supply --original and --report")
    args.original=args.original.resolve()
    args.native_source=(args.native_source or args.project or args.original).resolve()
    if args.child:
        import torch
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.utils.deterministic.fill_uninitialized_memory=True
        lib=build(args.original,args.native_source,args.child,args.stack)
        from check_tensor_input_v4_callers import observe_callers
        actual=dict(rows=observe(lib),callers=observe_callers(lib,args.original,args.project.resolve()))
        args.report.write_text(json.dumps(actual,allow_nan=False))
        return
    require(digest(args.original/SOURCE)==SOURCE_SHA,"frozen V4 input source hash")
    from check_tensor_input_base import DRIVER as BASE_DRIVER, PROGRAM as BASE_PROGRAM, SOURCE as BASE_SOURCE, TRANSPORT
    with tempfile.TemporaryDirectory(prefix="deepinfer-tensor-v4-") as tmp:
        root=Path(tmp).resolve()
        work=root/"sealed"
        work.mkdir()
        sealed,starts=run(args,work,"sealed")
        result=dict(**sealed,cases=len(sealed["rows"]),caller_cases=len(sealed["callers"]),
                    sources_sha256={path:digest(args.original/path) for path in sources()},
                    script_sha256=digest(SCRIPT),caller_script_sha256=digest(CALLER),
                    fixture_sha256=digest(BASE_FIXTURE),sealed_furnace_starts=starts)
        if args.project:
            args.project=args.project.resolve()
            args.furnace=Path(args.furnace or os.environ["DEEPINFER_DAO_FURNACE"]).resolve()
            work=root/"candidate"
            work.mkdir()
            stack="v4-only" if args.v4_only else "v4+base"
            actual,starts=run(args,work,stack)
            for section in ("rows","callers"):
                require(actual[section].keys()==sealed[section].keys(),(section,"case names"))
                for key,expected in sealed[section].items():
                    require(expected==actual[section][key],(section,key,expected,actual[section][key]))
            resources=resource_folder(args.project)
            products=[args.native_source/p for p in (SOURCE,TRANSPORT)]
            products.extend(resources/p for p in PROGRAMS)
            if stack=="v4+base":
                products.extend((args.native_source/BASE_SOURCE,resources/BASE_PROGRAM,resources/BASE_DRIVER))
            result.update(verification_ok=True,candidate_stack=stack,furnace_starts=starts,
                          project_root=str(args.project),native_source=str(args.native_source),
                          driver_path=str(resources/DRIVER),furnace_sha256=digest(args.furnace),
                          product_sha256={p.name:digest(p) for p in products})
        if args.canon:
            result["canon_sha256"]=digest(args.canon)
    args.report.write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)+"\n")
    print(json.dumps({k:result[k] for k in ("cases","caller_cases","verification_ok","furnace_starts") if k in result}))


if __name__=="__main__":
    main()
