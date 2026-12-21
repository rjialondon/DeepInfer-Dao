"""从封存 Sampler 进入目标模型，读取上一轮草稿并沿 DFlash 采样方法向下一轮写回。"""
import argparse
import ast
from datetime import timedelta
import json
import os
import subprocess
import tempfile
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
import sys
import socket
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from target_sampling_checks import loader, numerics

LAYERS = "deepinfer/model_executor/layers/"
OPS = LAYERS + "tilelang_ops/"
POST = "deepinfer/worker/model_runner.py"
COMM = "deepinfer/model_executor/parallel_utils/communication_op.py"
DFLASH = "deepinfer/model_executor/models/mtp/dflash.py"
PREPARE = OPS + "prepare_verification_input.py"
STORE = OPS + "store_mtp_info.py"
COMMON = OPS + "common.py"
MASK = OPS + "structure_output.py"
UTIL = LAYERS + "sampler_utils.py"
FILES = [POST, COMM, DFLASH, PREPARE, STORE, COMMON, MASK, UTIL, LAYERS+"sampler.py", LAYERS+"mtp_info_pool.py",
         "deepinfer/worker/target_sampling_cuda_graph_runner.py","deepinfer/worker/cuda_graph_runner.py"]


def definitions(source, file, names, env, cls=None):
    tree = ast.parse((source/file).read_bytes())
    body = tree.body if cls is None else next(c.body for c in tree.body if isinstance(c,ast.ClassDef) and c.name==cls)
    found = {n.name:n for n in body if isinstance(n,ast.FunctionDef) and n.name in names}
    assert set(found)==set(names)
    for name, fn in found.items():
        exec(compile("from __future__ import annotations\n"+ast.unparse(fn),file,"exec"),env)


def integer_constant(source,file,name):
    for n in ast.parse((source/file).read_bytes()).body:
        if isinstance(n,ast.Assign) and any(isinstance(k,ast.Name) and k.id==name for k in n.targets):
            return ast.literal_eval(n.value)
    raise KeyError(name)


def t(values):
    return torch.tensor(values,dtype=torch.int32)


VOCAB = 16
NEXT = 2
CAP = 3


def score(ids):
    # Unique finite logits for the exposed top-k info; top_k=1 fixes the sampled token.
    x = (torch.arange(VOCAB,dtype=torch.float32)/64 - 6).repeat(len(ids),1)
    x.scatter_(1,torch.as_tensor(ids,dtype=torch.long).reshape(-1,1),8)
    return x.bfloat16()


def rows(q):
    return [sum(q[:i]) for i in range(len(q))]


def cpu_gather(x,indices,out=None):
    valid = (indices >= 0) & (indices < len(x))
    value = torch.zeros((len(indices), *x.shape[1:]),dtype=x.dtype)
    value[valid] = x[indices[valid].long()]
    return value if out is None else out.copy_(value)


class CPUStream:
    def wait_stream(self, other):
        pass


class CPUEvent:
    def __init__(self):
        self.records = 0
    def record(self, stream=None):
        self.records += 1
    def query(self):
        return True
    def synchronize(self):
        pass


class RecordedGraph:
    def __init__(self):
        self.call = None
        self.replays = 0
    def replay(self):
        assert self.call is not None
        self.replays += 1
        self.call()


@contextmanager
def stream_and_capture():
    active = []
    @contextmanager
    def capture(graph, **opts):
        assert opts["capture_error_mode"]=="thread_local" and not active
        active.append(graph)
        try:
            yield
        finally:
            active.pop()
    with patch.multiple(torch.cuda, Event=CPUEvent,current_stream=lambda:CPUStream(),
                        stream=lambda _:nullcontext(), graph=capture,CUDAGraph=RecordedGraph):
        yield active


def store_wrapper(reference):
    def store(slots,tokens,logps,indices,confidence,token_pool,lp_pool,idx_pool,c_pool,
              *,token_ids_cpu,confidence_cpu,emitted_stop_token=None):
        reference(slots,tokens,logps,indices,confidence,token_pool,lp_pool,idx_pool,c_pool)
        # Sealed store_mtp_info's host mirrors include skipped slot 0. Stop masking follows
        # the pool write, as verified by the assertions in upstream test_store_mtp_info.
        token_ids_cpu.copy_(tokens)
        if confidence is not None:
            if emitted_stop_token is not None:
                confidence.masked_fill_(emitted_stop_token[:,None],0)
            confidence_cpu.copy_(confidence)
    return store


def dflash_module(api, ref, pool, embedding, env):
    import torch.nn as nn
    class DraftHarness(nn.Module):
        def forward_drafts(self, golden, metadata, caches):
            assert caches.swa_block_size_kvstore==16
            self.observed_gold.append(golden.tolist())
            ids = ((golden.long()[:, None] + torch.tensor([1,3])) % VOCAB).reshape(-1)
            return score(ids)
        def confidence_head(self, hidden, w1, *, out, step_i):
            assert w1 is None
            out.fill_(0.75 if step_i==0 else 0.5)
    env.update(MTPPredictInfo=api.MTPPredictInfo,torch=torch, cpu_timer=NS(record=lambda *args,**kw:nullcontext()),
               Movable=api.Movable, register_dataclass_buffers=api.register_dataclass_buffers,
               fused_sample=ref.fused_sample)
    for name in ("allocate_output","allocate_decode_buffers","decode_forward","run_drafts","sample_drafts"):
        # The target-only fixture combines the original draft methods with a controlled forward pass.
        definitions(api._sealed_root,DFLASH,[name],env,cls="DFlash")
        setattr(DraftHarness,name,env[name])
    m = DraftHarness()
    m.output_cpu = m.output_gpu = m.decode_graph_runner = None
    m.max_MTP_value = m.dflash_block_size = NEXT
    m.max_num_seqs, m.logprobs_dim, m.vocab_size = CAP, VOCAB, VOCAB
    m.force_topk, m.enable_markov, m.enable_confidence = 0, False, True
    m.post_norm, m.lm_head, m.mtp_info_pool = nn.Identity(), NS(weight=embedding), pool
    m.observed_gold=[]
    m.window_size=4
    return m


def inputs(api,q,read,write,gold):
    si=sys.modules["deepinfer.model_executor.sampling_inputs"]
    n=len(q); first=rows(q)
    read_rows=[]
    for slot,length in zip(read,q,strict=True):
        read_rows.extend([slot*NEXT+i for i in range(length-1)]+[0])
    seq=NS(is_prompt=False,num_reqs=n)
    builds=[]
    def build(first_tensor,offsets,block,win,*,swa_block_size):
        assert first_tensor.tolist()==first and block==NEXT and win==4 and swa_block_size==16
        builds.append(offsets.tolist())
        return NS()
    seq.build_dflash_input=build
    logits=si.LogitsTransformInputs(temperatures=torch.ones(n),top_ps=torch.ones(n),top_ks=t([1]*n))
    kernel=si.SamplingKernelInputs(logits=logits,seq_seeds=torch.tensor([11,19][:n],dtype=torch.uint64),
                                  sample_positions=t([70,90][:n]))
    spec=si.SpeculativeSamplingInputs(nextn_tokens=NEXT,mtp_info_read_rows=t(read_rows),mtp_info_write_slots=t(write),
                                     stop_token_ids=t([[4,-1],[8,-1]][:n]))
    driver=si.DriverSamplingInputs(kernel=kernel,speculative=spec,golden_output=None if gold is None else t(gold))
    decode=si.DecodeSamplingInputs(mtp_first_token_positions=t(first),mtp_seqlens_q=t(q))
    picked=torch.arange(sum(q)-1,-1,-1,dtype=torch.int32)
    return si.SamplerInputs(driver=driver,decode=decode,selected_token_indices=picked),seq,builds


def scenario(api, ref, *, graph=False, rank=0, world=1, second_round_golden=-1):
    original=api._project_root
    env={"torch":torch,"DRAFT_POS_HASH_MUL":integer_constant(original,COMMON,"DRAFT_POS_HASH_MUL"),
         "_BITS_PER_BLOCK":32,"bf16_gemm_nt":lambda x,w,out:out.copy_(x.float()@w.float().T)}
    for file,names in ((PREPARE,["prepare_verification_input_ref"]),(STORE,["store_mtp_info_ref"]),
                       (MASK,["apply_token_bitmask_ref"])):
        definitions(original,file,names,env)
    definitions(api._sealed_root, UTIL, ["get_logits"], env)
    ctx = torch.distributed.group.WORLD if world>1 else NS(size=lambda:1)
    env.update(PG=NS(context_parallel_group=lambda:ctx),dist=torch.distributed,
               envs=NS(DEEPINFER_ZERO_OVERHEAD_SCHEDULING=False),cuda_timer=NS(flush_out=lambda **kwargs:None))
    source_ast=ast.parse((original/COMM).read_bytes())
    cap=next(n for n in source_ast.body if isinstance(n,ast.Assign) and
             any(isinstance(k,ast.Name) and k.id=="_CP_BROADCAST_MAX_BUFFER_BYTES" for k in n.targets))
    exec(compile(ast.unparse(cap),COMM,"exec"),env)
    definitions(original,COMM,["cp_broadcast_multi_tensor"],env)
    definitions(api._sealed_root,POST,["post_process"],env,cls="ModelRunner")
    gm=api._graph
    pm=sys.modules[api.MTPInfoPool.__module__]
    records=[]
    with ExitStack() as st:
        active=st.enter_context(stream_and_capture())
        st.enter_context(patch.multiple(api.envs,create=True,DEEPINFER_USE_NEXTN_DECODE=NEXT,
                                       DEEPINFER_SAMPLER_FORCE_TOPK=0,DEEPINFER_COMPUTE_SUM_SMALLER_PROBS=True,
                                       DEEPINFER_MAX_TOP_LOGPROBS=2,DEEPINFER_DECODE_TOKEN_BLACKLIST=None,
                                       DEEPINFER_CUDAGRAPH_BATCH_SIZE_INTERVAL=2))
        st.enter_context(patch.multiple(api,gather=cpu_gather,get_logits=env["get_logits"],
                                       prepare_verification_input=env["prepare_verification_input_ref"],
                                       apply_token_bitmask=env["apply_token_bitmask_ref"]))
        st.enter_context(patch.object(gm,"prepare_verification_input",env["prepare_verification_input_ref"]))
        st.enter_context(patch.object(gm,"ops",NS(prepare_verification_input_tl=lambda *a:None)))
        st.enter_context(patch.multiple(pm,MappedHostMemoryTensor=lambda x:x,store_mtp_info=store_wrapper(env["store_mtp_info_ref"])))
        embed=torch.eye(VOCAB,dtype=torch.bfloat16)
        sampler=api._sampler.Sampler(VOCAB,CAP)
        target=sampler.target_sampling
        assert type(target) is api.TargetSampling and sampler.mtp_enabled
        pool=api.MTPInfoPool(CAP,NEXT,VOCAB,0,True)
        drafts=dflash_module(api,ref,pool,embed,env)
        # Sentinel initial writes let us check that skipped slots retain their old payload.
        pool.logprobs[NEXT:].fill_(-99.)
        seed=api.MTPPredictInfo(token_ids=t([[2,3],[5,6]]),confidence_rates=torch.tensor([[.5,.25],[.75,.5]]))
        lp=torch.full((2,NEXT,VOCAB),-torch.inf)
        lp.scatter_(-1,seed.token_ids.long().unsqueeze(-1),0)
        pool.store(t([2,1]),seed,lp,None,host_output=seed.allocate_cpu_buffers())
        slot0=(pool.token_ids[:NEXT].clone(),pool.logprobs[:NEXT].clone(),pool.confidence[:NEXT].clone())
        if graph:
            runner=gm.TargetSamplingCudaGraphRunner(CAP*(NEXT+1))
            target.decode_graph_runner=runner
            base=target.run_sampling
            def observed(embedding,movable,sampling_inputs,mtp_pool):
                if active:
                    # CUDAGraph captures GPU operations in production. Store only their CPU
                    # re-execution here; the views, prepare, select and replay remain sealed.
                    x=movable.move()
                    active[0].call=lambda:base(embedding,api.Movable(x),sampling_inputs,mtp_pool)
                    movable=api.Movable(x)
                return base(embedding,movable,sampling_inputs,mtp_pool)
            st.enter_context(patch.object(target,"run_sampling",observed))
            runner.capture(target,pool,embedding=embed, hidden_states=torch.zeros(CAP*(NEXT+1),VOCAB,dtype=torch.bfloat16),
                           graph_memory_pool=(0,0),graph_stream=CPUStream())
            assert runner.graphs and all(entry.graph.call for entry in runner.graphs.values())
        previous=None
        history=pool.token_ids.reshape(-1,NEXT).tolist()
        plan=[
            ([3,2],[2,1],[3,1],[2,4,6,5,0],None),
            ([2,1],[1,3],[2,3],[1,6,12],[second_round_golden,-1,2]),
            ([1,2],[3,2],[0,1],[9,7,8],None),
        ]
        for q,read,write,chosen,gold in plan:
            args,meta,builds=inputs(api,q,read,write,gold)
            expected_final,expected_offsets,verified,stops=[],[],[],[]
            n=len(q)
            for r,(start,length,slot) in enumerate(zip(rows(q),q,read,strict=True)):
                winners=[gold[i] if gold is not None and gold[i]!=-1 else chosen[i] for i in range(start,start+length)]
                off=0
                while off<length-1 and winners[off]==history[slot][off]:
                    off+=1
                expected_offsets.append(off);expected_final.append(winners[off])
                stops.append(any(v==[4,8][r] for v in winners[:off+1]))
                verified += winners[:off]+[-1]*(length-off)
            if rank:
                args.driver=None
            x=api.Movable(score(chosen).flip(0))
            out=sampler(drafts,embed,x,args,meta,NS(swa_block_size_kvstore=16))
            assert not x and builds==[expected_offsets]
            env["post_process"](NS(is_driver_worker=rank==0),[],out,False)
            assert not out.post_funcs and drafts.observed_gold[-1]==expected_final
            if rank:
                assert out.sampled_token.token_ids is None and out.predict_token_ids_gpu is None
                assert sampler.target_sampling.output is None and drafts.output_gpu is None
                proposed=[[(g+1)%VOCAB,(g+3)%VOCAB] for g in expected_final]
                for slot,proposal in zip(write,proposed,strict=True):
                    if slot:
                        history[slot]=proposal
                records.append({"broadcast_golden":drafts.observed_gold[-1],"broadcast_offsets":builds[0],
                                "follower_output_empty":True,"target_output_not_allocated":True})
                continue
            assert out.token_ids.tolist()==expected_final,(out.token_ids,expected_final)
            assert out.num_accepted_tokens_gpu.tolist()==expected_offsets
            assert out.verified_tokens.token_ids.tolist()==verified
            assert out.first_token_positions.tolist()==rows(q)
            assert out.num_generated_tokens==[n]+[sum(v>=j for v in expected_offsets) for j in (1,2)]
            assert out.num_verified_tokens==[n]+[sum(v>j for v in q) for j in (1,2)]
            expected_drafts=[[(g+1)%VOCAB,(g+3)%VOCAB] for g in expected_final]
            assert out.predict_tokens.token_ids.tolist()==expected_drafts
            assert out.predict_token_ids_gpu.tolist()==expected_drafts
            assert out.predict_tokens.confidence_rates.tolist()==[[0.,0.] if b else [.75,.5] for b in stops]
            for batch,slot in enumerate(write):
                if slot:
                    history[slot]=expected_drafts[batch]
                    assert pool.confidence[slot*NEXT:(slot+1)*NEXT].tolist()==[.75,.5]
            assert history==pool.token_ids.reshape(-1,NEXT).tolist()
            assert all(torch.equal(old,new[:NEXT]) for old,new in zip(slot0,(pool.token_ids,pool.logprobs,pool.confidence),strict=True))
            if previous is not None:
                assert previous.token_ids.data_ptr()==out.token_ids.data_ptr()
                assert previous.predict_tokens.token_ids.data_ptr()==out.predict_tokens.token_ids.data_ptr()
            previous=out
            bucket=0
            if graph:
                bucket,data=runner.select(sum(q))
                assert data.inputs.first_token_positions[:n].tolist()==rows(q)
                assert data.inputs.row_to_req.tolist()==[i for i,count in enumerate(q) for _ in range(count)]+[-1]*(bucket-sum(q))
                assert data.inputs.is_verify.tolist()==[step<length-1 for length in q for step in range(length)]+[False]*(bucket-sum(q))
                assert runner.so_mask_buffer.pending_read is runner.replay_done
                assert runner.hidden_states[:sum(q)].equal(score(chosen))
            records.append({"final":out.token_ids.tolist(),"verified":verified,"offsets":expected_offsets,"stopped":stops,
                            "positions":out.first_token_positions.tolist(),"generated":out.num_generated_tokens,
                            "checked":out.num_verified_tokens,"accept_rates":out.predicted_accept_rates,"drafts":expected_drafts,
                            "next_pool":pool.token_ids.reshape(-1,NEXT).tolist(),"host_confidence":out.predict_tokens.confidence_rates.tolist(),
                            "bucket":bucket,"pool_slot0_preserved":True})
        if graph:
            assert [r["bucket"] for r in records]==[6,4,4]
            assert runner.graphs[4].graph.replays==2 and runner.graphs[6].graph.replays==1
            assert runner.graphs[4].inputs.first_token_positions is runner.graphs[6].inputs.first_token_positions
            assert runner.graphs[4].inputs.kernel.sample_positions.data_ptr()==runner.graphs[6].inputs.kernel.sample_positions.data_ptr()
            try:
                runner.select(10)
            except ValueError as exc:
                assert "maximum captured batch size is 9" in str(exc)
            else: raise AssertionError("oversize graph selected")
            runner.destroy()
            assert not runner.graphs and runner.hidden_states is None
    return records


def run(api):
    with torch.inference_mode(), api._cpu_storage(), numerics.patches(api) as ref:
        eager = scenario(api, ref)
        graph = scenario(api, ref, graph=True)
        changed = scenario(api, ref, second_round_golden=11)
        changed_graph = scenario(api, ref, graph=True, second_round_golden=11)
    for direct, replay in ((eager, graph), (changed, changed_graph)):
        assert [{k:v for k,v in row.items() if k != "bucket"} for row in direct] == [
            {k:v for k,v in row.items() if k != "bucket"} for row in replay]

    # Only the second round's first golden input changes. Check the target token, the
    # resulting draft in slot 2, and what the next round reads after the batch swaps rows.
    assert eager[0] == changed[0]
    assert eager[1]["final"] == [6, 2] and changed[1]["final"] == [11, 2]
    assert eager[1]["offsets"] == [1, 0] and changed[1]["offsets"] == [0, 0]
    assert eager[1]["next_pool"][2] == [7, 9] and changed[1]["next_pool"][2] == [12, 14]
    assert all(a == b for slot, (a, b) in enumerate(zip(eager[1]["next_pool"], changed[1]["next_pool"],
                                                        strict=True)) if slot != 2)
    assert eager[2]["final"] == [9, 8] and changed[2]["final"] == [9, 7]
    assert eager[2]["offsets"] == [0, 1] and changed[2]["offsets"] == [0, 0]
    return {"两轮交接及跳过零槽": eager, "三次图回放": graph, "second-round-golden-token": changed}


def worker(project, original, rank, store):
    torch.set_num_threads(1)
    dist = torch.distributed
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=store.as_uri(),
                            timeout=timedelta(seconds=60))
    try:
        assert dist.get_backend() == "gloo" and dist.get_rank() == rank and dist.get_world_size() == 2
        with loader.loaded(project, original, mask_project=project) as api, torch.inference_mode(), api._cpu_storage(), numerics.patches(api) as ref:
            directory = project / loader.REL
            assert Path(api.__file__).resolve() == directory / "target_sampling.py"
            assert Path(api._sampler.__file__).resolve() == original / loader.SAMPLER
            runtime = sys.modules.get(loader.PACKAGE + "._target_sampling_runtime")
            if (directory / "_target_sampling_driver.dao").is_file():
                assert Path(runtime.__file__).resolve() == directory / "_target_sampling_runtime.py"
                assert Path(runtime._host.__file__).resolve() == project / loader.SHARED
                assert runtime._host._DRIVER.resolve() == directory / "_target_sampling_driver.dao"
            else:
                assert runtime is None
            calls = set()
            def profile(frame, event, arg):
                if event == "call" and runtime is not None and frame.f_code is runtime.invoke.__code__:
                    if frame.f_locals.get("namespace") is api.__dict__:
                        calls.add(frame.f_locals["name"])

            prior = sys.getprofile()
            try:
                sys.setprofile(profile)
                observations = scenario(api, ref, rank=rank, world=2)
            finally:
                sys.setprofile(prior)
            if runtime is not None:
                assert {"TargetSampling.forward", "TargetSampling._decode"} <= calls, (rank, calls)
                if rank == 0:
                    assert {"TargetSampling.sample", "TargetSampling._decode._decode_post_func"} <= calls, calls
                else:
                    assert "TargetSampling.sample" not in calls, calls
            return observations
    finally:
        dist.destroy_process_group()


def verify_exchange(ranks):
    assert len(ranks) == 2 and len(ranks[0]) == len(ranks[1]) == 3
    for driver, follower in zip(*ranks, strict=True):
        assert driver["final"] == follower["broadcast_golden"] and driver["offsets"] == follower["broadcast_offsets"]
        assert follower["follower_output_empty"] and follower["target_output_not_allocated"]


def run_gloo(project, original):
    if not torch.distributed.is_available() or not torch.distributed.is_gloo_available():
        raise RuntimeError("CPU PyTorch with Gloo is required")
    project, original = Path(project).resolve(), Path(original).resolve()
    env = dict(os.environ)
    if not env.get("GLOO_SOCKET_IFNAME"):
        for _, name in socket.if_nameindex():
            if name in ("lo", "lo0"):
                env["GLOO_SOCKET_IFNAME"] = name
                break
    with tempfile.TemporaryDirectory(prefix="deepinfer-target-sampling-gloo-") as scratch:
        work = Path(scratch).resolve()
        processes = []
        try:
            for rank in (0, 1):
                command = [sys.executable, "-I", "-B", str(Path(__file__).resolve()),
                           "--project", str(project), "--original", str(original), "--rank", str(rank),
                           "--store", str(work / "store"), "--report", str(work / f"{rank}.json")]
                with (work / f"{rank}.log").open("wb") as log:
                    child = subprocess.Popen(command, cwd=work, stdout=log, stderr=subprocess.STDOUT,
                                             env={**env, "DEEPINFER_TEST_ATTENTION_RANK": str(rank)})
                processes.append(child)
            for rank, proc in enumerate(processes):
                if proc.wait(timeout=120):
                    logs = "\n".join((work / f"{r}.log").read_text(errors="replace") for r in (0, 1))
                    raise RuntimeError(f"Sampling Gloo rank {rank} exited with {proc.returncode}\n{logs}")
            ranks = [json.loads((work / f"{rank}.json").read_bytes()) for rank in (0, 1)]
        finally:
            for proc in processes:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
    verify_exchange(ranks)
    return {"world_size": 2, "collective": "Gloo _broadcast_coalesced", "ranks": ranks}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--rank", type=int, choices=(0, 1), help=argparse.SUPPRESS)
    parser.add_argument("--store", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    project, original = args.project.resolve(), args.original.resolve()
    if args.rank is None:
        result = run_gloo(project, original)
    else:
        result = worker(project, original, args.rank, args.store.resolve())
    args.report.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
