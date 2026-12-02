"""Exercise the chosen package's offline entrypoint, engine, Worker and process transports on CPU.

The scheduler and model use deterministic fixture batches. The selected Worker, engine methods,
MessageQueue, deferred releases, PyTorch collectives and POSIX byte ring execute their own code.
"""
from __future__ import annotations
import argparse
import ast
from collections import defaultdict
from contextlib import ExitStack, contextmanager, nullcontext
from datetime import timedelta
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import torch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from worker_checks import loader, ring
ENGINE="deepinfer/engine/llm_engine.py"
OFFLINE="deepinfer/entrypoints/llm.py"
BASE="deepinfer/worker/base.py"
PARALLEL="deepinfer/model_executor/parallel_utils/parallel_state.py"
QUEUE="deepinfer/distributed/shm_broadcast.py"
RUNNER="deepinfer/worker/model_runner.py"
FILES=[ENGINE,OFFLINE,BASE,PARALLEL,QUEUE,RUNNER]
PREFIX=2**63+1000


def definitions(src,file,cls,selected,ns):
    body=ast.parse((src/file).read_bytes()).body
    if cls:
        body=next(c.body for c in body if isinstance(c,ast.ClassDef) and c.name==cls)
    found=[n for n in body if getattr(n,"name",None) in selected]
    assert len(found)==len(selected)
    unit=ast.Module([ast.parse("from __future__ import annotations").body[0],*found],[])
    exec(compile(unit,str(src/file),"exec"),ns)


class Event:
    def __init__(self,*args,**kwargs):
        self.recorded=False
    def record(self):
        self.recorded=True
    def synchronize(self):
        assert self.recorded


class StopLoop(Exception):
    pass


class Timer:
    def record(self,*args,**kw):
        return nullcontext_decorator()
    def add_time(self,*args):
        pass
    def flush_out(self,**kw):
        pass


@contextmanager
def nullcontext_decorator():
    yield


def scenario(api,rank=0,world=1,zos=True,tail=False,queue=None):
    dist=torch.distributed
    ctx=dist.group.WORLD if world>1 else NS(size=lambda:1)
    pg=NS(cpu_cp_group=ctx,cpu_data_parallel_group=lambda:NS(size=lambda:1),
          data_parallel_group=lambda:NS(size=lambda:1))
    src=api._worker_root
    timer=Timer()
    events,wire,collectives,returned=[],[],[],[]
    registry,release,scheduled,updates={},[],[],[]
    phase = {"n":0}
    outputs_for_phase={1:[14,21],2:[34,42],3:[],4:[55]}
    def seq(rid,q):
        return NS(request_id=rid,seqlen_q=q,is_last_prompt_chunk=False)
    batches=[([seq("2",2),seq("1",3)],True),([seq("1",1),seq("2",1)],False),([],False)]
    if tail:
        batches.append(([seq("2",1)],False))

    def build(sched,capacity,ids,*args,**kwargs):
        assert capacity==32 and ids.tolist()==outputs_for_phase[sched.phase]
        handles=[]
        for idx,(row,tok) in enumerate(zip(sched.scheduled_seqs,ids.tolist(),strict=True)):
            h=PREFIX+100*sched.phase+idx
            registry[h]=NS(request_id=row.request_id,token_id=tok,finished=sched.phase in (2,4))
            handles.append(h)
        return np.asarray(handles,dtype=np.uint64)
    def clone(h):
        value=registry[int(h)]
        return NS(**vars(value))
    def release_handles(handles):
        vals=handles.tolist()
        release.append(vals)
        for h in vals:
            del registry[h]
    class Scheduler:
        def has_unfinished_seqs(self):
            return phase["n"]<len(batches)
        def schedule(self,_):
            idx=phase["n"]
            rows,is_prompt=batches[idx]
            phase["n"]+=1
            s=NS(phase=idx+1,prompt_run=is_prompt,scheduled_seqs=rows,finished_seqs=[],
                 num_batched_tokens=sum(r.seqlen_q for r in rows),has_clone_or_zero=False,is_empty=lambda:not rows)
            def update(seqs,q,remap,nextn):
                assert seqs is rows and nextn==0 and remap.tolist()==[1,0] and q.tolist()==[1,1]
                updates.append([s.phase,q.tolist(),remap.tolist()])
            s.update_metadata_for_sampling_zos=update
            scheduled.append(idx+1)
            return rows,s
        def process_outputs(self,s,accepted,ids,so):
            assert not len(accepted) and ids.tolist()==outputs_for_phase[s.phase]
            events.append(["post",s.phase,ids.tolist()])
            return np.empty(0),np.zeros(len(ids),dtype=np.int32)
    def mtp(s,enabled,ids,confidence):
        assert not enabled and not ids.numel() and confidence is None
    def prepare(rows,prior,n,nextn):
        assert n==2 and nextn==0
        indexes=[next((i for i,r in enumerate(prior) if r.request_id==s.request_id),-1) for s in rows]
        return (torch.tensor(indexes,dtype=torch.int32),torch.ones(n,dtype=torch.int32),
                torch.tensor([3,4],dtype=torch.int32),True)
    @contextmanager
    def h2d():
        def copy(meta,*names):
            for name in names:
                setattr(meta,name,getattr(meta,name).clone())
        yield NS(async_copy=copy)
    class Runner:
        use_cuda_graph=False
        def __init__(self):
            self.calls=0
            self.is_driver_worker=rank==0
        def execute_main_model(self,rows,cache,metadata_zos=None,total_q=None):
            self.calls+=1
            n=self.calls
            expected=outputs_for_phase[n]
            if n==3:
                assert rows[0].request_id=="placeholder" and total_q is None
            elif rank:
                assert rows is None and total_q is None and metadata_zos is None
            else:
                assert total_q==sum(x.seqlen_q for x in rows)
                if n==2 and zos:
                    assert metadata_zos.remap.tolist()==[1,0]
                    assert metadata_zos.prev_sampled_token_ids[metadata_zos.remap.long()].tolist()==[21,14]
            contribution=torch.tensor([rank+1, n*(rank+1)],dtype=torch.int64)
            if world>1:
                dist.all_reduce(contribution,group=ctx)
            scale=world*(world+1)//2
            assert contribution.tolist()==[scale,n*scale]
            collectives.append(contribution.tolist())
            events.append(["forward",n])
            return NS(graph_size=0,input_metadata=n,model_output=contribution)
        def execute_sample(self,rows,n,movable,cache,*,scheduler_outputs):
            tensor=movable.move()
            assert tensor.tolist()==collectives[-1]
            assert scheduler_outputs is None if (rank or n==3) else scheduler_outputs.phase==n
            events.append(["sample",n])
            out=api._sequence.SamplerOutput()
            ids=torch.tensor(outputs_for_phase[n] if rank==0 else [],dtype=torch.int32)
            out.sampled_token_ids_gpu=ids
            def finish():
                events.append(["ready",n])
                out.sampled_token.token_ids=ids.clone()
            out.post_funcs=[finish]
            return out
    runner=Runner()
    ns=dict(torch=torch,np=np,dist=dist,os=os,time=time,envs=api.envs,PG=pg,EngineType=api.EngineType,
            cpu_timer=timer,cuda_timer=timer,SamplerOutput=api._sequence.SamplerOutput,RequestOutput=NS(clone=clone),
            build_request_outputs=build,process_MTPInfo=mtp,get_finished_seqs_info=lambda s:(0,0,0,0),
            get_nextn_pad_token_ids=lambda v:[],free_deferred_pool_handles=lambda:None,defaultdict=defaultdict,
            logger=api.logger,get_distributed_init_method=lambda cfg:"fixture",
            update_prompt_logprobs=lambda rows,probs:probs,
            SequenceMetadata=NS,SequenceData=lambda x:x,SamplingParams=NS,PLACEHOLDER_REQUEST_ID="placeholder")
    ctor=[]
    class Launch:
        def __init__(self,*,target,name,args,daemon):
            assert args[6]==len(ctor)+1 and daemon and name=="worker-cp1"
            self.args=args
        def start(self):
            ctor.append(self.args[6])
    ns.update(SpawnProcessWithCrashHeader=Launch,_spawn_worker=None)
    definitions(api._sealed_root,RUNNER,"ModelRunner",["post_process","_placeholder_seq_metadata"],ns)
    Runner.post_process=ns["post_process"]
    Runner._placeholder_seq_metadata=ns["_placeholder_seq_metadata"]
    runner.vocab_size=64
    if world>1:
        assert queue is not None
        pg.mq=queue
    definitions(src,PARALLEL,None,["cp_broadcast_object"],ns)
    original_broadcast=ns["cp_broadcast_object"]
    def send(obj):
        msg=original_broadcast(obj)
        wire.append([msg[0],dict(msg[1])])
        return msg
    definitions(src,ENGINE,None,["DeferredRelease"],ns)
    names=["step","_run_workers","_execute_model_async_step","post_process","_process_model_outputs",
           "pre_sampler_sync","flush_inflight_reqs","_init_workers","get_nextn_pad_token_ids",
           "has_unfinished_requests","so_builder_has_pending","post_schedule","post_process_model_outputs",
           "pe_do_save_kvcache","pe_prepare_save_kvcache","do_save_kvcache"]
    definitions(src,ENGINE,"LLMEngine",names,ns)
    Engine=type("Engine",(),{n:ns[n] for n in names})
    ns["get_nextn_pad_token_ids"]=lambda vocab_size:[]
    definitions(src,OFFLINE,"LLM",["_run_engine"],ns)
    def worker_init(worker,et,mc,pc,sc,cc,local_rank,cp_rank,addr,driver):
        assert driver==(rank==0) and cp_rank==rank
        worker.is_driver_worker=driver
        worker.model_runner,worker.gpu_cache,worker.step,worker.gc_interval_step=runner,object(),0,999
    def shutdown():
        raise StopLoop
    with ExitStack() as st:
        st.enter_context(patch.dict(os.environ,{"CUDA_VISIBLE_DEVICES":"0,1"}))
        st.enter_context(patch.multiple(api.envs,create=True,DEEPINFER_ZERO_OVERHEAD_SCHEDULING=zos,
                                       DEEPINFER_USE_NEXTN_DECODE=0,DEEPINFER_ENABLE_MTP_VARLEN=False))
        st.enter_context(patch.object(torch.cuda,"Event",Event))
        st.enter_context(patch.multiple(api,prepare_zos_inputs=prepare,copy_streams=NS(h2d_batch=h2d),
                                       cuda_timer=timer,cuda_graph_timer=timer))
        st.enter_context(patch.multiple(api._base,PG=pg,cp_broadcast_object=send,set_pdeathsig=lambda _:None))
        st.enter_context(patch.object(api.WorkerBase,"__init__",worker_init))
        st.enter_context(patch.object(api.Worker,"finish_fixture",staticmethod(shutdown),create=True))
        if rank:
            worker=api.Worker(api.EngineType.NORMAL,None,None,None,None,rank,rank,"fixture",False)
            assert worker.engine_callbacks is None
            try:
                worker.start_slave_worker_loop()
            except StopLoop:
                pass
            assert worker.prev_step_state is None and worker.step==len(batches)
            assert all(v[0] not in ("post","release_meta","pre") for v in events)
            return {"wire":wire,"events":events,"model_collectives":collectives,"steps":worker.step,
                    "follower_has_no_callbacks":True,"inflight_empty":True}
        engine=Engine()
        engine.parallel_config=NS(context_parallel_size=world)
        engine.model_config=NS(get_vocab_size=lambda:64)
        engine.engine_type=api.EngineType.NORMAL
        engine.scheduler_config=NS(max_num_batched_tokens=32)
        engine.cache_config=None
        engine.scheduler=Scheduler()
        engine.prev_step_start=engine.profile_manager=engine.copy_state=engine.copy_state_event=None
        engine.multi_modal_processor=engine._so_matcher_builder=None
        engine.log_stats=False
        engine.generate_step=0
        engine.request_output_pool=NS(release=release_handles)
        engine.sequence_metadata_pool=NS(release=lambda seqs:events.append(["release_meta",[s.request_id for s in seqs]]))
        engine.deferred_release=ns["DeferredRelease"](engine.sequence_metadata_pool,engine.request_output_pool,None,None)
        engine.process_output=lambda handles:events.append(["flush",handles.tolist()])
        engine.pe_prepare_save_kvcache=lambda rows,done:events.append(["pre","prompt"])
        engine.do_save_kvcache=lambda rows,done:events.append(["pre","decode"])
        engine._init_workers()
        assert ctor==list(range(1,world))
        assert engine.driver_worker.engine_callbacks.pre_sampler_sync_fn.__self__ is engine
        assert engine.driver_worker.engine_callbacks.post_process_fn.__self__ is engine
        original_step=engine.step
        def observed():
            handles=original_step()
            assert handles.dtype==np.uint64
            returned.append(handles.tolist())
            return handles
        engine.step=observed
        offline=NS(llm_engine=engine,decode_sequence=False)
        sequences=ns["_run_engine"](offline,False)
        assert engine.driver_worker.prev_step_state is None
        assert engine.flush_inflight_reqs().tolist()==[]
        # Consume the final collected handles and confirm clones outlive pool release.
        engine.deferred_release.release()
        assert not registry and not engine.deferred_release.sequence_metadata_to_release
        tokens=[[v.token_id for v in seq] for seq in sequences]
        assert tokens==[[21,34],[14,42]+([55] if tail else [])]
        ordered=[[PREFIX+100*n+i for i in range(len(outputs_for_phase[n]))] for n in range(1,len(batches)+1)]
        assert returned==([[]]+ordered[:-1] if zos else ordered)
        assert [v[1:] for v in events if v[0]=="post"]==[[n,outputs_for_phase[n]] for n in range(1,len(batches)+1)]
        timeline=[(e[0],e[1]) for e in events if e[0] in ("forward","sample","ready","post")]
        expected=[]
        for n in range(1,len(batches)+1):
            expected.append(("forward",n))
            if zos and n>1:
                expected.extend([("ready",n-1),("post",n-1)])
            expected.append(("sample",n))
            if not zos:
                expected.extend([("ready",n),("post",n)])
        if zos:
            expected.extend([("ready",len(batches)),("post",len(batches))])
        assert timeline==expected
        assert updates==([[2,[1,1],[1,0]]] if zos else [])
        assert engine.driver_worker.step==len(batches)
        if world>1:
            try:
                engine._run_workers("finish_fixture")
            except StopLoop:
                pass
        return {"tokens_by_request":tokens,"step_handles":returned,"flush_handles":[v[1] for v in events if v[0]=="flush"],
                "events":events,"release_handles":release,"updates":updates,"model_collectives":collectives,
                "wire":wire,"inflight_empty":True,"steps":engine.driver_worker.step}


def run(api):
    return {"ZOS-placeholder-flush":scenario(api),"ZOS-live-flush":scenario(api,tail=True),
            "immediate":scenario(api,zos=False)}


def verify_exchange(ranks):
    a,b=ranks
    assert a["wire"]==b["wire"] and len(a["wire"])==7
    assert [v[0] for v in a["wire"]]==["execute_model_step"]*4+["flush_inflight_reqs"]*2+["finish_fixture"]
    assert all(set(v[1])=={"is_prompt","is_placeholder"} for v in a["wire"][:4])
    assert a["model_collectives"]==b["model_collectives"]==[[3,i*3] for i in range(1,5)]
    assert b["follower_has_no_callbacks"] and a["inflight_empty"] and b["inflight_empty"]
    assert [v for v in a["events"] if v[0] in ("forward","sample","ready")]==b["events"]
    assert a["tokens_by_request"]==[[21,34],[14,42,55]]


def run_rank(project, original, worker_project, sampling_project, rank, store, ring_library):
    torch.set_num_threads(1)
    dist = torch.distributed
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=store.as_uri(),
                            timeout=timedelta(seconds=60))
    try:
        with loader.loaded(project, original, worker_project=worker_project, sampling_project=sampling_project) as api:
            queue_type = runpy.run_path(str(api._worker_root / QUEUE))["MessageQueue"]
            name_preflight = None
            if ring_library is None:
                queue = queue_type(None, rank == 0, dist.group.WORLD)
                assert queue._ring is None and queue._remote_group is dist.group.WORLD
            else:
                queue, name_preflight = ring.create_queue(queue_type, rank, ring_library)
            result = scenario(api, rank, 2, tail=True, queue=queue)
            return {"name_preflight": name_preflight, "result": result}
    finally:
        dist.destroy_process_group()


def run_pair(project, original, *, worker_project=None, sampling_project=None, ring_library=None):
    project, original = Path(project).resolve(), Path(original).resolve()
    worker = Path(worker_project or project).resolve()
    sampling = Path(sampling_project or project).resolve()
    env = dict(os.environ)
    env.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    with tempfile.TemporaryDirectory(prefix="worker-gloo-") as folder, ExitStack() as logs:
        work = Path(folder).resolve()
        extra = ["--ring-library", str(Path(ring_library).resolve())] if ring_library is not None else []
        processes = []
        try:
            for rank in (0, 1):
                log = logs.enter_context((work / f"{rank}.log").open("wb"))
                cmd = [sys.executable, "-I", "-B", str(Path(__file__).resolve()),
                       "--project", str(project), "--original", str(original),
                       "--worker-project", str(worker), "--sampling-project", str(sampling),
                       "--rank", str(rank), "--store", str(work / "store"),
                       "--output", str(work / f"{rank}.json"), *extra]
                rank_env = env | {"DEEPINFER_TEST_ATTENTION_RANK": str(rank)}
                processes.append(subprocess.Popen(cmd, cwd=work, env=rank_env, stdout=log, stderr=log))
            deadline = time.monotonic() + 120
            while any(p.poll() is None for p in processes):
                if any(p.returncode not in (0, None) for p in processes) or time.monotonic() >= deadline:
                    break
                time.sleep(.1)
            if any(p.poll() != 0 for p in processes):
                raise RuntimeError("\n".join(f"rank {r}: {(work / f'{r}.log').read_text()[-4000:]}" for r in (0, 1)))
        finally:
            for child in processes:
                if child.poll() is None:
                    child.kill()
                child.wait()
        records = [json.loads((work / f"{rank}.json").read_bytes()) for rank in (0, 1)]
    ranks = [rec["result"] for rec in records]
    verify_exchange(ranks)
    preflight = records[0]["name_preflight"]
    assert records[1]["name_preflight"] == preflight
    return {"world_size": len(ranks), "transport": "posix-ring" if ring_library else "gloo-object-broadcast",
            "name_preflight": preflight, "ranks": ranks}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("project", "original", "worker-project", "sampling-project", "store", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--rank", required=True, type=int, choices=(0, 1))
    parser.add_argument("--ring-library", type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run with assertions enabled")
    record = run_rank(args.project, args.original, args.worker_project, args.sampling_project, args.rank,
                      args.store, args.ring_library)
    args.output.write_text(json.dumps(record, allow_nan=False) + "\n")
