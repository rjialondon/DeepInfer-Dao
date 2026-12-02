"""Exercise the selected WorkerBase lifecycle and Worker failure/retry boundaries on a CPU."""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import weakref
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import torch


BASE="deepinfer/worker/"
RUNNER=BASE+"model_runner.py"
GRAPH=BASE+"cuda_graph_runner.py"
TARGET_GRAPH=BASE+"target_sampling_cuda_graph_runner.py"
DRAFT_GRAPH=BASE+"dflash_cuda_graph_runner.py"
ENGINE="deepinfer/engine/llm_engine.py"


def read(root,path,name,space,cls=None):
    tree=ast.parse((root/path).read_text())
    if cls:
        tree=next(item for item in tree.body if isinstance(item,ast.ClassDef) and item.name==cls)
    node=next(item for item in tree.body if getattr(item,"name",None)==name)
    code=ast.Module(body=[ast.parse("from __future__ import annotations").body[0],node],type_ignores=[])
    exec(compile(code,str(root/path),"exec"),space)
    return space[name]


class Fault(RuntimeError):
    pass


class Journal:
    def __init__(self):
        self.calls=[]
        self.point=None

    def hit(self,name,*values):
        self.calls.append([name,*values])
        if self.point==name:
            self.point=None
            raise Fault(name)

    def names(self):
        return [row[0] for row in self.calls]


def failed(fn,point):
    try:
        fn()
    except Fault as exc:
        assert str(exc)==point
    else:
        raise AssertionError(f"missing failure at {point}")


class Token:
    """Weak-referenceable container for dependency lifetime checks."""
    pass


class ClosedRPC(Exception):
    pass


def new_settings(journal):
    class Settings:
        def __setattr__(self,name,value):
            journal.hit(name,value)
    return Settings()


def selected_runner(api,space):
    root=api._worker_root
    read(root,GRAPH,"build_graph_batch_sizes",space)
    for cls,path in (("CudaGraphRunner",GRAPH),("TargetSamplingCudaGraphRunner",TARGET_GRAPH),("DFlashCudaGraphRunner",DRAFT_GRAPH)):
        space[cls]=type(cls,(),{"__init__":read(root,path,"__init__",space,cls)})
    return type("ModelRunner",(),{"__init__":read(api._sealed_root,RUNNER,"__init__",space,"ModelRunner")})


def install_constructor(api,st,j,flags,remote=False):
    base=api._base
    def hook(key):
        return lambda *args,**kw:j.hit(key,*args,**kw)
    log=NS(info=lambda *args:None)
    rspace={"torch":torch,"envs":flags,"EngineType":api.EngineType,"logger":log}
    runner=selected_runner(api,rspace)
    st.enter_context(patch.object(base,"ModelRunner",runner))
    # Exercise the actual _init_torch statements without changing global PyTorch thread counts or hardware state.
    subtorch=NS(device=torch.device,backends=NS(cuda=NS(matmul=new_settings(j))),
                _C=NS(_accelerator_setAllocatorSettings=hook("allocator")),
                set_num_threads=hook("threads"),set_num_interop_threads=hook("interop"),
                compiler=NS(config=new_settings(j)),
                cuda=NS(set_device=lambda d:j.hit("device",str(d)),
                        memory=NS(_record_memory_history=lambda *,max_entries:j.hit("profile",max_entries))))
    dist_state=Token()
    dist_state.initialized=False
    def start_dist(**kw):
        assert kw["backend"]=="gloo" and kw["timeout"]==flags.DEEPINFER_GLOO_TIMEOUT
        j.hit("distributed",kw["world_size"],kw["rank"],kw["init_method"])
        dist_state.initialized=True
    def group_init(dp, *,ep_size,cp_size,enp_size,async_start):
        j.hit("groups",dp,ep_size,cp_size,enp_size,async_start)
    st.enter_context(patch.dict(os.environ,{"CUDA_VISIBLE_DEVICES":"5,8"}))
    st.enter_context(patch.multiple(base,envs=flags,torch=subtorch,dist=NS(is_initialized=lambda:dist_state.initialized,
                init_process_group=start_dist),init_parallel_groups=group_init,configure_worker_environment=hook("environment"),
                configure_worker_kernels=hook("kernels"),_bind_numa=hook("numa"),bind_cpu=hook("bind_cpu"),
                set_random_seed=hook("seed"),gc=NS(disable=hook("gc.disable"),collect=hook("gc.collect"),freeze=hook("gc.freeze"))))
    st.enter_context(patch.object(api,"envs",flags))
    if remote:
        # tqdm's lock is process-local; installing the same RLock interface avoids the optional dependency.
        tqdm=ModuleType("tqdm")
        def set_lock(lock):
            assert lock.acquire()
            lock.release()
            j.hit("lock")
        tqdm.tqdm=NS(set_lock=set_lock)
        st.enter_context(patch.dict(sys.modules,{"tqdm":tqdm}))
    return dist_state


def constructor(api,typ,*,follower=False,fail=None,spawn=False):
    j=Journal()
    engine=getattr(api.EngineType,typ)
    flags=NS(DEEPINFER_USE_NEXTN_DECODE=2,DEEPINFER_ZERO_OVERHEAD_SCHEDULING=True,DEEPINFER_GC_INTERVAL_STEP=3,
             DEEPINFER_ENFORCE_EAGER=False,DEEPINFER_TARGET_SAMPLING_ENFORCE_EAGER=False,
             DEEPINFER_DFLASH_ENFORCE_EAGER=False,DEEPINFER_CUDAGRAPH_BATCH_SIZE_INTERVAL=4,
             DEEPINFER_DFLASH_CUDAGRAPH_BATCH_SIZE_INTERVAL=3,DEEPINFER_GLOO_TIMEOUT=17,
             DEEPINFER_PROFILE_TORCH_CUDA_MEMORY=1 if typ=="COMPLETION" else None)
    callbacks=api.EngineCallbacks() if not follower else None
    observed={}
    receiver=api.Worker.__new__(api.Worker)
    def get_vocab():
        j.hit("runner.vocab")
        if not spawn:
            assert receiver.engine_callbacks is callbacks and receiver.prev_step_state is None and receiver.nextn==2
            assert receiver.is_driver_worker is not follower
        return 37
    mc=NS(seed=73,max_num_seqs=5,get_vocab_size=get_vocab)
    pc=NS(engine_type=engine,data_parallel_rank=2,engine_rank=1,data_parallel_size=3,context_parallel_size=2,
          expert_parallel_size=2,engram_parallel_size=1,world_size=6)
    sc=NS(max_num_seqs=5)
    cfg=NS(block_size=16)
    local=1 if follower else 0
    rank=local+2
    args=(engine,mc,pc,sc,cfg,local,local,"file://fixture-transport",not follower)
    with ExitStack() as st:
        state=install_constructor(api,st,j,flags,follower)
        class CpuCacheEngine:
            def __init__(self,config,model_cfg,max_num_seqs):
                assert config is cfg and model_cfg is pc and max_num_seqs==5
                j.hit("cache.create",cfg.block_size,max_num_seqs)
                self.gpu_cache=torch.arange(5*cfg.block_size).reshape(5,cfg.block_size)
        st.enter_context(patch.object(api._base,"CacheEngine",CpuCacheEngine))
        def inspect(w):
            assert w.prev_step_state is None and w.engine_callbacks is callbacks and w.local_rank==local
            assert w.cp_rank==local and w.global_rank==rank and w.dp_rank==2 and w.nextn==2
            assert w.model_config is mc and w.parallel_config is pc and w.scheduler_config is sc and w.cache_config is cfg
            assert w.engine_type is engine and str(w.device)==f"cuda:{local}"
            assert w.cache_engine is w.gpu_cache is None
            assert w.model_runner.model_config is mc and w.model_runner.parallel_config is pc
            assert w.model_runner.scheduler_config is sc and w.model_runner.is_driver_worker is not follower
            assert w.model_runner.vocab_size==37 and w.model_runner.block_size==16 and w.model_runner.model is None
            assert w.gc_interval_step==(30 if typ=="COMPLETION" else 3)
            r=w.model_runner
            if typ=="PROMPT":
                assert r.cuda_graph_runner is r.target_sampling_cuda_graph_runner is r.dflash_cuda_graph_runner is None
            else:
                assert r.cuda_graph_runner.max_batch_size==15 and r.cuda_graph_runner.input_on_device
                assert r.dflash_cuda_graph_runner.max_num_seqs==5 and r.dflash_cuda_graph_runner.do_sample is not follower
                assert r.cuda_graph_runner.batch_sizes==[1,2,4,8,12,15] and r.dflash_cuda_graph_runner.batch_sizes==[1,2,3,5]
                if follower:
                    assert r.target_sampling_cuda_graph_runner is None
                else:
                    assert r.target_sampling_cuda_graph_runner.max_batch_size==15
            for _ in range(w.gc_interval_step):
                w.maybe_gc_collect()
            assert w.step==0
            r.model=NS(cfg=pc)
            w.init_cache_engine()
            assert w.gpu_cache is w.cache_engine.gpu_cache and w.gpu_cache[-1,-1].item()==79
            assert w.gpu_id==int("5,8".split(",")[local])
            result=w.flush_inflight_reqs()
            assert isinstance(result,np.ndarray) and result.dtype==np.uint64 and result.size==0
            observed.update(rank=rank,gc_interval=w.gc_interval_step,cache_tail=79,callback_bound=w.engine_callbacks is callbacks,
                            main_graph=r.use_cuda_graph,target_graph=r.target_sampling_use_cuda_graph,draft_graph=r.dflash_use_cuda_graph)
        if follower:
            st.enter_context(patch.object(api.Worker,"_fixture_inspect",inspect,create=True))
            pending=iter(["_fixture_inspect","flush_inflight_reqs"])
            def packet(value):
                assert value is None
                command=next(pending,None)
                j.hit("rpc",command)
                if command is None:
                    raise ClosedRPC
                return command,{}
            st.enter_context(patch.multiple(api._base,cp_broadcast_object=packet,
                                           set_pdeathsig=lambda sig:j.hit("pdeath",int(sig))))
        if spawn:
            mod=ModuleType("deepinfer.worker.runtime_config")
            mod.expose_all_gpus_to_cuda_driver=lambda:j.hit("expose")
            st.enter_context(patch.dict(sys.modules,{"deepinfer.worker.runtime_config":mod}))
            launch=read(api._worker_root,ENGINE,"_spawn_worker",{})
            run=lambda:launch(*args)
        else:
            run=lambda:api.Worker.__init__(receiver,*args,engine_callbacks=callbacks)
        if fail:
            j.point=fail
            failed(run,fail)
            assert receiver.engine_callbacks is callbacks and receiver.nextn==2 and receiver.prev_step_state is None
            assert hasattr(receiver,"model_runner")==(fail!="runner.vocab")
            assert hasattr(receiver,"device")== (fail in ("kernels","groups"))
            # A group bring-up failure leaves the process group initialized. The next init skips its creation.
            assert state.initialized==(fail=="groups")
            observed["partial"]={"attrs":sorted(vars(receiver)),"calls":list(j.calls)}
            j.calls.clear()
        if follower:
            try:
                run()
            except ClosedRPC:
                pass
            else:
                raise AssertionError("follower returned from its loop")
        else:
            run()
            inspect(receiver)
        setup=(["expose"] if spawn else [])+(["lock"] if follower else [])+[
            "runner.vocab","gc.disable","allow_fp16_reduced_precision_reduction","allow_bf16_reduced_precision_reduction",
            "allocator","threads","interop","force_cudagraph_gc"]+(["profile"] if typ=="COMPLETION" else [])+[
            "environment","numa","device","kernels","bind_cpu","seed"]+([] if fail=="groups" else ["distributed"])+["groups"]
        if follower:
            setup+=["gc.collect","gc.freeze","pdeath","rpc","gc.collect","cache.create","rpc","rpc"]
        else:
            setup+=["gc.collect","cache.create"]
        assert j.names()==setup,(j.names(),setup)
        for expected in (["seed",73+rank],["bind_cpu",[5,8][local]],["device",f"cuda:{local}"],["groups",3,2,2,1,True]):
            assert expected in j.calls
        if follower:
            assert ["pdeath",int(signal.SIGKILL)] in j.calls
        observed["calls"]=j.calls
    return observed


@contextmanager
def steps(api,*,zos,driver=True,graph=4):
    j=Journal()
    worker=api.Worker.__new__(api.Worker)
    runner=Token()
    runner.is_driver_worker=worker.is_driver_worker=driver
    worker.model_runner=runner
    worker.gpu_cache=torch.tensor([71])
    worker.nextn=2
    worker.prev_step_state=None
    worker.step=0
    worker.gc_interval_step=1000
    flags=NS(DEEPINFER_ZERO_OVERHEAD_SCHEDULING=zos,DEEPINFER_ENABLE_MTP_VARLEN=True)
    data={}
    refs={}
    returned={}
    pairs={}
    latest=Token()
    latest.ident=None
    latest.end=0
    def graph_flush():
        j.hit("graph.flush")
    def timed(name):
        j.hit(name)
        return pairs.setdefault((latest.ident,name),(Token(),Token()))
    timer=NS(latest_event_pair=timed,flush_out=lambda *,non_blocking:j.hit("timer.flush",non_blocking))
    def prompt_logprobs(seqs,values):
        j.hit("prompt",seqs[0].number)
        return values
    real_post=read(api._sealed_root,RUNNER,"post_process",dict(torch=torch,envs=flags,cuda_timer=timer,update_prompt_logprobs=prompt_logprobs),"ModelRunner")
    output=read(api._sealed_root,RUNNER,"MainModelOutput",dict(dataclass=dataclass,__name__=api.__name__))
    class Event:
        def __init__(self,*,enable_timing=True):
            assert enable_timing
            self.ident=latest.ident
            self.recorded=False
            latest.end+=1
        def record(self):
            j.hit("end.record",self.ident)
            self.recorded=True
        def synchronize(self):
            assert self.recorded
            j.hit("end.sync",self.ident)
    def forward(seqs,cache,*,metadata_zos=None,total_q=None):
        n=latest.ident=seqs[0].number
        assert cache is worker.gpu_cache and torch.is_inference_mode_enabled()
        assert total_q in (3,None) and metadata_zos is None
        j.hit("forward",n)
        h=torch.tensor([n,n+1],dtype=torch.float32)
        md=Token()
        md.ident=n
        packet=output(h,md,graph)
        refs[n]=[weakref.ref(x) for x in (packet,md,h)]
        return packet
    def sample(seqs,md,movable,cache,*,scheduler_outputs):
        n=md.ident
        assert torch.is_inference_mode_enabled() and cache is worker.gpu_cache
        assert (scheduler_outputs is data[n][1]) and refs[n][0]() is None
        j.hit("sample",n)
        h=movable.move()
        assert not movable and h is refs[n][2]() and torch.equal(h,torch.tensor([n,n+1.]))
        sample=Token()
        sample.number=n
        sample.post_funcs=[lambda:j.hit("post.1",n),lambda:j.hit("post.2",n)]
        sample.prompt_logprobs=None
        refs[n].append(weakref.ref(sample))
        return sample
    def sync(outputs):
        n=outputs.number
        assert outputs is data[n][1] and refs[n][0]() is refs[n][2]() is None
        assert refs[n][1]() is not None
        j.hit("pre.sync",n)
    def engine(state):
        n=state.sampler_output.number
        assert state.seq_metadata_list is data[n][0] and state.scheduler_outputs is data[n][1]
        assert state.sample_end_evt.recorded and state.sampler_output is refs[n][3]()
        assert refs[n][0]() is refs[n][1]() is refs[n][2]() is None
        if graph and not state.is_prompt:
            assert state.forward_events is pairs[(n,"device_forward")] and state.sample_events is pairs[(n,"device_sample")]
        j.hit("engine",n)
        return returned[n]
    def post(seqs,sampler,is_prompt):
        j.hit("model.post",sampler.number)
        return real_post(runner,seqs,sampler,is_prompt)
    runner.execute_main_model=forward
    runner.execute_sample=sample
    runner.post_process=post
    worker.engine_callbacks=api.EngineCallbacks(post_process_fn=engine,pre_sampler_sync_fn=sync) if driver else None
    worker._correct_seqlens_qk=lambda seq,n:None
    def execute(n,*,prompt=True):
        seqs,sched=data.setdefault(n,([NS(number=n,seqlen_q=3)],NS(number=n,num_batched_tokens=3)))
        # Noncontiguous uint64 buffers, including values outside the signed int64 range.
        if n not in returned:
            returned[n]=np.array([2**63+n,97,n],dtype=np.uint64)[::2]
        return worker.execute_model_step(prompt,False,seqs,sched)
    with ExitStack() as st:
        st.enter_context(patch.multiple(api,envs=flags,cuda_timer=timer,cuda_graph_timer=NS(flush_out=graph_flush)))
        st.enter_context(patch.object(torch.cuda,"Event",Event))
        yield NS(j=j,w=worker,go=execute,answers=returned,data=data,refs=refs,record=latest)


def by(tags, key, n):
    return tags.count([key,n])


def retry_after_execute(api,point,zos):
    with steps(api,zos=zos) as f:
        if zos:
            initial=f.go(10)
            assert initial.size==0 and initial.dtype==np.uint64
            old=f.w.prev_step_state
            assert old.seq_metadata_list is f.data[10][0]
            f.j.calls.clear()
        else:
            old=None
        f.j.point=point
        failed(lambda:f.go(20,prompt=False),point)
        assert f.w.prev_step_state is old
        first=list(f.j.calls)
        if 20 in f.refs:
            # A failed execution owns no retained forward tensors. Failure traceback has left scope.
            assert all(ref() is None for ref in f.refs[20])
        repeated=f.go(20,prompt=False)
        expected=10 if zos else 20
        assert repeated is f.answers[expected] and repeated.tolist()==[2**63+expected,expected]
        second=f.j.calls[len(first):]
        if zos:
            assert f.w.prev_step_state is not old
            assert f.w.flush_inflight_reqs() is f.answers[20]
            assert f.w.prev_step_state is None
            # Previous callbacks that had already completed can run again when a later
            # phase fails; the real ModelRunner has already cleared its post_funcs list.
            first_engine=by(first,"engine",10)
            assert by(second,"engine",10)==1 and first_engine==int(point in (
                "engine","sample","device_sample","pre.sync","end.record"))
            prev_done="post.2" in [k[0] for k in first] and point!="post.2"
            assert by(second,"post.1",10)==(0 if prev_done else 1)
        else:
            assert f.w.prev_step_state is None and f.w.flush_inflight_reqs().dtype==np.uint64
        return {"failed":first,"retry":second,"returned":repeated.tolist(),"old_retained_on_failure":zos}


def flush_retry(api,point):
    with steps(api,zos=True) as f:
        assert not len(f.go(7))
        old=f.w.prev_step_state
        f.j.calls.clear()
        f.j.point=point
        failed(f.w.flush_inflight_reqs,point)
        assert f.w.prev_step_state is old
        first=list(f.j.calls)
        assert f.w.flush_inflight_reqs() is f.answers[7]
        again=f.j.calls[len(first):]
        assert f.w.prev_step_state is None and f.w.flush_inflight_reqs().size==0
        assert by(again,"end.sync",7)==1
        pending=point in ("end.sync","graph.flush","model.post","post.1","post.2")
        assert by(again,"post.1",7)==int(pending)
        assert by(again,"post.2",7)==int(pending)
        return {"failed":first,"retry":again,"returned":f.answers[7].tolist()}


def execute_failures(api):
    out={}
    for mode,points in [(True,["forward","device_forward","end.sync","graph.flush","post.2","prompt","timer.flush","engine",
                              "sample","device_sample","pre.sync","end.record"]),
                        (False,["forward","device_forward","sample","device_sample","pre.sync","end.record","end.sync",
                                "graph.flush","post.2","engine"])]:
        for point in points:
            key=("zos/" if mode else "synchronous/")+point
            out[key]=retry_after_execute(api,point,mode)
    for point in ("end.sync","graph.flush","model.post","post.1","post.2","prompt","timer.flush","engine"):
        out["flush/"+point]=flush_retry(api,point)
    with steps(api,zos=True,driver=False,graph=0) as f:
        result=f.go(3)
        old=f.w.prev_step_state
        assert result.size==0 and result.dtype==np.uint64
        f.j.calls.clear()
        result=f.w._post_process_step(old,skip_sync=True)
        assert result.size==0 and result.dtype==np.uint64
        assert f.j.names()==["model.post","post.1","post.2","timer.flush"] and f.w.prev_step_state is old
        assert not len(f.w.flush_inflight_reqs()) and f.w.prev_step_state is None
        out["follower/skip_sync"]={"trace":f.j.calls}
    return out


def run(api):
    result={}
    for typ in ("PROMPT","NORMAL","COMPLETION"):
        result[typ+"/driver"]=constructor(api,typ)
        result[typ+"/follower"]=constructor(api,typ,follower=True)
    for point in ("runner.vocab","kernels","groups"):
        result["construct/retry/"+point]=constructor(api,"COMPLETION",fail=point)
    result["execution"]=execute_failures(api)
    result["spawn"]=run_child(api)
    return result


def run_child(api):
    # Enter the actual engine process target and the follower RPC loop in a fresh interpreter.
    cmd = [sys.executable, "-I", "-B", __file__, "--child", str(api._worker_root),
           str(api._sealed_root), str(api._sampling_root)]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
    if p.returncode:
        raise RuntimeError(p.stderr[-3000:])
    result = json.loads(p.stdout)
    assert result.pop("pid") != os.getpid() and result["rank"] == 3
    return result


if __name__ == "__main__" and sys.argv[1:2] == ["--child"]:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from worker_checks.loader import loaded

    worker, original, sampling = map(Path, sys.argv[2:])
    with loaded(worker, original, sampling_project=sampling) as api:
        result = constructor(api, "COMPLETION", follower=True, spawn=True)
    print(json.dumps(dict(result, pid=os.getpid()), ensure_ascii=False))
