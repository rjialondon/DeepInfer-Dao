"""封存图运行器的共享视图、重放、销毁及性能缓存。CPU 事件时间由试卷给定。"""
from __future__ import annotations

from contextlib import contextmanager, ExitStack, nullcontext
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
import torch.distributed as dist

from dflash_checks import loader as draft_loader, rounds as draft_rounds
from model_runner_checks import distributed

FILES=["deepinfer/worker/"+f for f in ("cuda_graph_runner.py","dflash_cuda_graph_runner.py",
    "target_sampling_cuda_graph_runner.py","decode_perf_cache.py")]+["deepinfer/model_executor/model_output.py",
    "deepinfer/model_executor/input_metadata/input_metadata.py"]


class Stream:
    def __init__(self): self.waits=[]
    def wait_stream(self,other): self.waits.append(other)


class Graph:
    def __init__(self,**kw):
        self.call=None
        self.pool_id=None
        self.replays=0
        self.instantiations=0
    def pool(self): return self.pool_id
    def instantiate(self): self.instantiations+=1
    def replay(self):
        assert self.call is not None
        self.replays+=1
        self.call()


class Trace:
    def __init__(self):
        self.active=[]
        self.captures=[]
        self.handle_reg=[]
        self.flips=[]
        self.unbinds=0
        self.stream=Stream()

    @contextmanager
    def capturing(self,graph,*,pool,stream,capture_error_mode):
        assert capture_error_mode=="thread_local" and not self.active
        graph.pool_id=pool if pool is not None else (1,len(self.captures)+1)
        self.captures.append((graph,pool,stream))
        self.active.append(graph)
        try: yield
        finally: self.active.pop()

    def unbind(self): self.unbinds+=1


class Event:
    def __init__(self,**kw): self.records=0
    def record(self,stream=None): self.records+=1
    def query(self): return True
    def synchronize(self): pass


def env(stack,obj,**fields):
    for k,v in fields.items():
        stack.enter_context(patch.object(obj,k,v,create=True))


def as_md(api,rows):
    assert all(v is rows[0] for v in rows) and not rows[0].is_prompt
    return dict(input_ids=torch.arange(len(rows),dtype=torch.int32),positions=torch.arange(len(rows),dtype=torch.int32),
                valid_token_mask=torch.zeros(len(rows),dtype=torch.bool),gate_force_random=torch.zeros(len(rows),dtype=torch.bool))


@contextmanager
def main_graph(api,group=None,*,with_timer=True,device_input=False):
    sealed_main=sys.modules[api.CudaGraphRunner.__module__]
    out_cls=sealed_main.CausalLMForwardOutput
    tr=Trace()
    m=api.ModelRunner.__new__(api.ModelRunner)
    m.block_size=4
    m.max_num_blocks=16
    m.window_size,m.swa_block_size=(4,0),16
    m.vocab_size=16
    m.nextn=2
    m.use_cuda_graph=True
    m.target_sampling_use_cuda_graph=m.dflash_use_cuda_graph=True
    m.dflash_cuda_graph_runner=m.target_sampling_cuda_graph_runner=None
    m.model_config=NS(model="tiny-model")
    m.parallel_config=NS(data_parallel_size=1,context_parallel_size=1,expert_parallel_size=group.size() if group else 1)
    cp=NS(rank=lambda:0,size=lambda:1)
    pg=NS(context_parallel_group=lambda:cp,expert_parallel_group=lambda:group,get_rank=lambda:0)
    class Cache(NS):
        def __getitem__(self,index):
            assert index==7
            return self
    cache=Cache(swa_block_size_kvstore=16)
    fail=NS(batch=None)
    class Model:
        def __init__(self):
            self.outputs=[]
            self.calls=[]
            self.model_metadata=NS(input_metadata_class=api.InputMetadata,
                prepare_inputmetadata_dict=lambda bl,rows,out,**kw:as_md(api,rows))
        def allocate_output(self,n):
            out=out_cls(torch.full((n,16),-99.,dtype=torch.bfloat16))
            self.outputs.append(out)
            return out
        def __call__(self,*,kv_caches,input_metadata):
            assert kv_caches is cache
            n=len(input_metadata.input_ids)
            self.calls.append(n)
            if n==fail.batch:
                raise RuntimeError("capture bucket failure")
            x=input_metadata.input_ids.long()
            out=torch.zeros((n,16),dtype=torch.bfloat16)
            out.scatter_(1,x.remainder(16)[:,None],4.)
            return out_cls(out)
    m.model=Model()
    m.model.lm_head=NS(weight=torch.eye(16,dtype=torch.bfloat16))
    with ExitStack() as s:
        s.enter_context(api._cpu_storage())
        env(s,api.envs,DEEPINFER_USE_NEXTN_DECODE=2,DEEPINFER_CUDAGRAPH_BATCH_SIZE_INTERVAL=4)
        s.enter_context(patch.multiple(api,SequenceMetadata=lambda **kw:NS(**kw),SequenceData=list,
                                      PG=pg,get_nextn_pad_token_ids=lambda vocab:[vocab-1]*2))
        s.enter_context(patch.object(torch.Tensor,"cuda",lambda t,*a,**k:t if device_input else t.clone()))
        s.enter_context(patch.multiple(torch.cuda,Stream=Stream,current_stream=lambda:tr.stream,
                     stream=lambda st:nullcontext(),CUDAGraph=Graph,graph=tr.capturing,Event=Event,
                     mem_get_info=lambda:(104857600,209715200)))
        fake_timer=NS(supported=lambda:with_timer,unbind_graphs=tr.unbind,register_graph=tr.handle_reg.append,
                      flip_event_buffer=tr.flips.append)
        s.enter_context(patch.multiple(sealed_main,PG=pg,cuda_graph_timer=fake_timer,
            PLATFORM=NS(is_gpu=with_timer),graph_timer=NS(GraphHandle=lambda g:NS(graph=g))))
        m.cuda_graph_runner=api.CudaGraphRunner(6,input_on_device=device_input)
        yield NS(owner=m,cache=cache,trace=tr,main=sealed_main,fail=fail,pg=pg)


@torch.inference_mode()
def capture_main(f):
    owner=f.owner
    runner=owner.cuda_graph_runner
    start=len(owner.model.calls)
    owner.capture_model(f.cache)
    assert list(runner.graphs)==[6,4,2,1]
    assert owner.model.calls[start:]==[6,6,4,4,2,2,1,1]
    for n,d in runner.graphs.items():
        # CPU replay executes the same captured model and copies into the original output view.
        d.graph.call=lambda d=d: d.output.copy_(f.main._run_model(owner.model,f.cache,d.input_metadata_source,d.input_metadata_device,
                                                                  not runner.input_on_device))
        assert d.output.hidden_states.data_ptr()==runner.graphs[6].output.hidden_states.data_ptr()
        assert d.graph.pool() is runner.graph_memory_pool
        assert (d.input_metadata_source.input_ids.data_ptr()==d.input_metadata_device.input_ids.data_ptr())==runner.input_on_device
        assert d.input_metadata_source is not d.input_metadata_device
        assert d.input_metadata_source.valid_token_mask.data_ptr()==runner.graphs[6].input_metadata_source.valid_token_mask.data_ptr()
    b,d=runner.select(3)
    assert b==4
    d.input_metadata_source.input_ids.copy_(torch.tensor([3,5,7,9],dtype=torch.int32))
    out=runner.replay(d)
    assert out is d.output and out.hidden_states.argmax(-1).tolist()==[3,5,7,9]
    if d.graph_handle:
        assert f.trace.flips[-1] is d.graph_handle and len(f.trace.handle_reg)>=4
    return runner


class Singleton:
    def size(self): return 1


class LocalDist:
    ReduceOp=dist.ReduceOp
    @staticmethod
    def get_rank(group): return 0
    @staticmethod
    def get_global_rank(group,rank): return rank
    @staticmethod
    def broadcast_object_list(data,src,group): assert src==0 and len(data)==1
    @staticmethod
    def all_reduce(tensor,group,op=None): assert group.size()==1


def samples(size,rank):
    # Rank 1 has a different extreme, and a different ordering of the middle three.
    return [90+size,4+size,1+size,7+size,2+size] if rank==0 else [11+size,5+size,92+size,3+size,8+size]


@torch.inference_mode()
def profile_case(api,folder,group=None,*,rank=0):
    actual=group is not None
    group=group or Singleton()
    comm=dist if actual else LocalDist
    cache_mod=sys.modules[api.DecodePerfCache.__module__]
    with main_graph(api,group) as f, ExitStack() as s:
        runner=capture_main(f)
        f.owner.model.calls.clear()
        clock=NS(tick=0,active=-1,count={},reduce=[],sync=0)
        def now():
            class E:
                def record(self,stream=None): self.stamp=clock.tick
                def synchronize(self): clock.sync+=1
                def elapsed_time(self,other): return other.stamp-self.stamp
            return E()
        for size,rec in runner.graphs.items():
            old=rec.graph.call
            def replay(old=old,size=size):
                old()
                assert runner.graphs[size].input_metadata_source.valid_token_mask.all()
                assert runner.graphs[size].input_metadata_source.gate_force_random.all()
                idx=clock.count.get(size,0)
                clock.tick+=0 if idx%6==0 else samples(size,rank)[idx%6-1]
                clock.count[size]=idx+1
            rec.graph.call=replay
        def reduce(v,group,op=None):
            clock.reduce.append(float(v.item()))
            if actual: comm.all_reduce(v,op=comm.ReduceOp.SUM,group=group)
        shim=NS(ReduceOp=dist.ReduceOp,all_reduce=reduce)
        s.enter_context(patch.object(api,"dist",shim))
        s.enter_context(patch.object(cache_mod,"dist",comm))
        s.enter_context(patch.object(torch.cuda,"Event",lambda **kw:now()))
        env(s,api.envs,DEEPINFER_DECODE_PERF_CACHE_DIR=str(folder),DEEPINFER_DECODE_PERF_CACHE_TTL_SEC=120)
        c=api.DecodePerfCache(f.owner.model_config.model,f.owner.parallel_config,runner.batch_sizes,group)
        # Dirty paths never leave this newly-created /tmp directory.
        now_s=__import__("time").time()
        if rank==0:
            (folder/"unparseable-file").write_text("stale")
            (folder/(c.hash_key+"."+"0"*32+"."+str(int(now_s)-10000))).write_text("[]")
        if actual: dist.barrier(group)
        vals=f.owner.profile_decode_perf()
        expected=[]
        for size in runner.batch_sizes:
            per_rank=[sum(sorted(samples(size,r))[1:-1])/3 for r in range(group.size())]
            expected.append((size,torch.tensor(per_rank,dtype=torch.float32).sum().item()/group.size()))
        assert vals==expected and clock.count=={b:6 for b in runner.batch_sizes}
        assert len(clock.reduce)==28 and clock.sync==40
        assert clock.reduce[::7]==[0.]*4 and all(v>0 for v in clock.reduce[6::7])
        if actual: dist.barrier(group)
        files=list(folder.iterdir())
        assert len(files)==1 and not files[0].name.endswith(".tmp") and json.loads(files[0].read_text())==[list(row) for row in expected]
        masks=runner.graphs[6].input_metadata_source
        masks.gate_force_random.zero_()
        previous=clock.count.copy()
        vals2=f.owner.profile_decode_perf()
        assert vals2==vals and clock.count==previous and not masks.gate_force_random.any()
        return {"group_size":group.size(),"durations_by_size":{str(b):samples(b,rank) for b in runner.batch_sizes},
                "avg_ms":[list(row) for row in vals],"total_replays":sum(previous.values()),"all_reduces":len(clock.reduce),
                "event_waits":clock.sync,"cache_hit_replays":sum(clock.count.values())-sum(previous.values()),"files":len(files)}


@torch.inference_mode()
def auxiliary_case(api,*,interrupted=False):
    with main_graph(api) as f, ExitStack() as s:
        owner=f.owner

        missing_bucket=None
        if interrupted:
            f.fail.batch=2
            try:
                owner.capture_model(f.cache)
            except RuntimeError as error:
                assert error.args==("capture bucket failure",)
            else:
                raise AssertionError("expected interrupted main capture")
            f.fail.batch=None
            current=owner.cuda_graph_runner
            assert list(current.graphs)==[6,4]
            try:
                current.select(2)
            except KeyError as error:
                assert error.args==(2,)
                missing_bucket={"query":2,"error":type(error).__name__,"args":list(error.args)}
            else:
                raise AssertionError("missing bucket was selectable")
        else:
            current=capture_main(f)
        full_count=len(f.trace.captures)
        main_buckets=list(current.graphs)
        largest=current.graphs[max(current.graphs)].input_metadata_device
        # Keep the actual data and operation types of each side of the earlier migration.
        draft=s.enter_context(draft_loader.loaded(api._sampling_root, api._sealed_root))
        target=draft._target
        gm_t,gm_d=target._graph,draft._dflash_graph
        dmodel,prev,ref,aux=draft_rounds.direct_fixture(draft,s,cap=3)
        env(s,target.envs,DEEPINFER_USE_NEXTN_DECODE=2,DEEPINFER_SAMPLER_FORCE_TOPK=0,
            DEEPINFER_COMPUTE_SUM_SMALLER_PROBS=True,DEEPINFER_MAX_TOP_LOGPROBS=2,
            DEEPINFER_DECODE_TOKEN_BLACKLIST=None,DEEPINFER_CUDAGRAPH_BATCH_SIZE_INTERVAL=4)
        env(s,gm_d.envs,DEEPINFER_DFLASH_CUDAGRAPH_BATCH_SIZE_INTERVAL=2)
        for path,names in ((prev.PREPARE,["prepare_verification_input_ref"]),(prev.MASK,["apply_token_bitmask_ref"])):
            prev.definitions(api._sealed_root,path,names,aux)
        aux["_BITS_PER_BLOCK"]=32
        aux["DRAFT_POS_HASH_MUL"]=prev.integer_constant(api._sealed_root,prev.COMMON,"DRAFT_POS_HASH_MUL")
        s.enter_context(patch.multiple(target,get_logits=aux["get_logits"],apply_token_bitmask=aux["apply_token_bitmask_ref"],
            prepare_verification_input=aux["prepare_verification_input_ref"],gather=prev.cpu_gather))
        s.enter_context(patch.object(gm_t,"prepare_verification_input",aux["prepare_verification_input_ref"]))
        s.enter_context(patch.object(gm_t,"ops",NS(prepare_verification_input_tl=lambda *a:None)))
        s.enter_context(patch.object(gm_d,"copy_dflash_decode_input",aux["copy_dflash_decode_input_ref"]))
        tmodel=target.TargetSampling(16,3,torch.nn.Identity())
        owner.model.sampler=NS(target_sampling=tmodel)
        owner.model.MTP_module=dmodel
        tg=owner.target_sampling_cuda_graph_runner=gm_t.TargetSamplingCudaGraphRunner(6)
        dg=owner.dflash_cuda_graph_runner=gm_d.DFlashCudaGraphRunner(3,True)
        base=tmodel.run_sampling
        def track(w,h,inputs,pool):
            assert w is owner.model.lm_head.weight and pool is dmodel.mtp_info_pool
            raw=h.move()
            if f.trace.active:
                f.trace.active[-1].call=lambda:base(w,target.Movable(raw),inputs,pool)
            return base(w,target.Movable(raw),inputs,pool)
        s.enter_context(patch.object(tmodel,"run_sampling",track))
        def build(md,first,offset,block,window,*,swa_block_size):
            assert md is largest and block==2 and window==4 and swa_block_size==16
            return md
        s.enter_context(patch.object(type(largest),"build_dflash_input",build,create=True))
        d_old=dmodel.run_drafts
        def track_d(md,inputs,caches):
            assert md is largest and caches is f.cache
            if f.trace.active:
                f.trace.active[-1].call=lambda:d_old(md,inputs,caches)
            return d_old(md,inputs,caches)
        s.enter_context(patch.object(dmodel,"run_drafts",track_d))
        owner.capture_target_sampling_model()
        owner.capture_dflash_model(f.cache)
        assert tmodel.decode_graph_runner is tg and dmodel.decode_graph_runner is dg
        assert list(tg.graphs)==[6,4,2,1] and list(dg.graphs)==[3,2,1]
        assert all(entry.graph.call is not None for table in (tg.graphs,dg.graphs) for entry in table.values())
        assert all(p is current.graph_memory_pool and st is current.graph_stream for _,p,st in f.trace.captures[full_count:])
        assert all(entry.inputs.kernel.sample_positions.data_ptr()==tg.graphs[6].inputs.kernel.sample_positions.data_ptr()
                   for entry in tg.graphs.values())
        assert all(entry.decode_input.first_token_positions.data_ptr()==dg.graphs[3].decode_input.first_token_positions.data_ptr()
                   for entry in dg.graphs.values())
        assert tg.hidden_states is owner.model.outputs[-1].hidden_states
        # Live DFlash replays into the common shared proposal pool; target graph sees these exact rows.
        inp=draft_rounds.decode(draft,[2,5],[1,2],[0,0],None)
        proposed=dg.replay(inp)
        assert proposed.token_ids.tolist()==[[3,5],[6,8]]
        assert dmodel.mtp_info_pool.token_ids[2:6].tolist()==[3,5,6,8]
        batch,_,_=prev.inputs(target,[3,3],[1,2],[2,1],None)
        choices=[3,5,9,6,12,10]
        tg.hidden_states.copy_(prev.score(choices))
        moved=target.Movable(tg.hidden_states)
        answer=tg.replay(moved,batch.driver,batch.decode)
        assert not moved and answer is tg.graphs[6].output
        assert answer.sampled_token_ids_gpu[:2].tolist()==[9,12]
        assert answer.last_valid_offset[:2].tolist()==[2,1]
        live={"replayed_drafts":proposed.token_ids.tolist(),"target_tokens":answer.sampled_token_ids_gpu[:2].tolist(),
              "accept":answer.last_valid_offset[:2].tolist()}
        tiny=dg.graphs[1]
        cap=len(f.trace.captures)
        owner.destroy_cuda_graphs()
        assert tg.graphs=={} and tg.replay_done is None and dg.graphs is dg.decode_input_padding is None
        assert tiny.graph is tiny.decode_input is tiny.output is None
        assert current.graphs is current.graph_stream is current.graph_memory_pool is None
        owner.destroy_cuda_graphs()
        return {**live,"missing_main_bucket":missing_bucket,"capture_count":cap,
                "main_buckets":main_buckets,"shared_pool_and_stream":True,"target_shapes":[1,2,4,6],"dflash_shapes":[1,2,3],
                "shared_hidden_and_output_views":True,"destroy_twice":True}


@torch.inference_mode()
def early_and_failure(api):
    # Disabled configurations return before touching a model, a group, or torch.cuda.
    off=api.ModelRunner.__new__(api.ModelRunner)
    off.use_cuda_graph=off.target_sampling_use_cuda_graph=off.dflash_use_cuda_graph=False
    off.cuda_graph_runner=off.target_sampling_cuda_graph_runner=off.dflash_cuda_graph_runner=None
    assert off.capture_model(None) is off.capture_target_sampling_model() is off.capture_dflash_model(None) is None
    assert off.profile_decode_perf()==[] and off.destroy_cuda_graphs() is None
    with main_graph(api,with_timer=False,device_input=True) as f:
        o=f.owner
        asserted=[]
        for method,args in ((o.capture_target_sampling_model,()),(o.capture_dflash_model,(f.cache,))):
            try: method(*args)
            except AssertionError as exc: asserted.append(str(exc))
            else: raise AssertionError("missing main graph guard")
        f.fail.batch=2
        try: o.capture_model(f.cache)
        except RuntimeError as exc: assert str(exc)=="capture bucket failure"
        else: raise AssertionError("missing capture failure")
        leftovers=o.cuda_graph_runner.graphs
        assert list(leftovers)==[6,4]
        observed=[]
        # The two auxiliary prerequisites check for a truthy graph dictionary. Observe the actual dispatch after partial main capture.
        def receive(*args,**kwargs):
            observed.append(("target" if "embedding" in kwargs else "dflash",kwargs))
        o.model.lm_head=NS(weight=torch.eye(16))
        o.model.MTP_module=NS(mtp_info_pool=object())
        o.model.sampler=NS(target_sampling=NS())
        o.target_sampling_cuda_graph_runner=NS(max_batch_size=6,capture=receive)
        o.dflash_cuda_graph_runner=NS(capture=receive)
        o.capture_target_sampling_model()
        o.capture_dflash_model(f.cache)
        assert [kind for kind,kw in observed]==["target","dflash"]
        assert observed[1][1]["main_input_metadata"] is leftovers[6].input_metadata_device
        old_data=leftovers[6]
        f.fail.batch=None
        full=capture_main(f)
        assert old_data.graph is None and full.input_on_device
        return {"disabled":True,"guards":asserted,"failed_main_bucket":2,"partial_buckets":[6,4],
                "aux_dispatch_after_partial":[k for k,kw in observed],"retry_full":list(full.graphs),
                "same_cpu_storage_in_device_input_mode":True}


@torch.inference_mode()
def run(api):
    with tempfile.TemporaryDirectory(prefix="model-runner-profile-") as td:
        prof=profile_case(api,Path(td))
    return {"curve":prof,"combined_capture":auxiliary_case(api),"partial_capture":early_and_failure(api),
            "auxiliary_after_partial_main":auxiliary_case(api,interrupted=True)}


def run_gloo(project, original, worker_root, runner_root, sampling_root):
    record = distributed.run_pair("curve", project, original, worker_root, runner_root, sampling_root)
    ranks = record["ranks"]
    first, second = ranks
    assert first["avg_ms"] == second["avg_ms"]
    assert first["durations_by_size"] != second["durations_by_size"]
    for rank in ranks:
        assert rank["group_size"] == 2 and rank["total_replays"] == 24
        assert rank["all_reduces"] == 28 and rank["cache_hit_replays"] == 0
        assert rank["event_waits"] == 40 and rank["files"] == 1
    for size, measured in first["avg_ms"]:
        values = [sum(sorted(rank["durations_by_size"][str(size)])[1:-1]) / 3 for rank in ranks]
        assert torch.tensor(values, dtype=torch.float32).sum().item() / 2 == measured
    return record
