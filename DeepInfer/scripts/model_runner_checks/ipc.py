"""从 ModelRunner 入口在 CPU 张量上验证两 rank 的输入、采样交接和固定图缓冲。"""
from __future__ import annotations

import ast
from contextlib import contextmanager, ExitStack, nullcontext
import sys
import runpy
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from model_runner_checks import distributed
COMM="deepinfer/model_executor/parallel_utils/communication_op.py"
PG_FILE="deepinfer/model_executor/parallel_utils/parallel_state.py"
QUEUE="deepinfer/distributed/shm_broadcast.py"
META="deepinfer/model_executor/input_metadata/input_metadata.py"
GRAPH="deepinfer/worker/cuda_graph_runner.py"
FILES=[COMM,PG_FILE,QUEUE,META,GRAPH,"deepinfer/copy_streams.py","deepinfer/model_executor/model_output.py",
       "deepinfer/worker/model_runner.py","csrc/engine/prepare_sample.cpp","csrc/engine/input_metadata/prepare_tensor_input_base.cpp"]
COLLECTIVE="Gloo broadcast_object_list/broadcast/_broadcast_coalesced"


class Stream:
    def wait_stream(self,other):
        pass


class Graph:
    def __init__(self,*args,**kwargs):
        self.fn=None
        self.replays=0
    def pool(self):
        return (0,0)
    def replay(self):
        assert self.fn is not None
        self.replays+=1
        self.fn()


def bind_object_broadcast(root,pg):
    body=ast.parse((root/PG_FILE).read_bytes()).body
    node=next(n for n in body if getattr(n,"name",None)=="cp_broadcast_object")
    env=dict(PG=pg)
    import __future__
    exec(compile(ast.Module([node],[]),PG_FILE,"exec",flags=__future__.annotations.compiler_flag),env)
    return env[node.name]


def pack_for_copy(tensors):
    # Match the H2D batch's 256-byte layout to exercise the sealed zero-copy branch.
    counts=[(t.nbytes+255)//256*256 for t in tensors]
    slab=torch.zeros(sum(counts),dtype=torch.uint8)
    result=[]
    pos=0
    for tensor,count in zip(tensors,counts,strict=True):
        view=torch.empty(0,dtype=tensor.dtype).set_(slab.untyped_storage(),pos//tensor.element_size(),tensor.shape)
        view.copy_(tensor)
        result.append(view)
        pos+=count
    return result


def input_columns(rows):
    ids=[]; positions=[]; valid=[]
    for row in rows:
        for j in range(row.seqlen_q):
            ids.append(0 if row.is_placeholder else row.seq_id*10+j)
            positions.append(row.seqlen_k-row.seqlen_q+j)
            valid.append(not row.is_placeholder)
    i32=lambda x:torch.tensor(x,dtype=torch.int32)
    return dict(input_ids=i32(ids),positions=i32(positions),valid_token_mask=torch.tensor(valid,dtype=torch.bool),
                positions_c={"4":i32([v//4 for v in positions])},total_q=len(ids))


def native_rows(n,phase,shape,prompt_logprobs):
    entities=[]; rows=[]
    for index,q in enumerate(shape):
        sid=2-index if phase==4 else index+1
        tokens=[sid]*max(6,q)
        params=NS(temperature=1.,top_p=1.,top_k=1,seq_seed=11+sid,top_logprobs=2,prompt_logprobs=prompt_logprobs,
                  first_n_token_no_eos=0,eos_id=15,ignore_eos=False,max_tokens=64)
        s=n.make_sequence(sid,tokens,sid,params,None,[5,8],0)
        if phase>=3:
            n.feedback(s,2,sid,3,[5,8],[],None,0,None,[])
        entities.append(s)
        is_prompt=phase<=2
        rows.append(n.metadata(s,is_prompt,q,q if is_prompt else q+2))
    return rows,n.schedule(entities,list(shape),phase<=2)


def scenario(api,n,rank=0,world=1):
    dist=torch.distributed
    group=dist.group.WORLD if world==2 else NS(size=lambda:1,rank=lambda:0)
    pg=NS(context_parallel_group=lambda:group)
    if world==2:
        mq=runpy.run_path(str(api._runner_root/QUEUE))["MessageQueue"]
        pg.mq=mq(None,rank==0,group)
    send=bind_object_broadcast(api._runner_root,pg)
    comm=api._communication
    gm=sys.modules[api.CudaGraphRunner.__module__]
    met=sys.modules["deepinfer.model_executor.input_metadata.input_metadata"]
    protocol=[]; produced=[]; calls=[]; results=[]
    def object_message(payload):
        val=send(payload)
        protocol.append(val[0] if isinstance(val,tuple) else "graph-fields")
        return val
    @contextmanager
    def graph_scope(g,**kw):
        assert not active and kw["capture_error_mode"]=="thread_local"
        active.append(g)
        try:
            yield
        finally:
            active.pop()
    stream=Stream(); active=[]; packed_copy=[True]
    with ExitStack() as st:
        st.enter_context(torch.inference_mode())
        st.enter_context(api._cpu_storage())
        st.enter_context(patch.multiple(api.envs,create=True,DEEPINFER_USE_NEXTN_DECODE=2,DEEPINFER_ENFORCE_EAGER=False,
            DEEPINFER_ZERO_OVERHEAD_SCHEDULING=False,DEEPINFER_DFLASH_ENFORCE_EAGER=True,DEEPINFER_DISABLE_SYNC_GUARD=True,
            DEEPINFER_TARGET_SAMPLING_ENFORCE_EAGER=True, DEEPINFER_CUDAGRAPH_BATCH_SIZE_INTERVAL=4,
            DEEPINFER_YOCO_PREFILL_KEEP_TOKENS=2))
        st.enter_context(patch.multiple(torch.cuda,Stream=Stream,current_stream=lambda:stream,stream=lambda _:nullcontext(),
                                      graph=graph_scope,CUDAGraph=Graph))
        st.enter_context(patch.object(api.cuda_timer,"record",lambda *args,**kw:nullcontext()))
        st.enter_context(patch.object(api.copy_streams,"to_device",
                            lambda values:pack_for_copy(values) if packed_copy[0] else [t.clone() for t in values]))
        # The CPU communicator can send these exact tensors; only the CUDA admission
        # property is mapped while inside the sealed communication functions.
        def with_cpu_tensors(fn):
            def decorated(*args,**kw):
                def admitted(tensor):
                    owner=sys._getframe(1).f_globals.get("__name__")
                    return owner in (comm.__name__,met.__name__) or tensor.device.type=="cuda"
                with patch.object(torch.Tensor,"is_cuda",property(admitted)):
                    return fn(*args,**kw)
            return decorated
        st.enter_context(patch.multiple(api,PG=pg, broadcast_tensor_dict=with_cpu_tensors(comm.broadcast_tensor_dict),
                prepare_sampler_inputs=lambda rows,width,mode,keep,sched:n.prepare_sampler_inputs(
                    rows,width,n.YocoPrefillTruncationMode(mode),keep,sched),
                DecodeSamplingInputs=n.DecodeSamplingInputs,SamplerInputs=n.SamplerInputs))
        st.enter_context(patch.multiple(comm,PG=pg,cp_broadcast_object=object_message))
        st.enter_context(patch.multiple(met,PG=pg,cp_broadcast_object=object_message))
        st.enter_context(patch.object(met.InputMetadata,"broadcast",with_cpu_tensors(met.InputMetadata.broadcast)))
        st.enter_context(patch.object(gm,"PG",pg))
        runner=api.ModelRunner(NS(get_vocab_size=lambda:32),NS(engine_type=api.EngineType.NORMAL),
                               NS(max_num_seqs=2),rank==0,block_size=4)
        runner.max_num_blocks=64; runner.window_size=4; runner.swa_block_size=16
        graph=runner.cuda_graph_runner
        typ=met.InputMetadataV4
        phase=[0]
        def prepare(block, rows, out, *, max_num_blocks,window_size,swa_block_size,metadata_zos):
            assert block==4 and max_num_blocks==64 and window_size==4 and swa_block_size==16
            data=input_columns(rows)
            if out is None:
                return data
            for key,t in data.items():
                if isinstance(t,torch.Tensor):
                    out[key].copy_(t)
                elif isinstance(t,dict):
                    out[key]["4"].copy_(t["4"])
            return out
        class Model:
            model_metadata=NS(prepare_inputmetadata_dict=prepare,input_metadata_class=typ)
            def allocate_output(self,size):
                self.full=api.CausalLMForwardOutput(torch.zeros(size,2))
                return self.full
            def __call__(self,*,kv_caches,input_metadata):
                m=input_metadata
                assert torch.equal(m.positions_c["4"],m.positions//4)
                return api.CausalLMForwardOutput(torch.stack((m.input_ids,m.positions),-1).float()
                            *m.valid_token_mask.reshape(-1,1))
            def sample(self,*,model_output,sampler_inputs,input_metadata,seq_metadata_list,kv_caches):
                assert (seq_metadata_list is not None)==(rank==0)
                assert (sampler_inputs.driver is not None)==(rank==0)
                assert kv_caches is caches
                hidden=model_output.move().hidden_states
                dec=sampler_inputs.decode
                def values(x):
                    return None if x is None else x.tolist()
                call={"selected":values(sampler_inputs.selected_token_indices),
                      "prompt_rows":values(sampler_inputs.selected_prompt_indices),
                      "first":None if dec is None else values(dec.mtp_first_token_positions),
                      "q":None if dec is None else values(dec.mtp_seqlens_q)}
                if input_metadata.is_prompt:
                    assert dec is None
                calls.append(call)
                return hidden[sampler_inputs.selected_token_indices.long()].tolist()
        model=runner.model=Model()
        caches=object()
        runner.yoco_prefill_truncation_mode="mask"
        def run_model(*args):
            result=base(*args)
            if active:
                m,cache,src,dev,copy=args
                dest=m.full.narrow(len(dev.input_ids))
                active[0].fn=lambda:dest.copy_(base(m,cache,src,dev,copy))
            return result
        base=gm._run_model
        st.enter_context(patch.object(gm,"_run_model",run_model))
        def placeholder(prompt):
            # This extension exposes SequenceMetadata's production constructor.
            return runner._placeholder_seq_metadata(prompt)
        def empty(rows):
            return typ(is_prompt=False,num_reqs=len(rows),**input_columns(rows))
        st.enter_context(patch.object(torch.Tensor,"cuda",lambda t,*a,**kw:t.clone()))
        if world==2:
            assert group.rank()==rank
        # First exercise eager with no captured graphs.
        for ix,shape in enumerate(((3,2),(3,2),(2,1),(2,1),(3,2),(3,),(1,)),1):
            prompt=ix<=2
            if ix==4:
                graph.capture(model,caches,empty,placeholder(False))
                assert graph.batch_sizes==[1,2,4,6]
            if ix==5:
                runner.yoco_prefill_truncation_mode="mask"
            if ix==2:
                runner.yoco_prefill_truncation_mode="compact"
            if ix==3:
                runner.yoco_prefill_truncation_mode="compact"  # decode must select off regardless.
            packed_copy[0]=ix!=2
            if ix==7:
                rows=[placeholder(False)]; sched=None
            else:
                rows,sched=native_rows(n,ix,shape,prompt_logprobs=ix==1)
            before=len(protocol)
            main=runner.execute_main_model(rows if rank==0 else None,caches,total_q=sum(shape) if ix%2 else None)
            m=main.input_metadata
            assert type(m) is typ and m.num_reqs==len(shape) and m.is_prompt==prompt
            expected=input_columns(rows)
            count=sum(shape); bucket=main.graph_size
            assert bucket==([0,0,0,4,6,4,1][ix-1])
            padding=bucket-count if bucket else 0
            want_ids=expected["input_ids"].tolist()+[0]*padding
            want_pos=expected["positions"].tolist()+[0]*padding
            want_valid=expected["valid_token_mask"].tolist()+[False]*padding
            assert m.input_ids.tolist()==want_ids and m.positions.tolist()==want_pos and m.valid_token_mask.tolist()==want_valid
            assert m.positions_c["4"].tolist()==[x//4 for x in want_pos]
            if bucket:
                chosen,data=graph.select(count)
                assert chosen==bucket and data.graph.replays>=1 and data.input_metadata_device is m
                assert main.model_output.hidden_states.data_ptr()==model.full.hidden_states.data_ptr()
            move=api.Movable(main.model_output)
            sampled=runner.execute_sample(rows if rank==0 else None,m,move,caches,sched if rank==0 else None)
            assert not move
            indices=calls[-1]["selected"]
            wanted_indices=([2,4] if ix==1 else [0,1] if ix==2 else list(range(count)))
            assert indices==wanted_indices,(ix,indices,wanted_indices)
            assert sampled==[[float(want_ids[j]),float(want_pos[j])] if want_valid[j] else [0.,0.] for j in indices]
            if prompt:
                assert calls[-1]["prompt_rows"]==(list(range(count)) if ix==1 else None)
            else:
                assert calls[-1]["first"]==[sum(shape[:j]) for j in range(len(shape))] and calls[-1]["q"]==list(shape)
            results.append({"phase":ix,"prompt":prompt,"bucket":bucket,"reqs":len(shape),"ids":want_ids,
                "mask":want_valid,"positions":want_pos,"native_sampling":calls[-1],"sampled":sampled,"wire":protocol[before:]})
        assert graph.graphs[4].graph.replays==2
        assert graph.graphs[4].input_metadata_device.input_ids.data_ptr()==graph.graphs[6].input_metadata_device.input_ids.data_ptr()
        try:
            graph.select(7)
        except ValueError as exc:
            assert "maximum captured batch size is 6" in str(exc)
        else: raise AssertionError("oversize graph selected")
        graph.destroy()
        assert graph.graphs is None
    return {"rank":rank,"driver_only_sampling":rank==0,"rounds":results}


def replay_messages(api,n):
    # Trace both entry points in one interpreter; the two-rank proof separately
    # exercises actual object/tensor collectives.
    met=sys.modules["deepinfer.model_executor.input_metadata.input_metadata"]
    queue=[]
    def wire(msg=None,*,src):
        assert src==0
        if msg is None:
            return queue.pop(0)
        queue.append({k:(v.clone() if isinstance(v,torch.Tensor) else v) for k,v in msg.items()})
        return msg
    group=NS(size=lambda:2)
    with ExitStack() as st:
        st.enter_context(api._cpu_storage())
        st.enter_context(patch.multiple(api,PG=NS(context_parallel_group=lambda:group),
                            broadcast_tensor_dict=wire,DecodeSamplingInputs=n.DecodeSamplingInputs,SamplerInputs=n.SamplerInputs,
                            prepare_sampler_inputs=lambda rows,width,mode,keep,sched:
                                n.prepare_sampler_inputs(rows,width,n.YocoPrefillTruncationMode(mode),keep,sched)))
        stream=object()
        st.enter_context(patch.object(torch.cuda,"current_stream",lambda:stream))
        st.enter_context(patch.object(api.copy_streams,"to_device",lambda tensors:[t.clone() for t in tensors]))
        driver=api.ModelRunner.__new__(api.ModelRunner)
        driver.is_driver_worker,driver.use_cuda_graph,driver.nextn=True,False,2
        driver.block_size,driver.max_num_blocks,driver.window_size,driver.swa_block_size=4,64,4,16
        driver.yoco_prefill_truncation_mode="mask"
        driver.model=NS(model_metadata=NS(input_metadata_class=met.InputMetadataV4,
            prepare_inputmetadata_dict=lambda block,rows,out,**kw:input_columns(rows)))
        follower=api.ModelRunner.__new__(api.ModelRunner)
        follower.is_driver_worker=False
        rows,sched=native_rows(n,3,(2,1),False)
        x=driver._prepare_input(rows,None)
        d=driver.prepare_sampler_inputs(rows,x[0],sched)
        y=follower._prepare_input(None,None)
        f=follower.prepare_sampler_inputs(None,y[0])
        assert not queue and x[1:]==y[1:] and d.driver is not None and f.driver is None
        assert x[0].input_ids.tolist()==y[0].input_ids.tolist()==[10,11,20]
        assert f.selected_token_indices.tolist()==[0,1,2] and f.decode.mtp_first_token_positions.tolist()==[0,2]
        queue.append({"is_prompt":True})
        try:
            follower.prepare_sampler_inputs(None,y[0])
        except AssertionError:
            pass
        else:
            raise AssertionError("follower accepted a sampler message for the wrong phase")
        return {"received":y[0].input_ids.tolist(),"sample_indices":f.selected_token_indices.tolist(),
                "wrong_phase_rejected":True,"driver_parameters_absent":True}


def run(api,native):
    return {"driver": scenario(api,native), "follower_local": replay_messages(api,native)}


def verify_exchange(ranks):
    a,b=ranks
    assert a["rank"]==0 and b["rank"]==1 and a["driver_only_sampling"] and not b["driver_only_sampling"]
    assert a["rounds"]==b["rounds"] and len(a["rounds"])==7
    tags=[r["wire"] for r in a["rounds"]]
    assert tags[0][0]=="packed" and tags[1][0]=="multi"
    assert all("graph-fields" in t for t in tags[3:])
    assert all(len(t)>=2 for t in tags)
    assert any("packed" in t for t in tags) and any("multi" in t for t in tags)


def run_gloo(project, original, worker_root, runner_root, sampling_root, native_path):
    record = distributed.run_pair("input", project, original, worker_root, runner_root,
                                  sampling_root, native_path=native_path)
    verify_exchange(record["ranks"])
    return record
