"""使用原生 remap/回写、封存 Q/K 入口与 PyTorch 参照验证 Worker 的跨步校正。"""
from __future__ import annotations

import ast
from contextlib import contextmanager, ExitStack
from itertools import accumulate
from worker_checks.native import make_seq
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch


OP="deepinfer/model_executor/layers/tilelang_ops/"
Q=OP+"schedule_mtp_varlen.py"
K=OP+"compute_seqlens_k_zos.py"
EXTRA_FILES=[Q,K,OP+"mapped_host_memory.py","deepinfer/copy_streams.py","deepinfer/worker/zos_status.py"]


def functions(root,path,*names):
    nodes=[n for n in ast.parse((root/path).read_bytes()).body if getattr(n,"name",None) in names]
    ns={"torch":torch}
    assert len(nodes)==len(names)
    module=ast.Module([ast.parse("from __future__ import annotations").body[0],*nodes],[])
    exec(compile(module,path,"exec"),ns)
    return ns


@contextmanager
def patches(api,native,*,deferred=False):
    """保留生产 Batch/映射别名和 Python kernel 包装，单设备的存储移动与末端内核改用 CPU。"""
    q=functions(api._worker_root,Q,"compute_seqlens_q_by_confidence_rates","compute_seqlens_q_by_confidence_rates_ref")
    k=functions(api._worker_root,K,"compute_seqlens_k_zos","compute_seqlens_k_zos_ref")
    ctx=NS(copies=[],trace=[],pending=None,scheduled=None,launches=[])
    def copy(tensors):
        outputs=[v.clone() for v in tensors]
        assert all(a.data_ptr()!=b.data_ptr() for a,b in zip(tensors,outputs) if a.numel())
        ctx.copies.append((list(tensors),outputs))
        ctx.trace.append("h2d")
        return outputs
    def q_kernel(*,nextn):
        def launch(remap,rates,work,lengths,prefix,host,total,n):
            assert work.dtype==torch.float32 and work.shape==(n,nextn)
            assert isinstance(host,api.MappedHostMemoryTensor)
            cpu=host.as_subclass(torch.Tensor)
            assert cpu.data_ptr()==host.data_ptr()==ctx.copies[-1][0][1].data_ptr()
            assert lengths.data_ptr()==ctx.copies[-1][1][1].data_ptr()
            q["compute_seqlens_q_by_confidence_rates_ref"](total,remap,rates,lengths,prefix,n_seq=n)
            ctx.launches.append((remap,lengths,prefix,host,rates))
            if deferred:
                assert ctx.pending is None
                ctx.pending=(cpu,lengths.clone())
            else:
                cpu.copy_(lengths)
            ctx.trace.append("q")
        return launch
    def k_kernel(nextn):
        def launch(kl,ql,remap,accepted,n):
            assert kl.data_ptr()==ctx.copies[-1][1][2].data_ptr()
            k["compute_seqlens_k_zos_ref"](kl,ql,remap,accepted,n_seq=n,nextn=nextn)
            ctx.trace.append("k")
        return launch
    class Event:
        def __init__(self): self.action=None
        def record(self):
            assert ctx.pending is not None
            self.action,ctx.pending=ctx.pending,None
            ctx.trace.append("record")
        def synchronize(self):
            if self.action is not None:
                cpu,values=self.action
                cpu.copy_(values)
                self.action=None
            ctx.trace.append("synchronize")
    q.update(ops=NS(compute_seqlens_q_by_confidence_rates_tl=q_kernel),PLATFORM=NS(is_npu=False))
    k.update(ops=NS(compute_seqlens_k_zos_tl=k_kernel))
    stream=object()
    with ExitStack() as s:
        s.enter_context(patch.multiple(api,prepare_zos_inputs=native.prepare_zos_inputs,
                    compute_seqlens_q_by_confidence_rates=q["compute_seqlens_q_by_confidence_rates"],
                    compute_seqlens_k_zos=k["compute_seqlens_k_zos"]))
        s.enter_context(patch.object(api.copy_streams,"to_device",copy))
        s.enter_context(patch.object(torch.cuda,"current_stream",lambda *a,**kw:stream))
        s.enter_context(patch.object(torch.cuda,"current_device",lambda:0))
        if deferred:
            s.enter_context(patch.object(torch.cuda,"Event",Event))
        yield ctx


def integers(v):
    return torch.tensor(v,dtype=torch.int32)


def expected(previous,current,q,k,rc,ac,pad,nextn,varlen,prev_prompt):
    # Explicit scalar ordering. Python stable sort resolves equal products by packed request/step order.
    number=len(q)
    prev={m.seq_id:i for i,m in enumerate(previous) if not m.is_placeholder}
    mapping=[prev.get(m.seq_id,-1) for m in current]
    if not any(r>=0 for r in mapping):
        return None
    updated=list(q)
    if varlen and not prev_prompt:
        ranks=[]
        for i,r in enumerate(mapping):
            prod=1.
            for d in range(len(rc[0])):
                prod*=rc[r][d] if r>=0 else 0.
                ranks.append((prod,i,d))
        ranks.sort(key=lambda item:-item[0])
        updated=[1]*number
        for _,i,_ in ranks[:sum(q)-number]: updated[i]+=1
    kval=list(k)
    if nextn>0 and not prev_prompt:
        kval=[x-a+b-(nextn-ac[r] if r>=0 else 0) for x,a,b,r in zip(k,q,updated,mapping)]
    return mapping+[-1]*pad, updated+[1]*pad,kval+[1]*pad


def scenario(api,native,make,*,name,current_ids,previous_ids,qlens,previous_prompt=False,varlen=True,
             graph_pad=0,nextn=2,rates=None,prior_placeholder=(),want_update=True):
    n=len(current_ids)
    kvlens=[14+i*3+v for i,v in enumerate(qlens)]
    if rates is None: rates=[[.75,.25],[.5,.5],[.875,.75]][:len(previous_ids)]
    accept=[i%(nextn+1) for i in range(len(previous_ids))]
    prevseq=[make(native,i,slot=j+1,draft=list(range(nextn))) for j,i in enumerate(previous_ids)]
    prev=[native.placeholder(s) if j in prior_placeholder else native.metadata(s,previous_prompt,1,3)
          for j,s in enumerate(prevseq)]
    seq=[make(native,id,slot=j+2,draft=list(range(nextn)),seed=100+id,cache=k-qq)
         for j,(id,qq,k) in enumerate(zip(current_ids,qlens,kvlens))]
    rows=[native.metadata(s,False,q,k) for s,q,k in zip(seq,qlens,kvlens)]
    scheduler=native.schedule(seq,qlens)
    initial_slots=[r.read_slot for r in rows]
    prevoutput=NS(sampled_token_ids_gpu=integers(list(range(len(prev)))),
                  predict_token_ids_gpu=integers([list(range(nextn)) for _ in prev]),
                  num_accepted_tokens_gpu=integers(accept),
                  confidence_rates_gpu=torch.tensor(rates,dtype=torch.float32))
    worker=api.Worker.__new__(api.Worker)
    worker.nextn=nextn
    worker.prev_step_state=api.WorkerStepState(prev,None,prevoutput,previous_prompt,False,None)
    selected=[]
    def select(n):
        selected.append(n)
        return n+graph_pad,None
    worker.model_runner=NS(use_cuda_graph=graph_pad>0,cuda_graph_runner=NS(select=select))
    want=expected(prev,rows,qlens,kvlens,rates,accept,graph_pad,nextn,varlen,previous_prompt)
    with patch.object(api.envs,"DEEPINFER_ENABLE_MTP_VARLEN",varlen),patches(api,native,deferred=True) as h:
        prop=worker._correct_seqlens_qk(rows,sum(qlens))
        assert selected==([sum(qlens)] if graph_pad else [])
        if want is None:
            assert prop is None and not h.copies and not h.trace
            return {"none":True,"graph_queries":selected}
        rem,ql,kl=want
        assert isinstance(prop,api._SeqlensCorrection) and isinstance(prop.metadata_zos,api.MetadataZOS)
        md=prop.metadata_zos
        assert len(h.copies)==1
        cpu,gpu=h.copies[0]
        assert md.remap is gpu[0] and md.seqlens_q is gpu[1] and md.seqlens_k is gpu[2]
        assert md.remap_cpu is cpu[0] and prop.seqlens_q_cpu is cpu[1]
        assert md.prev_sampled_token_ids is prevoutput.sampled_token_ids_gpu
        assert md.prev_predict_token_ids is prevoutput.predict_token_ids_gpu
        assert md.prev_num_accepted_tokens is prevoutput.num_accepted_tokens_gpu
        assert md.remap.tolist()==rem and md.remap_cpu.tolist()==rem
        assert md.seqlens_q.tolist()==ql and md.seqlens_k.tolist()==kl
        assert prop.seqlens_q_cpu.tolist()==qlens+[1]*graph_pad
        assert scheduler.seqlens_q==qlens and [m.seqlen_k for m in rows]==kvlens
        if varlen and not previous_prompt:
            assert md.cu_seqlens_q.tolist()==list(accumulate(ql))
            assert prop.ready_evt is not None
            prop.ready_evt.synchronize()
            assert h.trace==["h2d","q","record"]+(["k"] if nextn else [])+["synchronize"]
        else:
            assert prop.ready_evt is None and md.cu_seqlens_q is None
            assert h.trace==["h2d"]+(["k"] if nextn and not previous_prompt else [])
        assert prop.seqlens_q_cpu.tolist()==ql and cpu[1].data_ptr()!=gpu[1].data_ptr()
        assert cpu[2].tolist()==[k-(q if nextn and not previous_prompt else 0) for k,q in zip(kvlens,qlens)]+[1]*graph_pad
        result={"remap":rem,"q":ql,"k":kl,"cu_q":None if md.cu_seqlens_q is None else md.cu_seqlens_q.tolist(),
                "graph_queries":selected,"order":list(h.trace),"host_device_separate":True}
        if not want_update: return result
        # Simulate the previous step's completed callback before the production C++ refresh. The last live
        # request has released its slot. Its in-flight write slot stays usable and its read slot resets.
        matchers=[object() for _ in rows]
        write_slots=[]
        for i,s in enumerate(seq):
            slot=9+i if i!=n-1 else 0
            write_slots.append(slot)
            native.feedback(s,20+i,slot,90+i,[int(10+i+d) for d in range(nextn)],[i],list(range(21,30)),
                            2,matchers[i],[17+i])
        scheduler.update_metadata_for_sampling_zos(rows,prop.seqlens_q_cpu,md.remap_cpu,nextn)
        assert scheduler.seqlens_q==ql[:n] and [m.seqlen_q for m in rows]==ql[:n]
        assert [m.seqlen_k for m in rows]==[q+20+i for i,q in enumerate(ql[:n])]
        reads,writes=[],[]
        for i,(m,r) in enumerate(zip(rows,rem)):
            assert m.last_next_n_token==[10+i+d for d in range(nextn)] and m.last_accepted_token==[i]
            assert m.so_status==(2 if r>=0 else 0)
            assert m.so_matcher is (matchers[i] if r>=0 else None)
            assert m.last_output_token==(90+i if r>=0 else 3)
            assert m.golden==(list(range(22,22+2*nextn+1)) if r>=0 else None)
            assert seq[i].pending==(r<0 and write_slots[i]!=0)
            reads.append(write_slots[i] if r>=0 else initial_slots[i])
            writes.append(write_slots[i] if r>=0 and write_slots[i]!=0 else initial_slots[i])
            assert (m.read_slot,m.write_slot)==(reads[-1],writes[-1])
        prepared=native.prepare_sampler_inputs(rows,nextn,native.YocoPrefillTruncationMode.OFF,0,scheduler)
        assert prepared.decode.mtp_first_token_positions.tolist()==[0,*accumulate(ql[:n-1])]
        assert prepared.decode.mtp_seqlens_q.tolist()==ql[:n]
        assert prepared.driver.kernel.sample_positions.tolist()==[21+i for i in range(n)]
        assert prepared.driver.kernel.seq_seeds.tolist()==[100+id for id in current_ids]
        assert prepared.selected_token_indices.tolist()==list(range(sum(ql[:n])))
        if nextn:
            spec=prepared.driver.speculative
            packed=[x for i,count in enumerate(ql[:n]) for x in [*[reads[i]*nextn+d for d in range(count-1)],0]]
            assert spec.mtp_info_read_rows.tolist()==packed and spec.mtp_info_write_slots.tolist()==writes
            result["packed_read_rows"]=packed
        assert [[m.seq_id,m.seqlen_q] for m in rows]==[[v,q] for v,q in zip(current_ids,ql)]
        result.update(read_slots=reads,write_slots=writes,host_q=prop.seqlens_q_cpu.tolist(),scheduler_q=scheduler.seqlens_q,
                      seqlen_k_at_sampling=[m.seqlen_k for m in rows],seeds=prepared.driver.kernel.seq_seeds.tolist(),
                      golden=prepared.driver.golden_output.tolist())
        return result


def native_errors(native,make):
    seq=[make(native,400+i,slot=i+1,draft=[2,3]) for i in range(2)]
    rows=[native.metadata(s,False,2,12) for s in seq]
    sch=native.schedule(seq,[2,2])
    def error(fn,match):
        try: fn()
        except RuntimeError as exc:
            line=str(exc).splitlines()[0]
            assert match in line,(line,match)
            # libtorch includes the wall clock, source line and temporary build path for TORCH_CHECK_EQ.
            return line.split("Check failed: ", 1)[-1].strip()
        raise AssertionError("expected native rejection")
    result={}
    result["padding"]=error(lambda:native.prepare_zos_inputs(rows,rows,1,2),"n_seq_with_padding")
    for label,meta,q,r,match in (
            ("count",rows[:1],integers([2,2]),integers([0,1]),"scheduled_seqs.size()"),
            ("dtype",rows,torch.ones(2),integers([0,1]),"scalar_type()"),
            ("strided",rows,integers([1,9,2,9])[::2],integers([0,1]),"is_contiguous"),
            ("short_remap",rows,integers([2,2]),integers([0]),"remap.numel()")):
        result[label]=error(lambda:sch.update_metadata_for_sampling_zos(meta,q,r,2),match)
        assert sch.seqlens_q==[2,2] and [m.seqlen_k for m in rows]==[12,12]
    foreign=make(native,220,slot=8,draft=[2,3])
    other=native.metadata(foreign,False,2,11)
    for i,s in enumerate(seq): native.feedback(s,10+i,4+i,7+i,[6,7],[6],None)
    result["second_seq_id"]=error(lambda:sch.update_metadata_for_sampling_zos([rows[0],other],integers([3,1]),integers([0,1]),2),
                                  "metadata->seq_id")
    assert sch.seqlens_q==[3,2] and [(m.seqlen_q,m.seqlen_k) for m in rows]==[(3,13),(2,12)]
    assert not seq[0].pending and seq[1].pending and rows[0].read_slot==4
    result["partial"]=list(sch.seqlens_q)
    sch.update_metadata_for_sampling_zos(rows,integers([3,1]),integers([0,1]),2)
    assert [m.read_slot for m in rows]==[0,5] and [m.write_slot for m in rows]==[4,5]
    assert [m.seqlen_k for m in rows]==[13,12] and sch.seqlens_q==[3,1]
    result["after_retry"]={"read":[m.read_slot for m in rows],"write":[m.write_slot for m in rows],"q":sch.seqlens_q}
    return result


@torch.inference_mode()
def run(api,native):
    make=make_seq
    payload={}
    for label,prev,curr,q,options in (
        ("reorder-fresh-padded", [10,20,30],[30,40,10],[1,3,2],{"graph_pad":4}),
        ("same-order-tied-cutoff",[10,20],[10,20],[1,3],{"rates":[[.75,1.],[.75,1.]]}),
        ("minimum-budget",[10,20],[10,20],[1,1],{"graph_pad":2}),
        ("maximum-budget",[10,20],[20,10],[3,3],{}),
        ("fixed-width",[10,20],[20,10],[2,2],{"varlen":False}),
        ("prev-prefill",[20,10],[10,40],[3,1],{"previous_prompt":True,"graph_pad":2}),
        ("previous-placeholder-row",[10,20],[10,20],[1,3],{"prior_placeholder":[0]}),
        ("zero-drafts",[10,20],[20,10],[1,1],{"varlen":False,"nextn":0,"graph_pad":2}),
        ("disjoint",[10,20],[30,40],[2,1],{"graph_pad":2}),
        ("empty",[],[],[],{}),
    ):
        payload[label]=scenario(api,native,make,name=label,current_ids=curr,previous_ids=prev,qlens=q,**options)
    dummy=api.Worker.__new__(api.Worker)
    for name,prev in (("no-previous",None),("entire-previous-placeholder",NS(is_placeholder=True))):
        dummy.prev_step_state=prev
        assert dummy._correct_seqlens_qk(None,None) is None
        payload[name]={"none":True}
    payload["native_errors"]=native_errors(native,make)
    return payload
