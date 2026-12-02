"""Exercise MQA construction, CPU weight layout, cache reuse and state after failures."""
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import patch
import weakref

import torch
from torch import nn


def _bare(api, **fields):
    obj = api.MQA.__new__(api.MQA)
    nn.Module.__init__(obj)
    for name, value in fields.items():
        setattr(obj, name, value)
    return obj


def _error(fn, kind):
    try:
        fn()
    except kind as exc:
        return [type(exc).__name__, str(exc)]
    raise AssertionError(f"期望触发 {kind.__name__}")


def _construct(api):
    class Indexer(nn.Module):
        pass

    class KProject(nn.Module):
        def __init__(self, proj, norm):
            super().__init__()
            self.proj = proj
            self.norm = norm

    results = {}
    with patch.object(api, "MQAIndexer", Indexer), patch.object(api, "KProject", KProject):
        def observe(label, *, mode="dense", store=True, heads=12, dim=128, ratio=4, length=259, block=16,
                    topblocks=32, limit=8192, expected_error=None, min_rows=None, lookup_missing=False):
            indexer = Indexer()
            indexer.n_head, indexer.head_dim, indexer.rope_dim = heads, dim, 32
            indexer.kv_compress_ratio, indexer.topk_tokens = ratio, 7
            indexer.k_proj, indexer.k_norm = nn.Linear(4, 4), nn.LayerNorm(4)
            rotary = nn.Identity()
            cfg = api.AttrDict(runtime_max_model_len=length)
            topo = None
            if mode != "dense":
                candidate_cfg = api.AttrDict(candidate_topk_blocks=topblocks, candidate_block_size=block,
                                             topk_block_score_reduce="max")
                topo = NS(layer_candidate_source_map={} if mode=="plain-shared" else {7:0},
                          candidate_source_cfg={} if lookup_missing else {0:candidate_cfg},
                          is_candidate_source_layer=lambda n:mode=="source")
            obj = api.MQA.__new__(api.MQA)
            with patch.object(api,"envs",NS(DEEPINFER_INDEX_ATTN_MEMORY_LIMIT=limit)):
                def init():
                    obj.__init__(indexer,7,cfg,rotary,store_index_k=store,shared_topology=topo)
                if expected_error:
                    exc = _error(init, expected_error)
                else:
                    init()
                    exc = None
            state = {k:getattr(obj,k) for k in ("use_shared_index_k","store_index_k","layer_idx","rope_offset",
                                                "max_kv_len","ratio_key","is_candidate_topk_source",
                                                "use_candidate_topk","compute_chunk_size") if hasattr(obj,k)}
            if hasattr(obj,"candidate_topk_cfg"):
                state["candidate_topk_cfg"] = dict(obj.candidate_topk_cfg) if obj.candidate_topk_cfg else None
            state.update(error=exc, module_names=list(obj._modules), rotary_identity=obj.rotary_emb is rotary,
                         format_identity=obj.cache_format is api.FP4_INDEX_KV_FORMAT)
            if store:
                assert obj.index_k_module.norm is indexer.k_norm and obj.index_k_module.proj is indexer.k_proj
            else:
                assert not hasattr(obj,"index_k_module")
            if min_rows is not None:
                assert state["compute_chunk_size"] == min_rows
            if exc:
                assert "candidate_topk_cfg" not in state
            results[label] = state

        observe("dense-rounded-length", min_rows=64)
        observe("huge-budget-caps-at-8192", limit=2**80, min_rows=8192)
        observe("wide-python-config", length=2**70, limit=(2**68)*16, min_rows=8)
        observe("dense-7-rows-too-small", limit=1023, expected_error=AssertionError)
        observe("dense-8-rows", limit=1024, min_rows=8)
        observe("dense-15-rows-round-down", limit=2047, min_rows=8)
        observe("prefill-no-k-project", mode="plain-shared", store=False, min_rows=64)
        observe("candidate-source", mode="source", min_rows=64)
        observe("candidate-consumer", mode="consumer", limit=8192, min_rows=8)
        observe("candidate-byte-floor", mode="consumer", limit=8191, expected_error=AssertionError)
        observe("candidate-block-8", mode="consumer", block=8, topblocks=64, min_rows=8)
        observe("candidate-max-block-count", mode="consumer", block=8, topblocks=4096, limit=524288,min_rows=8)
        observe("candidate-invalid-head-count",mode="consumer",heads=33,expected_error=AssertionError)
        observe("candidate-invalid-head-size",mode="consumer",dim=64,expected_error=AssertionError)
        observe("candidate-invalid-block-size",mode="consumer",block=12,expected_error=AssertionError)
        for width in (0,30,4100):
            observe(f"candidate-invalid-count-{width}",mode="consumer",topblocks=width,expected_error=AssertionError)
        observe("candidate-unaligned-logit-rows",mode="consumer",topblocks=4,expected_error=AssertionError)
        observe("candidate-missing-config",mode="consumer",lookup_missing=True,expected_error=KeyError)
        observe("empty-max-kv",length=2,expected_error=ZeroDivisionError)
    return results


def _weights(api):
    results = {}
    for dtype in (torch.uint8,torch.bfloat16,torch.float32,torch.int64):
        unit = 16 // torch.empty(0,dtype=dtype).element_size()
        for label,rows,width,stride,offset in (
            ("already-aligned",3,unit,unit,0),("hidden-padding",3,unit-1,unit,0),
            ("misaligned-stride",3,unit+1,unit+1,0),("noncontiguous-needs-copy",2,unit-1,unit+1,1),
            ("zero-rows",0,unit+1,unit+1,0),("zero-columns",3,0,unit,0)):
            base=torch.arange(1,1+max(1,rows*stride+offset),dtype=torch.float32).to(dtype)
            x=torch.as_strided(base,(rows,width),(stride,1),offset)
            old=x.clone()
            aligned=api._align_mqa_weights(x)
            assert torch.equal(aligned,x) and aligned.shape==x.shape and aligned.dtype==x.dtype
            same=(aligned is x)
            assert same==(stride%unit==0)
            assert aligned.stride(0)%unit==0 and aligned.data_ptr()%16==0
            pad=[]
            if not same and rows:
                complete=aligned.as_strided((rows,aligned.stride(0)),(aligned.stride(0),1))
                pad=complete[:,width:].flatten().tolist()
                assert all(value==0 for value in pad)
            if rows and width:
                aligned[0,0]=0
                assert (x[0,0].item()==0)==same
            results[f"{str(dtype)}/{label}"]={"same":same,"stride":list(aligned.stride()),"offset":aligned.storage_offset(),
                                             "shape":list(x.shape),"old":old.tolist(),"source_after":x.tolist(),"padded":pad}
    base=torch.arange(32,dtype=torch.float32)
    misaligned=base.as_strided((3,3),(4,1),1)
    exc=_error(lambda:api._align_mqa_weights(misaligned),AssertionError)
    assert exc[1]==f"unaligned weights: weights.data_ptr()={misaligned.data_ptr()}"
    results["unaligned-base-address"]={"actual_address_in_diagnostic":True,"offset_mod_16":misaligned.data_ptr()%16}
    for label,x in (("rank-one",base),("inner-stride",base.reshape(4,8)[:,::2])):
        exc=_error(lambda:api._align_mqa_weights(x),AssertionError)
        assert exc[1]==f"weights.shape={x.shape}, weights.stride()={x.stride()}"
        results[label]=exc
    return results


def _loads(api):
    cache=torch.arange(20).reshape(4,5)
    segments=torch.tensor([3,0],dtype=torch.int32)
    meta=NS(load_segments_ca={"4":segments},total_k_compressed={"4":2})
    obj=_bare(api,ratio_key="4",cache_format=object(),layer_idx=7,use_shared_index_k=True,store_index_k=True)
    rt=NS(loaded_prefill_index_kv=(torch.tensor([91]),torch.tensor([92])))
    refs=[weakref.ref(t) for t in rt.loaded_prefill_index_kv]
    observations=[]
    def load(k,s,n,*,layout):
        assert k is cache and s is segments and layout is obj.cache_format
        observations.append([rt.loaded_prefill_index_kv is None,all(r() is None for r in refs),n])
        return k.index_select(0,s),torch.tensor([3,0]),None
    with patch.object(api,"load_paged_kv_cache",load):
        src=obj._load_prefill_kv(cache,meta,rt)
        assert rt.loaded_prefill_index_kv is src and observations==[[True,True,2]]
        obj.store_index_k=False
        consumer=obj._load_prefill_kv(cache,meta,rt)
        assert consumer is src and len(observations)==1
        consumer[0][0,0]=99
        assert src[0][0,0].item()==99
        rt.loaded_prefill_index_kv=None
        missing=_error(lambda:obj._load_prefill_kv(cache,meta,rt),AssertionError)
        assert "layer 7: index-K source" in missing[1]
        obj.use_shared_index_k=False
        obj.store_index_k=True
        dense=obj._load_prefill_kv(cache,meta,rt)
        assert dense[0][0,0].item()==15 and rt.loaded_prefill_index_kv is None
    obj.use_shared_index_k=True
    rt.loaded_prefill_index_kv=src
    def failed(*args,**kwargs):
        raise ValueError("injected load error")
    with patch.object(api,"load_paged_kv_cache",failed):
        propagated=_error(lambda:obj._load_prefill_kv(cache,meta,rt),ValueError)
        assert rt.loaded_prefill_index_kv is None
    return {"observations":observations,"shared_after_mutation":src[0].tolist(),"dense":dense[0].tolist(),
            "shared_identity":src is consumer,"missing":missing,"failed":propagated,"failed_slot":rt.loaded_prefill_index_kv}


def _schedules(api):
    qids=torch.tensor([2,0,1],dtype=torch.int32)
    ks=torch.tensor([3,12,19],dtype=torch.int32)
    ke=ks+torch.tensor([2,4,11])
    lens=ke-ks
    tables=torch.tensor([[3,1],[1,2],[0,4]],dtype=torch.int32)
    blocks=torch.tensor([[0,-1],[1,3],[2,0]],dtype=torch.int32)
    md=NS(ks={"4":ks},ke={"4":ke},klen={"4":lens},query_indices=qids,block_tables=tables,mlp_relu_schedule_metadata={})
    rt=NS(candidate_mqa_schedule_metadata={},candidate_mqa_lens=None,block_candidate_idxs=blocks,
          candidate_topk_block=2,candidate_block_size_before_compress=32)
    m=_bare(api,ratio_key="4",n_head=32,use_candidate_topk=True,kv_compress_ratio=4)
    def boxed(call_kind):
        return torch.tensor([len(traces),call_kind])
    traces=[]
    def pre(k,e,n,absolute,dtype,size,**kw):
        traces.append(["prefill",k.tolist(),e.tolist(),n,absolute.tolist(),str(dtype),size,kw])
        return boxed(1)
    def dense(k,*args,indices):
        assert indices is qids and torch.equal(k.squeeze(1),lens)
        traces.append(["dense",list(args)])
        return boxed(2)
    def sparse(k,bt,q,sz,b,dtype,size):
        assert bt is tables and q is qids and k is lens and b is blocks
        traces.append(["decode",sz,str(dtype),size])
        return boxed(3)
    gemm=NS(get_sparse_mqa_logits_metadata=pre,get_paged_mqa_logits_metadata=dense,
            get_paged_sparse_mqa_logits_metadata=sparse,get_num_sms=lambda:83)
    def compact(b,v,size):
        assert b is blocks and v is lens and size==8
        return torch.minimum(v,torch.tensor(b.shape[1]*size))
    results={}
    with patch.object(api,"get_candidate_compact_lens",compact):
        b,size,calculated=m._get_candidate_inputs(lens,rt)
        assert b is blocks and size==8 and calculated is rt.candidate_mqa_lens
        same=m._get_candidate_inputs(lens+100,rt)[2]
        assert same is calculated
        results["compact-lengths"]={"lens":calculated.tolist(),"cache_reused":True,"block_size":size}
        rt.candidate_topk_block=1
        results["wrong-width"]=_error(lambda:m._get_candidate_inputs(lens,rt),AssertionError)
        rt.candidate_topk_block=2
        rt.candidate_block_size_before_compress=31
        results["odd-compression"]=_error(lambda:m._get_candidate_inputs(lens,rt),AssertionError)
        rt.candidate_block_size_before_compress=32
        m.use_candidate_topk=False
        original=m._get_candidate_inputs(lens,None)
        assert original[0] is None and original[1]==0 and original[2] is lens
        results["dense-original-lengths"]=[0,True]
    with patch.object(api,"deep_gemm",gemm):
        for gpu in (True,False):
            with patch.object(api,"PLATFORM",NS(is_gpu=gpu,is_npu=not gpu)):
                md.mlp_relu_schedule_metadata.clear()
                a=m._get_decode_metadata(torch.bfloat16,16,md,None,0,None)
                before=len(traces)
                b=m._get_decode_metadata(torch.float32,32,md,None,0,None)
                assert a is b is md.mlp_relu_schedule_metadata["4"] and len(traces)==before
                assert traces[-1]==["dense",[16,83] if gpu else [32]]
                rt.candidate_mqa_schedule_metadata.clear()
                first=m._get_sparse_prefill_metadata(torch.bfloat16,48,md,slice(1,3),blocks,8,rt)
                before=len(traces)
                # Source cache is keyed by the query interval/shape/dtype; the next candidate source clears it.
                again=m._get_sparse_prefill_metadata(torch.bfloat16,97,md,slice(1,3),blocks+3,8,rt)
                assert again is first and len(traces)==before
                assert traces[-1][1:5]==[[12,19],[16,30],48,[[2,4],[4,2]]]
                assert traces[-1][-1]==({"use_unaligned_ks":True} if gpu else {})
                next_chunk=m._get_sparse_prefill_metadata(torch.bfloat16,48,md,slice(0,1),blocks,8,rt)
                assert next_chunk is not first
                first=m._get_decode_metadata(torch.bfloat16,16,md,blocks,8,rt)
                before=len(traces)
                again=m._get_decode_metadata(torch.bfloat16,16,md,blocks,8,rt)
                assert again is first and len(traces)==before
                changed=m._get_decode_metadata(torch.float32,16,md,blocks,8,rt)
                assert changed is not first
                keys=[[str(x) if isinstance(x,torch.dtype) else x for x in k] for k in rt.candidate_mqa_schedule_metadata]
                results["gpu-keys" if gpu else "npu-keys"]=keys
        before=len(traces)
        results["cross-page"]=_error(lambda:m._get_decode_metadata(torch.bfloat16,12,md,blocks,8,rt),AssertionError)
        assert len(traces)==before
        def fail_on_build(*args,**kwargs):
            raise ValueError("schedule creation failed")
        with patch.object(gemm,"get_paged_sparse_mqa_logits_metadata",fail_on_build):
            before=len(rt.candidate_mqa_schedule_metadata)
            results["build-failure"]=_error(lambda:m._get_decode_metadata(torch.bfloat16,32,md,blocks,8,rt),ValueError)
            assert len(rt.candidate_mqa_schedule_metadata)==before
    results["creation-order"]=traces
    return results


def _chunks(api):
    m=_bare(api,ratio_key="4",topk_tokens=2,use_candidate_topk=False,is_candidate_topk_source=False,
            layer_idx=3,compute_chunk_size=2)
    seen=[]
    refs=[]
    md=NS(ks={"4":torch.tensor([0,1,2,3,4])},klen={"4":torch.tensor([2,1,1,2,1])})
    values=torch.arange(5).reshape(5,1)
    def logits(q,kv,weights,metadata,chunk,candidates,size,runtime):
        if refs:
            assert refs[-1]() is None, "上个分块的 p_sum 仍在下一次分配时存活"
        output=weights[chunk].clone()
        refs.append(weakref.ref(output))
        seen.append([chunk.start,chunk.stop])
        return output
    def topk(logits,k,*,output_idx,end,output_idx_offset,**kw):
        assert k==2 and end.shape[0]==logits.shape[0]
        output_idx.copy_(logits.to(torch.int32).expand(-1,2))
        output_idx.add_(output_idx_offset[:,None])
    m._compute_prefill_p_sum=logits
    with patch.object(api,"topk",topk), patch.object(api,"cuda_timer",NS(record=lambda *a,**kw:nullcontext())), \
         patch.object(api,"get_enable_timer_layer",lambda _: (0,3,[3])):
        result=m._topk_prefill(values,None,values,values,values,md,None)
    assert seen==[[0,2],[2,4],[4,5]] and all(r() is None for r in refs)
    assert result.tolist()==[[2*x,2*x] for x in range(5)]
    return {"intervals":seen,"all_freed":True,"indexed":result.tolist()}


def _failures(api):
    result={}
    # Observe which mutations have already happened when a later external operation fails.
    m=_bare(api,ratio_key="4",layer_idx=7,store_index_k=True,kv_compress_ratio=4,n_head=2,
            head_dim=4,rope_offset=2,cache_format=api.FP4_INDEX_KV_FORMAT)
    m.rotary_emb=NS(cos_sin_cache=torch.ones(4),rotary_dim=2,is_neox_style=False)
    cache=torch.zeros((8,4))
    prior=torch.tensor([21])
    inputs=NS(positions=torch.tensor([1,2]),positions_c={"4":torch.tensor([3,1])},
              slot_mapping_store_ca={"4":torch.tensor([4,1])},is_prompt=False)
    result["store-missing-input"]=_error(lambda:m.store_index_kv(None,cache,None,inputs),AssertionError)
    result["store-unexpected-state"]=_error(lambda:m.store_index_kv(prior,cache,prior,inputs),AssertionError)
    m.store_index_k=False
    assert m.store_index_kv(None,cache,prior,None) is None and not cache.any()
    result["store-disabled"]={"cache_sum":cache.sum().item()}
    with patch.object(api,"fused_norm_rope_cast_store_kvcache",lambda *a,**kw:torch.empty(0)):
        result["quantizer-result-not-pair"]=_error(lambda:m._quantize_q(torch.zeros(2,8),inputs),AssertionError)
    result["quantizer-wrong-width"]=_error(lambda:m._quantize_q(torch.ones(2,7),inputs),RuntimeError)
    m._quantize_q=lambda q,md:(q,None)
    m.candidate_topk_cfg=NS(topk_block=3,block_size=8)
    rt=api.CrossLayerRuntime()
    old_blocks=torch.tensor([[7,4]],dtype=torch.int32)
    def reset():
        rt.block_candidate_idxs=old_blocks
        rt.candidate_topk_block=2
        rt.candidate_block_size_before_compress=5
        rt.candidate_mqa_lens=prior
        rt.candidate_mqa_schedule_metadata.clear()
        rt.candidate_mqa_schedule_metadata["old"]=prior
    def snap():
        return {"same_previous_blocks":rt.block_candidate_idxs is old_blocks,
                "same_previous_lens":rt.candidate_mqa_lens is prior,
                "cache_keys":list(rt.candidate_mqa_schedule_metadata),"blocks":rt.block_candidate_idxs.tolist(),
                "width":rt.candidate_topk_block,"uncompressed_block":rt.candidate_block_size_before_compress}
    def forward():
        m(torch.ones(2,2),torch.ones(2,8),None,kv_cache=cache,input_metadata=inputs,
          store_kv=False,cross_layer_runtime=rt)
    with patch.object(api,"PLATFORM",NS(is_gpu=False,is_npu=True)):
        reset()
        before=snap()
        err=_error(forward,AssertionError)
        assert snap()==before
        result["candidate-width-assertion"]={"error":err,"state":snap()}
        m.candidate_topk_cfg.topk_block=8
        def fail_alloc(*a,**kw):
            raise MemoryError("candidate allocation")
        with patch.object(torch,"full",fail_alloc):
            err=_error(forward,MemoryError)
        state=snap()
        assert state["same_previous_blocks"] and not state["same_previous_lens"] and state["cache_keys"]==[]
        assert state["width"]==2 and state["uncompressed_block"]==5
        result["candidate-allocation-failure"]={"error":err,"state":state}
        reset()
        def fail_decode(*a,**kw):
            raise ArithmeticError("decode after candidate reset")
        m._topk_decode=fail_decode
        err=_error(forward,ArithmeticError)
        state=snap()
        assert not state["same_previous_blocks"] and state["blocks"]==[[-1]*8]*2
        assert state["width"]==8 and state["uncompressed_block"]==32
        result["decode-after-reset"]={"error":err,"state":state}
    # A sparse path rejects missing Q scales after looking up compact lengths and before entering backend.
    valid=torch.tensor([5,0],dtype=torch.int32)
    rt.block_candidate_idxs=torch.tensor([[0,1],[-1,-1]],dtype=torch.int32)
    rt.candidate_topk_block=2
    rt.candidate_block_size_before_compress=32
    m.use_candidate_topk=True
    md=NS(klen={"4":valid},ks={"4":torch.zeros_like(valid)})
    def no_scale(): return torch.ones(2,1)
    with patch.object(api,"get_candidate_compact_lens",lambda *a:valid.clone()):
        for phase in ("prefill","decode"):
            rt.candidate_mqa_lens=None
            if phase=="prefill":
                call=lambda:m._topk_prefill(no_scale(),None,no_scale(),cache,cache,md,rt)
            else:
                call=lambda:api.MQA._topk_decode(m,no_scale(),None,no_scale(),cache,md,rt)
            err=_error(call,AssertionError)
            assert torch.equal(rt.candidate_mqa_lens,valid)
            result[phase+"-missing-scale"]={"error":err,"cached_lens":rt.candidate_mqa_lens.tolist()}
    return result


def run(api):
    result={}
    for prefix,test in (("init",_construct),("weights",_weights),("schedule",_schedules),("failure",_failures)):
        for case,observation in test(api).items():
            result[f"{prefix}/{case}"]=observation
    result["prefill/shared-load"]=_loads(api)
    result["prefill/chunk-memory"]=_chunks(api)
    return result
