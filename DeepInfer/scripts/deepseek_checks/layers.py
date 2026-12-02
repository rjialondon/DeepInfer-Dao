"""两层实际解码器贯通稀疏 MQA、FlashMLA CPU 参照及专家，逐层核物理缓存。"""
from __future__ import annotations
from contextlib import ExitStack
from hashlib import sha256
import os
from types import SimpleNamespace as NS
from unittest.mock import patch
import torch
from torch import nn


from attention_checks import forward as attention_fixture, loader as attention_loader
from index_attention_checks import loader as index_loader, numerics as index_cases
from mlp_checks import loader as expert_loader, numerics as expert_cases

FILES = [*attention_loader.SUPPORT, attention_loader.VENDOR, attention_loader.KINDEX,
         attention_loader.BACKEND.replace(".", "/") + ".py", str(index_loader.CACHE),
         index_cases.DG, index_cases.MATH, index_cases.CANDIDATES, index_cases.SLOTS,
         *expert_loader.SUPPORT, *expert_cases.FILES,
         *(str(index_loader.REL / name) for name in ("attn.py", "index_attn.py", "mlp.py"))]


def digest(t):
    return sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def install_backend(st, attn, fixture, observed):
    backend,ref = attn._fixture_backend,attn._fixture_reference
    def prefill(q, kv, indices, *, sm_scale, attn_sink, topk_length):
        n,h,d=q.shape
        p=NS(s_q=n,h_q=h,topk=indices.shape[-1],s_kv=kv.shape[0],d_qk=d,d_v=d)
        t=NS(q=q,kv=kv,indices=indices,attn_sink=attn_sink,sm_scale=sm_scale,topk_length=topk_length)
        out,_,maximum,lse=ref.ref_sparse_attn_fwd(p,t)
        observed.append((indices.squeeze(1).clone(),out[:,0].clone()))
        return out,maximum,lse
    def decode(**kw):
        q=kw["q"]
        b,n,h,d=q.shape
        def scope(cache,indices,length):
            return NS(blocked_k=cache,indices_in_kvcache=indices,topk_length=length)
        main=scope(kw["k_cache"],kw["indices"],kw["topk_length"])
        extra=scope(kw["extra_k_cache"],kw["extra_indices_in_kvcache"],kw["extra_topk_length"])
        p=NS(h_kv=1,decode=NS(b=b),s_q=n,h_q=h,d_qk=d,d_v=kw["head_dim_v"])
        t=NS(q=q,kv_scope=main,extra_kv_scope=extra,attn_sink=kw["attn_sink"],sm_scale=kw["softmax_scale"])
        out,lse=ref.ref_sparse_attn_decode(p,t)
        observed.append((extra.indices_in_kvcache.squeeze(1).clone(),out[:,0,0].clone()))
        return out,lse
    dec=attn._fixture_decoder_layer
    for obj,name,val in [(backend,"flash_mla_sparse_fwd",prefill),(backend,"flash_mla_with_kvcache",decode),
                         (attn,"kv_index_cat",attn._fixture_index_cat),(attn,"prefill_attn_varlen_sparse",backend.prefill_attn_varlen_sparse),
                         (attn,"decode_mla_mqa_sparse",backend.decode_mla_mqa_sparse),(dec,"cuda_timer",fixture),
                         (dec,"cuda_graph_timer",fixture),(dec,"get_enable_timer_layer",lambda i:(i,i,[i]))]:
        st.enter_context(patch.object(obj,name,val))


def scenario(api, idx, mlp, prompt, restricted):
    attn,dec=idx._attention,idx._attention._fixture_decoder_layer
    index=index_cases.Fixture(idx,n=2,max_kv=640,logical_dim=128,heads=1,page=16)
    attention=attention_fixture.Fixture(attn)
    class SmallExperts(expert_cases.Fixture):
        hidden=4
        intermediate=16
    experts=SmallExperts(mlp)
    gen=torch.Generator().manual_seed(9731)
    main_rows=torch.randn((640,1,4),generator=gen).mul_(18).bfloat16()
    qp=torch.randn((2,128),generator=gen)
    kp=torch.randn((4,128),generator=gen)
    _,_,icache,ind_meta=index.inputs(prompt)
    ind_meta.klen["2"]=torch.tensor([630,625],dtype=torch.int32)
    ind_meta.ke["2"]=ind_meta.ks["2"]+ind_meta.klen["2"]
    cache=[attention.cache(True,True) for _ in range(2)]
    for c in cache:
        c.ca_cache=main_rows
        c.ica_cache=icache
    cache[1].swa_cache.add_(32)
    meta=attention.metadata(prompt,True,True)
    for key,val in vars(ind_meta).items():
        setattr(meta,key,val)
    meta.kv_swa_full_index=torch.tensor([[0,1],[1,-1]],dtype=torch.int32)
    meta.kv_swa_index=meta.kv_swa_full_index.clone()
    meta.gate_force_random=meta.gate_force_random_cp=None
    meta.valid_token_mask=torch.ones(2,dtype=torch.bool)
    meta.images_seq_mask=torch.tensor([False,True])
    inp=attention_fixture.rows(2,1)
    original=inp.clone()
    before_index=icache.clone()
    before_main=main_rows.clone()
    before_swa=[c.swa_cache.clone() for c in cache]
    shared_states=[]
    index_rows=[]
    expert_rows=[]
    kernel=[]
    features=[]
    layers=[]
    def witness_layer(i,args,kwargs):
        move,c,m,residual=args
        assert move and c is cache[i] and m is meta and kwargs["embed_hook"] is None
        rt=kwargs["cross_layer_runtime"]
        assert residual is (None if i==0 else inp)
        if i==0:
            assert rt.block_candidate_idxs is None
        else:
            assert rt is shared_states[0] and rt.block_candidate_idxs is not None
        shared_states.append(rt)
    with torch.inference_mode(), ExitStack() as st:
        st.enter_context(experts.patches())
        st.enter_context(attention.patches())
        st.enter_context(index.patches())
        install_backend(st,attn,attention,kernel)
        st.enter_context(patch.object(dec,"Movable",api.Movable))
        for i in range(2):
            producer=i==0
            m=attention.layer(swa=True,packed=True,sparse=True,source=producer,shared=True)
            m.softmax_scale=.0002
            m.layer_idx=i
            role="source" if producer else ("consumer" if restricted else "ordinary")
            mqa=index.layer(role=role,store_index_k=producer,shared=True)
            if producer:
                mqa.index_k_module.forward_pre_norm=lambda k:(k.float()@kp).bfloat16()
            m.index_attn=mqa
            m.index_n_head,m.index_head_dim=1,128
            def project(q_a,sign=1 if producer else -1):
                return torch.cat([q_a,q_a+1,(sign*q_a.float()@qp).to(q_a.dtype)],-1)
            m.q_b_proj=project
            st.callback(mqa.register_forward_hook(lambda _,args,out:index_rows.append(out.clone()) or None).remove)
            layer=dec.DeepseekDecoderLayer.__new__(dec.DeepseekDecoderLayer)
            nn.Module.__init__(layer)
            layer.self_attn=m
            layer.layer_idx=i
            layer.engram=layer.dflash_input_index=None
            layer.yoco_captures_shared_hidden=False
            layer.num_mlp_layers=layer.num_prefill_mlp_layers=2
            def normalize(h,res,*hook):
                features.append(h.clone())
                return h,h,h if res is None else res
            layer.attn_norm_forward=normalize
            layer.ffn_norm_forward=lambda h,r:(h,h,r)
            layer.mlp=experts.layer()
            def check_expert(_,args,out):
                hidden,bf16,metadata=args
                assert hidden is bf16 and metadata is meta
                expected,ids,weights=experts.expected(bf16,meta)
                assert torch.equal(out,expected) and torch.equal(experts.gate_result[0],ids)
                expert_rows.append((out.clone(),ids.clone(),weights.clone()))
            st.callback(layer.mlp.register_forward_hook(check_expert).remove)
            st.callback(layer.register_forward_pre_hook(lambda _,a,k,idx=i:witness_layer(idx,a,k),with_kwargs=True).remove)
            layers.append(layer)
        model=api.DeepseekModel.__new__(api.DeepseekModel)
        nn.Module.__init__(model)
        model.layers=nn.ModuleList(layers)
        model.num_layers=2
        model.yoco_boundary_layer_idx=model.engram_runtime=None
        model.dflash_input_size=0
        model.hc_enabled=model.hc_shifted=False
        model.output_norm=nn.Identity()
        with patch.object(api,"PG",NS(context_parallel_group=lambda:NS(size=lambda:1))):
            out=model(cache,meta,inp)
    assert len(features)==len(kernel)==len(index_rows)==len(expert_rows)==2
    assert torch.equal(features[0],original) and torch.equal(features[1],expert_rows[0][0])
    assert torch.equal(out.hidden_states,(expert_rows[-1][0]+original)) and torch.equal(inp,original)
    assert not torch.equal(icache,before_index) and torch.equal(main_rows[2:],before_main[2:]) and not torch.equal(main_rows[:2],before_main[:2])
    slots=meta.slot_mapping_store_swa.tolist()
    for i,c in enumerate(cache):
        changed=(c.swa_cache!=before_swa[i]).flatten(1).any(-1).nonzero().flatten().tolist()
        assert changed==slots,(i,changed,slots)
        selected=index_rows[i]
        read=kernel[i][0]
        if prompt:
            expected=torch.where(selected==-1,selected,selected+4)
            assert torch.equal(read[:,2:],expected)
        else:
            assert torch.equal(read,selected)
    assert [r[0] for r in index.trace].count("store-index-k")==1
    return dict(slots=slots,core=[k.float().tolist() for _,k in kernel], index=[r.tolist() for r in index_rows],
                expert_ids=[ids.tolist() for _,ids,_ in expert_rows], expert=[v.float().tolist() for v,_,_ in expert_rows],
                output=out.hidden_states.float().tolist(), cache=[digest(c.swa_cache) for c in cache],
                compressed=digest(main_rows), index_cache=digest(icache),candidate=digest(shared_states[0].block_candidate_idxs))


def run(api):
    project, original = api._model_root, api._sealed_root
    directory = project / index_loader.REL
    result = {}
    with ExitStack() as owners:
        owners.enter_context(patch.dict(os.environ, {
            "DEEPINFER_TEST_FLASHMLA_REFERENCE": str(original / attention_loader.VENDOR)}))
        mlp = owners.enter_context(expert_loader.loaded(project, directory, original))
        idx = owners.enter_context(index_loader.loaded(project, directory, directory, original))
        for prompt in [True,False]:
            phase="prefill" if prompt else "decode"
            paired=[scenario(api,idx,mlp,prompt,r) for r in [False,True]]
            free,limited=paired
            assert free["index"][0]==limited["index"][0] and free["expert"][0]==limited["expert"][0]
            assert free["index"][1]!=limited["index"][1] and free["output"]!=limited["output"]
            result[phase]=dict(unrestricted=free,restricted=limited)
    return result
