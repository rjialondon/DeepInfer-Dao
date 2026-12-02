"""从 DeepseekModel 的构造、词嵌入到主干输出，核对缓存、HC、Engram、YOCO 和 DFlash。"""
from __future__ import annotations
import ast
from contextlib import ExitStack, nullcontext
from pathlib import Path
from dflash_checks import cache as draft_cache
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from torch import nn

GATHER="deepinfer/model_executor/layers/tilelang_ops/gather.py"
EXTRA_FILES=[GATHER,"deepinfer/model_executor/models/decoder_layer.py",
             "deepinfer/model_executor/models/v4_modules/mhc_ops.py","deepinfer/model_executor/models/v4_modules/mhc_modeling.py",
             "deepinfer/model_executor/models/v4_modules/engram_metadata.py","deepinfer/model_executor/models/v4_modules/engram.py"]


FILES = [*EXTRA_FILES, *draft_cache.FILES]


def fail(fn, kind, text=""):
    try: fn()
    except kind as exc:
        assert text in str(exc), (text,str(exc))
        return str(exc)
    raise AssertionError("expected "+kind.__name__)


def substitute(st,obj,**values):
    for k,v in values.items():
        st.enter_context(patch.object(obj,k,v,create=True))


def row_gather(sealed):
    env=dict(torch=torch)
    def kernel(_,__,___,____):
        def run(x, idx, out):
            valid=(idx>=0)&(idx<len(x))
            out.zero_()
            out[valid]=x[idx[valid].long()]
        return run
    env["ops"]=NS(gather_tl=kernel)
    tree=ast.parse((sealed/GATHER).read_bytes())
    body=[n for n in tree.body if getattr(n,"name","") in ("_flat_dense_int8","gather")]
    assert len(body)==2
    exec(compile(ast.Module(body,[]),GATHER,"exec"),env)
    return env["gather"]


def norm(x, w, eps):
    return (x.float()*torch.rsqrt(x.float().square().mean(-1,keepdim=True)+eps)*w.float()).to(x.dtype)


def norm_kernel(x,w,eps,*,residual=None,out_scale=1.0,out=None,**kw):
    merged=x if residual is None else x+residual
    y=norm(merged,w,eps)*out_scale
    if out is not None:
        out.copy_(y)
        y=out
    return y,None,merged if residual is not None else None


def fixed_config(api):
    a=api.AttrDict
    modules=[a(cfg=a(kv_compress_ratio=0,use_swa=True,sink_mode="swa")) for _ in range(2)]+[None]
    return a(vocab_size=7,hidden_size=4,hc_mult=2,hc_enabled=True,hc_dynamic=True,hc_shifted=False,hc_eps=.025,
             hc_pre_init_value=.5,hc_norm_group_size=8,hc_rms_after_fn=False,attention_dropout=0.,use_rope=True,
             max_position_embeddings=32,rms_norm_eps=.125,is_exp_norm=False,fp8_mlp=False,use_fp4_sparse_kv=False,
             num_hidden_layers=2,n_prefill_layer=1,attn_module_list=modules,window_size=(4,0),moe={"moe_intermediate_size":4},
             dflash_cfg=dict(dspark_target_layer_ids=[1,0],dspark_target_attn_input=True))


class Marker(nn.Module):
    def __init__(self,src,i,cfg):
        super().__init__()
        self.layer_id=i


class FixedExpert(Marker):
    def forward(self,x,bf16,md):
        assert torch.equal(bf16,x.bfloat16())
        return x*(self.layer_id+1)


class FixedAttention(nn.Module):
    def __init__(self,src,i,cfg,topology):
        super().__init__()
        self.index=i
        self.src=src
        self.topology=topology
    def forward(self,*,hidden_states,kv_cache,input_metadata,hidden_states_bf16,cross_layer_runtime):
        x=hidden_states.move()
        assert torch.equal(x.bfloat16(),hidden_states_bf16.move())
        assert kv_cache.layer==self.index
        kv_cache.events.append((cross_layer_runtime,input_metadata))
        return x+(self.index+1)


def build(api,cfg,st,*,hc=False,targets=False,engram=(),shifted=False):
    dec=api._dflash._decoder
    cfg.hc_enabled=True
    cfg.hc_shifted=shifted
    source=api.MultimodalEmbedding(cfg)
    weight=(torch.arange(28,dtype=torch.float32).reshape(7,4)/8+1).bfloat16()
    source.emb.tok_emb.weight=nn.Parameter(weight.clone())
    head=api.MainPredictHeadHC(cfg,layer_id=2)
    head.shared_head.norm.weight=nn.Parameter(torch.tensor([.5,1.,1.5,2.],dtype=torch.bfloat16))
    if not shifted:
        head.hc_head_layer_fn.data.zero_()
        head.hc_head_layer_scale.data.fill_(1)
    cfg.hc_enabled=hc
    if engram:
        cfg.engram=dict(engram_max_ngram_size=2,engram_layer_ids=list(engram),enable_tokenizer_compression=True,
                         tokenizer_name_or_path="fixture",vocab_size=[11],n_head_per_ngram=[1],n_embed_per_ngram=[4])
    if not targets:
        cfg.dflash_cfg.dspark_target_layer_ids=[]
    blocks=[]
    norm_cls=type(head.shared_head.norm)
    for i in range(2):
        b=dec.MoeDecoderBlockHC.__new__(dec.MoeDecoderBlockHC)
        nn.Module.__init__(b)
        b.self_attn,b.experts,b.engram_embedding=nn.Identity(),nn.Identity(),nn.Identity()
        b.norm1,b.norm2=norm_cls(4,eps=.125),norm_cls(4,eps=.125)
        blocks.append(b)
    topology=NS(is_kv_source_layer=lambda layer:layer==0)
    model=api.DeepseekModel([source,*blocks],head,cfg,int(targets),shared_topology=topology)
    assert isinstance(model.layers,nn.ModuleList) and all(isinstance(l,dec.DeepseekDecoderLayer) for l in model.layers)
    assert all(l.self_attn.src is blocks[i].self_attn and l.self_attn.topology is topology for i,l in enumerate(model.layers))
    assert model.embed_tokens.weight.data_ptr()==source.emb.tok_emb.weight.data_ptr() and not model.embed_tokens.weight.requires_grad
    assert model.output_norm.weight.data_ptr()==head.shared_head.norm.weight.data_ptr() and model.cfg is cfg
    assert (model.hc_head is None)==shifted
    slots=cfg.dflash_cfg.dspark_target_layer_ids
    expected_slots=[next((pos for pos in reversed(range(len(slots))) if slots[pos]==i),None) for i in range(2)]
    assert [l.dflash_input_index for l in model.layers]==expected_slots
    assert model.dflash_input_size==(8 if targets else 0)
    return model,source,head,blocks


class Caches(list):
    block_size=8
    swa_block_size_kvstore=9
    model_metadata=NS(window_size=4)


def make_caches():
    return Caches([NS(layer=i,events=[]) for i in range(2)])


def full_init(api,st):
    cfg=fixed_config(api)
    model,source,head,blocks=build(api,cfg,st)
    rows=[2,-1,7,0,2]
    meta=api.InputMetadata(True,torch.tensor(rows),torch.arange(5),num_reqs=2,total_q=5)
    caches=make_caches()
    w=source.emb.tok_emb.weight
    x=torch.stack([w[i] if 0<=i<7 else torch.zeros_like(w[0]) for i in rows])
    assert torch.equal(model.embed_input_ids(caches,meta),x)
    hidden,res=x,None
    for i in range(2):
        res=hidden if res is None else hidden+res
        a=norm(res,torch.ones(4),.125)+(i+1)
        res=a+res
        hidden=norm(res,torch.ones(4),.125)*(i+1)
    expected=norm(hidden+res,head.shared_head.norm.weight,.125)
    for embedded in [None,x.clone()]:
        out=model(caches,meta,embedded)
        assert isinstance(out,api.CausalLMForwardOutput) and torch.equal(out.hidden_states,expected)
    assert [len(c.events) for c in caches]==[2,2]
    assert all(caches[0].events[i][0] is caches[1].events[i][0] for i in [0,1])
    assert caches[0].events[0][0] is not caches[0].events[1][0]
    empty=model.allocate_output(0)
    dest=model.allocate_output(5)
    assert empty.hidden_states.shape==(0,4) and dest.hidden_states.shape==(5,4)
    assert dest.hidden_states.dtype==w.dtype and dest.hidden_states.count_nonzero().item()==0
    dest.copy_(out)
    assert dest.hidden_states.data_ptr()!=out.hidden_states.data_ptr() and torch.equal(dest.hidden_states,expected)
    bad={}
    bad["source"]=fail(lambda:model.build_embed_tokens(nn.Embedding(7,4)),AssertionError)
    with patch.object(cfg,"attention_dropout",.1): bad["dropout"]=fail(lambda:model.build_embed_tokens(source),AssertionError)
    bad["dflash_absent"]=fail(lambda:api.DeepseekModel([source,*blocks],head,cfg,1),ValueError,"Speculative decoding")
    bad["head"]=fail(lambda:api.DeepseekModel([source,*blocks],nn.Identity(),cfg,0),AssertionError,"head_module")
    bad["mismatch"]=fail(lambda:model(caches,meta,dflash=nn.Identity()),AssertionError,"MTP head")
    bad["block"]=fail(lambda:api.DeepseekModel([source,nn.Identity()],head,cfg,0),AssertionError,"type(layer)")
    ctx=NS(size=lambda:2)
    with patch.object(api,"PG",NS(context_parallel_group=lambda:ctx)):
        meta.mirror_cp_index=torch.tensor([4,0,-1,3])
        expected_mirror=torch.stack([w[2],w[2],torch.zeros_like(w[0]),w[0]])
        assert torch.equal(model.embed_input_ids(caches,meta),expected_mirror)
        bad["mirror"]=fail(lambda:model(caches,meta,x),AssertionError,"Expected CP mirror rows")
    return dict(output=expected.float().tolist(),zero_buffer=list(empty.hidden_states.shape),bad=bad)


def dflash_cases(api):
    refs,store=draft_cache.references(api._dflash)
    def actual(state,caches,meta,hidden_states,dflash):
        main=api.DeepseekModel.__new__(api.DeepseekModel)
        nn.Module.__init__(main)
        for name,value in vars(state).items():
            if name=="layers":
                value=nn.ModuleList(value)
            setattr(main,name,value)
        return main(caches,meta,hidden_states,dflash)
    refs.init_yoco=api.DeepseekModel._init_yoco
    refs.main_forward=actual
    with patch.object(api,"envs",refs.envs), patch.object(api,"PG",refs.PG):
        result={}
        for k,mode,targets,decode in [("reversed","off",(3,0),False),("mask","mask",(1,2),False),
            ("producer","compact",(1,0),False),("consumer","compact",(3,2),False),("ring","off",(1,0),True)]:
            result[k]=draft_cache.scenario(api._dflash,refs,store,mode,targets,decode=decode)
        refs.envs.DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE="compact"
        obj=api.DeepseekModel.__new__(api.DeepseekModel)
        nn.Module.__init__(obj)
        obj.cfg=api.AttrDict(n_prefill_layer=2,num_hidden_layers=4)
        result["bad_mixed"]=fail(lambda:obj._init_yoco((1,2),()),AssertionError,"same side")
        result["bad_engram"]=fail(lambda:obj._init_yoco((),(2,)),AssertionError,"Engram")
        obj._init_yoco((2,3),(0,))
        assert obj.yoco_boundary_layer_idx==2 and obj.dflash_targets_in_consumer
        return result


def hc_engram(api,st,shifted,direct):
    cfg=fixed_config(api)
    e=sys.modules[api.EngramRuntime.__module__]
    em=sys.modules[api.NgramHashMapping.__module__]
    hc=sys.modules[api.HCHead.__module__]
    meta_mod=sys.modules[api._dflash._decoder.__name__]
    trace=[]
    def hash_rows(tokens,multipliers,sizes,offsets,images):
        assert tokens.tolist()==[[1,2],[2,3],[3,4]] and images.tolist()==[False,True,False]
        assert sizes.flatten().tolist()==[11,13] and tuple(multipliers.shape)==(2,2)
        assert (multipliers%2).eq(1).all()
        trace.append("hash")
        return tokens[:,0].long()
    def fetch(hashes,*,use_tma_aligned_col_major_sf):
        assert hashes.tolist()==[1,2,3] and use_tma_aligned_col_major_sf
        trace.append("fetch")
        return [lambda:2,lambda:5]
    substitute(st,em,CompressedVocabulary=lambda path:range(7),tile_kernels=NS(torch=NS(engram=NS(make_offsets=lambda sizes:torch.zeros_like(sizes)))))
    substitute(st,e,userbuffer=NS(engram=NS(fetch=fetch)),tile_kernels=NS(engram=NS(engram_hash=hash_rows)))
    model,source,head,blocks=build(api,cfg,st,hc=True,shifted=shifted,engram=(1,0))
    assert [x.layer_id for x in model.engram_runtime._layers]==[1,0]
    assert model.engram_runtime._layers[1] is model.layers[0].engram
    meta=api.InputMetadata(True,torch.tensor([0,1,2]),torch.arange(3),num_reqs=1,total_q=3)
    meta.images_seq_mask=torch.tensor([False,True,False])
    meta.ngram_token_ids=torch.tensor([[1,2],[2,3],[3,4]],dtype=torch.int32)
    caches=make_caches()
    def apply_post(x,res,post,comb):
        return (torch.matmul(comb.float().transpose(-1,-2),res.float()) + x.float().unsqueeze(-2)*post.float()).to(x.dtype)
    def pre_mix(x,mix):
        return (x.float()*mix.float()).sum(-2).to(x.dtype)
    def head_mix(res,fn,scale,base,*,norm_weight,norm_eps,mhc_mult,pre_eps):
        assert fn.count_nonzero()==0 and norm_weight is None and mhc_mult==2
        return pre_mix(res,(torch.sigmoid(base)+pre_eps).view(1,1,2,1))
    ops=sys.modules[api.mhc_pre_apply_mix.__module__]
    substitute(st,ops,mhc_post_fwd=apply_post,
               mhc_pre_apply_mix_fwd=lambda x,m,out:out.copy_(pre_mix(x,m.unsqueeze(-1))))
    substitute(st,hc,mhc_head=head_mix)
    assert hc.mhc_post is ops.mhc_post
    x=source.emb.tok_emb.weight[:3].clone()
    # Real runtime routes first hook to layer 1, second hook to layer 0.
    def first(move,cache,md,residual,*,embed_hook,cross_layer_runtime,dflash_input):
        assert embed_hook()==5 and cache is caches[0] and md is meta and dflash_input is None
        trace.append("layer0")
        return move.move()+5,None
    def last(move,cache,md,residual,*,embed_hook,cross_layer_runtime,dflash_input):
        assert embed_hook()==2 and cache is caches[1] and md is meta
        trace.append("layer1")
        prev=move.move()
        f=prev+2
        trunk=torch.stack([prev,2*prev],1)
        post=torch.tensor([.25,.5]).view(1,1,2,1).expand(1,3,2,1)
        comb=torch.eye(2).view(1,1,2,2).expand(1,3,2,2)
        mix=torch.tensor([.75,.25]).view(1,1,2,1).expand(1,3,2,1)
        lazy=meta_mod.HCLazyPostData(trunk.unsqueeze(0),post,comb,mix)
        return (apply_post(f[None],lazy.residual,post,comb).squeeze(0) if direct else f),lazy
    model.layers[0].forward=first
    model.layers[1].forward=last
    actual=model(caches,meta).hidden_states
    a=(x+5+(x+7)*.25).bfloat16()
    b=(2*(x+5)+(x+7)*.5).bfloat16()
    if shifted:
        pre=(a.float()*.75+b.float()*.25).bfloat16()
    else:
        # layer 2 initializes +.5 on channel 0, -.5 on channel 1.
        wa,wb=(torch.sigmoid(v)+.025 for v in [torch.tensor(.5),torch.tensor(-.5)])
        pre=(a.float()*wa+b.float()*wb).bfloat16()
    expected=norm(pre,head.shared_head.norm.weight,.125)
    assert torch.equal(actual,expected) and trace==["hash","fetch","layer0","layer1"],(actual,expected,trace,direct,shifted)
    meta.is_prompt=False
    assert torch.equal(model(caches,meta).hidden_states,expected)
    meta.ngram_token_ids=None
    fail(lambda:model(caches,meta),AssertionError)
    return dict(output=actual.float().tolist(),events=trace,layer_order=[1,0],direct=direct,shifted=shifted)


def feature_gaps(api,st):
    """With an explicit sentinel allocator, identify columns to which no layer writes."""
    refs,store=draft_cache.references(api._dflash)
    substitute(st,api._dflash._decoder,dflash_input_store=store.__globals__["dflash_input_store"])
    meta=api.InputMetadata(False,torch.tensor([0,1]),torch.arange(2),num_reqs=2,total_q=2)
    x=torch.tensor([[0,1,2,3],[4,5,6,7]],dtype=torch.bfloat16)
    # Only the feature allocation is filled; the sentinel does not represent the production allocator's contents.
    marker=-96.
    basic_alloc=torch.Tensor.new_empty
    class ReachedCache(Exception): pass
    report={}
    for labels,expected_columns in [([1,0],[True,True]),([1,1],[False,True]),([0,4],[True,False])]:
        cfg=fixed_config(api)
        cfg.dflash_cfg.dspark_target_layer_ids=labels.copy()
        model,*_=build(api,cfg,st,hc=True,targets=True)
        observed=[]
        for i,layer in enumerate(model.layers):
            def serve(move,cache,md,residual,*,dflash_input,embed_hook,cross_layer_runtime,i=i,layer=layer):
                values=move.move()
                if layer.dflash_input_index is not None:
                    hc=torch.stack([values+i,values+i+2],dim=1)
                    layer._store_dflash_input(hc,dflash_input)
                return values+1,None
            layer.forward=serve
        def capture(buf,metadata,caches):
            assert metadata is meta
            observed.append(buf.clone())
            raise ReachedCache()
        def marked(t,shape,*args,**kwargs):
            allocated=basic_alloc(t,shape,*args,**kwargs)
            return allocated.fill_(marker) if tuple(shape)==(2,8) else allocated
        with patch.object(torch.Tensor,"new_empty",marked):
            fail(lambda:model(make_caches(),meta,x.clone(),NS(update_main_cache=capture)),ReachedCache)
        buf,=observed
        for i,should_write in enumerate(expected_columns):
            got=buf[:,4*i:4*i+4]
            expected=x+2*labels[i]+1 if should_write else x.new_full(x.shape,marker)
            assert torch.equal(got,expected)
        report[str(labels)]={"targets":labels,"columns_written":expected_columns,"observed":buf.float().tolist()}
    return report


def run(api):
    source=api._sealed_root
    dec=api._dflash._decoder
    gather=row_gather(source)
    noop=NS(record=lambda *args,**kwargs:nullcontext())
    with torch.inference_mode(),ExitStack() as st:
        st.enter_context(api._cpu_storage())
        substitute(st,api.envs,DEEPINFER_FORCE_LOAD_BALANCE=False,DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE="off")
        substitute(st,api,PG=NS(context_parallel_group=lambda:NS(size=lambda:1)),gather=gather)
        substitute(st,sys.modules[api.VocabParallelEmbedding.__module__],gather=gather)
        substitute(st,sys.modules[api.convert_rmsnorm.__globals__["RMSNorm"].__module__],norm_forward=norm_kernel)
        substitute(st,dec,DeepseekMoE=FixedExpert,V4Attention=FixedAttention,Engram=Marker,cuda_timer=noop,cuda_graph_timer=noop)
        result={"built":full_init(api,st)}
        for shifted in [False, True]:
            for direct in [False,True]:
                with ExitStack() as local:
                    result[f"HC-{int(shifted)}-{int(direct)}"]=hc_engram(api,local,shifted,direct)
        result["yoco_dflash"]=dflash_cases(api)
        with ExitStack() as local:
            result["target_columns"]=feature_gaps(api,local)
        cfg=fixed_config(api)
        built,_,_,_=build(api,cfg,st,hc=True,targets=True)
        assert built.load_nextn==1 and built.dflash_input_size==8 and [x.dflash_input_index for x in built.layers]==[1,0]
    return result
