"""Check HC residuals, Engram, YOCO compaction, timers and observable state after failure."""
import ast
from contextlib import ExitStack, contextmanager
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from torch import nn


from deepseek_checks import backbone
VENDOR = "vendor/DeepGEMM/tests/test_mega_mhc.py"
FEATURE = "deepinfer/model_executor/layers/tilelang_ops/dflash.py"
MODELS = "deepinfer/model_executor/models/v4_modules/"
EXTRA_FILES = [VENDOR, FEATURE, *(MODELS + f + ".py" for f in
    ("hc","hc_lazy","hc_blocks","mhc_ops","engram","yoco","utils","norm","cross_layer")),
    "deepinfer/model_executor/layers/tilelang_ops/gather.py","deepinfer/model_executor/layers/linear.py",
    "deepinfer/model_executor/layers/layernorm.py","deepinfer/model_executor/model_metadata_utils.py"]
BF = torch.bfloat16


def reference(root, rel, names):
    path = root / rel
    tree = ast.parse(path.read_bytes())
    env = {"torch":torch}
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in keep} == set(names)
    exec(compile(ast.Module(keep, []),str(path),"exec"),env)
    return env


def sub(stack, target, **items):
    for k, v in items.items():
        stack.enter_context(patch.object(target,k,v,create=True))


class Timer:
    def __init__(self, stream, events):
        self.stream, self.events = stream, events

    @contextmanager
    def record(self, name, *, enabled, scale):
        stamp = [self.stream, name, bool(enabled), scale]
        self.events.append(["enter",*stamp])
        try:
            yield
        except BaseException as exc:
            self.events.append(["exit",*stamp,type(exc).__name__])
            raise
        else:
            self.events.append(["exit",*stamp,None])


class Attention(nn.Module):
    def __init__(self, src, idx, cfg, topology):
        super().__init__()
        self.sched_meta_key = src.sched_meta_key
        self.fail_once = False
        self.last = None

    def forward(self, *,hidden_states,hidden_states_bf16,kv_cache,input_metadata,cross_layer_runtime):
        x, b = hidden_states.move(), hidden_states_bf16.move()
        assert torch.equal(x,b)
        self.last = x
        if self.fail_once:
            self.fail_once = False
            raise TimeoutError("attention boundary")
        if x.shape[0] != input_metadata.total_q:
            raise ValueError("hidden row count differs from compact metadata")
        return (x + 1).bfloat16()


class Expert(nn.Module):
    def __init__(self, src, idx, cfg):
        super().__init__()
        self.cfg, self.fail_once = cfg, False

    def forward(self,x,b,input_metadata):
        assert torch.equal(x,b) and x.shape[0]==input_metadata.total_q
        if self.fail_once:
            self.fail_once=False
            raise LookupError("expert boundary")
        return (2 * x - 1).bfloat16()


def config(api, prior, engram=False):
    cfg = prior.fixed_config(api)
    cfg.hc_shifted = True
    cfg.hc_post_init_value = .25
    cfg.hc_res_init_value = .5
    cfg.hc_dynamic_scale = .125
    cfg.hc_post_mult_value = 1.5
    cfg.hc_sinkhorn_iters = 3
    cfg.num_nextn_predict_layers = 3
    if engram:
        cfg.engram = dict(engram_layer_ids=[0], enable_tokenizer_compression=True, fp8_embed=True, engram_max_ngram_size=2)
    return cfg


def block(dec, mod, cfg, i, key="group"):
    block = dec.MoeDecoderBlockHC.__new__(dec.MoeDecoderBlockHC)
    nn.Module.__init__(block)
    block.layer_id, block.cfg = i,cfg
    block.hc_mult,block.hc_shifted,block.hc_norm_group_size = 2,True,8
    block.hc_sinkhorn_repeat,block.hc_post_mult_value = 3,1.5
    block.hc_pre_eps=block.hc_sinkhorn_eps=.025
    block._init_hc_parameters(cfg)
    n = mod.DropoutAddRMSNorm
    block.norm1, block.norm2 = n(4,eps=.125,dtype=BF), n(4,eps=.125,dtype=BF)
    block.norm1.weight.data.copy_(torch.tensor([1,.5,1.5,1],dtype=BF))
    block.norm2.weight.data.copy_(torch.tensor([1.5,1,.5,1],dtype=BF))
    block.self_attn=nn.Identity()
    block.self_attn.sched_meta_key=key
    block.experts=nn.Identity()
    block.hc_attn_fn.data.copy_(torch.arange(64).reshape(8,8).float()/64-.5)
    block.hc_ffn_fn.data.copy_(block.hc_attn_fn.data.flip(0))
    en = nn.Module()
    en.hc_mult,en.n_embed,en.eps,en.clamp_value = 2,4,.025,6.0
    en.fused_kv_projection=nn.Linear(4,12,bias=False,dtype=BF)
    en.fused_kv_projection.weight.data.copy_(torch.cat([torch.eye(4),torch.eye(4)*2,torch.eye(4)*3]))
    emb = nn.Module()
    emb.engram_parallel_size,emb.engram_parallel_rank,emb.embedding_dim,emb.num_per_part=1,0,4,6
    emb.embedding=nn.Parameter(torch.arange(24).reshape(6,4).to(BF),requires_grad=False)
    emb.embedding.sf=torch.ones(6,1)
    emb.head_vocab_sizes=[6]
    en.embedding=emb
    en.weight_hidden=nn.Parameter(torch.ones(2,4,dtype=BF))
    en.weight_embed=nn.Parameter(torch.ones(2,4,dtype=BF))
    block.engram_embedding=en
    return block


def failure(fn, cls, part):
    try:
        fn()
    except cls as e:
        assert part in str(e),(type(e).__name__,str(e))
        return [type(e).__name__,str(e)]
    raise AssertionError(f"expected {cls.__name__}")


def seed_lazy(dec, n):
    # Distinguish every token and both HC streams, including shifted pre mixes.
    trunk = (torch.arange(n*8).view(1,n,2,4).float()/8-.75).to(BF)
    post = torch.tensor([.75,.25]).view(1,1,2,1).expand(1,n,2,1).clone()
    comb = torch.tensor([[.75,.25],[.125,.875]]).view(1,1,2,2).expand(1,n,2,2).clone()
    pre = torch.tensor([.25,.75]).view(1,1,2,1).expand(1,n,2,1).clone()
    return dec.HCLazyPostData(trunk,post,comb,pre)


def attrs(lazy):
    return [lazy.residual,lazy.post_layer_mix,lazy.comb_res_mix,lazy.pre_layer_mix]


def oracle(vendor, x, fields, layer, tag, override=None):
    residual,post,comb,pre = [v.squeeze(0) for v in fields]
    if override is not None:
        # Supply the post-intervention trunk as an identity post input to the signed reference.
        residual = override
        post = torch.zeros_like(post)
        comb = torch.eye(2).expand(len(x),2,2)
    norm = getattr(layer,tag+"_layernorm")
    result=vendor(x,residual,post,comb,getattr(layer,"hc_"+tag+"_fn"),getattr(layer,"hc_"+tag+"_scale"),
        getattr(layer,"hc_"+tag),norm.weight,2,layer.hc_norm_eps,layer.hc_pre_eps,layer.hc_post_mult_value,
        layer.hc_sinkhorn_eps,layer.hc_sinkhorn_repeat,norm.variance_epsilon,norm.out_scale,pre)
    fields=[result[k].unsqueeze(0) for k in ("new_residual","new_post_mix","new_comb_res_mix","new_prev_mix")]
    return result["y_bf16"],fields


def hc_kernels(dec, stack, prior, sinkhorn):
    hc=sys.modules[dec.HCLayerMixin.__module__]
    ops=sys.modules[hc.mhc_post.__module__]
    norm=sys.modules[dec.convert_rmsnorm.__globals__["RMSNorm"].__module__]
    def matmul(x,w,out,sums):
        xf=x.float()
        out.copy_(xf @ w.T)
        sums.copy_(xf.square().sum(-1))
    def reduce(parts,squares,out_parts,out_sum,out,*,rms_group_size,rms_eps,n_splits):
        assert n_splits==1
        out.copy_(parts[0,:,0,:]*torch.rsqrt(squares[0,:,0]/rms_group_size+rms_eps)[:,None])
    def split(m,scale,base,pre,post,comb,post_scale,pre_eps):
        mhc=pre.shape[1]
        pre.copy_((m[:,:mhc]*scale[0]+base[:mhc]).sigmoid()+pre_eps)
        post.copy_((m[:,mhc:2*mhc]*scale[1]+base[mhc:2*mhc]).sigmoid()*post_scale)
        comb.copy_(m[:,2*mhc:]*scale[2]+base[2*mhc:])
    sub(stack,ops,default_n_splits=lambda n:1,tf32_hc_prenorm_gemm=matmul,mhc_reduce_partials_and_rmsnorm_fwd=reduce,
        mhc_pre_split_mixes_fwd=split,mhc_sinkhorn_fwd=lambda x,out,n,eps:out.copy_(sinkhorn(x,n,eps)),
        expand_to_mhc_fwd=lambda x,out:out.copy_(x.unsqueeze(-2).expand_as(out)),
        mhc_pre_apply_mix_fwd=lambda x,m,out:out.copy_((x.float()*m[...,None]).sum(-2)),
        mhc_post_fwd=lambda x,res,post,comb:(x.float().unsqueeze(-2)*post+comb.transpose(-1,-2)@res.float()).to(BF))
    sub(stack,norm,norm_forward=prior.norm_kernel)


def wire_engram(dec,stack,observed):
    en=sys.modules[dec.Engram.__module__]
    def gemm(x,w,out,bias):
        assert bias is None
        out.copy_(x.float() @ w.float().T)
    lin=sys.modules[en.ReplicatedLinear.__module__]
    sub(stack,lin,bf16_gemm_nt=gemm)
    def gate(hidden,kv,weights,aux,eps,clamp_value,*,save_for_backward,image_token_mask,inplace):
        assert aux is None and not save_for_backward and inplace and hidden.shape[-2]==2
        assert (eps,clamp_value)==(.025,6.) and tuple(weights.shape)==(2,4)
        # Deterministic CPU stand-in for the external tile-kernels gating kernel.
        mix = kv[...,:2,:].float().sigmoid()*kv[...,2:,:].float()
        if image_token_mask is not None:
            mix[image_token_mask]=0
        observed.append({"shape":list(kv.shape),"image":None if image_token_mask is None else image_token_mask.tolist()})
        return hidden.add_(mix),None
    sub(stack,en,PG=NS(engram_parallel_group=lambda:NS(size=lambda:1,rank=lambda:0)),
        tile_kernels=NS(engram=NS(fused_weight=lambda x,y:x*y,engram_gate_fwd=gate)))


def metadata(dec,n,prompt,keep=None):
    md=dec.YocoMetadataMixin()
    md.is_prompt,md.total_q=prompt,n
    if keep is not None:
        md.yoco_consumer_query_indices=torch.tensor(keep,dtype=torch.int32)
    return md


def timer_counts(events):
    pairs=[(e[1],e[2]) for e in events if e[0]=="enter"]
    assert len(events)==2*len(pairs)
    return [e[1:5] for e in events if e[0]=="enter" and e[3]]


def fresh_runtime(dec, md):
    rt=dec.CrossLayerRuntime()
    rt.consumer_full_metadata=md
    rt.topk_indices=torch.tensor([[20],[21],[22]],dtype=torch.int32)
    rt.block_candidate_idxs=torch.tensor([[10,20],[11,21],[12,22]],dtype=torch.int32)
    rt.prefill_kv_index=object()
    rt.candidate_mqa_lens=torch.ones(3,dtype=torch.int32)
    rt.candidate_mqa_schedule_metadata["previous"]=torch.tensor([1])
    return rt


def retry_case(dec,last,returned,previous,compact,md,events):
    def restored():
        return dec.HCLazyPostData(*(t.clone() for t in previous))
    # After the attention fails, both the full and compact HC normalization have already consumed their input.
    last.dflash_input_index=None
    normal=fresh_runtime(dec,md)
    final,_=last(returned,None,compact,restored(),cross_layer_runtime=normal)
    full,shared=normal.consumer_full_hidden,normal.shared_hidden
    events.clear()
    broken=fresh_runtime(dec,md)
    used=restored()
    last.self_attn.fail_once=True
    first_error=failure(lambda:last(returned,None,compact,used,cross_layer_runtime=broken),TimeoutError,"attention boundary")
    first_exits=[e for e in events if e[0]=="exit"]
    assert [e[1] for e in first_exits]==["graph","wall"] and all(e[-1]=="TimeoutError" for e in first_exits)
    assert all(v is None for v in attrs(used)) and torch.equal(broken.consumer_full_hidden,full)
    assert torch.equal(broken.shared_hidden,shared) and broken.topk_indices.shape[0]==2
    again=failure(lambda:last(returned,None,compact,used,cross_layer_runtime=broken),TypeError,"NoneType")
    # Fresh full-layout inputs with the already-mutated runtime skip compaction. Expose the stale-row mismatch at attention.
    wrong_rows=failure(lambda:last(returned,None,compact,restored(),cross_layer_runtime=broken),ValueError,"hidden row count")
    assert last.self_attn.last.shape[0]==3 and compact.total_q==2
    fixed,_=last(returned,None,compact,restored(),cross_layer_runtime=fresh_runtime(dec,md))
    assert torch.equal(fixed,final)
    return {"initial":first_error,"exits":first_exits,"previous_lazy_cleared":True,"full_rows":len(full),
            "compact_rows":len(shared),"same_input":again,"fresh_input_only":wrong_rows,"fresh_input_and_runtime":fixed.float().tolist()}


def forward_cases(dec, prior, vendor, st, events, gates):
    deep=dec._deepseek
    cfg=config(deep,prior,engram=True)
    cfg.engine_type="fixture"
    cfg.max_num_prefilling_tokens=8
    mod=sys.modules[dec.MoeDecoderBlockHC.__module__]
    block0,block1=(block(dec,mod,cfg,i) for i in (0,1))
    # Exercise the producer and consumer target placements separately. A compact model's targets must share one side.
    cfg.dflash_cfg.dspark_target_layer_ids=[0]
    first=dec.DeepseekDecoderLayer(block0,0,cfg,dflash_input_index=0)
    cfg.dflash_cfg.dspark_target_layer_ids=[1]
    last=dec.DeepseekDecoderLayer(block1,1,cfg,dflash_input_index=0)
    assert first.engram.layer_id==0 and last.engram is None and last.yoco_captures_shared_hidden
    assert first.num_mlp_layers==5 and first.num_prefill_mlp_layers==2
    assert first.hc_attn_fn is not block0.hc_attn_fn and first.hc_attn_fn.data_ptr()==block0.hc_attn_fn.data_ptr()
    assert first.engram.ngram_embedding.weight.data_ptr()==block0.engram_embedding.embedding.embedding.data_ptr()
    features=torch.full((3,8),-88,dtype=BF)
    x=(torch.arange(12).reshape(3,4)/8).to(BF)
    hooks=(torch.arange(12).reshape(3,4)/16-.125).to(BF)
    working=seed_lazy(dec,3)
    orig=[t.clone() for t in attrs(working)]
    md=metadata(dec,3,True)
    md.images_seq_mask=torch.tensor([False,True,False])
    # Engram is applied after post and before the shifted pre-mix.
    raw=(x.float().unsqueeze(-2)*orig[1][0]+orig[2][0].transpose(-1,-2)@orig[0][0].float()).bfloat16()
    kv=torch.stack([hooks,2*hooks,3*hooks],dim=1)
    delta=kv[:,:2].float().sigmoid()*kv[:,2:,:].float()
    delta[md.images_seq_mask]=0
    altered=(raw.float()+delta).bfloat16()
    assert torch.equal(raw[1],altered[1]) and not torch.equal(raw[[0,2]],altered[[0,2]])
    a0,alazy=oracle(vendor,x,orig,first,"attn",altered)
    a1,expected=oracle(vendor,(a0+1).bfloat16(),alazy,first,"ffn")
    inp=dec.Movable(x)
    returned, state=first(inp,None,md,working,embed_hook=lambda:hooks,dflash_input=features)
    assert all(v is None for v in attrs(working))
    failure(inp.move,RuntimeError,"already moved")
    assert torch.equal(returned,2*a1-1)
    for got,want in zip(attrs(state),expected,strict=True):
        torch.testing.assert_close(got,want,rtol=1e-6,atol=1e-7)
    assert torch.equal(features[:,:4],altered.float().mean(1).bfloat16())
    assert (features[:,4:]==-88).all() and len(gates)==1
    first_timers=timer_counts(events)
    assert first_timers==[["wall","attn-layer-0",True,2]],first_timers
    events.clear()

    keep=[1,2]
    compact=metadata(dec,2,True,keep)
    rt=fresh_runtime(dec,md)
    previous=[t.clone() for t in attrs(state)]
    full,full_fields=oracle(vendor,returned,previous,last,"attn")
    cffn,cfields=oracle(vendor,(full[keep]+1).bfloat16(),[v[:,keep] for v in full_fields],last,"ffn")
    outbuf=torch.full((2,8),-77,dtype=BF)
    final,tail=last(dec.Movable(returned),None,compact,state,cross_layer_runtime=rt,dflash_input=outbuf)
    assert torch.equal(final,2*cffn-1)
    assert torch.equal(rt.consumer_full_hidden,full)
    assert torch.equal(rt.shared_hidden,full[keep]) and rt.shared_hidden is last.self_attn.last
    assert rt.topk_indices.tolist()==[[21],[22]] and rt.block_candidate_idxs.tolist()==[[11,21],[12,22]]
    assert rt.prefill_kv_index is rt.candidate_mqa_lens is None and rt.candidate_mqa_schedule_metadata=={}
    assert all(v is None for v in attrs(state))
    for got,want in zip(attrs(tail),cfields,strict=True):
        torch.testing.assert_close(got,want,rtol=1e-6,atol=1e-7)
    assert torch.equal(outbuf[:,:4],full_fields[0][0,keep].float().mean(1).bfloat16()) and (outbuf[:,4:]==-77).all()
    second_timers=timer_counts(events)
    assert second_timers==[["wall","mlp",True,2]],second_timers
    events.clear()
    compact.is_prompt=False
    # Already captured shared hidden stays owned by the first consumer.
    shared=rt.shared_hidden
    reveal=rt.consumer_full_hidden
    repeat=last(final,None,compact,tail,cross_layer_runtime=rt,dflash_input=outbuf)
    assert repeat[0].shape==final.shape and rt.shared_hidden is shared and rt.consumer_full_hidden is reveal
    decode_timers=timer_counts(events)
    assert decode_timers==[["graph","attn-part-1",True,2],["graph","mlp",True,5]],decode_timers
    events.clear()
    compact.is_prompt=True
    retries=retry_case(dec,last,returned,previous,compact,md,events)
    # A failing MLP exits after the already-completed attention timers.
    events.clear()
    last.mlp.fail_once=True
    err=failure(lambda:last(returned,None,compact,dec.HCLazyPostData(*(t.clone() for t in previous)),cross_layer_runtime=fresh_runtime(dec,md)),LookupError,"expert boundary")
    assert [[e[1],e[-1]] for e in events if e[0]=="exit"]==[["graph",None],["wall",None],["graph","LookupError"],["wall","LookupError"]]

    early={}
    events.clear()
    unused=dec.Movable(x)
    untouched=seed_lazy(dec,3)
    early["missing_engram_hook"]=failure(lambda:first(unused,None,md,untouched,dflash_input=features),AssertionError,"")
    failure(unused.move,RuntimeError,"already moved")
    assert events==[] and all(t is not None for t in attrs(untouched))
    impossible=fresh_runtime(dec,md)
    early["engram_at_compaction"]=failure(lambda:first(x,None,md,untouched,embed_hook=lambda:hooks,
        cross_layer_runtime=impossible,dflash_input=features),AssertionError,"engram")
    assert impossible.consumer_full_hidden is None and impossible.prefill_kv_index is not None and len(gates)==1
    wrong_meta=NS(is_prompt=True,total_q=2)
    early["boundary_without_metadata"]=failure(lambda:last(returned,None,wrong_meta,untouched,
        cross_layer_runtime=impossible),AssertionError,"YOCO metadata")
    assert all(t is not None for t in attrs(untouched)) and impossible.consumer_full_hidden is None
    return {"early_errors":early,"engram":gates,"producer":returned.float().tolist(),"producer_trunk_after_gate":altered.float().tolist(),
            "selection":keep,"consumer_full_hidden":full.float().tolist(),"consumer_shared_hidden":shared.float().tolist(),
            "features":features.float().tolist(),"final":final.float().tolist(),"forward_timers":[first_timers,second_timers,decode_timers],
            "failed_then_retried":retries,"mlp_failure":err}


def constructors(dec,prior):
    mod=sys.modules[dec.MoeDecoderBlockHC.__module__]
    cfg=config(dec._deepseek,prior)
    bad=nn.Identity()
    outcomes={}
    outcomes["incompatible_mlp"]=failure(lambda:dec._build_mlp_and_layernorms(bad,0,cfg),NotImplementedError,"Identity")
    outcomes["incompatible_layer"]=failure(lambda:dec.DeepseekDecoderLayer(bad,0,cfg),AssertionError,"Identity")
    layer=block(dec,mod,cfg,0)
    for kind,valid_target,hc,msg in (("wrong_target",False,True,"attention-input targets"),("hc_required",True,False,"HC")):
        cfg.dflash_cfg.dspark_target_attn_input, cfg.hc_enabled=valid_target,hc
        outcomes[kind]=failure(lambda:dec.DeepseekDecoderLayer(layer,0,cfg,0),AssertionError,msg)
    cfg.engram=dict(engram_layer_ids=[0],engram_max_ngram_size=2,enable_tokenizer_compression=True)
    outcomes["engram_without_hc"]=failure(lambda:dec.DeepseekDecoderLayer(layer,0,cfg),AssertionError,"")
    cfg.engram=None
    with patch.object(dec.envs,"DEEPINFER_USE_NEXTN_DECODE",0):
        obj=dec.DeepseekDecoderLayer(layer,0,cfg)
        assert obj.num_mlp_layers==obj.num_prefill_mlp_layers==2
        outcomes["nextn_off"]=[obj.num_mlp_layers,obj.num_prefill_mlp_layers]
    cfg.fp8_attn,cfg.fp8_mlp=True,False
    _,attn,ffn=dec._build_mlp_and_layernorms(layer,0,cfg)
    assert attn.use_fp8 and not ffn.use_fp8
    assert attn.weight.data_ptr()==layer.norm1.weight.data_ptr() and ffn.weight.data_ptr()==layer.norm2.weight.data_ptr()
    return outcomes


def run(api,*,partial_only=False):
    prior = backbone
    ref=reference(api._sealed_root,VENDOR,("mhc_reference","_sinkhorn_reference"))
    store=reference(api._sealed_root,FEATURE,("dflash_input_store_ref",))
    events,gates=[],[]
    utils=sys.modules[api.get_enable_timer_layer.__module__]
    yoco=sys.modules[api.compact_yoco_boundary.__module__]
    with torch.inference_mode(),ExitStack() as stack:
        stack.enter_context(api._deepseek._cpu_storage())
        sub(stack,api,V4Attention=Attention,DeepseekMoE=Expert,cuda_timer=Timer("wall",events),
            cuda_graph_timer=Timer("graph",events),dflash_input_store=store["dflash_input_store_ref"])
        sub(stack,api.envs,DEEPINFER_FORCE_LOAD_BALANCE=False,DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE="off",DEEPINFER_USE_NEXTN_DECODE=1)
        sub(stack,utils,DeepseekDecoderLayerType={},DeepseekDecoderLayerIdx={})
        sub(stack,yoco,gather=prior.row_gather(api._sealed_root))
        hc_kernels(api,stack,prior,ref["_sinkhorn_reference"])
        if partial_only:
            cfg=config(api._deepseek,prior)
            source=block(api,sys.modules[api.MoeDecoderBlockHC.__module__],cfg,1)
            last=api.DeepseekDecoderLayer(source,1,cfg)
            data=(torch.arange(12).reshape(3,4).float()/8).bfloat16()
            fields=attrs(seed_lazy(api,3))
            return retry_case(api,last,data,fields,metadata(api,2,True,[1,2]),metadata(api,3,True),events)
        wire_engram(api,stack,gates)
        forward=forward_cases(api,prior,ref["mhc_reference"],stack,events,gates)
        return {"hc_yoco":forward,"constructors":constructors(api,prior)}
