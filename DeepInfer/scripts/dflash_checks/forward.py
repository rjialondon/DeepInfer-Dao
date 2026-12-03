"""用小型两层草稿模型对拍 BF16 隐藏状态、逐层 KV 槽、mHC 收口及 FP32 置信度。"""
from __future__ import annotations

import ast
from contextlib import ExitStack, contextmanager
from functools import lru_cache
import math
import os
from pathlib import Path
import runpy
from types import SimpleNamespace as NS
from typing import NamedTuple
from unittest.mock import patch

import torch
from torch import nn
import torch.nn.functional as F

from attention_checks import loader as attention_loader
from attention_checks.forward import Fixture as AttentionFixture
from mlp_checks import loader as mlp_loader
from mlp_checks.numerics import Fixture as ExpertFixture
from . import rounds

MODEL = Path("deepinfer/model_executor/models")
V4 = MODEL / "v4_modules"
LAYERS = Path("deepinfer/model_executor/layers")
DG = Path("vendor/DeepGEMM/tests/test_mega_mhc.py")
FLASH = Path("vendor/FlashMLA/tests/ref.py")
EXTRA_FILES = [str(s) for s in (MODEL / "decoder_layer.py", V4 / "hc.py", V4 / "hc_lazy.py",
    V4 / "mhc_modeling.py", V4 / "attn.py", V4 / "mlp.py", LAYERS / "layernorm.py",
    LAYERS / "linear.py", LAYERS / "vocab_parallel_embedding.py", LAYERS / "tilelang_ops/gather.py",
    LAYERS / "tilelang_ops/dflash.py", LAYERS / "attention_backend.py", MODEL.parent / "utils.py", DG, FLASH)]
DT = torch.bfloat16
N, H, B, S = 4, 4, 2, 2


def read_defs(space, root, file, *names):
    """只从封存文件装入给定完整定义，保持源码体和装饰器。"""
    tree = ast.parse((root / file).read_bytes())
    chosen = [n for n in tree.body if getattr(n, "name", None) in names]
    assert {n.name for n in chosen} == set(names)
    body = [ast.parse("from __future__ import annotations").body[0], *chosen]
    exec(compile(ast.Module(body, []), str(file), "exec"), space)


def rms(x, weight, eps):
    v = x.float()
    return (v * torch.rsqrt(v.square().mean(-1, keepdim=True) + eps) * weight.float()).to(DT)


def norm_kernel(x, weight, eps, *, residual, out_scale, with_rstd, out, out_dtype):
    assert out is None and not with_rstd and out_dtype is None and out_scale == 1.
    y = x if residual is None else (x + residual).to(DT)
    return rms(y, weight, eps), None, y if residual is not None else None


def post(x, residual, post_mix, comb):
    return (x.float().unsqueeze(-2) * post_mix +
            torch.einsum("...ij,...ih->...jh", comb, residual.float())).to(DT)


def premix(x, mix):
    # At the final shifted handoff x is [n,k,h], with a leading singleton on mix.
    weights = mix.view(*x.shape[:-1], 1)
    return (x.float() * weights).sum(-2).to(DT)


def prenorm(x, fn, norm_weight, eps, n_splits=None):
    assert norm_weight is None
    v = x.flatten(-2).float()
    return (v @ fn.T) * torch.rsqrt(v.square().mean(-1, keepdim=True) + eps)


def split_mixes(mixes, scale, bias, mult, post_scale, eps):
    pre, post_v, comb = (mixes * scale.repeat_interleave(
        torch.tensor([mult, mult, mult * mult])) + bias).split([mult, mult, mult * mult], -1)
    return (pre.sigmoid() + eps).unsqueeze(-1), (post_v.sigmoid() * post_scale).unsqueeze(-1), comb.unflatten(-1, (mult,mult))


def dense_gather(x, ids):
    valid = (ids >= 0) & (ids < len(x))
    return torch.where(valid[:, None], x[ids.clamp(0, len(x)-1).long()], 0)


@lru_cache(maxsize=4)
def references(sealed):
    ns = dict(torch=torch, nn=nn, F=F, NamedTuple=NamedTuple, __name__=__name__,
              norm_forward=norm_kernel, gather=dense_gather, default_n_splits=lambda _:1,
              get_fp8_cast_params=lambda:{}, mhc_post=post, mhc_pre_apply_mix=premix,
              mhc_pre_norm_fn=prenorm, mhc_pre_split_mixes=split_mixes,
              expand_to_mhc=lambda x,k:x.unsqueeze(-2).expand(-1,k,-1).contiguous(),
              mhc_head_compute_mix=lambda m,s,b,eps:(m*s+b).sigmoid()+eps)
    read_defs(ns, sealed, DG, "_sinkhorn_reference", "mhc_reference")
    ns["sinkhorn_normalize"] = ns["_sinkhorn_reference"]
    def prebig(x, fn, scale, base, norm_eps, pre_eps, sink_eps, post_scale, repeat):
        mixes = prenorm(x, fn, None, norm_eps)
        pre, post_v, comb = split_mixes(mixes, scale, base, x.shape[-2], post_scale, pre_eps)
        return post_v, ns["sinkhorn_normalize"](comb,repeat,sink_eps), premix(x,pre)
    ns["mhc_pre_big_fuse"] = prebig
    read_defs(ns,sealed,MODEL.parent / "utils.py","reconstruct_param")
    for file, names in ((LAYERS/"linear.py",["ReplicatedLinear"]),
                        (LAYERS/"vocab_parallel_embedding.py",["VocabParallelEmbedding"]),
                        (LAYERS/"layernorm.py",["RMSNorm"]),
                        (LAYERS/"tilelang_ops/dflash.py",["_sigmoid_with_temperature","confidence_head_fused_ref","confidence_head_fused"]),
                        (V4/"mhc_modeling.py",["mhc_head"]),
                        (V4/"hc.py",["HCSubmodules","_fused_cast_kwargs","HCLayerMixin","HCHead"])):
        read_defs(ns,sealed,file,*names)
    ns["HCLazyPostData"] = runpy.run_path(str(sealed / V4 / "hc_lazy.py"))["HCLazyPostData"]
    # Preserve the real kernel entry's shape/stride/dtype checks. Only its terminal TileLang call uses the source reference.
    def launch(n_embed, markov_rank, has_markov_emb):
        def kernel(x, markov, w, out, temperature):
            assert has_markov_emb == (markov is not None)
            ns["confidence_head_fused_ref"](x, w, temperature, markov, out)
        return kernel
    ns["ops"] = NS(confidence_head_fused_tl=launch)
    return NS(**ns)


def data(t):
    return t.detach().float().tolist()


def exact(x,y):
    torch.testing.assert_close(x, y, rtol=0, atol=0)


def confidence(api, ref, hidden=None):
    # Source kernel requires unit column stride and an 8-aligned row stride.
    if hidden is None:
        hidden = torch.zeros((5,16),dtype=DT)[:, :8]
        hidden[:,0] = torch.tensor([-128.,-60.,0.,60.,128.])
        hidden[:,2] = torch.tensor([3.,1.,0.,-1.,-3.])
        width = 8
    else:
        width = hidden.shape[-1]
    result = {}
    for rank, temp in ((0,0.), (0,.85), (2,(.65,1.45))):
        total = width+rank
        w = torch.linspace(-.75,.75,total).to(DT).reshape(1,total)
        w[0,0] = 1.
        with patch.object(api,"envs",NS(DEEPINFER_DFLASH_CONFIDENCE_HEAD_TEMPERATURE=temp)):
            h = api.ConfidenceHead(width,rank,2,nn.Parameter(w,requires_grad=False))
        assert list(h.temperature) == ([max(temp,api.SAMPLING_EPS)]*2 if isinstance(temp,float) else list(temp))
        recorded = []
        for i in range(2):
            rows = hidden if width == 8 else hidden[i::2]
            markov = torch.linspace(-1,1,2*len(rows)).view(len(rows),2).to(DT) if rank else None
            buff = torch.full((len(rows),5),-7.)
            dest = buff[:,i+1]
            ans = h(rows,markov,out=dest,step_i=i)
            assert ans is dest
            features = torch.cat((rows,markov),-1) if rank else rows
            expected = [1/(1+math.exp(-max(-60.,min(60.,sum(float(a)*float(b) for a,b in zip(r,w[0]))/h.temperature[i])))) for r in features]
            torch.testing.assert_close(ans,torch.tensor(expected),rtol=2e-6,atol=1e-28)
            exact(ans, h(rows,markov,step_i=i))
            recorded.append(ans.tolist())
            buff[:,i+1] = -7.
            assert torch.all(buff == -7.)
        result[str((rank,temp))] = recorded
    return result


def rope(x, pos, flip=False):
    v = x.float().clone()
    angle = pos.float().reshape(-1,*([1]*(x.ndim-2))) * (-.25 if flip else .25)
    a,b = x[..., -2].float(),x[..., -1].float()
    v[..., -2] = a*angle.cos()-b*angle.sin()
    v[..., -1] = a*angle.sin()+b*angle.cos()
    return v.to(DT)


class Rotary:
    is_neox_style=True
    cos_sin_cache=torch.tensor([])
    def __call__(self,pos,x,conjugate=False):
        x.copy_(rope(x,pos,conjugate))


def transformed(x,*,norm_args,rope_args,cast_args=None,out_args=None):
    if norm_args:
        x = rms(x,norm_args.weight,norm_args.eps)
    y = rope(x,rope_args.positions)
    if out_args is None:
        assert cast_args is None
        return y
    assert cast_args.dtype=="e4m3"
    v = y.to(torch.float8_e4m3fn).to(DT).view(len(y),1,H)
    out_args.cache.index_copy_(0,out_args.slot,v)


def mla_backend(ref):
    def decode(**kw):
        q = kw["q"]
        b,s,heads,d = q.shape
        assert heads == 64 and kw["extra_k_cache"] is None
        p = NS(h_kv=1, decode=NS(b=b), s_q=s,h_q=heads,d_qk=d,d_v=kw["head_dim_v"])
        sc = NS(blocked_k=kw["k_cache"],indices_in_kvcache=kw["indices"],topk_length=kw["topk_length"])
        args = NS(q=q,kv_scope=sc,extra_kv_scope=None,attn_sink=kw["attn_sink"],sm_scale=kw["softmax_scale"])
        return ref.ref_sparse_attn_decode(p,args)
    return decode


def matrix(seed, out, width):
    g = torch.Generator().manual_seed(seed)
    return (torch.randint(-8,9,(out,width),generator=g).float()/8).to(DT)


def linear(x,w):
    return (x.float() @ w.float().T).to(DT)


def blank(cls):
    obj = cls.__new__(cls)
    nn.Module.__init__(obj)
    return obj


def setup_attn(f,ref,i):
    a = f.layer(draft=True)
    a.layer_idx=i
    weights = [matrix(i+j, d, sz) for j,(d,sz) in enumerate(((6,4),(4,2),(4,4)))]
    a.q_a_kv_proj=lambda x:linear(x,weights[0])
    a.q_b_proj=lambda x:linear(x,weights[1])
    a.out_proj=lambda x:linear(x,weights[2])
    a.rotary_emb=Rotary()
    a.q_a_norm=ref.RMSNorm(2,eps=.03125,weight=torch.tensor([1.,.75],dtype=DT))
    a.kv_norm=ref.RMSNorm(H,eps=.03125,weight=torch.tensor([1.,.5,.75,1.25],dtype=DT))
    a.q_b_norm=ref.RMSNorm(H,eps=.03125,weight=torch.tensor([.5,1.,1.25,.75],dtype=DT))
    a.softmax_scale=.5
    return a,weights


def oracle_attn(x, slots, md, a, w):
    qa,kv = linear(x,w[0]).split([2,4],-1)
    q = linear(rms(qa,a.q_a_norm.weight,.03125),w[1])
    q=rope(rms(q,a.q_b_norm.weight,.03125),md.positions)
    kv=rope(rms(kv,a.kv_norm.weight,.03125),md.positions).to(torch.float8_e4m3fn).to(DT)
    updated=slots.clone()
    updated[md.dflash_newx_slot_mapping_store,0] = kv
    vs=[]
    for qi,ids in zip(q,md.dflash_kv_index):
        k = updated[ids[ids>=0].long(),0].float()
        coeff = (.5*(k@qi.float())).softmax(0)
        vs.append(coeff @ k)
    v=rope(torch.stack(vs).to(DT),md.positions,True)
    # Per-token expert attention fixture uses four-channel BF16 operands with exact unit scales.
    return linear(v,w[2]), updated


def make_hc_layer(ref, layer, mode):
    layer.hc_enabled = mode != "plain"
    # Original decoder's stub base from the attn loader has no HC methods. Bind the original production mixin.
    if not isinstance(layer, ref.HCLayerMixin):
        for name in ("attn_norm_forward","ffn_norm_forward","_attn_hc_modules","_ffn_hc_modules","_hc_fused_post_pre","_hc_pre"):
            setattr(layer,name,getattr(ref.HCLayerMixin,name).__get__(layer))
        layer.hc_post=ref.HCLayerMixin.hc_post
    layer.hc_mult=4
    layer.hc_pre_eps,layer.hc_norm_eps,layer.hc_sinkhorn_eps=1e-5,1e-5,1e-6
    layer.hc_post_mult_value,layer.hc_sinkhorn_repeat=2.,4
    layer.hc_shifted,layer.use_mega_mhc=(mode=="shifted"),False
    for j,sub in enumerate(("attn","ffn")):
        setattr(layer,"hc_"+sub+"_fn",matrix(201+layer.layer_idx+j,24,16).float()/8)
        setattr(layer,"hc_"+sub+"_scale",torch.tensor([.8,.125,.75]))
        setattr(layer,"hc_"+sub,torch.linspace(-.5,.5,24))


def oracle_norm(ref, layer, x, lazy, sub):
    norm=getattr(layer,sub+"_layernorm")
    if not layer.hc_enabled:
        y=x if lazy is None else x+lazy
        return rms(y,norm.weight,norm.variance_epsilon), y
    fn,scale,bias = [getattr(layer,"hc_"+sub+suffix) for suffix in ("_fn","_scale","")]
    if lazy is None:
        residual = x[:,None,:].repeat(1,4,1)
        x0 = torch.zeros_like(x)
        old_post = torch.zeros(len(x),4,1)
        comb = torch.eye(4).expand(len(x),4,4)
        prior_mix = torch.zeros(len(x),4,1)
        prior_mix[:,0] = 1.
    else:
        residual,old_post,comb,prior_mix = lazy
        x0 = x
    v = ref.mhc_reference(x0,residual,old_post,comb,fn,scale,bias,norm.weight,
        4,layer.hc_norm_eps,layer.hc_pre_eps,layer.hc_post_mult_value,layer.hc_sinkhorn_eps,
        layer.hc_sinkhorn_repeat,norm.variance_epsilon,1.,prior_mix)
    if layer.hc_shifted:
        y=v["y_bf16"]
    else:
        y=rms((v["new_residual"].float()*v["new_prev_mix"]).sum(1).to(DT),norm.weight,norm.variance_epsilon)
    return y, tuple(v[k] for k in ("new_residual","new_post_mix","new_comb_res_mix","new_prev_mix"))


@contextmanager
def setup(api,mode="plain", *, components_project=None):
    project, original = Path(components_project or api._project_root).resolve(), api._sealed_root
    components = project / V4
    ref = references(original)
    class Small(ExpertFixture):
        hidden = 4
        intermediate = 16
    with ExitStack() as s:
        s.enter_context(patch.dict(os.environ, {"DEEPINFER_TEST_FLASHMLA_REFERENCE": str(original / FLASH)}))
        a = s.enter_context(attention_loader.loaded(project, components, original))
        m = s.enter_context(mlp_loader.loaded(project, components, original))
        assert Path(a.__file__).resolve() == components / "attn.py"
        assert Path(m.__file__).resolve() == components / "mlp.py"
        f = AttentionFixture(a)
        moe=Small(m)
        s.enter_context(f.patches())
        s.enter_context(moe.patches())
        s.enter_context(patch.object(a,"fused_norm_rope_cast_store_kvcache",transformed))
        s.enter_context(patch.object(a,"decode_mla_mqa_sparse",a._fixture_backend.decode_mla_mqa_sparse))
        s.enter_context(patch.object(a._fixture_backend,"flash_mla_with_kvcache",mla_backend(a._fixture_reference)))
        s.enter_context(patch.multiple(api,HCLayerMixin=ref.HCLayerMixin,mhc_pre_apply_mix=premix,
            ReplicatedLinear=ref.ReplicatedLinear,confidence_head_fused=ref.confidence_head_fused))
        net=blank(api.DFlash)
        net.hc_enabled,net.hc_shifted=mode!="plain",mode=="shifted"
        net.noise_token_id,net.dflash_block_size=6,B
        net.embed_tokens=ref.VocabParallelEmbedding(7,H,nn.Parameter(matrix(771,7,H)))
        if mode=="head":
            head=blank(ref.HCHead)
            head.hc_mult,head.hc_pre_eps,head.hc_head_norm_eps=4,.00001,.00001
            head.hc_head,head.hc_head_scale=torch.linspace(-.25,.25,4),torch.tensor([.75])
            head.hc_head_fn=matrix(51,4,16).float()/4
            net.hc_head=head
        layers,caches,weights=[],{},[]
        for i in (3,7):
            layer = blank(a._fixture_decoder_layer.DFlashDecoderLayer)
            layer.layer_idx=i
            layer.self_attn,w=setup_attn(f,ref,i)
            weights.append(w)
            layer.mlp=moe.layer()
            layer.attn_layernorm=ref.RMSNorm(H,.03125,torch.tensor([.75,1.,.5,1.5],dtype=DT))
            layer.ffn_layernorm=ref.RMSNorm(H,.0625,torch.tensor([1.5,.875,.5,1.],dtype=DT))
            make_hc_layer(ref,layer,mode)
            cache=f.cache(True,False)
            cache.swa_cache=matrix(i+100,8,H).unsqueeze(1)
            caches[i]=cache
            layers.append(layer)
        net.layers=nn.ModuleList(layers)
        md=f.metadata(False,False,True,n=N)
        md.positions=torch.tensor([2,3,5,6])
        md.dflash_newx_slot_mapping_store=torch.tensor([2,3,4,5])
        md.dflash_kv_index=torch.tensor([[0,2,-1],[0,2,3],[1,4,-1],[1,4,5]],dtype=torch.int32)
        md.gate_force_random=md.gate_force_random_cp=None
        md.valid_token_mask=torch.ones(N,dtype=torch.bool)
        md.images_seq_mask=torch.tensor([False,True,True,False])
        yield NS(api=api,ref=ref,net=net,md=md,gold=torch.tensor([2,4],dtype=torch.int32),
                 weights=weights,caches=caches,expert=moe,fixture=f,mode=mode)


def oracle(f):
    net,md,moe=f.net,f.md,f.expert
    ids=torch.tensor([int(f.gold[0]),6,int(f.gold[1]),6])
    x=net.embed_tokens.weight.detach()[ids]
    initial=x.clone()
    lazy=None
    states=[]
    expected_caches={}
    for layer,w in zip(net.layers,f.weights):
        x,lazy=oracle_norm(f.ref,layer,x,lazy,"attn")
        x,expected_cache=oracle_attn(x,f.caches[layer.layer_idx].swa_cache,md,layer.self_attn,w)
        expected_caches[layer.layer_idx]=expected_cache
        x,lazy=oracle_norm(f.ref,layer,x,lazy,"ffn")
        x,experts,_=moe.expected(x,md)
        states.append((x.clone(),experts.tolist()))
    if f.mode == "plain":
        final=x+lazy
    else:
        # Independent reduction across four residual streams, including a non-symmetric mix.
        residual,mult,comb,mix=lazy
        r=torch.stack([sum(comb[:,i,j,None]*residual[:,i].float() for i in range(4))
                       +mult[:,j]*x.float() for j in range(4)],1).to(DT)
        if f.mode=="head":
            head=net.hc_head
            flat=r.flatten(1).float()
            normed=flat*torch.rsqrt(flat.square().mean(1,keepdim=True)+head.hc_head_norm_eps)
            mix=((normed @ head.hc_head_fn.T)*head.hc_head_scale+head.hc_head).sigmoid().unsqueeze(2)+head.hc_pre_eps
        final=(r.float()*mix).sum(1).to(DT)
    return initial,final,expected_caches,states


def case(f):
    net=f.net
    for raw in ([],[5],[4,2],[-1,7]):
        golden=torch.tensor(raw,dtype=torch.int64)
        idx = torch.tensor([v for g in raw for v in (g,6)],dtype=torch.long)
        expected=torch.stack([net.embed_tokens.weight[g] if 0<=g<7 else torch.zeros(H,dtype=DT)
                              for g in idx.tolist()]) if len(idx) else torch.empty(0,H,dtype=DT)
        exact(net._embed_draft_init_tokens(golden),expected)
    initial,final,cache,stages=oracle(f)
    exact(net._embed_draft_init_tokens(f.gold),initial)
    actual_stages=[]
    with ExitStack() as s:
        for layer in net.layers:
            def hook(_, args, out):
                actual_stages.append((out.detach().clone(),f.expert.gate_result[0].tolist()))
            s.callback(layer.mlp.register_forward_hook(hook).remove)
        got=net.forward_drafts(f.gold,f.md,f.caches)
    assert len(actual_stages)==len(stages)==2
    for actual,expected in zip(actual_stages,stages):
        exact(actual[0],expected[0])
        assert actual[1]==expected[1]
    for idx,c in cache.items():
        exact(f.caches[idx].swa_cache,c)
    exact(got,final)
    values={"hidden":data(got),"layers":[{"moe_output":data(x),"expert_ids":ids} for x,ids in actual_stages],
            "swa_slots":{str(i):data(f.caches[i].swa_cache[:,0]) for i in cache},
            "confidence":confidence(f.api,f.ref,got)}
    return values


@torch.inference_mode()
def run(api):
    cases={}
    for mode in ("plain","shifted","head"):
        with setup(api,mode) as f:
            cases[mode]=case(f)
            if mode=="plain":
                cases["confidence_clamp"]=confidence(api,f.ref)
                f.gold[0]=5
                changed=case(f)
                assert cases[mode]["hidden"][:2]!=changed["hidden"][:2]
                assert cases[mode]["hidden"][2:]==changed["hidden"][2:]
                assert cases[mode]["confidence"]!=changed["confidence"]
                cases["changed_golden"]=changed
    assert len({str(cases[k]["hidden"]) for k in ("plain","shifted","head")})==3
    baseline = joint(api)
    cases["forward_to_next_target"] = baseline
    changed = joint(api, first_golden=5)
    assert baseline["drafts"][0] != changed["drafts"][0]
    assert baseline["drafts"][1] == changed["drafts"][1]
    assert baseline["accepted_per_request"][0] != changed["accepted_per_request"][0]
    assert baseline["final"][0] != changed["final"][0]
    assert baseline["accepted_per_request"][1] == changed["accepted_per_request"][1]
    assert baseline["final"][1] == changed["final"][1]
    cases["changed_golden_to_next_target"] = changed
    return cases


@torch.inference_mode()
def joint(api, *, first_golden=2):
    """两层真实隐藏 → LM/置信头 → 草稿池 → 下一轮真实 target.sample 的接受与累计置信。"""
    target=api._target
    i32=lambda v:torch.tensor(v,dtype=torch.int32)
    with ExitStack() as s:
        # Prepare the proposal pool before the narrower attn/MLP import contexts.
        sampler, _, _, _ = rounds.direct_fixture(api, s)
        component_context=s.enter_context(ExitStack())
        f=component_context.enter_context(setup(api,"shifted"))
        f.gold[0] = first_golden
        oracle_hidden=oracle(f)[1]
        actual_hidden=f.net.forward_drafts(f.gold,f.md,f.caches)
        exact(actual_hidden,oracle_hidden)
        sampler.post_norm=f.ref.RMSNorm(H,.03125,weight=torch.tensor([.25,1.5,.75,1.],dtype=DT))
        sampler.lm_head.weight=matrix(308,16,H)
        w=torch.tensor([[.25,-.125,.625,-.375]],dtype=DT)
        with patch.object(api,"envs",NS(DEEPINFER_DFLASH_CONFIDENCE_HEAD_TEMPERATURE=(.65,1.45))):
            sampler.confidence_head=api.ConfidenceHead(H,0,2,nn.Parameter(w,requires_grad=False))
        slots=[3,1]
        inp=rounds.decode(api,f.gold.tolist(),slots,[1,2],[False,True],start=10)
        output=sampler.allocate_output(2)
        host=output.allocate_cpu_buffers()
        out=sampler.sample_drafts(actual_hidden,inp.driver,out=output,host_out=host)
        v=rms(oracle_hidden,sampler.post_norm.weight,.03125)
        expected=(v.float()@sampler.lm_head.weight.float().T).argmax(-1).view(2,2)
        rates=torch.empty((2,2))
        for r in range(2):
            for d,temp in enumerate((.65,1.45)):
                z=sum(float(a)*float(b) for a,b in zip(oracle_hidden[2*r+d],w[0]))
                rates[r,d]=1./(1.+math.exp(-z/temp))
        assert out is output and out.token_ids.tolist()==host.token_ids.tolist()==expected.tolist()
        masked=rates.clone()
        masked[1].zero_()
        torch.testing.assert_close(host.confidence_rates,masked,rtol=1e-6,atol=1e-7)
        torch.testing.assert_close(out.confidence_rates,masked,rtol=1e-6,atol=1e-7)
        pool=sampler.mtp_info_pool
        for r,slot in enumerate(slots):
            sl=slice(slot*2,slot*2+2)
            assert pool.token_ids[sl].tolist()==expected[r].tolist()
            torch.testing.assert_close(pool.confidence[sl],rates[r],rtol=1e-6,atol=1e-7)
            expected_lp=torch.full((2,16),-torch.inf)
            expected_lp.scatter_(1,expected[r,None].T.long(),0.)
            exact(pool.logprobs[sl],expected_lp)
        component_context.close()
        si=api._sampling_inputs
        k=si.SamplingKernelInputs(logits=si.LogitsTransformInputs(temperatures=torch.ones(6),
            top_ps=torch.ones(6),top_ks=i32([1]*6)),seq_seeds=torch.arange(101,107).to(torch.uint64),
            sample_positions=i32([2,3,4,9,10,11]))
        args=si.TargetSamplingInputs(kernel=k,first_token_positions=i32([0,3]),seqlens_q=i32([3,3]),
            golden_output=i32([-1]*6),nextn_tokens=2,mtp_info_read_rows=i32([6,7,0,2,3,0]),
            stop_token_ids=i32([[-1,-1],[-1,-1]]),row_to_req=i32([0,0,0,1,1,1]),
            is_verify=torch.tensor([True,True,False,True,True,False]))
        next_model=blank(target.TargetSampling)
        next_model.force_topk,next_model.max_top_logprobs,next_model.need_sum_smaller_probs=0,0,False
        buf=target.TargetSamplingOutput.allocate(2,6,num_steps=2,topk=None,has_sum_smaller_probs=False,
                has_confidence=True,has_draft_logprobs=False,device="cpu")
        # Keep the target distribution fixed when the draft-side golden token changes.
        # Every target row has one possible token, so a mismatch rejects the draft immediately.
        candidates = [[12, 13, 9], [2, 14, 6]]
        scores = torch.full((6,16),-32.)
        scores.scatter_(1, i32(candidates).long().reshape(-1, 1), 32.)
        moved=target.Movable(scores)
        again=next_model.sample(moved,args,pool,out_buffer=buf)
        assert again is buf and not moved
        offsets, final, verified = [], [], []
        for draft, targets in zip(expected.tolist(), candidates, strict=True):
            offset = next((i for i, token in enumerate(draft) if token != targets[i]), len(draft))
            offsets.append(offset)
            final.append(targets[offset])
            verified.extend(draft[:offset] + [-1] * (len(targets)-offset))
        assert again.last_valid_offset.tolist() == offsets
        assert again.sampled_token_ids_gpu.tolist() == final
        assert again.verified.token_ids.tolist() == verified
        mean_rates=torch.stack((rates[:,0].mean(),rates.prod(-1).mean()))
        torch.testing.assert_close(again.predicted_accept_rates,mean_rates,rtol=1e-6,atol=1e-7)
        return {"golden":f.gold.tolist(), "slots":slots, "target_top1":candidates,
                "pool_drafts":[pool.token_ids[slot*2:slot*2+2].tolist() for slot in slots],
                "drafts":out.token_ids.tolist(),"host_confidence":host.confidence_rates.tolist(),
                "pool_confidence":torch.stack([pool.confidence[s*2:s*2+2] for s in slots]).tolist(),
                "accepted_per_request":again.last_valid_offset.tolist(),"final":again.sampled_token_ids_gpu.tolist(),
                "next_predicted_accept_rates":again.predicted_accept_rates.tolist()}
