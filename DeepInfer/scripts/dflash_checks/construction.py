"""Run DFlash from its real constructor through main-cache writes on fixed CPU weights."""
from __future__ import annotations

import ast
import hashlib
import gc
import math
import importlib
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
from types import SimpleNamespace as NS
from typing import NamedTuple
from unittest.mock import patch

import torch
from torch import nn


BASE = "deepinfer/model_executor/"
L = BASE + "layers/"
V = BASE + "models/v4_modules/"
T = L + "tilelang_ops/"
BF = torch.bfloat16


def definitions(root, group, env):
    """Load just the named sealed definitions, with accelerator leaf imports supplied separately."""
    for file, names in group.items():
        tree = ast.parse((root / file).read_text())
        selected = [node for node in tree.body if getattr(node, "name", None) in names]
        assert {node.name for node in selected} == set(names)
        code = ast.Module(body=[ast.parse("from __future__ import annotations").body[0], *selected],type_ignores=[])
        exec(compile(code, str(root / file), "exec"), env)


def rms_cpu(x, weight, eps, *, out=None, out_scale=1., **kwargs):
    y = (x.float() * (x.float().square().mean(-1, keepdim=True) + eps).rsqrt() * weight.float() * out_scale).to(x.dtype)
    if out is not None:
        out.copy_(y)
        y = out
    return y, None, None


def bf16_nt(x, w, out, acc=None):
    product = x.float() @ w.float().T
    out.copy_(product if acc is None else product + acc.float())


def rotary_cpu(x, *, cos_sin_cache, positions, interleaved, conjugate):
    assert interleaved and not conjugate and x.shape[-1] == 2
    cs = cos_sin_cache.index_select(0,positions.long())[:, None]
    y = x.float()
    x.copy_(torch.stack([y[...,0]*cs[...,0]-y[...,1]*cs[...,1],
                         y[...,1]*cs[...,0]+y[...,0]*cs[...,1]], dim=-1))


def cast_cpu(x, fmt, group, **kwargs):
    assert fmt == "e4m3" and group == 32 and kwargs["round_sf"] and kwargs["use_packed_ue8m0"]
    parts = x.float().reshape(len(x), -1, group)
    exponents = torch.log2(parts.abs().amax(-1).clamp_min(1e-4) / 448).ceil()
    encoded = (parts / torch.exp2(exponents).unsqueeze(-1)).to(torch.float8_e4m3fn)
    return encoded.reshape_as(x), (exponents+127).to(torch.uint8).view(torch.int32)


class Mirror:
    """The second shard is -local. Wait must run inside the enclosing CP session."""
    def __init__(self):
        self.active = False
        self.waited = 0

    @contextmanager
    def cp_session(self, enabled=False):
        assert not self.active
        self.active = enabled
        try:
            yield
        finally:
            self.active = False

    def get_inplace_tensor(self, shape, dtype):
        assert self.active
        return torch.empty(shape, dtype=dtype)

    def all_gather(self, x):
        assert self.active
        def wait():
            assert self.active
            self.waited += 1
            return torch.cat([x,-x],0)
        return wait


class Block(nn.Module):
    pass


class AttnParameters(nn.Module):
    pass


class MoeMarker(nn.Module):
    def __init__(self, experts, layer_idx, cfg):
        super().__init__()
        self.layer_idx = layer_idx


def prepare(api, st):
    root = api._sealed_root
    attr = api.AttrDict
    def dependency(short):
        return importlib.import_module("deepinfer.model_executor."+short)
    linear=dependency("layers.linear")
    norm=dependency("layers.layernorm")
    containernorm=dependency("models.v4_modules.norm")
    heads=dependency("models.v4_modules.heads")
    util=dependency("models.v4_modules.utils")
    st.enter_context(patch.object(linear,"bf16_gemm_nt",bf16_nt))
    st.enter_context(patch.object(norm,"norm_forward",rms_cpu))
    rot = torch.tensor([[1.,0.],[0.,1.],[-1.,0.],[0.,-1.]] * 8)
    mirror = Mirror()
    env = dict(__name__="__main__", torch=torch, nn=nn, math=math, dataclass=dataclass, NamedTuple=NamedTuple,
               AttrDict=attr, envs=api.envs, EngineType=api.EngineType,
               norm_forward=rms_cpu, bf16_gemm_nt=bf16_nt, _OUTPUT_ALIGNMENT_BYTES=32,
               PLATFORM=NS(is_npu=False,fp8_sf_type=torch.int32), _get_kv_stream=lambda device:None,
               get_fp8_cast_params=lambda: {}, convert_rope=lambda *args:NS(cos_sin_cache=rot,is_neox_style=False),
               MoeDecoderBlockHC=Block, DeepseekMoE=MoeMarker, LoraRopeCompressFlashMHAAutoRecomp=AttnParameters,
               init_v41f_qkv_lora=lambda *args:None, DeepseekDecoderLayerIdx={}, DeepseekDecoderLayerType={},
               gather=lambda x, ids:x.index_select(0,ids.long()), quant=NS(norm_forward=rms_cpu,per_token_cast=cast_cpu),
               userbuffer=NS(cp_session=mirror.cp_session,cp=mirror), apply_rotary=rotary_cpu)
    env.update(ReplicatedLinear=api.ReplicatedLinear, RMSNorm=norm.RMSNorm, VocabParallelEmbedding=api.VocabParallelEmbedding,
               DropoutAddRMSNorm=containernorm.DropoutAddRMSNorm, convert_rmsnorm=util.convert_rmsnorm, merge_linear_weights=util.merge_linear_weights)
    definitions(root,{
        V+"mla_attn.py":["runtime_attn_sink"], BASE+"model_metadata_utils.py":["derive_main_kv_cache_num_per_channels"],
        V+"attn.py":["V4AttentionBase","DFlashAttention"],
        T+"cache_common.py":["KVCacheFormat","KVCacheTensors","get_kv_cache_format","resolve_kv_cache_layout","alloc_kv_cache","split_kv_cache","ref_cast_from_bf16"],
        T+"store_kv_cache.py":["_flatten_kv","_slot_scatter","_masked_cache_store","store_kv_cache_ref"],
        T+"fused_transform.py":["NormArgs","RopeArgs","CastArgs","KVCacheOutArgs","_resolve_cache_layout","_validate_cache_cast","fused_norm_rope_cast_store_kvcache_ref"],
    },env)
    # The table kept by the cache-format classifier is usually initialized on import.
    layout = env["KVCacheFormat"]("e4m3",512,32,True,"ue8m0","V41, main/swa kv.",True)
    env.update(SUPPORTED_KV_CACHE_FORMATS=[layout],_BYTE_KV_CACHE_FORMATS={528:[layout]},layout=layout,
               fused_norm_rope_cast_store_kvcache=env["fused_norm_rope_cast_store_kvcache_ref"])
    # CPU PyTorch does not implement all float8 indexing. Index the very same bytes.
    masked = env["_masked_cache_store"]
    def store(cache,slots,values,size):
        if cache.dtype == torch.float8_e4m3fn:
            cache, values = cache.view(torch.uint8), values.view(torch.uint8)
        return masked(cache,slots,values,size)
    env["_masked_cache_store"] = store
    # Decoder and attention initialization are real up to the unexercised O projection,
    # expert kernels, rotary table factory, and device stream/cache handle.
    st.enter_context(patch.object(torch.cuda,"current_device",lambda:0))
    st.enter_context(patch.object(env["V4AttentionBase"],"_init_wv_o_proj",lambda *args:None))
    st.enter_context(patch.multiple(api._decoder, DFlashAttention=env["DFlashAttention"], MoeDecoderBlockHC=Block, DeepseekMoE=MoeMarker))
    st.enter_context(patch.object(api,"DeepseekMoE",MoeMarker))
    hf_env=vars(heads)
    return env,hf_env,mirror


def config(api, env, *, prompt=False, rank=2, hc=False, shifted=False):
    return env["AttrDict"](
        num_hidden_layers=2,n_prefill_layer=2,num_nextn_predict_layers=2,hidden_size=8,head_dim=512,
        max_num_seqs=3,runtime_max_model_len=api.DRAFT_POS_HASH_MUL,vocab_size=16,qk_rope_head_dim=2,
        q_lora_rank=128,num_attention_heads=1,o_groups=1,o_lora_rank=1,kv_lora_norm_out_scale=1,
        v_scaling_factor=1,window_size=(5,0),engine_type=api.EngineType.PROMPT if prompt else api.EngineType.COMPLETION,
        hc_enabled=hc,hc_shifted=shifted,hc_mult=2,hc_eps=.05,hc_rms_after_fn=False,hc_norm_group_size=8,
        hc_pre_init_value=.125,rms_norm_eps=.125,is_exp_norm=False,fp8_mlp=False,use_rope=True,attention_dropout=0.,
        dflash_cfg=dict(dspark_noise_token_id=7,sliding_window=5,dspark_target_layer_ids=[1,0],
                        dspark_markov_rank=rank,dspark_block_size=3))


def parameter(x):
    return nn.Parameter(x,requires_grad=False)


def pattern(rows, cols, i):
    a=torch.arange(rows)[:,None]
    b=torch.arange(cols)[None,:]
    return (((i+1)*a+(i+2)*b+a.div(17,rounding_mode="floor"))%13-6).to(BF)/8


def fixed_heads(env, hf, cfg, *, fp8=False):
    norm = env["DropoutAddRMSNorm"]
    heads=[]
    for i in range(2):
        block=Block()
        block.cfg=env["AttrDict"](moe={"routes":1})
        block.experts=nn.Identity()
        block.norm1=norm(8)
        block.norm2=norm(8)
        a=block.self_attn=AttnParameters()
        a.Wkv=nn.Module()
        a.Wkv.A=nn.Module()
        a.Wkv.norm=norm(512,eps=.25)
        a.Wkv.norm.weight=parameter(torch.linspace(.5,1.5,512))
        a.Wq=nn.Module()
        a.Wq.A=nn.Module()
        a.Wq.B=nn.Module()
        for j,(obj,rows,cols) in enumerate(((a.Wkv.A,512,8),(a.Wq.A,128,8),(a.Wq.B,512,128))):
            value=pattern(rows,cols,i+j+1)
            obj.weight=parameter(value.to(torch.float8_e4m3fn) if fp8 and j!=2 else value)
            if obj.weight.element_size()==1:
                obj.weight.sf=torch.full((rows//32,1),i*10+j+1,dtype=torch.int32)
        a.Wq.norm=norm(128)
        a.attn_sink_params=parameter(torch.ones(1))
        a.use_qnorm=False
        a.rotary_emb=nn.Identity()
        # The supported HF constructor requires a positive Markov rank on the final head.
        hf_cfg=cfg if cfg.dflash_cfg.dspark_markov_rank else cfg + {"dflash_cfg":{"dspark_markov_rank":2}}
        m=hf["DFlashNextPredictHeadHC"](hf_cfg,3+i,block,markov_rank=hf_cfg.dflash_cfg.dspark_markov_rank,
                                        target_layer_count=2,is_last_shift=i==1)
        if i==0:
            m.projection.weight=parameter(pattern(8,16,3))
            m.project_norm.weight=parameter(torch.arange(1,9,dtype=BF)/4)
        else:
            rank=cfg.dflash_cfg.dspark_markov_rank
            m.confidence_head.proj.weight=parameter(torch.arange(8+rank).float().unsqueeze(0)/7)
            m.shared_head.markov_w1.weight=parameter(pattern(16,rank or 2,5))
            m.shared_head.markov_w2.weight=parameter(pattern(16,rank or 2,6))
            if not cfg.hc_shifted:
                m.hc_head_layer_fn.data.fill_(.125)
                m.hc_head_layer_scale.data.fill_(.5)
        heads.append(m)
    return heads


def model_args(env,hf,cfg,*,fp8=False):
    heads=fixed_heads(env,hf,cfg,fp8=fp8)
    m=nn.Module()
    m.module=nn.Module()
    m.module.module=nn.Sequential(*[nn.Identity() for _ in range(4)],*heads)
    embed=env["VocabParallelEmbedding"](16,8,weight=parameter(pattern(16,8,1)))
    lm=nn.Linear(8,16,bias=False)
    lm.weight=parameter(pattern(16,8,2))
    return heads,(m,cfg,embed,lm)


def same_bytes(a,b):
    assert a.dtype==b.dtype and a.shape==b.shape
    assert torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))


def signature(x):
    return hashlib.sha256(x.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def expect_error(call, kind, needle=""):
    try:
        call()
    except kind as exc:
        assert needle in str(exc), (needle, str(exc))
        return [type(exc).__name__,str(exc)]
    raise AssertionError(f"expected {kind.__name__}")


def initialize_pool(api, model):
    # The argument is supplied by the worker and may differ from cfg.max_num_seqs.
    pools=[]
    observations=[]
    with api._cpu_storage():
        for capacity in (4,1):
            assert model.init_mtp_info_pool(capacity) is None
            pool=model.mtp_info_pool
            assert isinstance(pool,api.MTPInfoPool)
            assert dict(model.named_children())["mtp_info_pool"] is pool
            assert pool.nextn==pool.slot_width==model.max_MTP_value==3
            assert pool.vocab_size==16 and pool.pad_token_id==15
            assert pool.force_topk==model.force_topk and pool.has_confidence is True
            width=pool.force_topk or 16
            rows=(capacity+1)*3
            expected_names={"token_ids","logprobs","confidence"}
            assert pool.token_ids.shape==(rows,) and pool.token_ids.dtype==torch.int32
            assert pool.token_ids.tolist()==[15]*rows
            assert pool.confidence.shape==(rows,) and pool.confidence.dtype==torch.float32
            assert pool.confidence.tolist()==[1.]*rows
            assert pool.logprobs.shape==(rows,width) and pool.logprobs.dtype==torch.float32
            expected=torch.full((3,width),float("-inf"))
            expected[:,0 if model.force_topk else 15]=0
            assert torch.equal(pool.logprobs[:3],expected)
            if model.force_topk:
                expected_names.add("logprobs_index")
                assert pool.logprobs_index.shape==(rows,width) and pool.logprobs_index.dtype==torch.int32
                assert pool.logprobs_index[:3].tolist()==[[15,*range(1,width)]]*3
            else:
                assert pool.logprobs_index is None
            assert set(dict(pool.named_buffers()))==expected_names
            assert not pool.state_dict()
            observations.append({"capacity":capacity,"rows":rows,"width":width,"buffers":sorted(expected_names)})
            if not pools:
                pool.token_ids[0]=2
                pool.logprobs[0,0]=.125
                pool.confidence[0]=.5
                if model.force_topk:
                    pool.logprobs_index[0,0]=7
            pools.append(pool)
    old,new=pools
    assert old is not new and all(dict(old.named_buffers())[k].data_ptr()!=v.data_ptr() for k,v in new.named_buffers())
    assert old.token_ids[0].item()==2 and old.logprobs[0,0].item()==.125 and old.confidence[0].item()==.5
    if model.force_topk:
        assert old.logprobs_index[0,0].item()==7
    return observations


def weights(api, env, hf, cfg, *, fp8=False, missing_conf=False):
    heads,args=model_args(env,hf,cfg,fp8=fp8)
    raw=[h.block.self_attn.Wkv.A.weight for h in heads]
    saved=[w.detach().clone() for w in raw]
    scales=[w.sf.clone() for w in raw] if fp8 else []
    if missing_conf:
        del heads[-1].confidence_head
    model=api.DFlash(*args)
    prompt=cfg.engine_type==api.EngineType.PROMPT
    assert model.lm_head is args[-1] and model.embed_tokens is args[-2]
    assert model.max_num_seqs==3 and model.output_gpu is model.output_cpu is model.mtp_info_pool is model.decode_graph_runner is None
    assert model.MTP_num_layers==2 and model.dflash_block_size==3 and model.target_layer_ids==[1,0] and model.num_target_feature_layers==2
    assert model.logprobs_dim==(model.force_topk or 16) and model.window_size==5 and model.noise_token_id==7
    assert model.enable_confidence and [x.layer_idx for x in model.layers]==[2,3]
    assert model.moe_layer_list()==([] if prompt else list(model.layers))
    combined=model.main_kv_proj.weight
    same_bytes(combined,torch.cat(saved))
    if fp8:
        same_bytes(combined.sf,torch.cat(scales))
    for i,w in enumerate(raw):
        # prepare the main and draft projections before releasing the original unmerged tensor.
        if prompt:
            assert w.untyped_storage().nbytes()>0 and w.data_ptr()!=combined.data_ptr()
            w.view(torch.uint8).zero_()
            if fp8: w.sf.zero_()
        else:
            assert w.untyped_storage().nbytes()==0
            if fp8: assert w.sf.untyped_storage().nbytes()==0
            draft=model.layers[i].self_attn.q_a_kv_proj.weight
            same_bytes(draft[128:],saved[i])
            assert draft.untyped_storage().data_ptr()!=combined.untyped_storage().data_ptr()
            draft.view(torch.uint8).zero_()
            if fp8:
                same_bytes(draft.sf[4:],scales[i])
                draft.sf.zero_()
    same_bytes(combined,torch.cat(saved))
    if fp8: same_bytes(combined.sf,torch.cat(scales))
    assert model.projection.weight.data_ptr()==heads[0].projection.weight.data_ptr()
    assert model.projection_norm.weight.data_ptr()==heads[0].project_norm.weight.data_ptr()
    if prompt:
        assert not any(hasattr(model,k) for k in ("post_norm","markov_w1","markov_w2","hc_head","confidence_head"))
    else:
        assert model.post_norm.weight.data_ptr()==heads[-1].shared_head.norm.weight.data_ptr()
        assert model.enable_markov == (cfg.dflash_cfg.dspark_markov_rank>0)
        assert (model.hc_head is not None) == (cfg.hc_enabled and not cfg.hc_shifted)
        assert model.confidence_head.proj.weight.dtype==BF
        assert model.confidence_head.proj.weight.data_ptr()!=heads[-1].confidence_head.proj.weight.data_ptr()
        same_bytes(model.confidence_head.proj.weight,heads[-1].confidence_head.proj.weight.to(BF))
        if model.enable_markov:
            assert model.markov_w1.weight.data_ptr()==heads[-1].shared_head.markov_w1.weight.data_ptr()
            assert model.markov_w2.use_fp32_output and model.markov_w2.weight.data_ptr()==heads[-1].shared_head.markov_w2.weight.data_ptr()
        if model.hc_head is not None:
            assert model.hc_head.hc_head.data_ptr()==heads[-1].hc_head_layer.data_ptr()
    pool_initializations=[] if prompt else initialize_pool(api,model)
    # load_state_dict copies into each registered weight. Check snapshot/shared ownership past that update.
    state=model.state_dict()
    assert state["main_kv_proj.weight"].data_ptr()==combined.data_ptr()
    assert all(not k.endswith(".sf") for k in state)
    before=combined.clone()
    model.load_state_dict({"main_kv_proj.weight":(-combined.float()).to(combined.dtype),
                           "projection.weight":model.projection.weight+1},strict=False)
    same_bytes(combined,(-before.float()).to(before.dtype))
    same_bytes(heads[0].projection.weight,pattern(8,16,3)+1)
    assert all(not w.untyped_storage().nbytes() or w.view(torch.uint8).count_nonzero().item()==0 for w in raw)
    if fp8:
        same_bytes(combined.sf,torch.cat(scales))
    report=dict(main_sha256=signature(combined), prefill=prompt, markov=model.enable_markov,
                temperatures=list(model.confidence_head.temperature) if not prompt else None,
                discarded_source_storages=[w.untyped_storage().nbytes()==0 for w in raw],pool_initializations=pool_initializations,
                registered_parameters=sorted(state.keys()), fp8_scale_in_state_dict=any(k.endswith(".sf") for k in state))


    # Keep only the returned state dict. Each tensor must keep its physical storage alive.
    del combined, model, args, heads, raw
    gc.collect()
    assert signature(state["main_kv_proj.weight"])==report["main_sha256"]
    same_bytes(state["projection.weight"],pattern(8,16,3)+1)
    return report


def clone_checks(api):
    out={}
    for dtype in (BF,torch.float8_e4m3fn):
        original=parameter(pattern(4,8,2).to(dtype))
        original.sf=torch.tensor([[1],[2],[3],[4]],dtype=torch.int32)
        original.unrelated_attribute=11
        expected=original.detach().clone()
        cloned=api._clone_linear_weight(original)
        same_bytes(cloned,expected)
        assert cloned.data_ptr()!=original.data_ptr() and not hasattr(cloned,"unrelated_attribute")
        if dtype==BF:
            assert not hasattr(cloned,"sf")
        else:
            assert cloned.sf.data_ptr()!=original.sf.data_ptr()
            original.sf.fill_(-1)
            assert cloned.sf.flatten().tolist()==[1,2,3,4]
        original.view(torch.uint8).zero_()
        same_bytes(cloned,expected)
        out[str(dtype)]={"clone_sha256":signature(cloned),"side_scale":hasattr(cloned,"sf"),
                         "requires_grad":cloned.requires_grad}
    weight=parameter(pattern(4,8,3).to(torch.float8_e4m3fn))
    out["missing-fp8-scale"]=expect_error(lambda:api._clone_linear_weight(weight),AttributeError,"sf")
    return out


def cache_expected(x, i, weights, cfg, mirror, reverse, positions, slots, before):
    # Independent dense GEMM, RMS normalizations and scalar RoPE. Pack 512 E4M3
    # bytes followed by the sixteen exponent bytes, using the actual physical cache layout.
    y=(x.float() @ weights[0].float().T).to(BF).float()
    y=(y / (y.square().mean(-1,keepdim=True)+cfg.rms_norm_eps).sqrt() * weights[1].float()).to(BF)
    k=(y.float() @ weights[2+i].float().T).to(BF).float()
    k=(k / (k.square().mean(-1,keepdim=True)+.25).sqrt() * torch.linspace(.5,1.5,512)).to(BF)
    if mirror:
        k=torch.cat([k,-k])[reverse.long()]
    out=before.clone()
    for row, position, slot in zip(k,positions,slots,strict=True):
        if slot<0:
            continue
        values=row.float().clone()
        a,b=values[-2:].tolist()
        values[-2:]=torch.tensor([(a,b),(-b,a),(-a,-b),(b,-a)][int(position)%4])
        packed=[]
        scales=[]
        for group in values.split(32):
            exponent=math.ceil(math.log2(max(1e-4,max(abs(float(v)) for v in group))/448))
            packed.append((group / (2.**exponent)).to(torch.float8_e4m3fn).view(torch.uint8))
            scales.append(exponent+127)
        block,offset=divmod(int(slot),4)
        out[block,offset,0]=torch.cat([*packed,torch.tensor(scales,dtype=torch.uint8)])
    return out


def cache_paths(api,env,hf,mirror):
    cfg=config(api,env,prompt=True)
    heads,args=model_args(env,hf,cfg)
    original=[h.block.self_attn.Wkv.A.weight.clone() for h in heads]
    weights=[heads[0].projection.weight.detach().clone(),heads[0].project_norm.weight.detach().clone(),*original]
    model=api.DFlash(*args)
    caches={i:NS(swa_cache=env["alloc_kv_cache"](env["layout"],2,4,device="cpu").fill_(239)) for i in [2,3]}
    result={}
    # Both independently mapped layers first write, then overwrite a subset of the same slots.
    for name, mirrored, slots, positions, reverse in [
        ("plain",False,[5,-1,2],[3,0,2],None),("mirror",True,[0,7,-1,2],[1,0,2,3],[2,0,3,1])]:
        x=pattern(2 if mirrored else 3,16,9 if mirrored else 6)
        pos=torch.tensor(positions,dtype=torch.int32)
        mapping=torch.tensor(slots,dtype=torch.int32)
        rev=None if reverse is None else torch.tensor(reverse,dtype=torch.int32)
        meta=NS(mirror_cp_reverse_index=rev,slot_mapping_store_swa=mapping,cp_mirror_len=len(x),
                positions=pos if not mirrored else None, positions_cp=pos if mirrored else None)
        before=[c.swa_cache.clone() for c in caches.values()]
        ret=model.update_main_cache(x,meta,caches)
        assert ret is None
        for i,c in enumerate(caches.values()):
            expected=cache_expected(x,i,weights,cfg,mirrored,rev,pos,mapping,before[i])
            same_bytes(c.swa_cache,expected)
        assert mirror.waited==(2 if mirrored else 0)
        result[name]={"slots":slots,"positions":positions,"reverse":reverse,
                      "sha256_per_layer":[signature(c.swa_cache) for c in caches.values()]}
        invalid=x[:1]
        result[name]["invalid_rows"]=expect_error(lambda:model.update_main_cache(invalid,meta,caches),AssertionError)
    assert result["plain"]["sha256_per_layer"]!=result["mirror"]["sha256_per_layer"]
    return result


def run(api):
    result={}
    with ExitStack() as st:
        st.enter_context(torch.no_grad())
        st.enter_context(torch.random.fork_rng(devices=[]))
        torch.manual_seed(307)
        st.enter_context(patch.multiple(api.envs, create=True, DEEPINFER_USE_NEXTN_DECODE=3,DEEPINFER_SAMPLER_FORCE_TOPK=0,
                                       DEEPINFER_DFLASH_CONFIDENCE_HEAD_TEMPERATURE=.75,DEEPINFER_BATCH_INVARIANT=True))
        env,hf,mirror=prepare(api,st)
        for name,options in (("completion-markov-HC",dict(hc=True)),("completion-HC-shifted",dict(hc=True,shifted=True)),
                             ("completion-zero-markov",dict(rank=0)),("prefill-without-confidence",dict(prompt=True)),
                             ("FP8-prefill",dict(prompt=True)),("FP8-completion",{})):
            cfg=config(api,env,**options)
            with patch.multiple(api.envs,DEEPINFER_SAMPLER_FORCE_TOPK=5 if "FP8" in name else 0,
                                DEEPINFER_DFLASH_CONFIDENCE_HEAD_TEMPERATURE=(-1.,.5,2.) if "shifted" in name else .75):
                item=weights(api,env,hf,cfg,fp8="FP8" in name,missing_conf=cfg.engine_type==api.EngineType.PROMPT)
                if item["temperatures"] is not None:
                    assert item["temperatures"]==([api.SAMPLING_EPS,.5,2.] if "shifted" in name else [.75]*3)
                result[name]=item
        result["clone"]=clone_checks(api)
        result["main-cache"]=cache_paths(api,env,hf,mirror)
        errors={}
        for case,exc,msg in [("no-heads",IndexError,"模型没有 MTP"),("other-head",NotImplementedError,"Only DFlash"),
                             ("rng-bound",ValueError,"runtime_max_model_len"),("count",AssertionError,"nextn_predict=1"),
                             ("window",AssertionError,""),("missing-confidence",AttributeError,"confidence_head")]:
            cfg=config(api,env)
            heads,args=model_args(env,hf,cfg)
            if case=="no-heads":
                args[0].module.module=args[0].module.module[:4]
            elif case=="other-head":
                args[0].module.module[-1]=nn.Identity()
            elif case=="rng-bound":
                cfg.runtime_max_model_len+=1
            elif case=="count":
                cfg.num_nextn_predict_layers=1
            elif case=="window":
                cfg.window_size=(4,0)
            else:
                del heads[-1].confidence_head
            errors[case]={"error":expect_error(lambda:api.DFlash(*args),exc,msg),
                          "discarded_source_kv":[h.block.self_attn.Wkv.A.weight.untyped_storage().nbytes()==0 for h in heads]}
            assert errors[case]["discarded_source_kv"]==[case in ("window","missing-confidence")]*2
        result["rejections"]=errors
    return result
