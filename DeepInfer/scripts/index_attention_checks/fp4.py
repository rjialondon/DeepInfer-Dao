"""Check packed FP4 bytes at the public MQA quantization, store and load entry points."""
from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
from types import SimpleNamespace as NS
from typing import NamedTuple, cast
from unittest.mock import patch

import torch

from .loader import definitions
from . import numerics

OPS=Path("deepinfer/model_executor/layers/tilelang_ops")
MATH="vendor/DeepGEMM/deep_gemm/utils/math.py"
COMPRESS="deepinfer/model_executor/models/v4_modules/compress.py"
FILES=[MATH,COMPRESS,*[str(OPS/name) for name in ("fused_transform.py","cache_common.py","load_paged_kv_cache.py","store_kv_cache.py")]]


def digest(t):
    return hashlib.sha256(bytes(t.contiguous().view(torch.uint8).flatten().tolist())).hexdigest()


def rotate(x,*,cos_sin_cache,positions,interleaved,conjugate):
    cos,sin=cos_sin_cache[positions].unsqueeze(1).chunk(2,-1)
    if conjugate:
        sin=-sin
    pair=x.float()
    a,b=(pair[...,0::2],pair[...,1::2]) if interleaved else pair.chunk(2,-1)
    u,v=a*cos-b*sin,b*cos+a*sin
    x.copy_(torch.stack((u,v),-1).flatten(-2) if interleaved else torch.cat((u,v),-1))


def reference(api):
    env={"torch":torch,"math":math,"NamedTuple":NamedTuple,"cast":cast,"dataclass":dataclass,
         "nn":torch.nn,"KVCacheFormat":type(api.FP4_INDEX_KV_FORMAT),"PLATFORM":NS(is_npu=False,fp8_sf_type=torch.int32),
         "NormArgs":api.NormArgs,"RopeArgs":api.RopeArgs,"KVCacheOutArgs":api.KVCacheOutArgs,"CastArgs":api.CastArgs}
    def read(file,names):
        root = api._reference_root if file == MATH else api._sealed_root
        path = root / file
        blob = definitions(path, set(names.split()))
        exec(compile("from __future__ import annotations\n"+blob,str(path), "exec"),env)
    read(MATH,"ceil_div align ceil_to_ue8m0 pack_ue8m0_to_int _quantize_to_fp4_e2m1 per_token_cast_to_fp4")
    read(OPS/"cache_common.py","V41_FORMAT V41_FP4_FORMAT FP4_INDEX_KV_FORMAT SUPPORTED_KV_CACHE_FORMATS KVCacheTensors alloc_kv_cache alloc_kv_load_output resolve_kv_cache_layout split_kv_cache ref_cast_from_bf16")
    read(OPS/"store_kv_cache.py","_flatten_kv _slot_scatter _masked_cache_store store_kv_cache_ref")
    read(OPS/"load_paged_kv_cache.py","load_paged_kv_cache_ref")
    read(OPS/"fused_transform.py","ContiguousOutArgs _resolve_cache_layout _validate_cache_cast fused_norm_rope_cast_store_kvcache_ref")
    read(COMPRESS,"KProject")

    def quant(x,fmt,g,**kw):
        assert fmt=="e2m1" and g==32 and kw["round_sf"] and kw["use_packed_ue8m0"]
        return env["per_token_cast_to_fp4"](x,True,g,use_packed_ue8m0=True)
    def norm(x,weight,eps,*,with_rstd):
        assert not with_rstd
        return torch.nn.functional.rms_norm(x.float(),(x.shape[-1],),weight.float(),eps).to(x.dtype),None
    env["quant"]=NS(norm_forward=norm,per_token_cast=quant)
    env["apply_rotary"]=rotate
    return NS(**{k:v for k,v in env.items() if not k.startswith("__")})


def measurements(api,ref,is_neox):
    m=api.MQA.__new__(api.MQA)
    torch.nn.Module.__init__(m)
    m.n_head,m.head_dim,m.rope_offset,m.ratio_key=2,128,96,"2"
    m.store_index_k=m.use_shared_index_k=True
    m.cache_format=api.FP4_INDEX_KV_FORMAT
    # Position 0 is identity. Position 1 maps each pair through a quarter-turn.
    cos=torch.tensor([1.,0.,-1.]).expand(16,-1).T
    sin=torch.tensor([0.,1.,0.]).expand(16,-1).T
    m.rotary_emb=NS(rotary_dim=32,is_neox_style=is_neox,cos_sin_cache=torch.cat((cos,sin),-1))
    k=ref.KProject.__new__(ref.KProject)
    torch.nn.Module.__init__(k)
    k.linear=torch.nn.Linear(128,128,bias=False,dtype=torch.bfloat16)
    k.linear.weight.data.copy_(torch.eye(128).roll(1,1))
    k.norm=NS(weight=torch.linspace(.75,1.25,128).bfloat16(),variance_epsilon=1e-5)
    m.index_k_module=k
    cache=ref.alloc_kv_cache(m.cache_format,3,3,device="cpu")
    cache.fill_(165)
    slots=torch.tensor([4,-1,0,7,0],dtype=torch.int32)
    seg=torch.tensor([[1,1,2,0],[2,1,2,1],[-1,0,1,2],[0,0,1,3]],dtype=torch.int32)
    meta=NS(positions=torch.tensor([1,0,2,1,2]),positions_c={"2":torch.tensor([2,0,0,1,2])},
            slot_mapping_store_ca={"2":slots},load_segments_ca={"2":seg},total_k_compressed={"2":4})
    x=(torch.arange(5*128).view(5,128)%43-21).bfloat16()
    q=torch.cat((x,x.flip(-1)),dim=-1)
    rt=api.CrossLayerRuntime()
    with patch.object(api,"fused_norm_rope_cast_store_kvcache",ref.fused_norm_rope_cast_store_kvcache_ref), \
         patch.object(api,"load_paged_kv_cache",ref.load_paged_kv_cache_ref):
        saved=q.clone()
        q4,scales=m._quantize_q(q,meta)
        expected_q=q.view(5,2,128).clone()
        rotate(expected_q[...,96:],cos_sin_cache=m.rotary_emb.cos_sin_cache,positions=meta.positions,
               interleaved=not is_neox,conjugate=False)
        packed,sf=ref.per_token_cast_to_fp4(expected_q.reshape(-1,128),True,32,use_packed_ue8m0=True)
        assert torch.equal(q4.view(10,64),packed) and torch.equal(scales.flatten(),sf.flatten())
        m.store_index_kv(x,cache,None,meta)
        assert torch.equal(q,saved)
        returned=m._load_prefill_kv(cache,meta,rt)
        assert rt.loaded_prefill_index_kv is returned
        m.store_index_k=False
        assert m._load_prefill_kv(cache,meta,rt) is returned
        m.store_index_kv(None,cache,object(),meta)
    result,keysf=returned
    raw=ref.split_kv_cache(cache,m.cache_format)[1]
    # 独立按页/槽检查。槽 0 有两项输入时，上游约定取第一个有效行。
    k1=k.forward_pre_norm(x)
    normalized=ref.quant.norm_forward(k1,k.norm.weight,k.norm.variance_epsilon,with_rstd=False)[0]
    rotate(normalized.unsqueeze(1)[...,96:],cos_sin_cache=m.rotary_emb.cos_sin_cache,positions=meta.positions_c["2"],
           interleaved=not is_neox,conjugate=False)
    expected_k,expected_sf=ref.per_token_cast_to_fp4(normalized,True,32,True)
    for physical,row in [(4,0),(0,2),(7,3)]:
        page,token=divmod(physical,3)
        assert torch.equal(raw.quantized_data[page,token],expected_k[row])
        assert torch.equal(raw.sf_data[page,token],expected_sf[row].view(torch.uint8))
    for hole in [1,2,3,5,6,8]:
        page,token=divmod(hole,3)
        assert (raw.quantized_data[page,token].view(torch.uint8)==165).all() and (raw.sf_data[page,token]==165).all()
    assert not result[2].count_nonzero() and keysf[2]==0
    assert torch.equal(result[[0,1,3]],expected_k[[0,3,2]])
    assert torch.equal(keysf[[0,1,3]],expected_sf[[0,3,2],0])
    return {"quantized_query":digest(q4),"query_scales":digest(scales),"cache_bytes":digest(cache),
            "loaded_codes":digest(result),"loaded_scales":digest(keysf),"cache_shape":list(cache.shape),
            "cache_stride":list(cache.stride()),"bytes_per_token":m.cache_format.bytes_per_token,
            "loaded_shape":list(result.shape),"first_codes":result[0,:8].view(torch.uint8).tolist(),
            "first_scales":keysf.view(torch.uint8)[:4].tolist(),"reused_pair":rt.loaded_prefill_index_kv is returned}


def packed_forward(api,ref,prompt):
    f=numerics.Fixture(api,n=9)
    owner=f.layer("source",store_index_k=True,shared=True)
    consumer=f.layer("consumer",store_index_k=False,shared=True)
    weights,q,cache,md=f.inputs(prompt)
    offsets=md.ks["2"]
    # 压缩后的两个逻辑序列在预填缓冲里留有间隔，页表次序不同。
    chunks=[[ -1,0,3,0],[-1,0,3,f.max_kv+3]]
    for row in (0,1):
        for i,page in enumerate(md.block_tables[row].tolist()):
            chunks.append([page,0,f.page,int(offsets[row])+i*f.page])
    md.load_segments_ca["2"]=torch.tensor(chunks,dtype=torch.int32)
    angles=torch.arange(f.n,dtype=torch.float32)[:,None]*torch.linspace(.07,.43,4)[None,:]
    for m in (owner,consumer):
        m.rotary_emb=NS(rotary_dim=8,is_neox_style=False,cos_sin_cache=torch.cat((angles.cos(),angles.sin()),1))
    k=ref.KProject.__new__(ref.KProject)
    torch.nn.Module.__init__(k)
    k.linear=torch.nn.Identity()
    k.norm=NS(weight=torch.linspace(.8,1.2,128).bfloat16(),variance_epsilon=1e-5)
    owner.index_k_module=k
    first_key=q.view(f.n,2,128)[:,0].contiguous()
    before=digest(cache)
    rt=api.CrossLayerRuntime()
    rotated=q.reshape(f.n,2,128).clone()
    rotate(rotated[...,120:],cos_sin_cache=owner.rotary_emb.cos_sin_cache,positions=md.positions,
           interleaved=True,conjugate=False)
    with f.patches(), patch.object(api,"fused_norm_rope_cast_store_kvcache",ref.fused_norm_rope_cast_store_kvcache_ref), \
         patch.object(api,"load_paged_kv_cache",ref.load_paged_kv_cache_ref):
        dense=numerics.forward_index(f,owner,weights,q,cache,md,rt,store=True,k_input=first_key)
        updated=digest(cache)
        restricted=numerics.forward_index(f,consumer,weights,q,cache,md,rt)
    assert before!=updated and updated==digest(cache)
    expected=numerics.independent(f,weights,rotated,cache,md)
    expected_restricted=numerics.independent(f,weights,rotated,cache,md,rt.block_candidate_idxs)
    assert torch.equal(dense,expected) and torch.equal(restricted,expected_restricted)
    return {"source_row_8":dense[-1].tolist(),"consumer_row_8":restricted[-1].tolist(),
            "source_topk":digest(dense),"consumer_topk":digest(restricted),"before_cache":before,
            "after_cache":updated,"shared_cache_unchanged_after_consumer":True,
            "loaded_index_pair":rt.loaded_prefill_index_kv is not None}


def run(api):
    ref=reference(api)
    rows={kind:measurements(api,ref,neox) for kind,neox in (("interleaved",False),("neox",True))}
    assert rows["neox"]["quantized_query"]!=rows["interleaved"]["quantized_query"]
    assert rows["neox"]["cache_bytes"]!=rows["interleaved"]["cache_bytes"]
    rows["prefill-through-packed-cache"]=packed_forward(api,ref,True)
    rows["decode-through-packed-cache"]=packed_forward(api,ref,False)
    return rows
