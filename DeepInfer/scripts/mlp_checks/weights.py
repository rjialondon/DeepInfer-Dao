"""V4 专家权重按组转置、E2M1/UE8M0 打包及构造后的内存关系。"""
import ast
from contextlib import contextmanager, ExitStack
import hashlib
import re
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from torch import nn


DG = "vendor/DeepGEMM"
MATH = DG + "/deep_gemm/utils/math.py"
MEGA = DG + "/deep_gemm/mega_moe/inference.py"
MEGA_UTILS = DG + "/deep_gemm/mega_moe/utils.py"
LAYOUT = DG + "/tests/test_layout.py"
FILES = [MATH, MEGA, MEGA_UTILS, LAYOUT, DG+"/csrc/apis/layout.hpp", DG+"/csrc/utils/math.hpp"]


def read_definitions(src, rel, names, env):
    path = src / rel
    body = ast.parse(path.read_bytes()).body
    selected = [n for n in body if getattr(n, "name", None) in names]
    assert {n.name for n in selected} == set(names)
    text = "from __future__ import annotations\n" + "\n".join(ast.unparse(n) for n in selected)
    exec(compile(text, str(path), "exec"), env)


def refs(api):
    env = {"torch": torch, "nn": nn, "PG": None}
    src = api._reference_root
    exec(compile((src/MATH).read_bytes(), MATH, "exec"), env)
    read_definitions(src, MEGA_UTILS, ["_transpose_sf_for_utccp"], env)
    read_definitions(src, MEGA, ["_interleave_weights", "transform_weights_for_mega_moe_inference"], env)
    read_definitions(src, LAYOUT, ["get_mn_major_tma_aligned_packed_ue8m0_tensor_torch_impl"], env)
    env["get_tma_aligned_size"] = lambda x, size: env["align"](x, 16//size)
    return env


def snapshot(t):
    raw = t.detach().contiguous().reshape(-1).view(torch.uint8)
    return {"shape": list(t.shape), "stride": list(t.stride()), "dtype": str(t.dtype),
            "sha256": hashlib.sha256(raw.numpy().tobytes()).hexdigest()}


def storage(t):
    return t.untyped_storage().nbytes()


def param(t):
    return nn.Parameter(t, requires_grad=False)


def failure(op):
    try:
        op()
    except Exception as exc:
        return [type(exc).__name__, str(exc)]
    raise AssertionError("expected failure")


def make_inputs(g=2, n=128, k=256):
    codes = torch.tensor([0,.5,1,1.5,2,3,4,6,-.5,-1,-1.5,-2,-3,-4,-6])
    rows = torch.arange(g*k).view(-1,1)
    cols = torch.arange(n).view(1,-1)
    weight = param(codes[(rows+cols) % len(codes)].to(torch.float8_e4m3fn))
    weight.sf = torch.tensor([.5,1,2,4])[(torch.arange(g*k//32)[:,None]+torch.arange(n//32)[None,:]) % 4]
    return weight


def dense_input(w,g):
    n, k = w.shape[1], w.shape[0]//g
    data = w.float().view(g,k,n).mT
    sf = w.sf.view(g,k//32,n//32).mT.repeat_interleave(32,1).repeat_interleave(32,2)
    return data * sf


def cpu_kernels(ref, events):
    def pack(x, fmt, gran, **kw):
        w, sf = x
        assert fmt == "e2m1" and gran == 32
        assert kw == dict(x_block_size=(32,32), round_sf=True,
                          use_tma_aligned_col_major_sf=True, use_packed_ue8m0=True)
        dense = w.float() * sf.repeat_interleave(32,0).repeat_interleave(32,1)
        data, scales = ref["per_token_cast_to_fp4"](dense, True, gran, use_packed_ue8m0=True)
        events.append(["cast", list(w.shape), list(sf.shape)])
        return data, scales.mT.contiguous().mT

    def sf_transform(sf,n,k,*,recipe,num_groups,is_sfa,disable_ue8m0_cast):
        assert recipe==(1,32,32) and not is_sfa and not disable_ue8m0_cast
        assert list(sf.shape)==[num_groups,n//32,k//32]
        events.append(["sm100-scale", list(sf.shape), n, k])
        expanded=sf.index_select(-2,torch.arange(n)//32)
        return ref["get_mn_major_tma_aligned_packed_ue8m0_tensor_torch_impl"](expanded)

    def aligned(v):
        events.append(["alignment",v])
    gemm = NS(transform_sf_into_required_layout=sf_transform,
              transform_weights_for_mega_moe=ref["transform_weights_for_mega_moe_inference"],
              get_theoretical_mk_alignment_for_contiguous_layout=lambda: 16,
              set_mk_alignment_for_contiguous_layout=aligned,
              get_block_m_for_mega_moe=lambda *args: events.append(["block_m",list(args)]) or 48,
              fp8_fp4_mega_moe=object(), bf16_mega_moe=object())
    tile = NS(quant=NS(per_token_cast=pack),set_token_alignment=aligned)
    return gemm, tile


def regular_weights(api,ref):
    g,n,k=2,128,256
    results={}
    for fp4 in (False,True):
        w=make_inputs(g,n,k)
        old=w.untyped_storage()
        old_sf=w.sf.untyped_storage()
        baseline=dense_input(w,g)
        data_before=w.view(torch.uint8).clone().view(g,k,n).mT.contiguous()
        target=api.process_moe_weight(w,g,fp4)
        assert old.nbytes()==old_sf.nbytes()==0
        assert not target.requires_grad and getattr(target,"mxfp4",False)==fp4
        if fp4:
            restored=ref["cast_back_from_fp4"](target.flatten(0,1), target.sf.contiguous().flatten(0,1),
                                               gran_k=32, use_packed_ue8m0=True).view(g,n,k)
            assert list(target.shape)==[g,n,k//2]
            values=torch.tensor([0,.5,1,1.5,2,3,4,6])
            codes=target.view(torch.uint8)
            nibbles=torch.stack((codes&15,codes>>4),dim=-1).flatten(-2)
            sf_bytes=target.sf.contiguous().view(torch.uint8)
            scales=torch.pow(2., sf_bytes.to(torch.int32)-127).repeat_interleave(32,-1)
            by_bits=torch.where((nibbles&8)!=0,-1.,1.)*values[(nibbles&7).long()]*scales
            assert torch.equal(by_bits,baseline)
        else:
            assert torch.equal(data_before,target.view(torch.uint8))
            sf_bytes=target.sf.contiguous().view(torch.uint8)
            scales=torch.pow(2.,sf_bytes.to(torch.int32)-127).repeat_interleave(32,-1)
            restored=target.float()*scales
        assert torch.equal(restored,baseline) and target.sf.stride()==(n*2,1,n)
        results["fp4" if fp4 else "fp8"]={"weight":snapshot(target),"scales":snapshot(target.sf),
              "decoded":snapshot(restored),"source_storage_bytes":[old.nbytes(),old_sf.nbytes()],
              "first_bytes":target.view(torch.uint8)[0,0,:12].tolist(),
              "first_scale_bytes":sf_bytes[0,0,:].tolist()}

    native=param(torch.arange(2*6*5).bfloat16().view(12,5))
    expected=native.view(2,6,5).mT.clone()
    old=native.untyped_storage()
    target=api.process_moe_weight(native,2)
    assert torch.equal(target,expected) and target.requires_grad and old.nbytes()==0
    results["bf16"]={"weight": snapshot(target),"requires_grad":target.requires_grad,"source_bytes":old.nbytes()}
    for shape in ((7,1),(2,6,1),(2,6,3)):
        sf=torch.arange(torch.tensor(shape).prod()).view(shape)
        out=api._copy_column_major_sf(sf)
        assert torch.equal(sf,out) and out.data_ptr()!=sf.data_ptr()
        assert out.stride()[-2:]==(1,shape[-2])
        results["column-major-"+str(shape)] = snapshot(out)
    return results


def edge_weights(api):
    result={}
    for name,w,g in (("ndim",torch.zeros(2,3,4),2),("expert-divisibility",torch.zeros(3,2),2)):
        before=storage(w)
        err=failure(lambda: api.process_moe_weight(w,g))
        assert storage(w)==before
        result[name]={"error":err,"before_after":[before,storage(w)]}
    w=make_inputs()
    del w.sf
    result["missing-scale"]=failure(lambda: api.process_moe_weight(w,2))
    assert storage(w)==0 and result["missing-scale"][0]=="AttributeError"
    w=make_inputs()
    w.sf=torch.ones(8,8)
    initial=storage(w.sf)
    result["wrong-scale-shape"]=failure(lambda: api.process_moe_weight(w,2))
    assert storage(w)==0 and storage(w.sf)==initial
    w=make_inputs()
    w.view(torch.uint8)[0,0]=0x39
    result["invalid-qat"]=failure(lambda: api.process_moe_weight(w,2,True))
    assert result["invalid-qat"]==["AssertionError","Only support FP4-QAT checkpoint"]
    assert storage(w)==0 and storage(w.sf)==0
    result.update(singleton_storage(api))
    w=torch.frombuffer(bytearray(48),dtype=torch.bfloat16).view(8,3)
    err=failure(lambda:api.process_moe_weight(w,2))
    assert "resizable" in err[1] and storage(w)==48
    result["non-resizable"]={"error":err,"input_bytes":storage(w)}
    return result

def singleton_storage(api):
    result={}
    # 仅观察元数据。连续的转置可与原件共用 Storage；原件随后缩至 0。
    for name,shape in (("singleton-n",(8,1)),("singleton-k",(2,4))):
        w=param(torch.arange(8).reshape(shape).bfloat16())
        old=w.untyped_storage()
        original_bytes=old.nbytes()
        target=api.process_moe_weight(w,2)
        assert target.numel()==8 and target.untyped_storage()._cdata==old._cdata
        assert old.nbytes()==storage(target)==0
        result[name]={"input_shape":list(shape),"experts":2,"input_bytes":original_bytes,
                      "returned_shape":list(target.shape),"returned_numel":target.numel(),
                      "same_storage":True,"output_storage_bytes":storage(target)}
    # 32-column FP8 scale grid: scale transpose retains the singleton axis.
    w=make_inputs(g=2,n=32,k=128)
    old=w.sf.untyped_storage()
    observations={}
    def inspect_only(sf, *args, **kwargs):
        observations.update(shape=list(sf.shape),same_storage=sf.untyped_storage()._cdata==old._cdata,
                            storage_bytes=storage(sf),requested_mn_k=list(args))
        raise RuntimeError("scale boundary observed")
    with patch.object(api.deep_gemm,"transform_sf_into_required_layout",inspect_only,create=True):
        err=failure(lambda: api.process_moe_weight(w,2))
    assert err==["RuntimeError","scale boundary observed"] and observations["same_storage"] and observations["storage_bytes"]==0
    result["singleton-scale"]=observations
    return result


@contextmanager
def construction(api, *, kind="bf16", shared=1, vision=True, gpu=False, domain=False,
                 completion=True, layer_idx=0, ref=None):
    """真正的 FusedExperts 容器与运行时 ReplicatedLinear。进程组、对齐与分配器使用本机夹具。"""
    ref=ref or refs(api)
    events=[]
    gemm,tile=cpu_kernels(ref,events)
    holder=NS(rank=lambda:1,size=lambda:2)
    ascend = kind=="fp4" and not gpu and domain
    hidden = 256 if ascend else 128
    if ascend:
        _,gemm.transform_weights_for_mega_moe=ascend_reference(api)
    cfg=api.AttrDict(hidden_size=hidden,fp8_mlp=kind!="bf16",mxfp4=kind=="fp4",
              activation_type="swiglu",swiglu_limit=5.,
              num_hidden_layers=4,max_num_decoding_tokens=7,max_num_prefilling_tokens=13,
              engine_type=api.EngineType.COMPLETION if completion else api.EngineType.PROMPT,vision=vision,
              moe=dict(n_routed_experts=3,n_redundant_experts=1,n_shared_experts=shared,
                       moe_intermediate_size=hidden,num_experts_per_tok=2,routed_scaling_factor=1.25,
                       topk_method="noaux_tc",norm_topk_prob=True,scoring_func="sqrtsoftplus"))
    sym=NS(x=torch.zeros(16,5),x_sf=torch.zeros(16,2),shared_l1_acts_sf=torch.zeros(16,1),num_max_tokens_per_rank=16)

    def record_buffer(name,result):
        def capture(group,*args,**kw):
            assert group is holder
            events.append([name,list(args),kw])
            return result
        return capture

    buffers=NS(allocate_ep=record_buffer("ep",object()),allocate_sym_buffer=record_buffer("symmetric",sym))
    with ExitStack() as scope, torch.random.fork_rng(devices=[]):
        torch.manual_seed(1287)
        for n,v in (("expert_parallel_group",lambda:holder),("context_parallel_group",lambda:holder),
                    ("is_within_nvl_domain",lambda group:domain)):
            scope.enter_context(patch.object(api.PG,n,v,create=True))
        for n,v in (("deep_gemm",gemm),("tile_kernels",tile),("userbuffer",buffers)):
            scope.enter_context(patch.object(api,n,v))
        for n,v in (("is_gpu",gpu),("is_npu",not gpu),("fp8_sf_type",torch.int16 if ascend else torch.int32)):
            scope.enter_context(patch.object(api.PLATFORM,n,v))
        scope.enter_context(patch.object(api.logger,"info",lambda msg:events.append(["info",msg])))
        container=api.FusedExperts(cfg,layer_idx)
        container.gate.Wgate.weight=param(container.gate.Wgate.weight.bfloat16())
        if kind=="fp4":
            for layer,n,k in ((container.linear1,2*hidden,hidden),(container.linear2,hidden,hidden)):
                data,sf=ref["per_token_cast_to_fp4"](dense_input(make_inputs(2,n,k),2).flatten(0,1),
                                                    True,32,use_packed_ue8m0=True)
                layer.weight=param(data.view(2,n,k//2))
                layer.weight.sf=(sf.view(torch.int16) if ascend else sf).view(2,n,-1)
        elif kind=="fp8":
            container.linear1.weight=make_inputs(2,256,128)
            container.linear2.weight=make_inputs(2,128,128)
        else:
            for layer in (container.linear1,container.linear2):
                layer.weight=param(layer.weight.bfloat16())
        for expert in container.shared_experts:
            for layer in (expert.linear1,expert.linear2):
                if kind=="bf16":
                    layer.weight=param(layer.weight.bfloat16())
                else:
                    data,sf=ref["per_token_cast_to_fp8"](layer.weight.float(),True,32,use_packed_ue8m0=True)
                    layer.weight=param(data)
                    layer.weight.sf=sf.view(torch.int16) if ascend else sf
        yield cfg,container,events


def construct_cases(api,ref):
    rows={}
    for kind,shared,gpu,domain,completion,vision,bias in (
        ("bf16",0,False,True,False,False,"absent"),
        ("bf16",1,True,True,True,True,"own"),
        ("fp8",0,True,True,True,True,"fallback"),
        ("fp8",1,True,True,False,True,"own"),
        ("fp8",1,False,False,True,False,"own"),
        ("fp4",0,True,False,False,True,"fallback"),
        ("fp4",1,True,True,True,True,"own"),
        ("fp4",1,False,True,False,True,"own")):
        shape_key=f"{kind}-shared{shared}-gpu{gpu}-domain{domain}"
        with construction(api,kind=kind,shared=shared,gpu=gpu,domain=domain,vision=vision,
                          completion=completion,ref=ref) as (cfg,container,events):
            if bias=="absent":
                del container.gate.e_score_correction_bias
            if bias=="fallback":
                container.gate.e_score_correction_bias_vl=None
            source_refs=[x.weight for x in (container.linear1,container.linear2)]
            m=api.DeepseekMoE(container,0,cfg)
            assert m.max_num_tokens==(7 if completion else 13) and m.has_shared==bool(shared)
            assert (m.num_physical_experts,m.num_extra_experts,m.num_local_physical_experts)==(4,1,2)
            assert m.use_mega_moe==((gpu or kind=="fp4") and domain)
            assert m.gate.weight.data_ptr()==container.gate.Wgate.weight.data_ptr()
            if bias=="absent":
                assert m.e_score_correction_bias is None
            else:
                assert m.e_score_correction_bias.data_ptr()==container.gate.e_score_correction_bias.data_ptr()
            if vision:
                expected=container.gate.e_score_correction_bias_vl if bias=="own" else container.gate.e_score_correction_bias
                assert m.e_score_correction_bias_vl.data_ptr()==expected.data_ptr()
            else:
                assert m.e_score_correction_bias_vl is None
            if kind=="fp4" and not domain:
                assert m.gate_up_proj_weight.data_ptr()==source_refs[0].data_ptr()
                assert m.gate_up_proj_weight.sf is source_refs[0].sf
            else:
                assert all(storage(t)==0 for t in source_refs)
            if m.use_mega_moe:
                assert m.mega_moe_func is getattr(api.deep_gemm,"bf16_mega_moe" if kind=="bf16" else "fp8_fp4_mega_moe")
                assert len(m.shared_weights_kwargs)==2*int(shared>0)
                if shared:
                    for key,mod in (("shared_l1_weights",m.shared_gate_up_proj),("shared_l2_weights",m.shared_down_proj)):
                        val=m.shared_weights_kwargs[key]
                        assert (val is mod.weight) if kind=="bf16" else (val[0] is mod.weight and val[1] is mod.weight.sf)
            else:
                assert m.post_load_weights() is None
            assert m.fused_norm_cast_kwargs(3)=={}
            m.allocate_userbuffer()
            buf=events[-1]
            assert buf[0]==("symmetric" if m.use_mega_moe else "ep")
            if m.use_mega_moe:
                assert buf[1]==[4,m.max_num_tokens,2,cfg.hidden_size,cfg.moe.moe_intermediate_size]
                assert buf[2]==dict(num_shared_experts=shared,mma_type=m.mma_type,activation="swiglu")
            else:
                assert buf[1]==[m.max_num_tokens,cfg.hidden_size,2,4] and buf[2]=={"use_fp8_dispatch":kind!="bf16"}
            views={}
            for count in (0,3,19):
                kw=m.fused_norm_cast_kwargs(count)
                if m.use_mega_moe and m.use_fp8_act:
                    x,sf=kw["out"]
                    assert x.shape[0]==min(count,16)
                    assert x.untyped_storage()._cdata==m.sym_buffer.x.untyped_storage()._cdata
                    assert sf.untyped_storage()._cdata==m.sym_buffer.x_sf.untyped_storage()._cdata
                    assert kw["extra_sf_layout"]=="mega_moe" and kw["fp8_cast_params"]==dict(
                        fmt="e4m3",num_per_channels=32,round_sf=True,use_packed_ue8m0=True,
                        use_tma_aligned_col_major_sf=False)
                    if shared and gpu:
                        assert kw["extra_sf_block_m"]==48
                        assert kw["extra_sf_out"].untyped_storage()._cdata==m.sym_buffer.shared_l1_acts_sf.untyped_storage()._cdata
                    else:
                        assert "extra_sf_out" not in kw and "extra_sf_block_m" not in kw
                    views[str(count)]=[list(t.shape) for t in kw["out"]]
                else:
                    assert not kw
            rows[shape_key]={"weight":snapshot(m.gate_up_proj_weight),"down":snapshot(m.down_proj_weight),
                  "shared": None if not shared else snapshot(m.shared_gate_up_proj.weight),
                  "mma":m.mma_type,"events":events,"views":views,"source_bytes":[storage(t) for t in source_refs]}
    return rows

def broken_constructors(api,ref):
    rows={}
    for name in ("method","normalization","scoring","unsupported-mma","physical-count",
                 "activation","gate-type","shared-type","allocation-error","second-transform"):
        with construction(api,shared=1,gpu=True,domain=False,ref=ref) as (cfg,box,events):
            if name=="method": cfg.moe.topk_method="other"
            elif name=="normalization": cfg.moe.norm_topk_prob=False
            elif name=="scoring": cfg.moe.scoring_func="softmax"
            elif name=="unsupported-mma": cfg.fp8_mlp=True
            elif name=="physical-count": box.n_routed_experts=5
            elif name=="activation": cfg.activation_type="relu"
            elif name=="gate-type": box.gate=nn.Identity()
            elif name=="shared-type": box.shared_experts[0]=nn.Identity()
            model=api.DeepseekMoE.__new__(api.DeepseekMoE)
            old=[box.linear1.weight,box.linear2.weight]
            if name in ("allocation-error","second-transform"):
                api.DeepseekMoE.__init__(model,box,0,cfg)
                def trip(*args,**kw): raise RuntimeError("injected "+name)
                if name=="allocation-error":
                    model.ep_buffer="previous"
                    with patch.object(api.userbuffer,"allocate_ep",trip):
                        err=failure(model.allocate_userbuffer)
                    assert model.ep_buffer=="previous"
                else:
                    model.use_mega_moe=True
                    routed_before=model.gate_up_proj_weight
                    shared_before=model.shared_gate_up_proj.weight
                    def transform(l1,l2):
                        if l1 is shared_before: trip()
                        return ref["transform_weights_for_mega_moe_inference"](l1,l2)
                    with patch.object(api.deep_gemm,"transform_weights_for_mega_moe",transform):
                        err=failure(model.post_load_weights)
                    assert model.gate_up_proj_weight is not routed_before and storage(routed_before)==0
                    assert model.shared_gate_up_proj.weight is shared_before and storage(shared_before)>0
                    assert not hasattr(model,"shared_weights_kwargs")
            else:
                err=failure(lambda:api.DeepseekMoE.__init__(model,box,0,cfg))
                assert err[0]=="AssertionError"
            rows[name]={"error":err,"has_gate":hasattr(model,"gate"),"has_weights":hasattr(model,"gate_up_proj_weight"),
                        "source_bytes":[storage(p) for p in old],"events":events}
    return rows


def post_reload(api,ref):
    # 模拟重新装载权重完成后的阶段。每次交进来的都是新填的、未交错的布局。
    rows={}
    for kind in ("bf16","fp4"):
        with construction(api,kind=kind,shared=1,gpu=True,domain=True,ref=ref) as (cfg,box,events):
            model=api.DeepseekMoE(box,0,cfg)
            dest=(model,model,model.shared_gate_up_proj,model.shared_down_proj)
            attrs=("gate_up_proj_weight","down_proj_weight","weight","weight")
            old=[getattr(obj,key) for obj,key in zip(dest,attrs)]
            groups=[]
            for step in (0,1):
                src=[]
                want=[]
                for i,t in enumerate(old):
                    # 人工小权重的形状、dtype和轴沿用首次变换后的张量，内容重新填入原顺序。
                    raw=(torch.arange(t.numel(),dtype=torch.int32).reshape(t.shape)*13+step*11+i)%127
                    w=param(raw.to(t.dtype))
                    if hasattr(t,"sf"):
                        numbers=(torch.arange(t.sf.numel(),dtype=torch.int32).reshape(t.sf.shape)*17+step+3)
                        w.sf=numbers.to(t.sf.dtype)
                    src.append(w)
                for i in (0,2):
                    a,b=src[i:i+2]
                    args=((a,a.sf),(b,b.sf)) if hasattr(a,"sf") else (a,b)
                    outs=ref["transform_weights_for_mega_moe_inference"](*args)
                    for pair in outs:
                        want.append(tuple(x.clone() for x in pair) if isinstance(pair,tuple) else (pair.clone(),))
                for obj,key,value in zip(dest,attrs,src):
                    setattr(obj,key,value)
                model.post_load_weights()
                out=[getattr(obj,key) for obj,key in zip(dest,attrs)]
                for value,prev,target in zip(out,src,want):
                    assert storage(prev)==0 and torch.equal(value.view(torch.uint8),target[0].view(torch.uint8))
                    assert not value.requires_grad
                    if len(target)==2:
                        assert storage(prev.sf)==0 and torch.equal(value.sf,target[1])
                        assert value.sf.stride()[-2:]==(1,value.sf.shape[-2])
                assert all(storage(x)>0 for x in old)
                groups.append([snapshot(x) for x in out])
            assert groups[0]!=groups[1]
            rows[kind]={"fresh_loads":groups,"retained_first_outputs_have_storage":True}
    return rows


ASC = "vendor/DeepGEMM-Ascend"
ASC_INFERENCE=ASC+"/deep_gemm/mega/inference.py"
ASC_LAYOUT=ASC+"/deep_gemm/include/deep_gemm/layout/mega_moe.hpp"
FILES += [ASC_INFERENCE,ASC_LAYOUT]


def ascend_reference(api):
    source=api._reference_root
    block_n=int(re.search(r"\bBLOCK_N\s*=\s*(\d+)",(source/ASC_LAYOUT).read_text()).group(1))
    ref={"torch":torch,"BLOCK_N":block_n}
    read_definitions(source,ASC_INFERENCE,["_transform_weight_nz","_interleave_weights","_reshape_weights",
                                          "_scale_fp4_weight_sf","transform_weights_for_mega_moe"],ref)
    return block_n, ref["transform_weights_for_mega_moe"]


def ascend_cases(api):
    block_n, transform = ascend_reference(api)
    rows={}
    for label,dtype,groups in (("routed-fp4",torch.int8,2),("shared-fp8",torch.float8_e4m3fn,None),
                               ("bad-scales",torch.int8,1)):
        weights=[]
        flat=[]
        for n in (2*block_n,block_n):
            k=128
            prefix=[] if groups is None else [groups]
            d=k//2 if dtype==torch.int8 else k
            nd=(groups or 1)*n
            data=torch.arange(nd*d).remainder(100).to(dtype).view(*prefix,n,d)
            sf=((torch.arange(nd*(k//32)).reshape(*prefix,n,k//32)%5)+123).to(torch.uint8)
            sf[...,0,0]=249 if label=="bad-scales" else 255
            w=param(data)
            w.sf=sf.view(torch.int16)
            weights.append(w)
            flat.append((data.clone(),sf.clone()))
        with patch.object(api.PLATFORM,"is_gpu",False), \
             patch.object(api.deep_gemm,"transform_weights_for_mega_moe",transform,create=True):
            if label=="bad-scales":
                err=failure(lambda:api._convert_mega_moe_weight(*weights))
                assert err==["ValueError","FP4 weight scale exponent must be 0..248 or 255"]
                assert all(storage(t)>0 and storage(t.sf)>0 for t in weights)
                rows[label]=err
                continue
            converted=api._convert_mega_moe_weight(*weights)
        pair=[]
        for i,(t,(w,sf)) in enumerate(zip(converted,flat)):
            assert storage(weights[i])==0 and storage(weights[i].sf)==0
            # 反解非连续矩阵：NZ 块、门控与上投影的交错以及 FP4 缩放指数的补偿。
            n,kbytes=w.shape[-2:]
            width=16 if dtype==torch.int8 else 32
            raw=t.view(torch.uint8).reshape(*w.shape[:-2],n//block_n,kbytes//width,block_n,width)
            x=raw.transpose(-2,-3).reshape_as(w)
            adjusted=t.sf.transpose(-1,-2).contiguous().view(torch.uint8).reshape_as(sf)
            if i==0:
                idx=torch.arange(n)
                j=(idx%(n//2))//(block_n//2)*block_n + (idx//(n//2))*(block_n//2) + idx%(block_n//2)
                x=x.index_select(-2,j)
                adjusted=adjusted.index_select(-2,j)
            reference_sf=torch.where(sf==255,sf,sf+6) if dtype==torch.int8 else sf
            assert torch.equal(x,w.view(torch.uint8)) and torch.equal(adjusted,reference_sf)
            pair.append({"weight":snapshot(t),"scale":snapshot(t.sf),"recovered_inputs":True})
        rows[label]=pair
    return rows


def run(api):
    ref=refs(api)
    gemm,tile=cpu_kernels(ref,[])
    old=torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with patch.object(api,"deep_gemm",gemm),patch.object(api,"tile_kernels",tile):
            groups={"权重":regular_weights(api,ref),"权重边界":edge_weights(api),"构造":construct_cases(api,ref),
                    "构造边界":broken_constructors(api,ref),"重新装载":post_reload(api,ref),"Ascend权重布局":ascend_cases(api)}
    finally:
        torch.set_num_threads(old)
    return {group+"/"+case:value for group,items in groups.items() for case,value in items.items()}
