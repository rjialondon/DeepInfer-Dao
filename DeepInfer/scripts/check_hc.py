"""Compare all HC host entries, actual CPU tensors and the retained kernel contracts."""
import argparse
import ast
from collections import Counter
from contextlib import ExitStack, contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

V4 = Path("deepinfer/model_executor/models/v4_modules")
PACKAGE = ".".join(V4.parts)
PRODUCT = ("hc.py", "hc.dao", "_hc_runtime.py", "_hc_driver.dao")
DG = Path("vendor/DeepGEMM/tests/test_mega_mhc.py")
UTILS = Path("deepinfer/model_executor/utils.py")
SEALED = {
    V4 / "hc.py": "dd12f8abe5e45484fd3cfed1d22795dc93bc28944e39c22f9e74ea89e60b0687",
    V4 / "hc_lazy.py": "30910dd16cb3ba9cb017ac9c2913e0abf34a8ace5fa7cbad40344baf1c95923d",
    V4 / "mhc_modeling.py": "d7f01785e4970a906e8a866eaaa129e922a470d593717dc187b8a323ab5bb8b5",
    UTILS: "c6b358a125f33c690173da89d09a8220ad2651c56ee25a0a66a88713418a053c",
    DG: "df55c1a9e9a76847fe9ffa72ae74e2f688f51eca9ce1a51d13fc2d98d8d4f91d",
}
BF = torch.bfloat16


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def entries(path):
    result = {}
    for node in ast.parse(path.read_bytes()).body:
        members = [(node.name + "." + method.name, method) for method in node.body
                   if isinstance(method, ast.FunctionDef)] if isinstance(node, ast.ClassDef) else []
        if isinstance(node, ast.FunctionDef):
            members = [(node.name, node)]
        for name, method in members:
            result[name] = (ast.unparse(method.args), ast.unparse(method.returns),
                            [ast.unparse(d) for d in method.decorator_list])
    return result


def definitions(path, *names, **values):
    nodes = [n for n in ast.parse(path.read_bytes()).body if getattr(n, "name", None) in names]
    assert {n.name for n in nodes} == set(names)
    future = ast.parse("from __future__ import annotations").body[0]
    ns = {"torch": torch, "F": F, **values}
    exec(compile(ast.Module([future, *nodes], []), str(path), "exec"), ns)
    return NS(**{n: ns[n] for n in names})


def values(tensor):
    return tensor.detach().to(torch.float32).tolist()


def tensor_info(tensor):
    raw = tensor.detach().to(torch.float32).contiguous().numpy().tobytes()
    return [str(tensor.dtype), list(tensor.shape), list(tensor.stride()), hashlib.sha256(raw).hexdigest()]


def fields(lazy):
    return [lazy.residual, lazy.post_layer_mix, lazy.comb_res_mix, lazy.pre_layer_mix]


def normal(x, weight, eps, scale):
    z = x.float()
    return (z * torch.rsqrt(z.square().mean(-1, keepdim=True) + eps) * (weight.float() * scale)).bfloat16()


def pre_norm(x, fn, norm_weight, eps, n_splits=None):
    assert norm_weight is None
    z = x.float().flatten(-2)
    return (z @ fn.T) * torch.rsqrt(z.square().mean(-1, keepdim=True) + eps)


def pre_split(value, scales, bases, m, post_scale, eps):
    a, b, c = (value * scales.repeat_interleave(torch.tensor([m, m, m*m])) + bases).split([m, m, m*m], -1)
    return (a.sigmoid()+eps).unsqueeze(-1), (b.sigmoid()*post_scale).unsqueeze(-1), c.unflatten(-1,(m,m))


def pre_apply(x, mix):
    return (x.float() * mix).sum(-2).bfloat16()


def post(x, residual, coeff, comb):
    return (x.float().unsqueeze(-2)*coeff + torch.einsum("...ij,...ih->...jh", comb, residual.float())).bfloat16()


def fixture_modules(original):
    vendor = definitions(original/DG, "mhc_reference", "_sinkhorn_reference")
    def big_pre(x, fn, scale, base, norm_eps, pre_eps, sink_eps, post_scale, repeat):
        pre, p, c = pre_split(pre_norm(x, fn, None, norm_eps), scale, base, x.shape[-2], post_scale, pre_eps)
        return p, vendor._sinkhorn_reference(c, repeat, sink_eps), pre_apply(x, pre)
    head = definitions(original/V4/"mhc_modeling.py", "mhc_head", default_n_splits=lambda _: 1,
                       mhc_pre_norm_fn=pre_norm, mhc_pre_apply_mix=pre_apply,
                       mhc_head_compute_mix=lambda x,s,b,eps: (x*s+b).sigmoid()+eps)
    mods = {}
    def module(name, **attrs):
        obj = ModuleType(name)
        obj.__path__ = []
        vars(obj).update(attrs)
        mods[name] = obj
        return obj
    for package in ("deepinfer", "deepinfer.model_executor", "deepinfer.model_executor.layers",
                    "deepinfer.model_executor.models", PACKAGE, "tile_kernels"):
        module(package)
    mods["deepinfer"].PLATFORM = NS(fp8_sf_type=torch.int32)
    module("deep_gemm", mega_mhc=None)
    module("tile_kernels.quant", per_token_cast=None)
    module("deepinfer.model_executor.layers.layernorm", RMSNorm=nn.Module)
    module("deepinfer.model_executor.layers.linear", get_fp8_cast_params=lambda: {"gran_k":128},
           get_fp8_casting_granularity=lambda:128)
    module(PACKAGE+".hc_blocks", SigmoidHCHeadMixin=nn.Module, SigmoidHCBlockMixin=nn.Module)
    module(PACKAGE+".mhc_modeling", mhc_head=head.mhc_head, mhc_pre_big_fuse=big_pre)
    module(PACKAGE+".mhc_ops", expand_to_mhc=lambda x,m: x.unsqueeze(-2).expand(-1,m,-1).contiguous(),
           mhc_post=post, mhc_pre_apply_mix=pre_apply, mhc_pre_norm_fn=pre_norm,
           mhc_pre_split_mixes=pre_split, sinkhorn_normalize=vendor._sinkhorn_reference)
    module("deepinfer.model_executor.utils", reconstruct_param=definitions(original/UTILS,"reconstruct_param").reconstruct_param)
    return mods, vendor


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@contextmanager
def loaded(original, impl):
    mods, vendor = fixture_modules(original)
    mods[PACKAGE].__path__ = [str(impl)]
    with patch.dict(sys.modules, mods):
        load(PACKAGE+".hc_lazy", original/V4/"hc_lazy.py")
        api = load(PACKAGE+".hc", impl/"hc.py")
        try:
            yield api, vendor
        finally:
            runtime = sys.modules.get(PACKAGE+"._hc_runtime")
            if runtime:
                runtime._host._close_sessions()


class Norm(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.register_buffer("weight", torch.linspace(.5, 1.5, h).bfloat16())
        self.variance_epsilon, self.out_scale, self.use_fp8 = .001, 1.25, False

    def forward(self, x, residual=None, *, return_bf16, **kwargs):
        assert return_bf16 and not kwargs
        net = x if residual is None else (x + residual).bfloat16()
        y = normal(net, self.weight, self.variance_epsilon, self.out_scale)
        return (y,y) if residual is None else ((y,y),net)


def weights(m=4,h=4,shifted=False):
    count = m*(m+2)
    layer = NS(hc_mult=m,hc_post_mult_value=1.75,hc_sinkhorn_repeat=3,hc_pre_eps=.001,
               hc_sinkhorn_eps=.002,hc_shifted=shifted,hc_attn_norm=NS(eps=.0004),hc_ffn_norm=NS(eps=.0004))
    for index,name in enumerate(("hc_attn","hc_ffn")):
        setattr(layer,name,nn.Parameter(torch.linspace(-.5+index,.5+index,count)))
        setattr(layer,name+"_scale",nn.Parameter(torch.tensor([.5,.75,1.25])))
        a=torch.arange(count*m*h).reshape(count,m*h).remainder(41).float()
        setattr(layer,name+"_fn",nn.Parameter((a-17+index)/64))
    layer.hc_attn_fn.sf=object()
    return layer


def init(api, h=4, shifted=False):
    source=weights(h=h,shifted=shifted)
    model=api.HCLayerMixin(source)
    model.attn_layernorm=Norm(h)
    model.ffn_layernorm=Norm(h)
    model.hc_enabled=True
    model.mlp=nn.Identity()
    assert model.hc_attn_fn is not source.hc_attn_fn and model.hc_attn_fn.data_ptr()==source.hc_attn_fn.data_ptr()
    assert model.hc_attn_fn.sf is source.hc_attn_fn.sf and not model.hc_attn_fn.requires_grad
    for sub,name in ((model._attn_hc_modules(),"hc_attn"),(model._ffn_hc_modules(),"hc_ffn")):
        assert sub.fn is getattr(model,name+"_fn") and sub.scale is getattr(model,name+"_scale") and sub.base is getattr(model,name)
    return model


def fails(fn, kind):
    try:
        fn()
    except kind as error:
        return [type(error).__name__,str(error)]
    raise AssertionError(f"expected {kind.__name__}")


def constructors(api):
    results={}
    assert api.HCSubmodules._fields == ("fn", "scale", "base", "layer_norm")
    assert not hasattr(api.HCLayerMixin(NS()),"hc_mult")
    results["block gate"]=[api.HCLayerMixin(weights(h=h)).use_mega_mhc for h in (1023,1024,1025)]
    assert results["block gate"]==[False,True,False]
    for key,edit in (("zero",lambda w:setattr(w,"hc_mult",0)),
                     ("eps",lambda w:setattr(w.hc_ffn_norm,"eps",1.)),
                     ("width",lambda w:setattr(w,"hc_ffn_fn",nn.Parameter(torch.ones(24,12))))):
        w=weights()
        edit(w)
        partial=api.HCLayerMixin.__new__(api.HCLayerMixin)
        results[key]=[fails(lambda:api.HCLayerMixin.__init__(partial,w),AssertionError),list(partial._parameters)]
    w=weights()
    headsrc=NS(hc_mult=4,hc_pre_eps=.02,hc_head_layer_norm=None,hc_head_norm=NS(eps=.001),
               hc_head_layer=torch.linspace(-.5,.5,4),hc_head_layer_fn=w.hc_attn_fn[:4],
               hc_head_layer_scale=torch.tensor([.75]))
    head=api.HCHead(headsrc)
    assert head.hc_head_fn.data_ptr()==headsrc.hc_head_layer_fn.data_ptr()
    results["head"]=values(head(torch.arange(32).reshape(2,4,4).bfloat16()/4))
    headsrc.hc_shifted=True
    results["shifted head"]=fails(lambda:api.HCHead(headsrc),AssertionError)
    headsrc.hc_shifted=False
    headsrc.hc_mult=0
    results["zero-width head"]=fails(lambda:api.HCHead(headsrc),AssertionError)
    marker={}
    assert api._fused_cast_kwargs(NS(),3)=={} and api._fused_cast_kwargs(NS(fused_norm_cast_kwargs=None),1)=={}
    passed=[]
    def provider(n):
        passed.append(n)
        return marker
    assert api._fused_cast_kwargs(NS(fused_norm_cast_kwargs=provider),7) is marker and passed==[7]
    return results


def regular(api):
    rows={}
    x=(torch.arange(12).reshape(3,4)-4).bfloat16()/4
    for shifted in (False,True):
        m=init(api,shifted=shifted)
        a,t,lazy=m.attn_norm_forward(x,None)
        assert a is t
        if shifted:
            expected=normal(x,m.attn_layernorm.weight,m.attn_layernorm.variance_epsilon,m.attn_layernorm.out_scale)
            assert torch.equal(a,expected)
        before=[None if v is None else tensor_info(v) for v in fields(lazy)]
        b,u,new=m.ffn_norm_forward(a,lazy)
        assert b is u and fields(lazy)==[None]*4
        out=m.hc_post(b,new)
        rows[str(shifted)]=[values(a),before,values(b),values(out)]
        m.use_mega_mhc=True
        events=[]
        def intervention(residual):
            events.append(tensor_info(residual))
            return residual+2
        a,t,fresh=m.attn_norm_forward(x,None,intervention)
        b,u,tail=m.attn_norm_forward(a,fresh,intervention)
        assert fields(fresh)==[None]*4 and len(events)==2
        rows["intervention "+str(shifted)]=[events,values(b)]
        if shifted:
            rows["expanded shifted"]=fails(lambda:m.attn_norm_forward(x.expand(3,3,4),None),AssertionError)
        else:
            expanded=x.unsqueeze(1).expand(-1,4,-1).contiguous()
            rows["expanded"]=values(m.attn_norm_forward(expanded,None)[1])
        rows["wrong pre "+str(shifted)]=fails(lambda:m._hc_pre(x,m._attn_hc_modules(),None if shifted else x),AssertionError)
        _,_,prior=m.attn_norm_forward(x,None)
        def stop(_):
            raise LookupError("after lazy clear")
        rows["callback failure "+str(shifted)]=[fails(lambda:m.attn_norm_forward(a,prior,stop),LookupError),fields(prior)]
        assert fields(prior)==[None]*4
        rows["empty "+str(shifted)]=[tensor_info(v) for v in m.attn_norm_forward(x[:0], None)[:2]]
    m.hc_enabled=False
    a,b,r=m.attn_norm_forward(x,None)
    assert r is x and a is b
    c,d,r2=m.attn_norm_forward(x,r)
    e,f,r3=m.ffn_norm_forward(x,r2)
    assert c is d and e is f
    rows["plain"]=[values(t) for t in (a,c,e,r2,r3)]
    return rows


def fused_case(api, vendor, layout, shifted):
    # Three rows exercise the padded scale-stride case. 256 features gives columns for both word sizes.
    n,h,m=3,256,4
    layer=init(api,h,shifted)
    layer.use_mega_mhc=True
    routed = layout in ("routed", "routed-minimal")
    tag = "ffn" if routed else "attn"
    norm = getattr(layer, tag + "_layernorm")
    modules = getattr(layer, "_" + tag + "_hc_modules")()
    norm.use_fp8=layout.startswith("col") or layout=="separate" or routed
    x=(torch.arange(n*h).reshape(n,h).remainder(23).float()/8-1).bfloat16()
    old=api.HCLazyPostData(x[:,None,:].expand(-1,m,-1).unsqueeze(0).clone(),
                           torch.tensor([.25,.5,.75,1.]).reshape(1,1,m,1).expand(1,n,-1,-1),
                           torch.eye(m).expand(1,n,-1,-1),
                           torch.linspace(.1,.4,m).reshape(1,1,m,1).expand(1,n,-1,-1) if shifted else None)
    old_tensors=[z.squeeze(0) if z is not None else None for z in fields(old)]
    pre=old_tensors[3] if shifted else torch.ones(n,m,1)
    reference=vendor.mhc_reference(x,*old_tensors[:3],modules.fn,modules.scale,modules.base,
                                   norm.weight,m,layer.hc_norm_eps,layer.hc_pre_eps,layer.hc_post_mult_value,
                                   layer.hc_sinkhorn_eps,layer.hc_sinkhorn_repeat,norm.variance_epsilon,norm.out_scale,pre)
    if not shifted:
        y=pre_apply(reference["new_residual"],reference["new_prev_mix"])
        reference["y_bf16"]=normal(y,norm.weight,norm.variance_epsilon,norm.out_scale)
    log=[]
    buffers={"out":(torch.zeros_like(x,dtype=torch.float8_e4m3fn),torch.zeros(n,2,dtype=torch.int32)),
             "extra_sf_out":torch.zeros(5,2,dtype=torch.int32), "extra_sf_block_m":17}
    if layout == "routed-minimal":
        buffers = {"out": buffers["out"]}
    def kernel(x_arg,res,prior,post_mix,comb,**kw):
        assert x_arg is x
        assert all(a.data_ptr()==b.data_ptr() for a,b in ((res,old_tensors[0]),(post_mix,old_tensors[1]),(comb,old_tensors[2])))
        assert (prior.data_ptr()==old_tensors[3].data_ptr()) if shifted else prior is None
        assert fields(old)==[None]*4
        assert all(kw[k] is value for k,value in (("fn",modules.fn),("mix_scales",modules.scale),
                                                  ("mix_bases",modules.base),("rmsnorm_weight",norm.weight)))
        log.append({k:kw[k] for k in ("hc_mult","hc_norm_eps","hc_pre_eps","hc_post_scale","sinkhorn_eps",
                                       "num_sinkhorn_iters","rmsnorm_eps","rmsnorm_scale","shared_sf_block_m")})
        for k,v in reference.items():
            if kw[k] is not None:
                kw[k].copy_(v)
        if kw["y_fp8"] is not None:
            kw["y_fp8"].copy_(reference["y_bf16"])
        # FP8 scale packing is a device operation. Mark its buffers to check routing and aliasing.
        for i,name in enumerate(("y_gemm_sf","y_routed_sf","y_shared_sf"),start=1):
            if kw[name] is not None:
                kw[name].fill_(100+i)
        if routed:
            assert kw["y_fp8"] is buffers["out"][0] and kw["y_routed_sf"] is buffers["out"][1]
            assert kw["y_shared_sf"] is buffers.get("extra_sf_out")
            assert kw["shared_sf_block_m"] == buffers.get("extra_sf_block_m", 0)
        if layout=="failure":
            raise ArithmeticError("fused kernel failed after writes")
    def cast(y, *,gran_k):
        assert gran_k==128
        log.append("per_token_cast")
        return y.to(torch.float8_e4m3fn), torch.full((n,2),107,dtype=torch.int32)
    with ExitStack() as stack:
        stack.enter_context(patch.object(api.deep_gemm,"mega_mhc",kernel))
        stack.enter_context(patch.object(api,"per_token_cast",cast))
        gran=32 if layout.startswith("col") else 128
        stack.enter_context(patch.object(api,"get_fp8_casting_granularity",lambda:gran))
        word=torch.int16 if layout=="col16" else torch.int32
        stack.enter_context(patch.object(api.PLATFORM,"fp8_sf_type",word))
        kwargs={"extra_sf_out":buffers["extra_sf_out"]} if layout=="malformed" else None
        def cast_buffers(tokens):
            assert tokens == n
            log.append("ffn cast buffers")
            return buffers
        def run():
            if routed:
                layer.mlp.fused_norm_cast_kwargs = cast_buffers
                return layer.ffn_norm_forward(x, old)
            return layer._hc_fused_post_pre(x,old,modules,kwargs)
        if layout == "missing-shift":
            old.pre_layer_mix = None
            caught = fails(run, AttributeError)
            assert all(z is not None for z in fields(old)[:3]) and not log
            return {"error": caught, "lazy_cleared": False, "calls": log}
        if layout in ("failure","malformed"):
            caught=fails(run,ArithmeticError if layout=="failure" else KeyError)
            assert fields(old)==[None]*4
            assert bool(log)==(layout=="failure")
            return {"error":caught,"lazy_cleared":True,"calls":log}
        y,bf,lazy=run()
    assert torch.equal(bf,reference["y_bf16"]) and fields(old)==[None]*4
    for output,key in zip(fields(lazy),("new_residual","new_post_mix","new_comb_res_mix","new_prev_mix"),strict=True):
        if key=="new_prev_mix" and not shifted:
            assert output is None
        else:
            assert torch.equal(output.squeeze(0),reference[key])
    if layout=="bf16":
        assert y is bf
    else:
        quant,scale=y
        assert torch.equal(quant.float(),bf.to(torch.float8_e4m3fn).float())
        if routed:
            assert quant is buffers["out"][0] and scale is buffers["out"][1] and scale.eq(102).all()
            if "extra_sf_out" in buffers:
                assert buffers["extra_sf_out"].eq(103).all()
        if layout.startswith("col"):
            assert scale.stride()==(1,4) and scale.dtype==word and scale.shape==(n,h//(32*word.itemsize))
    return {"calls":log,"outputs":[tensor_info(t) for t in (y if isinstance(y,tuple) else (y,))],
            "bf16":tensor_info(bf),"bf16_first":values(bf[0,:4]),
            "lazy":[tensor_info(t) if t is not None else None for t in fields(lazy)]}


def observe(original, impl, methods, candidate):
    calls=Counter()
    with loaded(original, impl) as (api,vendor), ExitStack() as stack, torch.inference_mode():
        if candidate:
            runtime=sys.modules[PACKAGE+"._hc_runtime"]
            cls=runtime._host._Session
            send=cls.send
            def track(session,message):
                if message[0] in methods:
                    assert Path(session.proc.args[-1]).resolve()==impl/"_hc_driver.dao"
                    calls[message[0]]+=1
                return send(session,message)
            stack.enter_context(patch.object(cls,"send",track))
        rows={"constructors":constructors(api),"residual":regular(api),"fused":{}}
        for shifted in (False,True):
            layouts = ["bf16", "col32", "col16", "separate", "routed", "routed-minimal", "failure", "malformed"]
            if shifted:
                layouts.append("missing-shift")
            for layout in layouts:
                rows["fused"][f"{layout}/{shifted}"]=fused_case(api,vendor,layout,shifted)
    assert set(calls)==(set(methods) if candidate else set()), calls
    return rows,dict(sorted(calls.items()))


def compare(original,project,impl):
    torch.set_num_threads(1)
    for path,hash_value in SEALED.items():
        assert sha(original/path)==hash_value, path
    methods=entries(original/V4/"hc.py")
    assert len(methods)==12 and entries(impl/"hc.py")==methods
    names=(*PRODUCT,"_attn_runtime.py")
    resources={name:sha(impl/name) for name in names}
    assert resources=={name:sha(project/V4/name) for name in names}
    source,_=observe(original,original/V4,methods,False)
    actual,calls=observe(original,impl,methods,True)
    for group in source:
        for case,value in source[group].items():
            assert value==actual[group][case], (group,case,value,actual[group][case])
    assert source==actual
    return {"verification_ok":True,"groups":{k:len(v) for k,v in source.items()},
            "methods":calls,"source_digest":digest(source),"dao_digest":digest(actual),
            "api_digest":digest(methods),"product_sha256":resources,
            "source_sha256":{str(k):v for k,v in SEALED.items()},
            "furnace_sha256":sha(Path(shutil.which(os.environ["DEEPINFER_DAO_FURNACE"]))),
            "observations":actual}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original",type=Path)
    parser.add_argument("--project",type=Path)
    parser.add_argument("--implementation-dir",type=Path,help="v4_modules directory from a relocated installation")
    parser.add_argument("--report",type=Path)
    parser.add_argument("--list-sources",action="store_true")
    args=parser.parse_args()
    if args.list_sources:
        print("\n".join(map(str,SEALED)))
    else:
        if not __debug__ or not all((args.original,args.project,args.report)):
            parser.error("enable assertions and supply --original, --project and --report")
        data=compare(args.original.resolve(), args.project.resolve(), (args.implementation_dir or args.project/V4).resolve())
        args.report.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)+"\n")
