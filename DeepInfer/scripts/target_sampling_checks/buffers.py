"""在真实 CPU 张量上逐字段核对采样缓冲区、切片别名与失败后的模块状态。"""
import ast
from dataclasses import fields, is_dataclass
from itertools import product
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch


MASK = "deepinfer/model_executor/layers/tilelang_ops/structure_output.py"
FILES = [MASK]


def leaves(obj, prefix=""):
    if isinstance(obj,torch.Tensor):
        yield prefix, obj
    elif is_dataclass(obj):
        for f in fields(obj):
            path = f"{prefix}.{f.name}" if prefix else f.name
            yield from leaves(getattr(obj,f.name),path)


def storage(t):
    # Compare even zero-row or zero-column views, whose data_ptr() would both be zero.
    return t.untyped_storage()._cdata


def geometry(api, batch, total, steps, topk, sum_prob, conf, draft):
    out = api.TargetSamplingOutput.allocate(batch, total, num_steps=steps, topk=topk, has_sum_smaller_probs=sum_prob,
            has_confidence=conf, has_draft_logprobs=draft, device="cuda")
    groups = {"sampled":batch if steps else total} | ({"verified":total} if steps else {})
    assert (out.verified is not None) == bool(steps)
    expect = {}
    for name, rows in groups.items():
        info = getattr(out,name)
        assert info.bs == batch and info.is_verified_token == (name=="verified") and info.topk_tokens.topk == (topk or 0)
        expect[name+".token_ids"] = ((rows,), torch.int32)
        expect[name+".token_logprobs"] = ((rows,), torch.float32)
        if sum_prob:
            expect[name+".sum_smaller_probs"] = ((rows,), torch.float32)
        if topk is not None:
            expect[name+".topk_tokens.logps"] = ((rows,topk),torch.float32)
            expect[name+".topk_tokens.tokens"] = ((rows,topk),torch.int32)
    expect.update(sampled_token_ids_gpu=((groups["sampled"],),torch.int32),last_valid_offset=((batch,),torch.int32),
                  num_generated_tokens=((steps,),torch.int32), num_verified_tokens=((steps,),torch.int32))
    if conf:
        expect.update(predicted_accept_rates=((steps,),torch.float32),emitted_stop_token=((batch,),torch.bool))
    if steps:
        expect["first_token_positions"] = ((batch,),torch.int32)
    if draft:
        expect["accepted_token_last_logprobs"] = ((total,),torch.float32)
    buffers = dict(leaves(out))
    assert set(buffers) == set(expect) and len({storage(t) for t in buffers.values()}) == len(buffers)
    for n,(shape,dtype) in expect.items():
        t = buffers[n]
        assert tuple(t.shape) == shape and t.dtype == dtype and t.device.type == "cpu", n
        t.zero_()

    width = max(0,total-2)
    cut = out.narrow(width)
    views = dict(leaves(cut))
    assert set(views) == set(buffers) and cut.sampled is not out.sampled
    for n, v in views.items():
        base = buffers[n]
        assert storage(base)==storage(v)
        count = (batch if steps else width) if n.startswith("sampled.") or n=="sampled_token_ids_gpu" else width if n.startswith("verified.") or n=="accepted_token_last_logprobs" else len(base)
        assert v.shape == (count, *base.shape[1:]), n
        v.fill_(1)
        assert torch.all(base[:count]==1) and torch.all(base[count:]==0)
        base.zero_()
    req_cnt = min(batch, width, 2)
    packed = cut.as_result(req_cnt,width)
    sampled,verified,draft_lp,offset,generated,accepted,emitted,ids,first,pred = packed
    assert sampled.bs == req_cnt and sampled.is_verified_token is False
    assert verified.bs == (req_cnt if steps else None)
    assert verified.is_verified_token == bool(steps)
    assert (verified.token_ids is None) == (not steps)
    assert generated is out.num_generated_tokens and accepted is out.num_verified_tokens and pred is out.predicted_accept_rates
    rows = {"sampled."+n:(t,req_cnt) for n,t in leaves(sampled)}
    rows |= {"verified."+n:(t,width) for n,t in leaves(verified)}
    for key,t,count in (("accepted_token_last_logprobs",draft_lp,width),("last_valid_offset",offset,req_cnt),
                        ("emitted_stop_token",emitted,req_cnt),("sampled_token_ids_gpu",ids,req_cnt),
                        ("first_token_positions",first,req_cnt)):
        if t is not None:
            rows[key]=(t,count)
        else:
            assert key not in buffers
    for key,(t,count) in rows.items():
        base=buffers[key]
        assert storage(t)==storage(base) and t.shape == (count,*base.shape[1:])
        t.fill_(1)
        assert torch.all(base[:count]==1) and torch.all(base[count:]==0)
    return {"base_shapes":{k:list(v.shape) for k,v in buffers.items()}, "dtypes":{k:str(v.dtype) for k,v in buffers.items()},
            "selected_rows":{k:len(v) for k,v in views.items()}, "result_rows":{k:len(t) for k,(t,_) in rows.items()}}


def capture(fn):
    try:
        fn()
    except (ValueError,KeyError,RuntimeError,IndexError,AssertionError) as exc:
        return [type(exc).__name__,str(exc)]
    raise AssertionError("expected failure")


def constructor_limits(api):
    results={}
    for force,max_top,limit in ((0,-1,5),(0,6,5),(2,3,2),(2,2,2),(20,5,5),(20,6,5)):
        with patch.object(api.envs,"DEEPINFER_SAMPLER_FORCE_TOPK",force), patch.object(api.envs,"DEEPINFER_MAX_TOP_LOGPROBS",max_top):
            if 0 <= max_top <= limit:
                m=api.TargetSampling(5,4,torch.nn.Identity()); result=[m.force_topk,m.max_top_logprobs]
            else:
                result=capture(lambda:api.TargetSampling(5,4,torch.nn.Identity()))
                assert result==["ValueError",f"DEEPINFER_MAX_TOP_LOGPROBS must be in [0, {limit}], got {max_top}."]
        results[f"{force}/{max_top}"]=result
    for dims in ((-1,0,False,False),(0,0,True,False),(0,0,False,True),(0,-1,False,False)):
        steps,k,conf,draft=dims
        err=capture(lambda:api.TargetSamplingOutput.allocate(2,2,num_steps=steps,topk=k,has_sum_smaller_probs=False,
                          has_confidence=conf,has_draft_logprobs=draft,device="cuda"))
        assert err[0] == ("RuntimeError" if k<0 else "AssertionError")
        results["allocation/"+str(dims)]=err
    return results


def registry(api):
    with patch.object(api.envs,"DEEPINFER_MAX_TOP_LOGPROBS",2), patch.object(api.envs,"DEEPINFER_COMPUTE_SUM_SMALLER_PROBS",True):
        model=api.TargetSampling(6,3,torch.nn.Identity())
    pool=NS(nextn=2,has_confidence=True)
    collision="output__sampled__topk_tokens__tokens"
    setattr(model,collision,object())
    err=capture(lambda:model.allocate_decode_buffers(pool))
    assert err[0] == "KeyError" and collision in err[1] and model.output is None
    partial=dict(model.named_buffers())
    assert list(partial)==["output__sampled__token_ids","output__sampled__token_logprobs","output__sampled__topk_tokens__logps"]
    delattr(model,collision)
    model.allocate_decode_buffers(pool)
    final=dict(model.named_buffers())
    expected={f"output__{k.replace('.','__')}":t for k,t in leaves(model.output)}
    assert set(final)==set(expected) and all(final[k] is v for k,v in expected.items())
    assert all(final[k] is not old for k,old in partial.items()) and not model.state_dict() and not list(model.parameters())
    original=model.output
    with patch.object(model,"allocate_output",side_effect=AssertionError("unexpected reallocation")):
        model.allocate_decode_buffers(pool)
        model.allocate_decode_buffers(None)
    assert model.output is original

    default=api.TargetSampling(6,3,torch.nn.Identity())
    with patch.object(api.envs,"DEEPINFER_MAX_TOP_LOGPROBS",0):
        plain=default.allocate_output(3,None)
    zero=api.TargetSamplingOutput.allocate(3,3,num_steps=0,topk=0,has_sum_smaller_probs=False,
                      has_confidence=False,has_draft_logprobs=False,device="cuda")
    assert plain.sampled.topk_tokens.topk==zero.sampled.topk_tokens.topk==0
    assert plain.sampled.topk_tokens.logps is None and list(zero.sampled.topk_tokens.logps.shape)==[3,0]
    default.allocate_decode_buffers(None)
    first=default.output
    default.allocate_decode_buffers(pool)
    assert default.output is first and first.verified is None and len(first.num_verified_tokens)==0
    stated=NS(nextn_tokens=1,row_to_req=None,is_verify=None)
    moved=api.Movable(torch.ones(1,6))
    mismatch=capture(lambda:default.sample(moved,stated,pool,out_buffer=first))
    assert mismatch==["AssertionError","nextn mismatch: inputs=1, pool=2"] and not moved

    return {"registration_partial":list(partial),"error":err,"registered_tensor_count":len(final),"registered_names":list(final),
            "state_dict":list(model.state_dict()),"same_output_on_second_call":True,"first_pool_fixes_capacity":[len(first.num_verified_tokens),first.verified is None],
            "zero_topk_forms":{"model_max_zero":None,"explicit_zero":list(zero.sampled.topk_tokens.logps.shape)},
            "pool_mismatch":mismatch}


def logits_cases(api):
    src=(api._sealed_root/MASK).read_text()
    tree=ast.parse(src)
    fn=next(n for n in tree.body if getattr(n,"name",None)=="apply_token_bitmask_ref")
    ns={"torch":torch,"_BITS_PER_BLOCK":32}
    exec(compile(ast.get_source_segment(src,fn),MASK,"exec"),ns)
    reference=ns["apply_token_bitmask_ref"]
    embeddings=torch.tensor([[1,0],[0,1],[1,1],[-1,1],[1,-1]],dtype=torch.bfloat16)
    hidden=torch.tensor([[1,2],[-1,3]],dtype=torch.bfloat16)
    control=NS(bitmask=torch.tensor([[29],[30]],dtype=torch.int32))
    rows=torch.tensor([True,False])
    model=api.TargetSampling(5,2,torch.nn.Identity())
    def gemm(x,weight,out):
        out.copy_(x.float()@weight.float().mT)
    def exposed(x):
        return [[str(float(v)) if torch.isinf(v) else float(v) for v in row] for row in x]
    result={}
    with patch.object(api._sampler_utils,"bf16_gemm_nt",gemm),patch.object(api,"apply_token_bitmask",reference):
        for case,mask,selected,blacklist in (("unmasked",None,None,None),("unmasked-with-blacklist",None,None,[0]),
                    ("row-mask",control,rows,None),("row-mask-and-blacklist",control,rows,[0]),
                    ("padding",NS(bitmask=torch.ones((3,1),dtype=torch.int32)),torch.zeros(2,dtype=torch.bool),None)):
            out=torch.full((2,7),123.,dtype=torch.float32)
            target=out[:,:5]
            moved=api.Movable(hidden)
            x=model.forward_logits(embeddings,moved,mask,row_mask=selected,out=target,
                    blacklist=None if blacklist is None else torch.tensor(blacklist))
            assert x is target and not moved and (out[:,5:]==123).all()
            expected=hidden.float()@embeddings.float().mT
            if mask is not None:
                if blacklist is not None: expected[:,blacklist]=-torch.inf
                reference(expected,mask.bitmask[:2],row_mask=selected)
            assert torch.equal(expected,x)
            result[case]=exposed(x)
        for case,mask,sel,size,bl in (("missing-rowmask",control,None,5,None),("missing-bitmap",NS(bitmask=None),rows,5,None),
                   ("short-bitmap",NS(bitmask=control.bitmask[:1]),rows,5,None),("short-output",control,rows,4,None),
                   ("out-of-range-blacklist",control,rows,5,[8])):
            target=torch.full((2,size),123.,dtype=torch.float32)
            moved=api.Movable(hidden)
            error=capture(lambda:model.forward_logits(embeddings,moved,mask,row_mask=sel,out=target,
                     blacklist=None if bl is None else torch.tensor(bl)))
            assert not moved
            if case=="out-of-range-blacklist":
                assert torch.equal(target,hidden.float()@embeddings.float().mT)
            else:
                assert torch.all(target==123)
            result[case]={"error":error,"output":exposed(target)}
    return result


def run(api):
    with torch.inference_mode(),api._cpu_storage():
        cases = {}
        for steps,k,add in product((0,2),(None,0,3),(False,True)):
            cases[f"steps={steps}/topk={k}/extras={add}"]=geometry(api,3,9 if steps else 3,steps,k,add,bool(steps) and add,bool(steps) and add)
        cases["empty-speculative"]=geometry(api,0,0,2,0,True,True,True)
        cases["empty-ordinary"]=geometry(api,0,0,0,None,False,False,False)
        cases["constructor-limits"]=constructor_limits(api)
        cases["registration"]=registry(api)
        cases["forward-logits"]=logits_cases(api)
    return cases
