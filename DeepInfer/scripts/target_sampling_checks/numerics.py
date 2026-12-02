"""在 CPU 上执行随仓数值参照，核对采样、重采样、逐请求前缀与共享输出。"""
import ast
from contextlib import ExitStack, contextmanager
from dataclasses import fields, is_dataclass, replace
import math
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

OPS = "deepinfer/model_executor/layers/tilelang_ops/"
UTILS = "deepinfer/model_executor/layers/sampler_utils.py"
FILES = [UTILS, *(OPS + n + ".py" for n in ("common","fused_sample","random_sampling","sampler",
                                              "sum_smaller_probs","cuda/random_sampling","cuda/sampler","cuda/fused_sample"))]


def bind(root, name, symbols, ns):
    path = root / (OPS + name + ".py")
    nodes = ast.parse(path.read_bytes()).body
    found = []
    for n in nodes:
        if isinstance(n, ast.FunctionDef) and n.name in symbols:
            found.append(n)
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id in symbols:
            found.append(n)
    assert len(found) == len(symbols), (name,symbols)
    text = "from __future__ import annotations\n" + ast.unparse(ast.Module(body=found,type_ignores=[]))
    exec(compile(text,str(path),"exec"),ns)


def references(api):
    ns = {"torch":torch,"math":math, "SamplingKernelInputs":api._sampling_inputs.SamplingKernelInputs}
    bind(api._sealed_root,"common",{"REJECTION_MAX_MASS","DRAFT_POS_HASH_MUL"},ns)
    ns["Config"] = lambda vocab,threads,bd,scale_bits=31:NS(acc_slots=bd,scale_bits=scale_bits)
    ns["tilelang"] = NS(next_power_of_2=lambda v: 1 << (v-1).bit_length())
    bind(api._sealed_root,"cuda/random_sampling",{"sampling_config_tl"},ns)
    ns["ops"] = NS(sampling_config_tl=ns["sampling_config_tl"])
    bind(api._sealed_root,"random_sampling",{"float_to_fixed_ref","_philox4x32_ref","_rejection_target_ref",
                                             "rejection_sampling_ref","i64","urshift","_splitmix64","_hash_to_uniform",
                                             "random_sampling_ref"},ns)
    bind(api._sealed_root,"sampler",{"map_lookup_ref","remap_draft_topk_ref","get_accept_result_ref","finalize_sampling_ref"},ns)
    bind(api._sealed_root,"sum_smaller_probs",{"sum_smaller_probs_ref"},ns)
    bind(api._sealed_root,"fused_sample",{"apply_top_p_top_k_ref","fused_sample_ref","_MTP_SEED_OFFSET"},ns)
    def seeded(probs,seeds,positions,is_nextn_predict=False):
        # Translate randint(uint32) and the two-level CDF order from cuda/random_sampling.py.
        weights = ns["float_to_fixed_ref"](probs)
        total = weights.sum(-1)
        if total.numel() and not bool(torch.all((total > 0) & (total < 2**32))):
            raise ValueError("fresh sample has invalid fixed-point mass")
        if not len(total):
            return torch.empty(0,dtype=torch.int32)
        groups = ns["sampling_config_tl"](probs.size(1)).acc_slots
        order = [i for g in range(groups) for i in range(g,probs.size(1),groups)]
        cdf = weights[:,order].cumsum(-1)
        seq = positions.to(torch.int64)*3 + int(is_nextn_predict)
        threshold = ((2**32-1)//total)*total
        pending = torch.ones(len(total),dtype=torch.bool)
        draws = torch.zeros_like(total)
        counter = 0
        while pending.any():
            for word in ns["_philox4x32_ref"](seeds,seq,counter):
                used = pending & (word < threshold)
                draws[used] = word[used] % total[used]
                pending &= ~used
            counter += 1
        selected = (cdf > draws[:,None]).long().argmax(-1)
        return torch.tensor(order,dtype=torch.int32)[selected]
    ns["random_sampling"] = seeded
    ns["rejection_sampling"] = ns["rejection_sampling_ref"]
    return NS(**{key:v for key,v in ns.items() if key != "__builtins__"})


def cpu_topk(scores,k,sorted_output=True,*,indices_type=torch.int32):
    # The external DeepSelect call permits unspecified ordering when sorted_output is false.
    # Use the same descending value/ascending original column order for every reference run.
    ids = torch.argsort(scores,dim=-1,descending=True,stable=True)[:,:k]
    return scores.gather(-1,ids),ids.to(indices_type)


def live_layout(rows, ftp):
    q = int((rows>=0).sum())
    assert (rows[:q]>=0).all() and (rows[q:]==-1).all()
    req = int(rows[:q].max())+1 if q else 0
    assert (ftp[req:]==q).all()
    return q,req


def fill_output(buffer,expected):
    for item in fields(expected):
        a,b = getattr(buffer,item.name),getattr(expected,item.name)
        if isinstance(b,torch.Tensor):
            assert a.dtype == b.dtype and a.shape[0] >= len(b)
            a[:len(b)].copy_(b)
        elif is_dataclass(b):
            fill_output(a,b)


@contextmanager
def patches(api):
    ref = references(api)
    def accept(raw,golden,pool,indices,candidates,verify,ftp,req,*,num_steps,confidence_pool,predicted_accept_rates_out):
        q,n = live_layout(req,ftp)
        gather = indices[:q].long()
        confidence = confidence_pool[gather] if confidence_pool is not None else None
        tokens,accepted,final,rates = ref.get_accept_result_ref(raw[:q],golden[:q],pool[gather],candidates[:q],
                                         verify[:q],ftp[:n],req[:q],num_steps=num_steps,confidence=confidence)
        if rates is not None:
            predicted_accept_rates_out.copy_(rates)
        def pad(t,fill):
            return torch.nn.functional.pad(t,(0,len(raw)-q),value=fill)
        return pad(tokens,-1),pad(accepted,False),pad(final,False),predicted_accept_rates_out
    def finalize(tokens,logps,smaller,top_values,top_ids,*,verification_result,out_buffer):
        v = verification_result
        if v is None:
            result=ref.finalize_sampling_ref(tokens,logps,smaller,top_values,top_ids)
        else:
            q,n=live_layout(v.row_to_req,v.first_token_positions)
            def cut(x,k):
                return None if x is None else x[:k]
            live = replace(v,effective_accept=v.effective_accept[:q], is_final=v.is_final[:q],
                           first_token_positions=v.first_token_positions[:n], seqlens_q=v.seqlens_q[:n],
                           row_to_req=v.row_to_req[:q], is_verify=v.is_verify[:q],
                           draft_token_logprobs=cut(v.draft_token_logprobs,q), stop_token_ids=cut(v.stop_token_ids,n))
            result=ref.finalize_sampling_ref(tokens[:q],logps[:q],cut(smaller,q),cut(top_values,q),cut(top_ids,q),
                                             verification_result=live)
            # CUDA finalize writes masked values to verified padding rows, preserving inactive request storage.
            ver=out_buffer.verified
            ver.token_ids[q:].fill_(-1)
            for tensor in (ver.token_logprobs,ver.sum_smaller_probs,ver.topk_tokens.logps,ver.topk_tokens.tokens):
                if tensor is not None:
                    tensor[q:].zero_()
            if v.draft_token_logprobs is not None:
                out_buffer.accepted_token_last_logprobs[q:].copy_(v.draft_token_logprobs[q:])
        fill_output(out_buffer,result)
    ref.topk = cpu_topk
    def fused(logits, inputs, *, candidate_token_ids_out=None, token_index=None, sample_position_offsets=None,
              sample_position_delta=0, **kwargs):
        if sample_position_offsets is not None or sample_position_delta:
            pos = inputs.sample_positions.long() + sample_position_delta * ref.DRAFT_POS_HASH_MUL
            if sample_position_offsets is not None:
                pos += sample_position_offsets.long()
            inputs = api._sampling_inputs.SamplingKernelInputs(logits=inputs.logits,seq_seeds=inputs.seq_seeds,sample_positions=pos)
        lp, ids, accepted, draft_lp = ref.fused_sample_ref(logits.clone(), inputs, **kwargs)
        if token_index is not None:
            ids = token_index.gather(1, ids[:,None].long()).squeeze(1)
        if candidate_token_ids_out is not None:
            candidate_token_ids_out.copy_(ids)
            ids = candidate_token_ids_out
        return lp, ids, accepted, draft_lp
    ref.fused_sample = fused
    utils = api._sampler_utils
    with ExitStack() as stack:
        for obj, ops in ((utils,dict(topk=cpu_topk,fused_sample=fused,
                                     map_lookup=ref.map_lookup_ref,remap_draft_topk=ref.remap_draft_topk_ref)),
                         (api,dict(process_sampling=utils.process_sampling,prepare_top_info=utils.prepare_top_info,
                                   map_lookup=ref.map_lookup_ref,get_accept_result=accept,finalize_sampling=finalize,
                                   get_sum_smaller_probs=ref.sum_smaller_probs_ref))):
            for key,val in ops.items():
                stack.enter_context(patch.object(obj,key,val))
        ref.process_sampling = utils.process_sampling
        ref.prepare_top_info = utils.prepare_top_info
        yield ref

def philox(seed, seq, counter):
    """Scalar cuRAND Philox4x32-10 for an independently computed expected stream."""
    u = (1<<32)-1
    a,b,c,d = counter&u,counter>>32,seq&u,(seq>>32)&u
    k,l = seed&u,(seed>>32)&u
    for _ in range(10):
        lo = a*0xd2511f53
        hi = c*0xcd9e8d57
        a,b,c,d = (hi>>32)^b^k,hi&u,(lo>>32)^d^l,lo&u
        k,l = (k+0x9e3779b9)&u,(l+0xbb67ae85)&u
    return a,b,c,d


def draw(seed, seq, mass, bits):
    cutoff = ((1<<bits)-1)//mass*mass
    counter = 0
    while True:
        a,b,c,d = philox(seed,seq,counter)
        stream = (a,b,c,d) if bits==32 else ((a<<32)|b,(c<<32)|d)
        for word in stream:
            if word<cutoff:
                return word%mass
        counter += 1


def weights_of(lp):
    return [min((1<<31)-1,math.floor(float(p)*(1<<31))) for p in torch.tensor(lp,dtype=torch.float32).exp().tolist()]


def transform(row, force, temp, top_p, top_k):
    ids=sorted(range(len(row)),key=lambda i:-row[i])[:force] if force else list(range(len(row)))
    xs=[row[i]/temp for i in ids]
    order=sorted(range(len(xs)),key=lambda i:-xs[i])
    weights=[math.exp(x-max(xs)) for x in xs]
    total=sum(weights)
    mass=0
    keep=[]
    for col in order:
        if mass <= top_p and (top_k<0 or len(keep)<top_k):
            keep.append(col)
        mass+=weights[col]/total
    masked=[x if j in keep else -math.inf for j,x in enumerate(xs)]
    # torch computes the same float32 normalization as the kernel reference; filtering above is scalar.
    lp=torch.log_softmax(torch.tensor(masked,dtype=torch.float32),-1).tolist()
    return ids,lp


def candidate(ids,lp,seed,pos,draft=None):
    w=weights_of(lp)
    mass=sum(w)
    if draft is None:
        target=draw(seed,3*pos,mass,32)
        for col,weight in enumerate(w):
            if target<weight:
                return ids[col],False
            target-=weight
        raise AssertionError("CDF ended early")
    # The fixture draft is concentrated on one token. Each rejected case has a
    # single positive residual token, giving an oracle independent of the reference tree.
    q=(1<<31)-1
    wd=w[ids.index(draft)] if draft in ids else 0
    pick = draw(seed,3*pos+2,mass*q,64)
    if draft not in ids:
        # All draft mass is the outside leaf. Its paired interval belongs to
        # the first in-vocabulary CDF crossing, in the small case's column order.
        for tok, weight in zip(ids,w,strict=True):
            if pick < weight*q:
                return tok,False
            pick -= weight*q
        raise AssertionError("outside transfer ended early")
    if pick < wd*q:
        return draft,True
    eligible=[i for i,ww in zip(ids,w,strict=True) if ww and i!=draft]
    assert len(eligible)==1,eligible
    return eligible[0],False


def unpack_fields(obj):
    if is_dataclass(obj):
        return {v.name:unpack_fields(getattr(obj,v.name)) for v in fields(obj)}
    if isinstance(obj,torch.Tensor):
        return unpack_fields(obj.tolist())
    if isinstance(obj,list):
        return [unpack_fields(x) for x in obj]
    if isinstance(obj,float) and not math.isfinite(obj):
        return str(obj)
    return obj


def compare(t, data):
    assert t is not None
    want=torch.tensor(data,dtype=t.dtype)
    assert want.shape==t.shape
    torch.testing.assert_close(t,want,rtol=2e-6,atol=2e-6)


def payload(info,idx,lp,force,small,top):
    token=info[0]
    col=idx.index(token) if token in idx else None
    less=0.
    if col is not None:
        less=sum(math.exp(value) for j,value in enumerate(lp) if value<lp[col] or (value==lp[col] and j<=col))
    best=sorted(range(len(lp)),key=lambda j:-lp[j])[:top]
    return (token, lp[col] if col is not None else -math.inf, less,
            [lp[j] for j in best],[idx[j] for j in best])


def check_sampled(value,rows,small,top):
    compare(value.token_ids,[x[0] for x in rows])
    compare(value.token_logprobs,[x[1] for x in rows])
    if small:
        compare(value.sum_smaller_probs,[x[2] for x in rows])
    else:
        assert value.sum_smaller_probs is None
    assert value.topk_tokens.topk == top
    if top:
        compare(value.topk_tokens.logps,[x[3] for x in rows])
        compare(value.topk_tokens.tokens,[x[4] for x in rows])
    else:
        assert value.topk_tokens.logps is None and value.topk_tokens.tokens is None


def make_logits():
    values=torch.arange(16,dtype=torch.float32)[None].neg().repeat(6,1)-1000
    for row, peaks in enumerate(({4:1.},{7:.75,2:.25},{2:.48,11:.52},{10:1.},{8:1.},{9:.5,11:.35,1:.15})):
        for token,p in peaks.items():
            values[row,token]=math.log(p)
    return values


def kernel(api,seeds,positions,temps,ps,ks):
    defs=api._sampling_inputs
    return defs.SamplingKernelInputs(logits=defs.LogitsTransformInputs(
        temperatures=torch.tensor(temps,dtype=torch.float32),top_ps=torch.tensor(ps,dtype=torch.float32),
        top_ks=torch.tensor(ks,dtype=torch.int32)),
        seq_seeds=torch.tensor(seeds,dtype=torch.uint64), sample_positions=torch.tensor(positions,dtype=torch.int32))


def one(api,*,force,spec,prefill=False,small=True,top=2,seed=1,golden=False,confidence=True,filters=False,outside=False):
    ns=api._sampling_inputs
    logits=make_logits()
    Q=len(logits)
    row_to_req=[0,0,0,1,1,1]
    verify=[True,True,False,True,True,False]
    forced=[-1]*Q
    if golden:
        forced[3:5]=[4,15]
    temps=[1,.82,1.5,1.,2.,.52] if filters else [1.]*Q
    ps=[.87,.5,1.,1.,.9,.8] if filters else [1.]*Q
    ks=[1,3,2,1,1,2] if filters else [-1]*Q
    seeds=[seed+i*1007 for i in range(Q)]
    positions=[7,19,5,8,4,21]
    k=kernel(api,seeds,positions,temps,ps,ks)
    draft=[4,15 if outside else 2,8,4,8,9]
    pool=None
    buffer=None
    if spec:
        # Pool row indices deliberately interleave two requests and wrap the table.
        read=[3,6,2,5,0,4]
        conf=[.5,.75,.25,.375,.625,.875]
        pool=NS(token_ids=torch.zeros(7,dtype=torch.int32),logprobs=torch.full((7,force or 16),-torch.inf),
                logprobs_index=torch.zeros((7,force),dtype=torch.int32) if force else None,
                confidence=torch.zeros(7) if confidence else None,has_confidence=confidence,nextn=2)
        for r,slot in enumerate(read):
            tid=draft[r]
            pool.token_ids[slot]=tid
            if force:
                vocab=[tid]+[i for i in range(16) if i!=tid][:force-1]
                pool.logprobs_index[slot]=torch.tensor(vocab,dtype=torch.int32)
                pool.logprobs[slot,0]=0.
            else:
                pool.logprobs[slot,tid]=0.
            if confidence: pool.confidence[slot]=conf[r]
        inputs=ns.TargetSamplingInputs(kernel=k,first_token_positions=torch.tensor([0,3],dtype=torch.int32),
                     seqlens_q=torch.tensor([3,3],dtype=torch.int32),golden_output=torch.tensor(forced,dtype=torch.int32),
                     nextn_tokens=2,mtp_info_read_rows=torch.tensor(read,dtype=torch.int32),
                     stop_token_ids=torch.tensor([[4,-1],[15,8]],dtype=torch.int32),
                     row_to_req=torch.tensor(row_to_req,dtype=torch.int32),is_verify=torch.tensor(verify))
    elif prefill:
        inputs=ns.DriverSamplingInputs(kernel=k,golden_output=torch.tensor(forced,dtype=torch.int32) if golden else None)
    else:
        inputs=ns.TargetSamplingInputs(kernel=k,first_token_positions=torch.arange(Q,dtype=torch.int32),
                     seqlens_q=torch.ones(Q,dtype=torch.int32),golden_output=torch.tensor(forced,dtype=torch.int32) if golden else None,
                     nextn_tokens=0,mtp_info_read_rows=None,stop_token_ids=None)
    if not prefill:
        buffer=api.TargetSamplingOutput.allocate(2 if spec else Q,Q,num_steps=2 if spec else 0,topk=top or None,
                    has_sum_smaller_probs=small,has_confidence=spec and confidence,has_draft_logprobs=spec and small,device="cpu")
    model=api.TargetSampling.__new__(api.TargetSampling)
    torch.nn.Module.__init__(model)
    model.force_topk,model.max_top_logprobs,model.need_sum_smaller_probs=force,top,small
    moved=api.Movable(logits.clone())
    result=model.sample(moved,inputs,pool,out_buffer=buffer)
    assert not moved
    details=[]
    rows=[]
    for r in range(Q):
        ids,lp=transform(logits[r].tolist(),force,temps[r],ps[r],ks[r])
        token,accepted=candidate(ids,lp,seeds[r],positions[r],draft[r] if spec and verify[r] else None)
        raw=token
        if forced[r]!=-1:
            token=forced[r]
            accepted=spec and verify[r] and token==draft[r]
        details.append([raw,token,accepted])
        rows.append(payload((token,),ids,lp,force,small,top))
    if spec:
        final=[]
        accepted_rows=set()
        stop=[]
        generated=[0,0]
        for r in (0,3):
            for s in range(3):
                if s<2 and details[r+s][2]:
                    accepted_rows.add(r+s)
                    generated[s]+=1
                else:
                    final.append(r+s)
                    break
            stop.append(any(rows[pos][0] in inputs.stop_token_ids[r//3].tolist() for pos in range(r,final[-1]+1)))
        ver=[x if i in accepted_rows else (-1,0.,0.,[0.]*top,[0]*top) for i,x in enumerate(rows)]
        check_sampled(result.verified,ver,small,top)
        compare(result.last_valid_offset,[final[0],final[1]-3])
        compare(result.num_generated_tokens,generated)
        compare(result.num_verified_tokens,[2,2])
        compare(result.first_token_positions,[0,3])
        if confidence:
            compare(result.predicted_accept_rates,[(conf[0]+conf[3])/2,(conf[0]*conf[1]+conf[3]*conf[4])/2])
            compare(result.emitted_stop_token,stop)
        if small:
            expected_lp=[]
            for r,v in enumerate(draft):
                ids,_=transform(logits[r].tolist(),force,temps[r],ps[r],ks[r])
                expected_lp.append(0. if v in ids else -math.inf)
            compare(result.accepted_token_last_logprobs,expected_lp)
        rows=[rows[i] for i in final]
    elif not prefill:
        compare(result.last_valid_offset,[0]*Q)
    if not prefill:
        assert result is buffer
        compare(result.sampled_token_ids_gpu,[x[0] for x in rows])
    check_sampled(result if prefill else result.sampled,rows,small,top)
    return {"raw_tokens":[x[0] for x in details],"effective_tokens":[x[1] for x in details],
            "output":unpack_fields(result),"moved":True}


def distribution(api):
    """Each of 1,024 requests has one stochastic draft row and one fresh row."""
    count, width = 1024, 16
    probs = torch.tensor([.25,.75]); draft_probs = torch.tensor([.75,.25])
    seeds = [r*314159+439 for r in range(count)]
    pos = [5+r%11 for r in range(count)]
    draft_mass = weights_of(draft_probs.log().tolist())
    target_mass = weights_of(probs.log().tolist())
    base = torch.arange(2*count,dtype=torch.int32)
    draft, expected_accept, expected_first = [],[],[]
    for seed,position in zip(seeds,pos,strict=True):
        draft_draw = draw(seed+1000000007,3*position,sum(draft_mass),32)
        j = int(draft_draw>=draft_mass[0])
        threshold = draft_mass[j]*sum(target_mass)
        accepted = draw(seed,3*position+2,threshold,64) < target_mass[j]*sum(draft_mass)
        draft.append([2,7][j])
        expected_accept.append(accepted)
        expected_first.append([2,7][j if accepted else 1-j])
    q = 2*count
    logits = torch.full((q,width),-1000.)
    logits[0::2,2],logits[0::2,7]=probs.log()
    logits[1::2,0]=0.
    pool_lp=torch.full((q,width),-torch.inf)
    pool_lp[0::2,2],pool_lp[0::2,7]=draft_probs.log()
    pool_lp[1::2,0]=0.
    tids=torch.zeros(q,dtype=torch.int32)
    tids[::2]=torch.tensor(draft,dtype=torch.int32)
    pool=NS(logprobs=pool_lp,token_ids=tids,logprobs_index=None,has_confidence=False,confidence=None,nextn=1)
    check_kernel=kernel(api,[s for s in seeds for _ in range(2)],
                        [x for p in pos for x in (p,p+1)],[1.]*q,[1.]*q,[-1]*q)
    inputs=api.TargetSamplingInputs(kernel=check_kernel,first_token_positions=base[::2],seqlens_q=torch.full((count,),2,dtype=torch.int32),
           golden_output=torch.full((q,),-1,dtype=torch.int32),nextn_tokens=1,mtp_info_read_rows=base,
           stop_token_ids=None,row_to_req=base//2,is_verify=base%2==0)
    buf=api.TargetSamplingOutput.allocate(count,q,num_steps=1,topk=None,has_sum_smaller_probs=False,
                                         has_confidence=False,has_draft_logprobs=False,device="cpu")
    model=api.TargetSampling.__new__(api.TargetSampling)
    torch.nn.Module.__init__(model)
    model.force_topk,model.max_top_logprobs,model.need_sum_smaller_probs=0,0,False
    result=model.sample(api.Movable(logits),inputs,pool,out_buffer=buf)
    obs=result.verified.token_ids[::2]
    first=torch.where(obs!=-1,obs,result.sampled.token_ids)
    assert first.tolist()==expected_first and (obs!=-1).tolist()==expected_accept
    assert result.last_valid_offset.tolist()==list(map(int,expected_accept))
    assert result.num_generated_tokens.tolist()==[sum(expected_accept)] and result.num_verified_tokens.tolist()==[count]
    assert all(x==2 for x,ok in zip(draft,expected_accept,strict=True) if not ok)
    assert abs(expected_first.count(2)/count-.25)<.05 and abs(draft.count(2)/count-.75)<.05
    return {"requests":count,"draft_histogram":[draft.count(t) for t in (2,7)],
            "verified_output_histogram":[expected_first.count(t) for t in (2,7)],"retained":sum(expected_accept),
            "replaced":count-sum(expected_accept),"first16":expected_first[:16]}


def seed_probe(ref):
    """Compare the upstream distribution reference and a CPU replay of the CUDA draw."""
    probs = torch.tensor([[.5, .5, 0, 0, 0, 0, 0, 0]], dtype=torch.float32)
    seed = torch.tensor([6], dtype=torch.uint64)
    position = torch.tensor([0], dtype=torch.int32)
    direct = ref.random_sampling_ref(probs, seed, position)
    fixed = ref.random_sampling(probs, seed, position)
    mass = ref.float_to_fixed_ref(probs)
    scalar = draw(6, 0, int(mass.sum()), 32)
    expected = (mass.cumsum(1) > scalar).long().argmax(1)
    assert direct.tolist() == [1] and fixed.tolist() == expected.tolist() == [0]
    return {
        "probabilities": probs.tolist(), "seed": 6, "position": 0, "is_nextn_predict": False,
        "sealed_random_sampling_ref_token": direct.item(),
        "sealed_splitmix64_uniform": ref._hash_to_uniform(seed.to(torch.int64)).item(),
        "cpu_replay_of_cuda_fixed_point_token": fixed.item(), "fixed_point_weights": mass.tolist(),
        "philox_words": list(philox(6, 0, 0)), "draw": scalar,
    }


def run(api):
    settings = {
        "prefill/dense-random": dict(force=0,spec=False,prefill=True),
        "prefill/temperature-nucleus-k": dict(force=0,spec=False,prefill=True,filters=True),
        "prefill/different-seed": dict(force=0,spec=False,prefill=True,seed=8),
        "prefill/topk-golden":dict(force=8,spec=False,prefill=True,golden=True),
        "decode/fresh-topk":dict(force=8,spec=False),
        "decode/fresh-golden-outside":dict(force=8,spec=False,golden=True),
        "decode/no-optional-outputs":dict(force=0,spec=False,small=False,top=0),
        "spec/partial-reject":dict(force=0,spec=True),
        "spec/another-draw":dict(force=0,spec=True,seed=2),
        "spec/golden":dict(force=0,spec=True,golden=True),
        "spec/topk-golden":dict(force=8,spec=True,golden=True),
        "spec/outside-draft":dict(force=8,spec=True,golden=True,outside=True),
        "spec/no-optional-outputs":dict(force=0,spec=True,small=False,top=0,confidence=False),
    }
    with torch.inference_mode(),api._cpu_storage(),patches(api) as ref:
        out = {k:one(api,**options) for k,options in settings.items()}
        out["spec/1024-seeded-requests"] = distribution(api)
        out["rng/two-reference-rules"] = seed_probe(ref)
    assert out["spec/another-draw"]["output"]["last_valid_offset"]==[2,0]
    assert out["spec/partial-reject"]["output"]["last_valid_offset"]==[1,0]
    assert out["prefill/dense-random"]["raw_tokens"]!=out["prefill/different-seed"]["raw_tokens"]
    return out
