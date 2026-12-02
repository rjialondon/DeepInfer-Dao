"""Exercise MQA candidate creation and reuse against DeepGEMM references on CPU."""
import ast
from contextlib import ExitStack, contextmanager
from functools import lru_cache
import hashlib
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

DG = "vendor/DeepGEMM/tests/test_attention.py"
MATH = "vendor/DeepGEMM/deep_gemm/utils/math.py"
CANDIDATES = "deepinfer/model_executor/layers/tilelang_ops/candidate_blocks.py"
SLOTS = "deepinfer/model_executor/layers/tilelang_ops/flash_mla_utils.py"


@lru_cache(maxsize=4)
def references(project, reference):
    ns = {"torch":torch,"JIT_DRY_RUN":False}
    exec(compile((reference/MATH).read_bytes(), MATH, "exec"), ns)
    for path, names in ((DG, ("ref_mqa_logits","ref_paged_mqa_logits")),
                        (CANDIDATES, ("_check_inputs","candidate_block_max_ref","get_candidate_compact_lens_ref","restore_candidate_indices_inplace_ref")),
                        (SLOTS, ("convert_kv_index_ref",))):
        root = reference if path == DG else project
        text = (root / path).read_text()
        body=[ast.get_source_segment(text,n) for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name in names]
        assert len(body)==len(names)
        fragment="\n\n".join(body)
        if path==DG:
            # The prefill reference has three literal CUDA allocations. Only their device changes.
            assert fragment.count("device='cuda'")==3
            fragment=fragment.replace("device='cuda'","device=q.device")
        exec(compile(fragment,path,"exec"),ns)
    return NS(**{n:f for n,f in ns.items() if callable(f)})


def bits(t):
    data=t.detach().cpu().contiguous().view(torch.uint8).flatten().tolist()
    return {"shape":list(t.shape),"dtype":str(t.dtype),"sha256":hashlib.sha256(bytes(data)).hexdigest()}


class Fixture:
    """CPU reference boundary with real packed E2M1 values and UE8M0 scales."""
    def __init__(self,api,n=17,max_kv=640,logical_dim=128,heads=2,page=16,gpu=True):
        self.api,self.n,self.max_kv=api,n,max_kv
        self.dim,self.heads,self.page,self.gpu=logical_dim,heads,page,gpu
        self.ref=references(Path(api._sealed_root), Path(api._reference_root))
        self.trace=[]
        self.scores=[]
        self.inject=None

    def mark(self, tag, *details):
        self.trace.append([tag,*details])
        if self.inject==tag:
            raise RuntimeError("injected "+tag)

    def pack(self,x):
        d=x.shape[-1]
        v,s=self.ref.per_token_cast_to_fp4(x.reshape(-1,d),True,gran_k=32,use_packed_ue8m0=True)
        return v.reshape(*x.shape[:-1],d//2), s.reshape(*x.shape[:-1],s.shape[-1])

    def unpack(self,pair):
        values,sf=pair
        if sf is None:
            return values.float()
        d=values.shape[-1]
        values=values.reshape(-1,d).contiguous().view(torch.int8)
        sf=sf.reshape(values.size(0),-1).contiguous().view(torch.int32)
        decoded=self.ref.cast_back_from_fp4(values,sf,gran_k=32,use_packed_ue8m0=True)
        return decoded.reshape(*pair[0].shape[:-1],2*d)

    def planes(self,cache):
        num_pages,size=cache.shape[:2]
        data_width=self.dim//2
        flat=cache.view(num_pages,-1)
        return (flat[:,:size*data_width].view(num_pages,size,data_width).view(torch.int8),
                flat[:,size*data_width:].view(num_pages,size,-1).view(torch.int32))

    def transform(self,x,*,rope_args,cast_args,norm_args=None,out_args=None):
        # This fixture supplies already positioned Q/K values. It verifies the call operands;
        # the production RoPE and RMS transform are separate dependencies.
        assert rope_args.positions.numel()==x.shape[0]
        v,s=self.pack(x)
        if out_args is None:
            self.mark("pack-query",list(v.shape),list(s.shape))
            return v,s.squeeze(-1)
        self.mark("store-index-k",out_args.slot_mapping.tolist(),norm_args is not None)
        data,scale=self.planes(out_args.kv_cache)
        slot=out_args.slot_mapping
        data[slot//self.page,slot%self.page]=v.reshape(len(slot),-1)
        scale[slot//self.page,slot%self.page]=s.reshape(len(slot),-1)

    def load(self,cache,segments,total_k,*,layout):
        self.mark("load-index-pages",total_k)
        data,scale=self.planes(cache)
        # The fixture supplies explicit logical-to-physical row IDs as its segments.
        slots=segments[:total_k].long()
        return data[slots//self.page,slots%self.page],scale[slots//self.page,slots%self.page],None

    def dense_values(self,q,kv,weights,starts,ends):
        keys=self.unpack(kv).reshape(-1,self.dim)
        query=self.unpack(q)
        values,_=self.ref.ref_mqa_logits(query,keys,weights.float(),starts,ends)
        return values

    @staticmethod
    def relative(values,starts,ends,width):
        idx=torch.arange(width)[None,:]+starts.long()[:,None]
        valid=idx<ends[:,None]
        return torch.where(valid,values.gather(1,idx.clamp(0,values.shape[1]-1)),65536.).to(torch.bfloat16)

    def log_scores(self,name,values):
        self.mark(name,*values.shape)
        self.scores.append([name,bits(values)])
        return values

    def prefill(self,q,kv,weights,ks,ke,*,max_seqlen_k):
        return self.log_scores("dense-prefill",self.relative(self.dense_values(q,kv,weights,ks,ke),ks,ke,max_seqlen_k))

    def prefill_meta(self,ks,ke,total,absolute,dtype,block_size,**kwargs):
        self.mark("sparse-prefill-meta",ks.tolist(),ke.tolist(),list(absolute.shape),sorted(kwargs))
        return NS(ks=ks,ke=ke,absolute=absolute,block_size=block_size)

    def sparse_prefill(self,q,kv,weights,meta,nblocks,size,**kwargs):
        # The unaligned prefix is measured from floor(ks / block_size); candidate ids are absolute.
        rel=(meta.absolute-meta.ks[:,None]//size)
        idx=(meta.absolute[:,:,None]*size+meta.ks[:,None,None]%size+torch.arange(size)).flatten(1).long()
        valid=(rel[:,:,None].expand(-1,-1,size).flatten(1)>=0)&(idx<meta.ke[:,None])
        full=self.dense_values(q,kv,weights,meta.ks,meta.ke)
        scores=torch.where(valid,full.gather(1,idx.clamp(0,full.size(1)-1)),65536.).to(torch.bfloat16)
        return self.log_scores("sparse-prefill",scores)

    def paged_values(self,q,cache,weights,lens,tables):
        flat=self.unpack(self.planes(cache)).unsqueeze(2)
        return self.ref.ref_paged_mqa_logits(self.unpack(q),flat,weights.float(),lens.reshape(-1,1),tables,self.max_kv)

    def decode_meta(self,klens,*args,indices):
        self.mark("dense-decode-meta",list(args),list(indices.shape))
        return NS(lens=klens)

    def sparse_decode_meta(self,klens,tables,queries,page,blocks,dtype,size):
        self.mark("sparse-decode-meta",page,size,list(blocks.shape))
        return NS(lens=klens,tables=tables,blocks=blocks)

    def paged(self,q,cache,weights,klens,tables,schedule,width,**kw):
        self.mark("paged-options",sorted(kw))
        full=self.paged_values(q,cache,weights,klens,tables)
        return self.log_scores("dense-decode",torch.where(torch.isneginf(full),65536.,full).to(torch.bfloat16))

    def sparse_paged(self,q,cache,weights,schedule,nblocks,size):
        m=schedule
        full=self.paged_values(q,cache,weights,m.lens,m.tables)
        i=(m.blocks[:,:,None]*size+torch.arange(size)).flatten(1).long()
        valid=(i>=0)&(i<m.lens[:,None])
        return self.log_scores("sparse-decode",torch.where(valid,full.gather(1,i.clamp(0,full.shape[1]-1)),65536.).to(torch.bfloat16))

    def select(self,scores,count,*,sorted,end,indices_type,sorted_index,idx_oob_fill_value,return_value,
               output_idx=None,output_idx_offset=None):
        assert not sorted and sorted_index and not return_value and indices_type==torch.int32 and idx_oob_fill_value==-1
        self.mark("topk",count,end.tolist(),output_idx_offset.tolist() if output_idx_offset is not None else None)
        answer=(output_idx if output_idx is not None else torch.empty((scores.size(0),count),dtype=indices_type))
        answer.fill_(-1)
        for row,limit in enumerate(end.tolist()):
            # Equal scores use increasing input index in this CPU oracle.
            picked=torch.argsort(scores[row,:limit],descending=True,stable=True)[:count].sort().values
            if output_idx_offset is not None:
                picked=picked+output_idx_offset[row]
            answer[row,:len(picked)]=picked
        return None,answer

    def restore(self,idx,blocks,size,offset=None):
        self.mark("restore",size,offset.tolist() if offset is not None else None)
        self.ref.restore_candidate_indices_inplace_ref(idx,blocks,size,offset)

    def convert(self,idx,size,valid,tables):
        self.mark("convert",size,valid.flatten().tolist())
        prefix=torch.arange(idx.size(-1),device=idx.device)[None,None,:]<valid.unsqueeze(-1)
        if ((idx<0)&prefix).any():
            raise ValueError("invalid index in valid prefix")
        # The reference gathers before masking. Only inactive suffix entries use the safe lookup.
        safe=torch.where(prefix,idx,0)
        idx.copy_(self.ref.convert_kv_index_ref(safe,size,valid,tables))

    def compact_lens(self,blocks,lens,size):
        self.mark("compact-lengths",size)
        return self.ref.get_candidate_compact_lens_ref(blocks,lens,size)

    @contextmanager
    def record(self,name,**kw):
        self.mark("timer-enter",name)
        try:
            yield
        finally:
            self.mark("timer-exit",name)

    def patches(self):
        gemm=NS(fp8_fp4_mqa_logits=self.prefill,get_sparse_mqa_logits_metadata=self.prefill_meta,
                fp8_fp4_sparse_mqa_logits=self.sparse_prefill,get_paged_mqa_logits_metadata=self.decode_meta,
                get_paged_sparse_mqa_logits_metadata=self.sparse_decode_meta,fp8_fp4_paged_mqa_logits=self.paged,
                fp8_fp4_paged_sparse_mqa_logits=self.sparse_paged,get_num_sms=lambda:12)
        replacements=dict(deep_gemm=gemm,topk=self.select,load_paged_kv_cache=self.load,
                          candidate_block_max=self.ref.candidate_block_max_ref,get_candidate_compact_lens=self.compact_lens,
                          restore_candidate_indices_inplace=self.restore,convert_kv_index=self.convert,
                          fused_norm_rope_cast_store_kvcache=self.transform,PLATFORM=NS(is_gpu=self.gpu,is_npu=not self.gpu),
                          get_enable_timer_layer=lambda i:(i,i,[i]),cuda_timer=self,cuda_graph_timer=self)
        stack=ExitStack()
        for k,v in replacements.items():
            stack.enter_context(patch.object(self.api,k,v))
        return stack

    def layer(self,role="ordinary",store_index_k=True,shared=False):
        m=self.api.MQA.__new__(self.api.MQA)
        torch.nn.Module.__init__(m)
        m.layer_idx={"ordinary":2,"source":3,"consumer":4}[role]
        m.use_candidate_topk=role=="consumer"
        m.is_candidate_topk_source=role=="source"
        m.candidate_topk_cfg=NS(topk_block=64,block_size=8,score_reduce="max") if role=="source" else None
        m.kv_compress_ratio,m.ratio_key=2,"2"
        m.n_head,m.head_dim,m.rope_dim,m.rope_offset=self.heads,self.dim,8,self.dim-8
        m.rotary_emb=NS(rotary_dim=8,is_neox_style=False,cos_sin_cache=torch.zeros(1))
        m.cache_format=self.api.FP4_INDEX_KV_FORMAT
        m.max_kv_len,m.topk_tokens,m.compute_chunk_size=self.max_kv,8,8
        m.use_shared_index_k,m.store_index_k=shared,store_index_k
        if store_index_k:
            m.index_k_module=NS(forward_pre_norm=lambda x:x,norm=NS(weight=torch.ones(self.dim),variance_epsilon=1e-6))
        return m

    def inputs(self,prompt):
        n=self.n
        pages=self.max_kv//self.page
        # Two disjoint logical sequences draw rows from the same physical KV pool in different orders.
        table0=torch.arange(pages-1,-1,-1,dtype=torch.int32)
        table1=torch.roll(torch.arange(pages,dtype=torch.int32),shifts=3)
        tables=torch.stack([table0 if i%2==0 else table1 for i in range(n)])
        gen=torch.Generator().manual_seed(8007)
        real=torch.randn((pages,self.page,self.dim),generator=gen).bfloat16()
        cache=torch.empty((pages,self.page,1,self.dim//2+4),dtype=torch.uint8)
        data,scale=self.planes(cache)
        v,s=self.pack(real);data.copy_(v);scale.copy_(s)
        q=torch.randn((n,self.heads*self.dim),generator=gen).bfloat16()
        weights=(torch.rand((n,self.heads),generator=gen)*1.5+.25).bfloat16()
        lens=torch.tensor(([0,1,2,7,8,18,63,104,self.max_kv-1]*((n+8)//9))[:n],dtype=torch.int32)
        starts=torch.tensor([(i%2)*(self.max_kv+3)+3 for i in range(n)],dtype=torch.int32)
        packed_segments=torch.zeros(2*self.max_kv+6,dtype=torch.int32)
        offsets=torch.arange(self.page,dtype=torch.int32)
        for offset,table in ((3,table0),(self.max_kv+6,table1)):
            packed_segments[offset:offset+self.max_kv]=(table[:,None]*self.page+offsets).flatten()
        md=NS(is_prompt=prompt,ks={"2":starts},ke={"2":starts+lens},klen={"2":lens},positions=torch.arange(n),
              positions_c={"2":torch.arange(n)},slot_mapping_store_ca={"2":torch.arange(n,dtype=torch.int32)},
              load_segments_ca={"2":packed_segments},total_k_compressed={"2":len(packed_segments)},
              query_indices=torch.arange(n,dtype=torch.int32),block_tables=tables,mlp_relu_schedule_metadata={})
        return weights,q,cache,md


def forward_index(f,model,weights,q,cache,md,rt,store=False,k_input=None):
    return model(weights,q,k_input,kv_cache=cache,input_metadata=md,store_kv=store,cross_layer_runtime=rt)


def independent(f,weights,q,cache,md,blocks=None,block_size=8):
    """Directly score each row's eligible physical keys, skipping the production chunking and metadata."""
    key=f.unpack(f.planes(cache))
    query=f.unpack(f.pack(q.reshape(f.n,f.heads,f.dim)))
    outputs=[]
    for r,length in enumerate(md.klen["2"].tolist()):
        if blocks is None:
            eligible=list(range(length))
        else:
            eligible=[t for b in blocks[r].tolist() if b>=0 for t in range(b*block_size,min((b+1)*block_size,length))]
        local=torch.tensor(eligible,dtype=torch.int64)
        table=md.block_tables[r]
        physical=table[local//f.page].long()*f.page+local%f.page
        logits=(key[physical//f.page,physical%f.page]@query[r].T).clamp_min(0)
        logits=(logits*weights[r].float()).sum(-1).bfloat16()
        scores=logits.float().tolist()
        order=sorted(range(len(scores)),key=lambda j:(-scores[j],j))[:8]
        indices=sorted(eligible[j] for j in order)
        if md.is_prompt:
            idx=[x+md.ks["2"][r].item() for x in indices]
        else:
            idx=[table[x//f.page].item()*f.page+x%f.page for x in indices]
        outputs.append(idx+[-1]*(8-len(idx)))
    return torch.tensor(outputs,dtype=torch.int32)


def chain(api,prompt,gpu):
    f=Fixture(api,gpu=gpu)
    w,q,cache,md=f.inputs(prompt)
    runtime=api.CrossLayerRuntime()
    runtime.candidate_mqa_schedule_metadata["stale"]=torch.empty(0)
    runtime.candidate_mqa_lens=torch.full((f.n,),-13)
    src=f.layer("source",shared=True)
    consumer=f.layer("consumer",store_index_k=False,shared=True)
    dense=f.layer("ordinary",shared=False)
    k_input=torch.arange(f.n*f.dim).reshape(f.n,f.dim).remainder(7).bfloat16()-3
    with f.patches():
        first=forward_index(f,src,w,q,cache,md,runtime,store=True,k_input=k_input)
        assert torch.equal(first,independent(f,w,q,cache,md))
        assert "stale" not in runtime.candidate_mqa_schedule_metadata and runtime.candidate_mqa_lens is None
        blocks=runtime.block_candidate_idxs
        assert blocks.shape==(f.n,64) and torch.all(blocks[0]==-1)
        row=8
        valid=md.klen["2"][row].item()
        last=(valid-1)//8
        chosen=blocks[row].tolist()
        assert chosen==sorted(chosen) and last in chosen and len(set(chosen))==64
        omitted=next(b for b in range(last) if b not in chosen)
        target=omitted*8
        physical=md.block_tables[row,target//f.page].item()*f.page+target%f.page
        key=f.unpack(f.planes(cache))[physical//f.page,physical%f.page]
        w2,q2=w.clone(),q.clone()
        q2[row].zero_()
        q2[row,:f.dim]=key
        w2[row]=torch.tensor([1,0])
        after=forward_index(f,consumer,w2,q2,cache,md,runtime)
        expected=independent(f,w2,q2,cache,md,blocks)
        assert torch.equal(after,expected)
        full=forward_index(f,dense,w2,q2,cache,md,runtime)
        assert torch.equal(full,independent(f,w2,q2,cache,md))
        target_output=md.ks["2"][row].item()+target if prompt else physical
        assert target_output in full[row].tolist() and target_output not in after[row].tolist()
        old_lens=runtime.candidate_mqa_lens
        old_schedules=dict(runtime.candidate_mqa_schedule_metadata)
        hits=f.trace.count(["compact-lengths",8])
        assert hits==1 and len(old_schedules)==(3 if prompt else 1)
        again=forward_index(f,consumer,w2,q2,cache,md,runtime)
        assert old_lens is runtime.candidate_mqa_lens and f.trace.count(["compact-lengths",8])==hits
        assert all(runtime.candidate_mqa_schedule_metadata[k] is v for k,v in old_schedules.items())
        assert torch.equal(again,after)
        if prompt:
            assert sum(row[0]=="load-index-pages" for row in f.trace)==2
        # New source pass replaces candidates and drops the preceding compact-length / schedule group.
        forward_index(f,src,w,q,cache,md,runtime)
        assert runtime.candidate_mqa_lens is None and not runtime.candidate_mqa_schedule_metadata
        assert runtime.block_candidate_idxs is not blocks
    return {"device_argument_branch":"gpu" if gpu else "npu","phase":"prefill" if prompt else "decode",
            "chunk_size":src.compute_chunk_size,"row_lens":md.klen["2"].tolist(),"score_rows":f.scores,
            "selected_source":first.tolist(),"selected_consumer":after.tolist(),"pruned_example":{
            "row":row,"length":valid,"omitted_logical_block":omitted,"target_output":target_output,
            "dense":full[row].tolist(),"restricted":after[row].tolist()},
            "stored_fp4_cache":bits(cache),"compact_lens":old_lens.tolist(),"cache_keys":[str(k) for k in old_schedules],
            "trace":f.trace,"three_snapshots_checked":True}


def partial_failure(api):
    f=Fixture(api); w,q,cache,md=f.inputs(True)
    layer=f.layer("source",shared=True)
    rt=api.CrossLayerRuntime()
    original=f.prefill
    count=0
    def second(*a,**k):
        nonlocal count
        count+=1
        if count==2:
            raise ValueError("boundary after first query chunk")
        return original(*a,**k)
    with patch.object(f,"prefill",second),f.patches():
        try:
            forward_index(f,layer,w,q,cache,md,rt)
        except ValueError as e:
            assert str(e)=="boundary after first query chunk"
        else:
            raise AssertionError("second-chunk exception was swallowed")
        partial=rt.block_candidate_idxs.clone()
        assert torch.any(partial[:8]!=-1) and torch.all(partial[8:]==-1)
        assert f.trace[-1][0]=="timer-exit"
        full=forward_index(f,layer,w,q,cache,md,rt)
        assert torch.equal(full,independent(f,w,q,cache,md))
    return {"partial":bits(partial),"filled_in_first_chunk":int((partial[:8]>=0).sum()),
            "filled_after_first_chunk":int((partial[8:]>=0).sum()),"recovered_indices":bits(full)}


def zero_prefill(api):
    f=Fixture(api); model=f.layer()
    k=torch.zeros(1,64,dtype=torch.int8); sf=torch.zeros(1,1,dtype=torch.int32)
    metadata=NS(ks={"2":torch.empty(0,dtype=torch.int32)},klen={"2":torch.empty(0,dtype=torch.int32)})
    with f.patches():
        result=model._topk_prefill(torch.empty(0,2,64,dtype=torch.int8),None,torch.empty(0,2),
                                  k,sf,metadata)
    assert result.shape==(0,8) and result.dtype==torch.int32 and not f.scores
    return {"shape":list(result.shape),"trace":f.trace}


def run(api):
    previous=torch.get_num_threads();torch.set_num_threads(1)
    try:
        with torch.inference_mode():
            results={f"{phase}-{platform}":chain(api,phase=="prefill",platform=="gpu")
                     for phase in ("prefill","decode") for platform in ("gpu","npu")}
            results["second-chunk-error"]=partial_failure(api)
            results["empty-prefill"]=zero_prefill(api)
        return results
    finally:
        torch.set_num_threads(previous)

def page_tail(api):
    """Probe the upstream CPU page-table reference before and after suffix masking."""
    fixture = Fixture(api)
    table = torch.tensor([[7]], dtype=torch.int32)
    valid = torch.tensor([[1]], dtype=torch.int32)
    cases = {}
    for name, pair in (("padding", [2, -1]), ("safe-padding", [2, 0]),
                       ("valid-negative", [-1, 0]), ("valid-negative-two", [-2, 0])):
        indices = torch.tensor([[pair]], dtype=torch.int32)

        def guarded():
            output = indices.clone()
            fixture.convert(output, 4, valid, table)
            return output

        def direct():
            return fixture.ref.convert_kv_index_ref(indices, 4, valid, table)

        row = {"input": indices.tolist(), "valid_length": valid.tolist(),
               "block_table": table.tolist(), "page_size": 4}
        for side, probe in (("cpu_reference", direct), ("guarded_reference", guarded)):
            try:
                row[side] = {"output": probe().tolist()}
            except (RuntimeError, ValueError) as error:
                row[side] = {"error": type(error).__name__, "message": str(error)}
        cases[name] = row

    assert cases["padding"]["cpu_reference"].get("error") == "RuntimeError"
    assert cases["padding"]["guarded_reference"] == {"output": [[[30, -1]]]}
    assert cases["safe-padding"]["cpu_reference"] == cases["padding"]["guarded_reference"]
    for key in ("valid-negative", "valid-negative-two"):
        assert cases[key]["guarded_reference"] == {"error": "ValueError", "message": "invalid index in valid prefix"}
    return cases
