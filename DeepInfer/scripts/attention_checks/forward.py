"""Use real torch CPU payloads at the V4 and DFlash entry points; supply deterministic external operations."""
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace as NS
from unittest.mock import patch
import weakref

import torch

D = 4
RANK = 2


def rows(n, offset=0):
    return torch.arange(offset, offset+n*D, dtype=torch.float32).reshape(n,D).bfloat16()


def value(obj):
    if isinstance(obj, torch.Tensor):
        return {"dtype": str(obj.dtype), "shape": list(obj.shape), "data": obj.float().tolist()}
    if isinstance(obj, (list,tuple)):
        return [value(v) for v in obj]
    return obj


class Move:
    def __init__(self,tensor):
        self.tensor=tensor
        self.moves=0

    def move(self):
        self.moves+=1
        if self.tensor is None:
            raise RuntimeError("moved twice")
        result,self.tensor=self.tensor,None
        return result


class Stream:
    def __init__(self,fixture,name):
        self.fixture=fixture
        self.name=name

    def wait_stream(self,other):
        self.fixture.mark("wait-stream",self.name,other.name)

    def wait_event(self,event):
        self.fixture.mark("wait-event",self.name,event)


class Norm:
    def __init__(self,fixture,name):
        self.fixture=fixture
        self.name=name
        self.weight=torch.ones(D,dtype=torch.bfloat16)
        self.variance_epsilon=0.125

    def __call__(self,x,*,out=None):
        self.fixture.mark(self.name)
        result=x+1
        if out is None:
            return result
        out.copy_(result)
        return out


class Rotary:
    def __init__(self,fixture):
        self.fixture=fixture
        self.is_neox_style=True
        self.cos_sin_cache=rows(8)

    def __call__(self,positions,x,conjugate=False):
        self.fixture.mark("rotary",conjugate)
        x.add_(positions.reshape(-1,*([1]*(x.ndim-1))) * (-1 if conjugate else 1))


class Metadata(NS):
    def compute_attn_info(self,*args,**kw):
        self.fixture.mark("metadata",self.label,list(args),kw)
        self.prepared+=1


class Packed:
    def __init__(self,fixture):
        self.fixture=fixture

    def prepare_pre_norm(self,projected,state,meta,*,cp):
        self.fixture.mark("main-prepare",meta.label,cp is not None)
        def finish():
            self.fixture.mark("main-wait",meta.label)
            return projected+3
        return finish

    def forward_store_kv_cache(self,proj,cache,meta,*,return_pre_rope_kv):
        self.fixture.mark("main-store",meta.label,return_pre_rope_kv)
        n=min(proj.shape[0],cache.shape[0])
        cache[:n,0].copy_(proj[:n])
        return proj if return_pre_rope_kv else None


class Indexer:
    def __init__(self,fixture):
        self.fixture=fixture

    def __call__(self,weights,q,k,*,kv_cache,state_cache,input_metadata,store_kv,cross_layer_runtime):
        self.fixture.mark("indexer",input_metadata.label,k is not None,store_kv)
        if store_kv and k is not None:
            self.store_index_kv(k,kv_cache,state_cache,input_metadata)
        return ((weights[:,0]+q[:,0]).long()%2).reshape(-1,1)

    def store_index_kv(self,k,cache,state,meta):
        self.fixture.mark("index-store",meta.label)
        n=min(k.shape[0],cache.shape[0])
        cache[:n,0].copy_(k[:n]+1)


class Fixture:
    def __init__(self, api,*,cp=False,fast=False,fail=False):
        self.api=api
        self.cp=cp
        self.fast=fast
        self.fail=fail
        self.trace=[]
        self.operands=[]
        self.main=Stream(self,"main")
        self.aux=Stream(self,"kv")
        self.active=self.main
        self.level=0

    def mark(self,*args):
        self.trace.append(list(args))

    @contextmanager
    def cp_session(self,*,enabled):
        if self.level:
            raise RuntimeError("nested CP sessions")
        self.level+=1
        self.mark("session-enter",enabled)
        try:
            yield
        finally:
            self.level-=1
            self.mark("session-exit",enabled)

    def get_inplace_tensor(self,shape,dtype):
        self.mark("cp-space",list(shape))
        return torch.empty(shape,dtype=dtype)

    def all_gather(self,tensor):
        self.mark("cp-begin",list(tensor.shape))
        def wait():
            self.mark("cp-wait")
            return torch.cat([tensor,tensor+12])
        return wait

    def copy_all_gather_result(self,wait,out):
        self.mark("cp-copy")
        out.copy_(wait())
        return "swa-copy-done"

    @contextmanager
    def stream(self,stream):
        self.mark("stream-enter",stream.name)
        previous=self.active
        self.active=stream
        try:
            yield
        finally:
            self.active=previous
            self.mark("stream-exit",stream.name)

    @contextmanager
    def record(self,name,*,enabled,scale):
        self.mark("timer-enter",name,enabled,scale)
        try:
            yield
        finally:
            self.mark("timer-exit",name)

    def transform(self,x,*,norm_args,rope_args,cast_args=None,out_args=None):
        positions=rope_args.positions
        self.mark("transform",self.active.name,norm_args is not None,cast_args is not None,
                  "store" if isinstance(out_args,NS) else ("out" if out_args is not None else "return"),positions.tolist())
        n=x.shape[0]
        result=x.reshape(n,-1,D)+positions.reshape(-1,1,1)
        if norm_args is not None:
            result=result+1
        if isinstance(out_args,NS):
            out_args.cache.index_copy_(0,out_args.slot,result)
            return None
        if out_args is not None:
            out_args.view_as(result).copy_(result)
            return out_args.view_as(x)
        return result.view_as(x)

    def load(self,cache,segments,n,*,out):
        self.mark("cache-load",segments.tolist(),n)
        out.copy_(cache.index_select(0,segments[:n]))

    def store(self,x,cache,slots,*,swa_cu_seqlens,swa_row_mapping):
        self.mark("cache-store",slots.tolist(),value(swa_row_mapping),swa_cu_seqlens.tolist())
        if swa_row_mapping is not None:
            x=x.index_select(0,swa_row_mapping)
        cache.index_copy_(0,slots,x)

    def index_cat(self,swa,main,cached,cur):
        self.mark("index-cat",cached,cur)
        adjusted=torch.where(main>=0,main+cached+cur,main)
        return torch.cat([swa,adjusted],dim=1)

    def gather(self,x,idx):
        self.mark("gather-rows",idx.tolist())
        return x.index_select(0,idx)

    @staticmethod
    def indexed(cache,index):
        # The selected rows influence each query differently; -1 is padding.
        gathered=cache[index.clamp(min=0)]
        return (gathered*(index>=0)[...,None,None]).sum(1)

    def prefill(self,q,kv,index,scale,*,attn_sink,index_length,fused_norm_rope_cast_kwargs):
        self.mark("prefill-kernel",fused_norm_rope_cast_kwargs is not None)
        self.operands.append({"phase":"prefill","index":value(index),"length":value(index_length),"kv":value(kv),"q":value(q)})
        if self.fail:
            raise ValueError("injected attention kernel failure")
        return q+self.indexed(kv,index),None

    def decode(self,q,key_cache,head_dim_v,indices_in_kvcache,sched_meta,*,softmax_scale,attn_sink,batch_invariant,
               fused_norm_rope_cast_kwargs,key_cache_extra=None,indices_in_kvcache_extra=None,index_length=None,index_length_extra=None):
        self.mark("decode-kernel",sched_meta,batch_invariant,fused_norm_rope_cast_kwargs is not None)
        self.operands.append({"phase":"decode","index":value(indices_in_kvcache),"extra":value(indices_in_kvcache_extra),
                              "length":value(index_length),"length_extra":value(index_length_extra),"q":value(q)})
        if self.fail:
            raise ValueError("injected attention kernel failure")
        context=q+self.indexed(key_cache,indices_in_kvcache)
        if key_cache_extra is not None:
            context=context+self.indexed(key_cache_extra,indices_in_kvcache_extra)
        return context,None

    def fast_qkv(self,layer,hidden,qkv,norm,pos,slot,cache):
        self.mark("v41f-qkv",pos.tolist(),slot.tolist())
        hidden=hidden[0] if isinstance(hidden,tuple) else hidden
        payload=(hidden+pos[:,None]).unsqueeze(1)
        cache.index_copy_(0,slot,payload)
        return payload+2,None

    def per_token(self,x,**kwargs):
        self.mark("per-token-cast",list(x.shape))
        return x,torch.ones_like(x)

    def einsum(self,fmt,q,w,out,*,recipe):
        self.mark("wv-einsum",fmt,list(recipe))
        out.copy_(torch.einsum(fmt,q[0].float(),w[0].float()).to(out.dtype))

    def patches(self):
        layer=self.api
        overrides={
            'PG':NS(context_parallel_group=lambda:NS(size=lambda:2 if self.cp else 1)),
            'userbuffer':NS(cp=self,cp_session=self.cp_session),
            'envs':NS(DEEPINFER_BATCH_INVARIANT=False),
            'PLATFORM':NS(is_gpu=False,fp8_sf_type=torch.uint8),
            'get_enable_timer_layer':lambda i:(i, i, [0,1]),
            'cuda_graph_timer':self,'cuda_timer':self,
            'NormArgs':lambda weight,eps:NS(weight=weight,eps=eps),
            'RopeArgs':lambda positions,cache,dim,neox,offset:NS(positions=positions,cache=cache,dim=dim,neox=neox,offset=offset),
            'CastArgs':lambda dtype,n,**kw:NS(dtype=dtype,n=n,**kw),
            'KVCacheOutArgs':lambda cache,slot:NS(cache=cache,slot=slot),
            'fused_norm_rope_cast_store_kvcache':self.transform,
            'can_use_v41f_qkv_lora':lambda layer,x,proj,cache,is_prompt:self.fast and not is_prompt,
            'v41f_qkv_lora_decode':self.fast_qkv,
            'load_paged_kv_cache':self.load,'store_kv_cache':self.store,'gather':self.gather,'kv_index_cat':self.index_cat,
            'PrefillKVIndexCache':lambda swa,main,off,idx:NS(swa_indices=swa,main_indices=main,main_kv_offset=off,indices=idx),
            'prefill_attn_varlen_sparse':self.prefill,'decode_mla_mqa_sparse':self.decode,
            'can_use_v41f_wv_o_proj':lambda layer,x,is_prompt:False,
            'get_fp8_casting_granularity':lambda:1,'get_fp8_cast_params':lambda:{},
            'tile_kernels':NS(quant=NS(per_token_cast=self.per_token)), 'deep_gemm':NS(fp8_einsum=self.einsum)
        }
        stack=ExitStack()
        for k,v in overrides.items():
            stack.enter_context(patch.object(layer,k,v))
        stack.enter_context(patch.object(torch.cuda,'current_stream',lambda:self.main))
        stack.enter_context(patch.object(torch.cuda,'stream',self.stream))
        return stack

    def metadata(self,is_prompt,packed,swa,*,n=2,label="compact"):
        current=n*(2 if self.cp and is_prompt else 1)
        cached=2
        slots=(torch.arange(current)+1)%6
        reverse=torch.arange(current-1,-1,-1)
        return Metadata(fixture=self,prepared=0,label=label,is_prompt=is_prompt,total_q=n,cp_mirror_len=n,
                        positions=torch.arange(n)+1,total_k_swa=cached,total_k_compressed={"2":2},cu_seqlens_q=torch.tensor([0,n]),
                        slot_mapping_store_swa=slots,mirror_cp_reverse_index=reverse,
                        kv_ca_index={"2":(torch.arange(n)%2).reshape(-1,1)},kv_ca_index_len={"2":torch.ones(n,dtype=torch.long)},
                        load_segments_ca={"2":torch.tensor([1,0])},load_segments_swa=torch.tensor([1,3]),
                        kv_swa_full_index=torch.stack([torch.arange(n)%cached,torch.arange(n)+cached],dim=-1),
                        kv_swa_index=torch.stack([torch.arange(n)+1,torch.zeros(n,dtype=torch.long)],dim=-1),
                        flash_mla_sched_meta_dict={"cfg":"ordinary","DFlash":"draft"},
                        dflash_kv_index=torch.tensor([[2,3],[3,0]]),dflash_newx_slot_mapping_store=torch.tensor([2,3]))

    def layer(self,*,swa=True,packed=False,sparse=False,source=True,shared=False,yoco=False,local=True,draft=False):
        cls=self.api.DFlashAttention if draft else self.api.V4Attention
        m=cls.__new__(cls)
        torch.nn.Module.__init__(m)
        m.layer_idx=3
        m.max_model_len,m.window_size,m.qk_head_dim,m.qk_rope_head_dim=8,3,D,2
        m.q_lora_rank,m.num_heads,m.n_wv_group,m.wv_group_dim,m.o_head_dim=RANK,1,1,D,D
        m.is_sparse,m.use_swa,m.has_packed_kv,m.use_shared_kv=sparse,swa,packed,shared
        m.kv_compress_ratio,m.ratio_key,m.sched_meta_key=2,'2','cfg'
        m.is_kv_source,m.is_index_k_source,m.has_local_index=source,source,(sparse and local)
        m.is_yoco_hidden_consumer_layer,m.is_first_yoco_consumer_layer,m.yoco_swa_share_hidden=yoco,yoco,yoco and swa
        m.softmax_scale,m.attn_sink_params,m.swa_cache_num_per_channels=0.5,None,1
        m.kv_stream=self.aux if swa else None
        m.use_fused_norm_rope_attn_rope_cast=self.fast
        m.use_q_b_norm=True
        m.rotary_emb=Rotary(self)
        m.kv_norm=Norm(self,"draft-kv-norm")
        m.kv_swa_norm=Norm(self,"kv-norm")
        m.q_a_norm,m.q_b_norm=Norm(self,"q-a-norm"),Norm(self,"q-b-norm")
        m.q_a_kv_swa_proj=lambda x: torch.cat([x[:,:RANK],x+1],-1) if swa and not yoco else x[:,:RANK]
        m.q_a_kv_proj=lambda x:torch.cat([x[:,:RANK],x+1],-1)
        m.kv_swa_proj=lambda x:x+7
        m.index_n_head,m.index_head_dim=1,2
        m.q_b_proj=lambda x:torch.cat([x,x+1,x+2],-1) if m.has_local_index else torch.cat([x,x+1],-1)
        m.PackedWkv=Packed(self) if packed and source else None
        m.index_attn=Indexer(self) if sparse and local else None
        layout=[]
        if packed and source and not yoco:
            layout.append(("kv",D))
        if m.has_local_index:
            layout.append(("index_weights",1))
        m.current_hidden_proj_layout=tuple(layout)
        m.current_hidden_proj=(lambda x: torch.cat([x+2 if name=='kv' else x[:,:1] for name,size in layout],dim=-1)) if layout else None
        m.shared_hidden_kv_proj=(lambda x:x+4) if yoco and packed and source else None
        m.use_fp8_einsum_output=False
        m.einsum_out_clamp_value=256
        m.wv_weight=torch.eye(D).reshape(1,D,D).bfloat16()
        m.wv_weight.sf=torch.ones(1)
        m.out_proj=lambda x:x+2
        return m

    @staticmethod
    def cache(swa,packed):
        return NS(ca_cache=rows(6,20).unsqueeze(1) if packed else None,
                  swa_cache=rows(6,40).unsqueeze(1) if swa else None,
                  ica_cache=rows(6,60).unsqueeze(1),ica_state=None,ca_state=None)

    @staticmethod
    def runtime():
        return NS(shared_hidden=None,pre_rope_kv=None,consumer_full_metadata=None,consumer_full_hidden=None,
                  topk_indices=None,prefill_kv_index=None,loaded_prefill_kv=None,loaded_prefill_kv_main_offset=0)


def observe(f,cache,rt,*,outputs=(),moves=(),error=None,meta=None):
    index=rt.prefill_kv_index
    return {"outputs":value(outputs),"error":error,
            "swa_cache":value(cache.swa_cache),"main_cache":value(cache.ca_cache),"index_cache":value(cache.ica_cache),
            "indexed":f.operands,"topk":value(rt.topk_indices),"pre_rope_kv":value(rt.pre_rope_kv),
            "segment":value(rt.loaded_prefill_kv),"offset":rt.loaded_prefill_kv_main_offset,
            "prefill_index":value(index.indices) if index is not None else None,
            "integral_lengths":value(meta.kv_ca_index_len["2"]) if meta else None,
            "moves":[m.moves for m in moves],"full_prepared":getattr(rt.consumer_full_metadata,"prepared",0),
            "trace":f.trace,"clean_context":f.level==0 and f.active is f.main}


def main_case(api,*,prompt=True,swa=True,packed=False,sparse=False,shared=False,chain=False,
              compact=False,cp=False,fast=False,missing=None,fail=False):
    f=Fixture(api,cp=cp,fast=fast,fail=fail)
    cache,rt=f.cache(swa,packed),f.runtime()
    md=f.metadata(prompt,packed,swa)
    outputs=[]
    moves=[]
    error=None
    if missing in ("rows","topk"):
        # Consumer receives an existing main-KV segment from its upstream KV source.
        rt.loaded_prefill_kv=rows(6,11).unsqueeze(1)
        rt.loaded_prefill_kv_main_offset=4
    if compact:
        rt.consumer_full_metadata=f.metadata(True,packed,swa,n=3,label="full")
        rt.consumer_full_hidden=rows(3 if missing!="full" else 1,18)
        rt.shared_hidden=rows(2,9)
    with f.patches():
        for layer_no in range(2 if chain else 1):
            source=(layer_no==0 and missing not in ("topk","rows"))
            if missing=="rows":
                rt.topk_indices=torch.zeros((3,1),dtype=torch.long)
            m=f.layer(swa=swa,packed=packed,sparse=sparse,source=source,shared=shared,yoco=compact,local=source)
            if layer_no:
                m.layer_idx+=1
            x=rows(2,1+layer_no) if not fast else (rows(2,1+layer_no),torch.ones(1))
            m0,m1=Move(x),Move(rows(2,5+layer_no))
            moves.extend([m0,m1])
            try:
                outputs.append(m(m0,cache,md,m1,rt))
            except (AssertionError,ValueError) as exc:
                error=[type(exc).__name__,str(exc)]
                break
    result=observe(f,cache,rt,outputs=outputs,moves=moves,error=error,meta=md)
    if missing or fail:
        assert error is not None, result
        if fail:
            assert error==["ValueError","injected attention kernel failure"],error
        elif missing=="rows":
            assert "topk_indices rows (3)" in error[1],error
        elif missing=="full":
            assert "full (per-rank mirror) layout" in error[1],error
        elif missing=="topk":
            assert "index-source topk indices not stored" in error[1],error
    else:
        assert error is None and len(outputs)==1+int(chain),result
        assert all(v.shape==(2,D) for v in outputs)
    assert result["clean_context"] and result["moves"]==[1]*len(moves),result
    names=[event[0] for event in f.trace]
    if prompt and swa and outputs:
        assert names.index("cache-load")<names.index("cache-store")<names.index("prefill-kernel")
        if cp:
            assert names.index("cp-copy")<names.index("wait-event")<names.index("cache-store")
    if chain:
        assert names.count("indexer")==1 and names.count("index-cat")==1 and names.count("prefill-kernel")==2
    if compact and missing is None:
        assert names.count("main-store")==1 and names.count("index-store")==1
        assert rt.consumer_full_metadata.prepared==1 and rt.topk_indices.shape[0]==2
    return result


def draft_case(api,*,cp=False,fast=False,fail=False):
    f=Fixture(api,cp=cp,fast=fast,fail=fail)
    cache,rt=f.cache(True,False),f.runtime()
    meta=f.metadata(False,False,True)
    positions=torch.tensor([4,2,1,3]) if cp else torch.tensor([3,1])
    slots=torch.tensor([5,3,1,2]) if cp else torch.tensor([4,1])
    reverse=torch.tensor([3,0,1,2]) if cp else None
    with f.patches():
        m=f.layer(draft=True)
        m.update_main_cache(rows(2,7),cache,positions,slots,reverse)
        before_draft=cache.swa_cache.clone()
        x=rows(2,1)
        if fast:
            x=(x,torch.ones(1))
        try:
            result=m.forward_drafts(x,cache,meta)
            error=None
        except ValueError as exc:
            if not fail: raise
            result=None
            error=[type(exc).__name__,str(exc)]
        if fail:
            assert error==["ValueError","injected attention kernel failure"]
        else:
            assert list(result.shape)==[2,D]
        assert not torch.equal(before_draft,cache.swa_cache)
    record=observe(f,cache,rt,outputs=(result,),error=error,meta=meta)
    record["before_draft"]=value(before_draft)
    assert record["clean_context"]
    return record


def decode_lifetimes(api):
    # Keep weak references only. Query the objects at the source's auxiliary-stream boundaries.
    states={}
    refs={}

    def snapshot(label):
        states[label]={name:ref() is not None for name,ref in refs.items()}

    class Lifetimes(Fixture):
        def transform(self,x,**kwargs):
            if kwargs.get("cast_args") is not None:
                refs["kv_input"]=weakref.ref(x)
                snapshot("kv_write")
            return super().transform(x,**kwargs)

        def decode(self,*args,**kwargs):
            snapshot("attention")
            return super().decode(*args,**kwargs)

    f=Lifetimes(api)
    def moved(name):
        x=rows(2)
        refs[name]=weakref.ref(x)
        return Move(x)

    with f.patches():
        layer=f.layer()
        join=f.main.wait_stream
        def wait_for_kv(stream):
            snapshot("stream_join")
            return join(stream)
        f.main.wait_stream=wait_for_kv
        out=layer(moved("hidden"),f.cache(True,False),f.metadata(False,False,True),moved("bf16"),f.runtime())
    during={"hidden":False,"bf16":False,"kv_input":True}
    after={**during,"kv_input":False}
    if states!={"kv_write":during,"stream_join":during,"attention":after}:
        raise AssertionError(states)
    return {"tensor_object_alive":states,"output":value(out)}


def run(api):
    specs={
        "swa-prefill-overlapping-slots":{},
        "swa-prompt-cp":{"cp":True},
        "swa-decode-stream":{"prompt":False},
        "packed-dense-with-swa":{"packed":True},
        "packed-dense-no-swa":{"packed":True,"swa":False},
        "packed-decode-no-swa":{"prompt":False,"packed":True,"swa":False},
        "packed-sparse-local-index-decode":{"prompt":False,"packed":True,"sparse":True},
        "shared-index-kv-producer-consumer":{"packed":True,"sparse":True,"shared":True,"chain":True},
        "compact-yoco-full-then-query":{"packed":True,"sparse":True,"shared":True,"compact":True},
        "compact-yoco-cp-full-then-query":{"packed":True,"sparse":True,"shared":True,"compact":True,"cp":True},
        "compact-yoco-wrong-full-hidden":{"packed":True,"sparse":True,"shared":True,"compact":True,"missing":"full"},
        "shared-missing-topk":{"packed":True,"sparse":True,"shared":True,"missing":"topk"},
        "compact-wrong-index-rows":{"packed":True,"sparse":True,"shared":True,"compact":True,"missing":"rows"},
        "decode-v41f-fused-qkv":{"prompt":False,"fast":True},
        "backend-error-after-cache-store":{"cp":True,"fail":True},
    }
    cases={k:main_case(api,**args) for k,args in specs.items()}
    for name,opts in {
        "draft-main-slow":{}, "draft-cp-main-slow":{"cp":True},
        "draft-fused-qkv":{"fast":True},"draft-backend-failure":{"fail":True},
    }.items():
        cases[name]=draft_case(api,**opts)
    cases["decode-tensor-lifetimes"]=decode_lifetimes(api)
    return cases
