"""以真实双 rank Gloo 检查 DeepseekModel 的镜像预填、零行及输出归位。"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager, nullcontext
from itertools import accumulate
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
import torch.distributed as dist

from deepseek_checks import backbone, experts


BASE="deepinfer/model_executor/"
CP=BASE+"parallel_utils/cp.py"
MIRROR=BASE+"layers/tilelang_ops/prepare_cp_mirror.py"
FILES=[CP,MIRROR,BASE+"input_metadata/input_metadata.py",BASE+"layers/vocab_parallel_embedding.py"]
CASES={
    1:[[0,1,-1,-1,5,-1],[2,3,4,-1,6,7]],
    2:[[-1,0,-1,-1,5,6,-1,-1],[1,2,3,4,-1,-1,7,-1]],
}
COLLECTIVE="Gloo all_gather_into_tensor, asynchronous rank-ordered BF16 into reusable CPU storage"


class Bucket:
    def __init__(self,group,num_bytes,*,explicitly_destroy):
        assert explicitly_destroy
        self.group,self.num_bytes=group,num_bytes
        self.storage=torch.empty(num_bytes,dtype=torch.uint8)
        self.active=False
        self.shards=[]
        self.waited=0
    @contextmanager
    def session(self):
        assert not self.active
        self.active=True
        try: yield self
        finally: self.active=False
    def all_gather(self,x):
        assert self.active and x.is_contiguous() and x.dtype==torch.bfloat16
        count=self.group.size()*x.numel()
        out=self.storage.view(x.dtype)[:count].view(-1,x.size(-1))
        job=dist.all_gather_into_tensor(out,x,group=self.group,async_op=True)
        def wait():
            assert self.active
            job.wait()
            self.shards.append(out.clone())
            self.waited+=1
            return out
        return NS(wait=wait)
    def destroy(self):
        assert not self.active


def refs(api):
    ref=experts.extract(api._sealed_root,MIRROR,{"accumulate":accumulate},["prepare_cp_mirror_ref"])["prepare_cp_mirror_ref"]
    # BucketBuffer is supplied by Gloo; CPManager's session, all_gather, wait,
    # view/flatten and destruction run from the sealed file.
    cpu=NS(cuda=NS(Stream=lambda:NS(synchronize=lambda:None)))
    CPManager=experts.extract(api._sealed_root,CP,{"torch":cpu,"dist":dist,"contextmanager":contextmanager,"BucketBuffer":Bucket},["CPManager"])["CPManager"]
    return ref,CPManager


def expected_output(x,w):
    norm=backbone.norm
    residual=None
    for i in (0,1):
        residual=x if residual is None else x+residual
        attention=norm(residual,torch.ones(4),.125)+(i+1)
        residual=attention+residual
        x=norm(residual,torch.ones(4),.125)*(i+1)
    return norm(x+residual,w,.125)


def rows(x,layout,pad):
    return torch.stack([x[idx] if idx>=0 else pad for idx in layout])


def scenario(api,rank):
    group=dist.group.WORLD
    ref,cp_type=refs(api)
    pg=NS(context_parallel_group=lambda:group)
    metas=sys.modules[api.InputMetadata.__module__]
    dec=api._dflash._decoder
    gather=backbone.row_gather(api._sealed_root)
    timer=NS(record=lambda *args,**kw:nullcontext())
    prepared=[]
    def mirror(cq,ck,world,which,ratios,total,local,*,layout_compress_ratio):
        assert (world,which,ratios,total)==(2,rank,(1,2),8)
        assert cq.tolist()==[0,5,8] and ck.tolist()==[0,8,13]
        actual=ref(cq.diff().tolist(),ck.diff().tolist(),world,which,ratios,layout_compress_ratio=layout_compress_ratio)
        assert len(actual[0])==local
        prepared.append(layout_compress_ratio)
        return tuple(torch.tensor(part,dtype=torch.int32) for part in actual)
    results=[]
    substitute=backbone.substitute
    cp=cp_type(group,4096)
    ub=api.userbuffer
    with torch.no_grad(),ExitStack() as st:
        st.enter_context(api._cpu_storage())
        substitute(st,api.envs,DEEPINFER_FORCE_LOAD_BALANCE=False,DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE="off")
        substitute(st,api,PG=pg,gather=gather)
        substitute(st,ub,cp=cp)
        substitute(st,metas,PG=pg,gather=gather,prepare_cp_mirror=mirror)
        substitute(st,sys.modules[api.VocabParallelEmbedding.__module__],gather=gather)
        substitute(st,sys.modules[api.convert_rmsnorm.__globals__["RMSNorm"].__module__],norm_forward=backbone.norm_kernel)
        substitute(st,dec,DeepseekMoE=backbone.FixedExpert,V4Attention=backbone.FixedAttention,Engram=backbone.Marker,
                   cuda_timer=timer,cuda_graph_timer=timer)
        model,source,head,_=backbone.build(api,backbone.fixed_config(api),st)
        assert all(isinstance(block,api.DeepseekDecoderLayer) for block in model.layers)
        ids=torch.tensor([0,2,-1,7,5,1,0,4])
        positions=torch.tensor([3,4,5,6,7,2,3,4],dtype=torch.int32)
        gates=torch.tensor([False,True,True,False,True,False,True,True])
        ng=torch.stack([torch.arange(8)+11,torch.arange(8)+81],1)
        emb=source.emb.tok_emb.weight
        assert emb[0].count_nonzero().item()==4
        word=torch.stack([emb[token] if 0<=token<7 else torch.zeros_like(emb[0]) for token in ids.tolist()])
        supplied=((torch.arange(32).reshape(8,4)%11-4)*.5).bfloat16()
        for ratio,layouts in CASES.items():
            layout=layouts[rank]
            all_rows=layouts[0]+layouts[1]
            reverse=[all_rows.index(i) for i in range(8)]
            out_global=[]
            local_shards=[]
            for external in (False,True):
                md=api.InputMetadata(True,ids,positions,ngram_token_ids=ng,gate_force_random=gates,
                       total_q=8,num_reqs=2,cp_layout_compress_ratio=ratio,cp_mirror_len=len(layout))
                md.cu_seqlens_q=torch.tensor([0,5,8],dtype=torch.int32)
                md.cu_seqlens_k=torch.tensor([0,8,13],dtype=torch.int32)
                md.ks={"2":None,"1":None}
                cache=backbone.make_caches()
                before=len(prepared)
                waits_before=cp._buffer.waited
                global_x=supplied if external else word
                pad=torch.full_like(global_x[0],-9) if external else torch.zeros_like(global_x[0])
                local_x=rows(global_x,layout,pad)
                if external:
                    # Wrong-size prefill must prepare metadata but enter no layers/collectives.
                    try: model(cache,md,torch.zeros(len(layout)+1,4))
                    except AssertionError as e:
                        err_text=str(e)
                        assert err_text==f"Expected CP mirror rows: {len(layout)+1} vs {len(layout)}"
                    else: raise AssertionError("expected malformed external mirror")
                    assert not any(c.events for c in cache) and cp._buffer.waited==waits_before
                else:
                    got=model.embed_input_ids(cache,md)
                    assert torch.equal(got,local_x)
                    assert got[md.mirror_cp_index<0].count_nonzero().item()==0
                idx_storage=md.mirror_cp_index.data_ptr()
                out=model(cache,md,local_x.clone()) if external else model(cache,md)
                assert cp._buffer.waited==waits_before+1 and not cp._buffer.active and cp._session is None
                assert len(prepared)==before+1 and prepared[-1]==ratio
                assert md.mirror_cp_index.tolist()==layout and md.mirror_cp_reverse_index.tolist()==reverse
                assert md.mirror_cp_index.data_ptr()==idx_storage and md.input_ids.data_ptr()==ids.data_ptr()
                assert md.valid_token_mask.tolist()==[j!=-1 for j in layout]
                assert md.positions.tolist()==[positions[j].item() if j>=0 else 0 for j in layout]
                assert md.gate_force_random_cp.tolist()==[bool(gates[j]) if j>=0 else False for j in layout]
                assert torch.equal(md.ngram_token_ids,rows(ng,layout,torch.zeros(2,dtype=ng.dtype)))
                # Sparse prefix windows include the first sequence's pre-existing keys.
                for r in (1,2):
                    valid_ks=[0 if j<5 else 8//r for j in layout if j>=0]
                    assert [v for v,j in zip(md.ks[str(r)].tolist(),layout) if j>=0]==valid_ks
                    for off,j in enumerate(layout):
                        base=md.ks[str(r)][off].item()
                        expected_ke=base+((int(positions[j])+1)//r if j>=0 else 0)
                        assert md.ke[str(r)][off].item()==expected_ke
                assert all(len(c.events)==1 and c.events[0][1] is md for c in cache)
                assert cache[0].events[0][0] is cache[1].events[0][0]
                weight=head.shared_head.norm.weight
                expected=expected_output(global_x,weight)
                local_expected=expected_output(local_x,weight)
                gathered=cp._buffer.shards[-1]
                start=rank*len(layout)
                assert torch.equal(gathered[start:start+len(layout)],local_expected)
                all_inputs=rows(global_x,all_rows,pad)
                assert torch.equal(gathered,expected_output(all_inputs,weight))
                assert torch.equal(out.hidden_states,expected) and torch.equal(gathered[reverse],expected)
                out_global.append(out.hidden_states.float().tolist())
                local_shards.append(local_expected.float().tolist())
            results.append(dict(layout_ratio=ratio,index=layout,reverse=reverse,valid=[j>=0 for j in layout],
                                internal_and_external_outputs=out_global,internal_and_external_shards=local_shards,wrong_rows=err_text))
        assert prepared==[1,1,2,2] and cp._buffer.waited==4
        cp.destroy()
    return dict(rank=rank,prepare_calls=prepared,all_gather_waits=4,cases=results)


def validate(ranks):
    a,b = ranks
    assert [a["rank"],b["rank"]]==[0,1]
    for rank in (a,b):
        assert rank["all_gather_waits"]==4 and rank["prepare_calls"]==[1,1,2,2]
    for ratio,first,second in zip((1,2),a["cases"],b["cases"],strict=True):
        assert [first["index"],second["index"]]==CASES[ratio] and first["reverse"]==second["reverse"]
        assert first["internal_and_external_outputs"]==second["internal_and_external_outputs"]
        assert first["internal_and_external_outputs"][0]!=first["internal_and_external_outputs"][1]
        assert first["internal_and_external_shards"]!=second["internal_and_external_shards"]
        assert first["wrong_rows"]==second["wrong_rows"]
