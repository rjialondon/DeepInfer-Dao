"""沿封存解码层运行 MQA，核索引的消费者能否从 FlashMLA 的 CPU 数值参照取得相同注意力。"""
from unittest.mock import patch

import torch


from attention_checks import decoder as attention
from . import numerics as numeric


def scenario(api, *, prompt, variant):
    attn = api._attention
    base = attention.FIXTURE["Fixture"]
    f = numeric.Fixture(api,n=2,max_kv=640,logical_dim=128,heads=1,page=16)
    runtime = api.CrossLayerRuntime()
    _,_,index_cache,index_meta = f.inputs(prompt)
    lens = torch.tensor([630,625],dtype=torch.int32)
    index_meta.klen["2"] = lens
    index_meta.ke["2"] = index_meta.ks["2"]+lens

    # 主 KV 和索引 K 的物理槽对应，主 KV 数值按槽号变化。随机种子固定。
    gen = torch.Generator().manual_seed(9731)
    main_rows = torch.randn((f.max_kv,1,4),generator=gen).mul_(18).bfloat16()
    cache = base.cache(True,True)
    cache.ca_cache = main_rows
    cache.ica_cache = index_cache
    query_projection = torch.randn((2,128),generator=gen)
    key_projection = torch.randn((4,128),generator=gen)
    index_before = numeric.bits(index_cache)
    records = []

    class Connected(base):
        def __init__(self, api):
            super().__init__(api)
            self.active_ordinal = len(records)

        def layer(self, **kw):
            is_source = self.active_ordinal==0
            is_group = variant in {"restricted","unrestricted"}
            model = super().layer(swa=True,packed=True,sparse=True,source=is_source,shared=is_group)
            role = ("source" if is_source else "consumer") if is_group else "ordinary"
            if not is_source and variant=="unrestricted":
                role = "ordinary"
            mqa = f.layer(role=role,store_index_k=is_source,shared=is_group)
            if is_source:
                mqa.index_k_module.forward_pre_norm = lambda k:(k.float()@key_projection).bfloat16()
            model.index_attn=mqa
            model.index_n_head=1
            model.index_head_dim=128
            sign = -1 if (variant=="opposite" or not is_source) else 1
            def projected(q_a):
                base_q=torch.cat([q_a,q_a+1],dim=-1)
                index_q=(sign*q_a.float()@query_projection).to(q_a.dtype)
                return torch.cat([base_q,index_q],dim=-1)
            model.q_b_proj=projected
            mqa.register_forward_hook(lambda _,args,out: picked.append(out.clone()) or None)
            return model

        def cache(self,*args):
            return cache

        def metadata(self,prompt,packed,swa,**kwargs):
            md = super().metadata(prompt,packed,swa,**kwargs)
            for key,value in vars(index_meta).items():
                setattr(md,key,value)
            return md

    stages = 2 if variant in {"restricted","unrestricted"} else 1
    with f.patches(), patch.object(attn._fixture_decoder_layer,"CrossLayerRuntime",lambda:runtime), \
            patch.dict(attention.FIXTURE,{"Fixture":Connected}):
        for _ in range(stages):
            picked=[]
            trace_start=len(f.trace)
            observation = attention.entry(attn,prompt,True)
            assert len(picked)==1
            raw = picked[0]
            consumed=torch.tensor(observation["index" if prompt else "extra"],dtype=torch.int32).squeeze(1)
            if prompt:
                # 预填拼接同一张 SWA/主 KV 表。前两列为 SWA，主索引加上 2 缓存 + 2 当前的位置。
                expect=torch.where(raw==-1,raw,raw+4)
                assert torch.equal(consumed[:,2:],expect)
            else:
                assert torch.equal(consumed,raw)
            records.append({"mqa_topk":raw.tolist(),"core":observation["core"],"output":observation["output"],
                            "attention_indices":consumed.tolist(),"kernel_heads":observation["kernel_heads"],
                            "index_cache":numeric.bits(index_cache),"calls":[e[0] for e in f.trace[trace_start:]]})
    assert records[0]["index_cache"]!=index_before
    assert "store-index-k" in records[0]["calls"]
    if stages==2:
        assert records[0]["index_cache"]==records[1]["index_cache"]
        assert "store-index-k" not in records[1]["calls"]
        branch = ("sparse-" if variant=="restricted" else "dense-")+("prefill" if prompt else "decode")
        assert branch in records[1]["calls"]
    return {"stages":records,"candidate_blocks":None if runtime.block_candidate_idxs is None else runtime.block_candidate_idxs.tolist()}


def run(api):
    results={}
    for prompt in (True,False):
        phase="prefill" if prompt else "decode"
        for variant in ("ordinary","opposite","restricted","unrestricted"):
            results[phase+"/"+variant]=scenario(api,prompt=prompt,variant=variant)
        def row(variant,stage):
            return results[phase+"/"+variant]["stages"][stage]
        for key in ("mqa_topk","core","output"):
            assert row("ordinary",0)[key]!=row("opposite",0)[key],(phase,key)
            assert row("restricted",0)[key]==row("unrestricted",0)[key],(phase,key)
            assert row("restricted",1)[key]!=row("unrestricted",1)[key],(phase,key)
    return results
