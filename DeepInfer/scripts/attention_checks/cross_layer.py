"""单独验证 KV 来源层、索引 K 来源层和共享隐藏态消费层彼此分开的现场。"""
from pathlib import Path
import runpy
from unittest.mock import patch

import torch

SUPPORT = runpy.run_path(str(Path(__file__).with_name("forward.py")))


def run(api):
    sample = SUPPORT["rows"]
    value = SUPPORT["value"]
    records = {}
    for cp in (False,True):
        f = SUPPORT["Fixture"](api,cp=cp)
        for supplied in (True,False):
            for compact in (True,False):
                runtime = api.CrossLayerRuntime()
                base = sample(2,20)
                if supplied:
                    runtime.pre_rope_kv = base
                metadata = f.metadata(True,True,True)
                cache = f.cache(True,True)
                model = f.layer(swa=True,packed=True,sparse=True,source=False,shared=True,local=True)
                model.is_index_k_source = True
                if compact:
                    runtime.consumer_full_metadata = metadata
                key = f"index-k-source/cp{int(cp)}/full{int(compact)}/input{int(supplied)}"
                with f.patches():
                    try:
                        if compact:
                            model._store_yoco_full_kv(runtime,cache)
                            topk = None
                        else:
                            topk = model._compute_kv_ca_index(None,sample(2),sample(2),cache,metadata,runtime)
                    except AssertionError as exc:
                        if supplied:
                            raise
                        assert "pre-rope kv not stored" in str(exc)
                        records[key] = {"error":str(exc),"stored":False}
                    else:
                        assert supplied and torch.equal(cache.ica_cache[:2,0],base+1)
                        assert runtime.pre_rope_kv is base
                        records[key] = {"stored":value(cache.ica_cache[:2]),"topk":value(topk),"same_input":True}

    f = SUPPORT["Fixture"](api)
    rt = api.CrossLayerRuntime()
    rt.consumer_full_metadata = f.metadata(True,False,True)
    with f.patches():
        ordinary = f.layer()
        ordinary._store_yoco_full_kv(rt,f.cache(True,False))
        assert rt.consumer_full_metadata.prepared==0
        records["pure-swa-full-view"] = {"metadata_updates":rt.consumer_full_metadata.prepared}

    for prompt in (True,False):
        f = SUPPORT["Fixture"](api)
        rt = api.CrossLayerRuntime(shared_hidden=sample(2,11))
        meta = f.metadata(prompt,True,True)
        kv = f.cache(True,True)
        with f.patches():
            m = f.layer(swa=True,packed=True,sparse=False,source=True,shared=True,yoco=True)
            out = m(api.Movable(sample(2,1)),kv,meta,api.Movable(sample(2,3)),rt)
        assert any(event[0]=="main-store" for event in f.trace)
        records["shared-hidden/"+("prompt" if prompt else "decode")] = {"result":value(out),"cache":value(kv.ca_cache),
                                                                       "shared":value(rt.shared_hidden)}
    return records
