"""沿封存 decoder_layer 和 attention_backend 调用，以 FlashMLA 随附的 CPU PyTorch 数值参照收口。"""
from contextlib import ExitStack
from pathlib import Path
import runpy
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

FIXTURE = runpy.run_path(str(Path(__file__).with_name("forward.py")))


def entry(api, prompt, packed, draft=False, empty=False, sink=False, cache_slot_zero=None):
    fixture = FIXTURE["Fixture"](api)
    rows = FIXTURE["rows"]
    reference = api._fixture_reference
    backend = api._fixture_backend
    decoder = api._fixture_decoder_layer
    kernels = []

    def prefill(q, kv, indices, *, sm_scale, attn_sink, topk_length):
        n, heads, dim = q.shape
        p = NS(s_q=n,h_q=heads,topk=indices.shape[-1],s_kv=kv.shape[0],d_qk=dim,d_v=dim)
        t = NS(q=q,kv=kv,indices=indices,attn_sink=attn_sink,sm_scale=sm_scale,topk_length=topk_length)
        out, _, max_logits, lse = reference.ref_sparse_attn_fwd(p,t)
        kernels.append((q,indices,out[:,0].clone(),None))
        return out,max_logits,lse

    def decode(**kw):
        q = kw["q"]
        batch, seq, heads, dim = q.shape
        def scope(k, idx, length):
            return NS(blocked_k=k,indices_in_kvcache=idx,topk_length=length)
        main = scope(kw["k_cache"],kw["indices"],kw["topk_length"])
        extra = None
        if kw["extra_k_cache"] is not None:
            extra = scope(kw["extra_k_cache"],kw["extra_indices_in_kvcache"],kw["extra_topk_length"])
        p = NS(h_kv=1,decode=NS(b=batch),s_q=seq,h_q=heads,d_qk=dim,d_v=kw["head_dim_v"])
        t = NS(q=q,kv_scope=main,extra_kv_scope=extra,attn_sink=kw["attn_sink"],sm_scale=kw["softmax_scale"])
        out,lse = reference.ref_sparse_attn_decode(p,t)
        kernels.append((q,main.indices_in_kvcache,out[:,0,0].clone(),extra.indices_in_kvcache if extra else None))
        return out,lse

    with torch.inference_mode(), fixture.patches(), ExitStack() as stack:
        for obj, name, fn in ((backend,"flash_mla_sparse_fwd",prefill),(backend,"flash_mla_with_kvcache",decode),
                             (api,"kv_index_cat",api._fixture_index_cat),(api,"prefill_attn_varlen_sparse",backend.prefill_attn_varlen_sparse),
                             (api,"decode_mla_mqa_sparse",backend.decode_mla_mqa_sparse),(decoder,"cuda_timer",fixture),
                             (decoder,"cuda_graph_timer",fixture),(decoder,"get_enable_timer_layer",lambda i:(i,i,[i]))):
            stack.enter_context(patch.object(obj,name,fn))
        attn = fixture.layer(swa=True,packed=packed,draft=draft)
        if sink:
            attn.attn_sink_params = torch.tensor([1.25])
        # 低幅值的分数保留多个位置的非零 softmax 权重，可观察缩放和 sink 对输出的影响。
        attn.softmax_scale = .0002
        cache = fixture.cache(True,packed)
        if cache_slot_zero is not None:
            assert cache.swa_cache[0, 0, 0].item() == 40
            cache.swa_cache[0, 0, 0] = cache_slot_zero
        meta = fixture.metadata(prompt,packed,True)
        cls = decoder.DFlashDecoderLayer if draft else decoder.DeepseekDecoderLayer
        layer = cls.__new__(cls)
        torch.nn.Module.__init__(layer)
        layer.self_attn = attn
        layer.layer_idx = 3
        layer.engram = layer.dflash_input_index = None
        layer.yoco_captures_shared_hidden = False
        layer.num_mlp_layers = layer.num_prefill_mlp_layers = 1
        layer.attn_norm_forward = lambda hidden,residual,*hook: (hidden,hidden,hidden if residual is None else residual)
        layer.ffn_norm_forward = lambda hidden,residual:(hidden,hidden,residual)
        layer.mlp = lambda hidden,bf16,md:hidden
        inp = rows(2,1)
        meta.kv_swa_full_index = torch.tensor([[0,1],[1,-1]],dtype=torch.int32)
        meta.kv_swa_index = torch.tensor([[0,1],[1,-1]],dtype=torch.int32)
        if packed and empty:
            meta.kv_ca_index_len["2"].zero_()
        if empty:
            meta.kv_swa_full_index[1].fill_(-1)
            meta.kv_swa_index[1].fill_(-1)
        if draft:
            layer.update_main_cache(rows(2,5),cache,torch.tensor([2,1]),torch.tensor([3,1]))
            result,residual = layer.forward_drafts(inp,cache,meta,None)
        else:
            # 强制走 isinstance(self.self_attn, V4Attention) 的原分支。
            movable = api.Movable(inp)
            result,residual = layer(movable,cache,meta,None)
            assert not movable
        assert residual is inp and len(kernels)==1
        q,idx,core,extra = kernels[0]
        assert q.shape[-2]==64 and torch.isfinite(core).all()
        if empty and not draft:
            assert not core[1].count_nonzero(), (prompt,idx,core,extra)
        return {"core":core.float().tolist(),"output":result.float().tolist(),"kernel_heads":q.shape[-2],
                "index":idx.tolist(),"extra":None if extra is None else extra.tolist(),
                "swa_after":cache.swa_cache.flatten(1).float().tolist(),"residual_identity":residual is inp}

def run(api):
    configurations = {"prefill-swa":(True,False), "prefill-swa-sink":(True,False,False,False,True),
                      "prefill-dual-mask":(True,True,False,True), "decode-swa":(False,False),
                      "decode-dual-mask":(False,True,False,True), "dflash-decoder":(False,False,True)}
    cases = {k:entry(api,*v) for k,v in configurations.items()}
    baseline = cases["decode-swa"]
    edited = entry(api, False, False, cache_slot_zero=80)
    assert baseline["index"] == edited["index"]
    for key in ("core", "output"):
        assert baseline[key][0] != edited[key][0]
        assert baseline[key][1] == edited[key][1]
    cases["decode-swa-edited-slot"] = edited
    assert cases["prefill-swa"]["core"]!=cases["prefill-swa-sink"]["core"]
    assert cases["decode-dual-mask"]["extra"] is not None
    return cases
