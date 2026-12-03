"""从 decoder._build_mlp_and_layernorms 装入 BF16 权重，再以同一实例走完前向。"""
import ast
from contextlib import nullcontext
import sys
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import torch


from mlp_checks import numerics, weights

HC = "deepinfer/model_executor/models/v4_modules/hc.py"
NORM = "deepinfer/model_executor/layers/layernorm.py"


def extract(path, names, namespace, owner=None):
    source = path.read_text()
    body = ast.parse(source).body
    if owner:
        body = next(x.body for x in body if isinstance(x, ast.ClassDef) and x.name == owner)
    found = {x.name: x for x in body if isinstance(x, (ast.ClassDef, ast.FunctionDef))}
    for name in names:
        src = "from __future__ import annotations\n" + ast.get_source_segment(source, found[name])
        exec(compile(src, str(path), "exec"), namespace)


def run(api):
    f = numerics.Fixture(api)
    dec = api._fixture_decoder_layer
    def norm_kernel(x, w, eps, *, residual, out_scale, with_rstd, out, out_dtype):
        assert not with_rstd and out is None and out_dtype is None and out_scale == 1.
        trunk = (x + residual) if residual is not None else x
        value = torch.nn.functional.rms_norm(trunk.float(), (trunk.shape[-1],), w.float(), eps).bfloat16()
        return value, None, trunk if residual is not None else None

    ns = {"torch": torch, "nn": torch.nn, "reconstruct_param": api.reconstruct_param, "norm_forward": norm_kernel}
    source = api._reference_root
    extract(source / HC, ["_fused_cast_kwargs"], ns)
    extract(source / HC, ["attn_norm_forward", "ffn_norm_forward"], ns, "HCLayerMixin")
    extract(source / NORM, ["RMSNorm"], ns)
    signature = numerics.signature
    def parameter(x):
        return torch.nn.Parameter(x.clone(), requires_grad=False)
    def convert(weight, *, use_fp8):
        return ns["RMSNorm"](f.hidden, weight=weight, use_fp8=use_fp8)
    def matmul(x,w,d,c):
        assert c is None
        d.copy_(x.float() @ w.float().T)

    with weights.construction(api) as (cfg, _, _), torch.no_grad():
        cfg.moe.n_routed_experts, cfg.moe.n_redundant_experts = 4, 0
        cfg.moe.routed_scaling_factor = 1.5
        cfg.swiglu_limit = f.clamp
        pg = SimpleNamespace(size=lambda:1, rank=lambda:0)
        with patch.object(api.PG, "expert_parallel_group", lambda:pg), patch.object(api.PG,"context_parallel_group",lambda:pg):
            block = dec.MoeDecoderBlockHC()
            cfg.fp8_attn = False
            block.norm1 = parameter(torch.linspace(.5,1.,f.hidden))
            block.norm2 = parameter(torch.linspace(1.5,.5,f.hidden))
            block.experts = container = api.FusedExperts(cfg, 1)
            for target, matrix in ((container.linear1,f.l1), (container.linear2,f.l2)):
                target.weight = parameter(matrix.mT.contiguous().view(-1, matrix.shape[1]))
            former = [container.linear1.weight.untyped_storage(), container.linear2.weight.untyped_storage()]
            container.gate.Wgate.weight = parameter(f.gate)
            container.gate.e_score_correction_bias = parameter(f.bias)
            container.gate.e_score_correction_bias_vl = parameter(f.image_bias)
            s = container.shared_experts[0]
            s.linear1.weight, s.linear2.weight = parameter(f.s1), parameter(f.s2)
            with patch.object(dec, "convert_rmsnorm", convert):
                model, attn_norm, ffn_norm = dec._build_mlp_and_layernorms(block, 1, cfg)
            assert type(model) is api.DeepseekMoE and all(store.nbytes()==0 for store in former)
            assert torch.equal(model.gate_up_proj_weight,f.l1) and torch.equal(model.down_proj_weight,f.l2)

        model.ep_buffer = f.buffer
        layer = dec.DeepseekDecoderLayer.__new__(dec.DeepseekDecoderLayer)
        torch.nn.Module.__init__(layer)
        layer.mlp, layer.attn_layernorm, layer.ffn_layernorm = model, attn_norm, ffn_norm
        layer.layer_idx = model.layer_idx
        layer.yoco_captures_shared_hidden = layer.hc_enabled = False
        layer.engram = layer.dflash_input_index = None
        layer.num_mlp_layers = layer.num_prefill_mlp_layers = 2
        layer.attn_norm_forward = MethodType(ns["attn_norm_forward"], layer)
        layer.ffn_norm_forward = MethodType(ns["ffn_norm_forward"], layer)
        def attention(hidden_states, hidden_states_bf16, **kw):
            x = hidden_states.move()
            assert hidden_states_bf16.move() is x
            return x
        layer.self_attn = attention
        linear = sys.modules[api.ReplicatedLinear.__module__]
        timers = SimpleNamespace(record=lambda *a, **k: nullcontext())
        result = {}
        with f.patches(), patch.object(dec, "get_enable_timer_layer", lambda idx:(idx,idx,[idx])), \
                patch.object(dec, "cuda_timer",timers), patch.object(dec, "cuda_graph_timer",timers), \
                patch.object(linear.deep_gemm,"bf16_gemm_nt",matmul,create=True):
            _, x, md = f.inputs(prompt=False)
            # Independent RMSNorm formula and expected trunk supplied to the MoE oracle.
            def norm(x, weight):
                a=x.float()
                return (a * torch.rsqrt(a.square().mean(-1,keepdim=True)+1e-6) * weight.float()).bfloat16()
            for label, routing in (("mixed",True), ("text-only",False)):
                if not routing:
                    md.images_seq_mask = None
                trunk = norm(x, block.norm1) + x
                expected_in = norm(trunk, block.norm2)
                expected, picks, _ = f.expected(expected_in, md)
                out, residual = layer(dec.Movable(x), None, md, None)
                assert torch.equal(out,expected) and torch.equal(f.gate_result[0],picks)
                assert torch.equal(residual,trunk)
                result[label] = {"result":signature(out), "slot_ids":picks.tolist(), "expected":signature(expected),
                                 "normed":signature(expected_in), "residual":signature(residual),
                                 "released_source_bytes":[s.nbytes() for s in former]}
            assert result["mixed"]["result"] != result["text-only"]["result"]
    return result
