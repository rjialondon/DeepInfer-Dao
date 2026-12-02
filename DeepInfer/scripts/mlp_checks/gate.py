"""以真实张量核对模拟负载、门控输出缓冲、DeepEP 参数与解码统计时点。"""
import itertools
import math
import struct
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch


class CPUAllocations:
    """仅将模拟门控的硬编码 CUDA 分配映射到 CPU；使用原 PyTorch RNG、切片和 topk。"""
    def __getattr__(self, name):
        return getattr(torch, name)

    def empty(self, shape, **kwargs):
        assert kwargs["device"] == "cuda"
        return torch.empty(shape, **(kwargs | {"device": "cpu"}))


def bits(x):
    return struct.pack(">d", x).hex()


def ratio_cases(api):
    cases = {}
    for ep, local, k in ((2, 4, 2), (4, 1, 4), (8, 4, 1), (1, 3, 1)):
        state = NS(ep_size=ep, num_local_physical_experts=local, num_physical_experts=ep*local, num_physical_topk=k)
        ratios = (-1.0, -0.0, 0.125, 1.0, 12.25, 2**48 - 1, float("inf"), float("-inf"),
                  float("nan"), 1e-310, 2**1200)
        for i, ratio in enumerate(ratios):
            def independent():
                fraction = ratio / (ratio + ep - 1)
                level = 1 - (1 - fraction)*k/(ep*local-local)
                denom = 1 - fraction*k/local
                return level/denom if denom > 0 else 100.0
            def record(fn):
                try:
                    return {"binary64": bits(fn())}
                except (ZeroDivisionError, OverflowError) as exc:
                    return {"error": type(exc).__name__, "text": str(exc)}
            result = record(lambda: api.DeepseekMoE._map_unbalanced_ratio_to_factor(state, ratio))
            assert result == record(independent), (ep, k, i, result)
            cases[f"{ep}/{local}/{k}/{i}"] = result
    return cases


def simulation(api):
    model = api.DeepseekMoE.__new__(api.DeepseekMoE)
    torch.nn.Module.__init__(model)
    model.num_physical_experts, model.num_local_physical_experts, model.num_physical_topk = 8, 4, 2
    model.ep_size, model.simulated_imbalance_ratio = 2, 2.0
    torch_cpu = CPUAllocations()
    cases = {}
    # The simulator should run without asking for CP metadata, gating weights, or an EPLB instance.
    with torch.random.fork_rng(devices=[]), patch.object(api, "torch", torch_cpu):
        for n, supplied in itertools.product((0, 1, 9), (False, True)):
            out = (torch.empty((n,2),dtype=torch.int64), torch.empty((n,2))) if supplied else None
            torch.manual_seed(2341)
            chosen, weights = model.gate_forward(torch.ones(n,3), NS(), out)
            state = torch.get_rng_state()
            torch.manual_seed(2341)
            expected = torch.empty(n,8)
            expected[:,:4].uniform_(to=model._map_unbalanced_ratio_to_factor(2.0))
            expected[:,4:].uniform_(to=1)
            values, ids = torch.topk(expected, k=2, dim=-1, sorted=False)
            assert torch.equal(ids, chosen) and torch.equal(values, weights) and torch.equal(state, torch.get_rng_state())
            assert out is None or (chosen is out[0] and weights is out[1])
            cases[f"{n}/out={supplied}"] = [chosen.tolist(), weights.tolist()]
        torch.manual_seed(2341)
        invalid = (torch.zeros((1,2),dtype=torch.int32), torch.zeros(1,2))
        try:
            model.gate_forward(torch.ones(1,3), NS(), invalid)
        except RuntimeError as exc:
            cases["bad_out_dtype"] = [type(exc).__name__,str(exc)]
        else:
            raise AssertionError("topk accepted an int32 index output")
    return cases


def communication(api):
    cases = {}
    logs = []
    data, ids, weights, counter = (torch.ones(3,2),torch.tensor([[0,1]]),torch.tensor([[.7,.3]]),torch.zeros(4))
    event, returned = object(), object()

    def send(**kw):
        assert kw.pop("x") is data and kw.pop("topk_idx") is ids and kw.pop("topk_weights") is weights
        assert kw.pop("cumulative_local_expert_recv_stats") is counter
        kw["previous_event"] = kw["previous_event"] is event
        logs.append(kw)
        return returned
    def combine(**kw):
        assert kw.pop("x") is data and kw.pop("handle") is handle
        kw["bias"] = kw["bias"] is weights
        kw["previous_event"] = kw["previous_event"] is event
        logs.append(kw)
        return returned
    handle = object()
    model = NS(ep_buffer=NS(dispatch=send, combine=combine), num_physical_experts=4, max_num_prefilling_tokens=128,
               max_num_decoding_tokens=7, _eplb_layer=lambda:NS(expert_count=counter))
    with patch.object(api.deep_gemm, "get_mk_alignment_for_contiguous_layout", lambda:32, create=True):
        for gpu, prompt, mode, ev in itertools.product((False, True), (False, True), ("compact","other"), (None,event)):
            with patch.object(api.PLATFORM,"is_gpu",gpu), patch.object(api.envs,"DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE",mode):
                assert api.DeepseekMoE.dispatch(model,data,ids,weights,NS(is_prompt=prompt),ev) is returned
            kw = logs[-1]
            assert kw["num_max_tokens_per_rank"] == (128 if prompt else 7) and kw["expert_alignment"]==32
            assert kw["do_cpu_sync"] == (prompt and (not gpu or mode!="compact"))
            assert kw["allocate_on_comm_stream"] == (ev is event) and kw["previous_event"] == (ev is event)
            assert kw["do_expand"] and kw["defer_epilogue"] and not kw["do_handle_copy"]
            cases[f"dispatch/{gpu}/{prompt}/{mode}/{ev is event}"] = kw
    for ev, shared in itertools.product((None,event), (False,True)):
        assert api.DeepseekMoE.combine(model,data,weights if shared else None,handle,ev) is returned
        kw = logs[-1]
        assert kw["bias"] == shared and kw["allocate_on_comm_stream"] == (ev is event)
        cases[f"combine/{ev is event}/{shared}"] = kw
    steps = []
    with patch.object(api.eplb, "current", lambda:NS(num_moe_layers=2,update_step=steps.append),create=True):
        for layer,prompt in itertools.product((0,1),(False,True)):
            steps.clear()
            api.DeepseekMoE._finish_decode_step(NS(layer_idx=layer),NS(is_prompt=prompt))
            assert steps == ([False] if layer==1 and not prompt else [])
            cases[f"finish/{layer}/{prompt}"] = list(steps)
    return cases


def gate_arguments(api):
    x = torch.tensor([[1.,2.],[0.,-1.]]).bfloat16()
    weight = torch.tensor([[1.,2.],[-2.,1.]]).bfloat16()
    state = NS(simulated_imbalance_ratio=0, ep_size=2, gate=NS(weight=weight), num_topk=2,
               routed_scaling_factor=.625, ep_rank=1, e_score_correction_bias=torch.tensor([1.,-1.]),
               e_score_correction_bias_vl=torch.tensor([2.,0.]), scoring_func="sqrtsoftplus")
    el = NS(logical_to_physical_map=torch.tensor([[1],[0]]),logical_count=torch.tensor([1,1]))
    state._eplb_layer = lambda:el
    total = {}
    for prompt, cp, image, supplied in itertools.product((False,True),(1,2),(False,True),(False,True)):
        out = (torch.empty((2,2),dtype=torch.long),torch.empty((2,2))) if supplied else None
        mask = torch.tensor([False,True]) if image else None
        md = NS(is_prompt=prompt, gate_force_random="ep",gate_force_random_cp="cp",valid_token_mask=torch.tensor([True,False]))
        if image:
            md.images_seq_mask = mask
        def gate(h,w,**kw):
            assert h is x and w is weight and kw["out"] is out
            assert kw["mask"] is md.valid_token_mask and kw["bias"] is state.e_score_correction_bias
            assert kw["image_bias"] is (state.e_score_correction_bias_vl if image else None)
            assert kw["image_token_mask"] is mask and kw["to_physical_map"] is el.logical_to_physical_map
            assert kw["logical_count"] is el.logical_count and kw["num_topk"] == 2 and kw["num_shared_experts"] == 0
            assert kw["routed_scaling_factor"] == .625 and not kw["use_shared_as_routed"] and kw["ep_rank"] == 1
            assert kw["force_random"] == ("cp" if prompt and cp>1 else "ep") and kw["scoring_func"]=="sqrtsoftplus"
            return out if supplied else (el.logical_count, weight)
        with patch.object(api.deep_gemm,"bf16_mega_gate",gate,create=True), patch.object(api.PG,"context_parallel_group",lambda:NS(size=lambda:cp),create=True):
            idx, scores = api.DeepseekMoE.gate_forward(state,x,md,out)
        assert idx is (out[0] if supplied else el.logical_count) and scores is (out[1] if supplied else weight)
        total[f"{prompt}/{cp}/{image}/{supplied}"] = {"forced": "cp" if prompt and cp>1 else "ep", "out": supplied}
    return total


def run(api):
    return {"浮点比例":ratio_cases(api), "模拟负载":simulation(api),
            "通信参数":communication(api), "选专家参数":gate_arguments(api)}
