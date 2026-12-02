"""从两层 DFlash 解码块的主键写入，经草稿注意力与专家，核到下一轮目标采样。"""

import importlib
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from dflash_checks import cache, construction, forward, rounds
from torch import nn

FILES = ["deepinfer/model_executor/layers/tilelang_ops/get_kv_index.py", "deepinfer/model_executor/input_metadata/dflash.py"]
FILES += [*forward.EXTRA_FILES, *cache.FILES, *rounds.FILES]
FEATURES = torch.tensor(
    [[1.0, 3.0, -2.0, 2.0], [3.0, -2.0, 1.0, 4.0], [-3.0, 1.0, 4.0, -2.0], [1.0, -2.0, 3.0, -4.0]], dtype=torch.bfloat16
)


class Block(nn.Module):
    def __init__(self, draft, cfg):
        super().__init__()
        self.self_attn, self.experts = draft.self_attn, draft.mlp
        self.norm1, self.norm2 = draft.attn_layernorm, draft.ffn_layernorm
        self.cfg = cfg


def configure_blocks(api, f):
    layers = []
    records = []
    for old in f.net.layers:
        block = Block(old, api._dflash.AttrDict(moe={"scope": "draft-only", "id": old.layer_idx}))
        cfg = api._dflash.AttrDict(moe={"scope": "main"}, hc_enabled=f.mode != "plain")

        def expert(module, layer_idx, layer_cfg):
            assert module is old.mlp and layer_idx == old.layer_idx
            assert layer_cfg.moe == block.cfg.moe and cfg.moe == {"scope": "main"}
            records.append((layer_idx, layer_cfg.moe.scope))
            return module

        def attention(module, layer_idx, layer_cfg, *, prefill_only):
            assert module is old.self_attn and layer_idx == old.layer_idx and layer_cfg is cfg and not prefill_only
            return module

        def norm(module, *, use_fp8):
            assert not use_fp8
            return module

        with patch.multiple(api, MoeDecoderBlockHC=Block, DeepseekMoE=expert, DFlashAttention=attention, convert_rmsnorm=norm):
            layer = api.DFlashDecoderLayer(block, old.layer_idx, cfg)
        assert type(layer) is api.DFlashDecoderLayer and layer.self_attn is old.self_attn and layer.mlp is old.mlp
        # Use sealed HC methods with the same CPU tensor references as the independent mHC oracle.
        forward.make_hc_layer(f.ref, layer, f.mode)
        layers.append(layer)
    f.net.layers = nn.ModuleList(layers)
    assert records == [(3, "draft-only"), (7, "draft-only")]
    f.net.projection = f.net.projection_norm = nn.Identity()
    f.net.MTP_num_layers, f.net.qk_head_dim = 2, 4
    f.net.main_kv_proj = nn.Linear(4, 8, bias=False, dtype=torch.bfloat16)
    eye = torch.eye(4, dtype=torch.bfloat16)
    f.net.main_kv_proj.weight.copy_(torch.cat((eye, eye.roll(1, dims=1))))


def write_main(f, *, omit_request=False):
    slots = [0, 2, 1, 4]
    positions = [0, 2, 3, 5]
    # Slot 2 or 4 contains a rejected target key; the next draft will overwrite both.
    meta = NS(mirror_cp_reverse_index=None, positions=torch.tensor(positions), slot_mapping_store_swa=torch.tensor(slots))
    before = {idx: c.swa_cache.clone() for idx, c in f.caches.items()}
    args = (FEATURES, meta)
    if omit_request:
        args = (
            FEATURES[2:],
            NS(mirror_cp_reverse_index=None, positions=meta.positions[2:], slot_mapping_store_swa=meta.slot_mapping_store_swa[2:]),
        )
    f.net.update_main_cache(*args, f.caches)
    snapshots = {}
    for i, l in enumerate(f.net.layers):
        expected = before[l.layer_idx].clone()
        keys = FEATURES if i == 0 else FEATURES.roll(-1, dims=1)
        rot = forward.rope(forward.rms(keys, l.self_attn.kv_norm.weight, 0.03125), meta.positions)
        packed = rot.to(torch.float8_e4m3fn).bfloat16()
        take = slice(2, None) if omit_request else slice(None)
        expected[slots[take], 0] = packed[take]
        forward.exact(f.caches[l.layer_idx].swa_cache, expected)
        snapshots[l.layer_idx] = expected
    return snapshots


def installed_setup(api, lower_root, *, omit_request=False):
    base = forward.setup

    @contextmanager
    def setup(draft, mode="plain"):
        with base(draft, mode, components_project=lower_root) as f:
            configure_blocks(api, f)
            f.after_main = write_main(f, omit_request=omit_request)
            yield f

    return setup


def retry_case(f):
    _, final, expected_layers, _ = forward.oracle(f)
    marker = ArithmeticError("second draft layer expert")
    try:
        with patch.object(f.net.layers[1].mlp, "forward", side_effect=marker):
            f.net.forward_drafts(f.gold, f.md, f.caches)
    except ArithmeticError as exc:
        assert exc is marker
    else:
        raise AssertionError("DFlash 草稿解码未传播第二层专家异常")
    for i, c in f.caches.items():
        forward.exact(c.swa_cache, expected_layers[i])
    forward.exact(f.net.forward_drafts(f.gold, f.md, f.caches), final)
    return {"error": str(marker), "main_and_draft_slots_preserved": True, "retried_hidden": forward.data(final)}


def chains(api, lower_root, mode, *, omit_request=False, test_retry=False):
    setup = installed_setup(api, lower_root, omit_request=omit_request)
    with setup(api._dflash, mode) as f:
        result = forward.case(f)
        reads = f.md.dflash_kv_index.tolist()
        assert reads == [[0, 2, -1], [0, 2, 3], [1, 4, -1], [1, 4, 5]]
        for layer in f.net.layers:
            idx = layer.layer_idx
            cached = f.caches[idx].swa_cache
            for slot in (2, 4):
                assert not torch.equal(cached[slot], f.after_main[idx][slot])
            for slot in (0, 1, 6, 7):
                forward.exact(cached[slot], f.after_main[idx][slot])
        result["main_slots_written"] = [1, 4] if omit_request else [0, 2, 1, 4]
        result["draft_slots_written"] = f.md.dflash_newx_slot_mapping_store.tolist()
        result["read_index"] = reads
        result["overwritten_main_slots"] = [2, 4]
        if test_retry:
            for idx, c in f.caches.items():
                c.swa_cache.copy_(f.after_main[idx])
            result["interrupted"] = retry_case(f)
        return result


def constructor(api):
    """从真实 DFlash 构造两层，核仅预填形状、完整权重转移及带缩放的物理缓存。"""
    draft = api._dflash
    assert draft._decoder is api and draft.DFlashDecoderLayer is api.DFlashDecoderLayer
    with ExitStack() as s:
        s.enter_context(torch.random.fork_rng(devices=[]))
        torch.manual_seed(307)
        s.enter_context(
            patch.multiple(
                draft.envs,
                create=True,
                DEEPINFER_USE_NEXTN_DECODE=3,
                DEEPINFER_SAMPLER_FORCE_TOPK=0,
                DEEPINFER_DFLASH_CONFIDENCE_HEAD_TEMPERATURE=0.75,
                DEEPINFER_BATCH_INVARIANT=True,
            )
        )
        env, hf, mirror = construction.prepare(draft, s)
        records = {}
        for label, prompt, fp8 in (("completion", False, False), ("prefill", True, True)):
            cfg = construction.config(draft, env, prompt=prompt)
            records[label] = construction.weights(draft, env, hf, cfg, fp8=fp8, missing_conf=prompt)
            heads, args = construction.model_args(env, hf, cfg)
            model = draft.DFlash(*args)
            assert [type(layer) is api.DFlashDecoderLayer for layer in model.layers] == [True, True]
            for layer in model.layers:
                assert hasattr(layer, "mlp") is not prompt and hasattr(layer, "attn_layernorm") is not prompt
        records["packed_main_slots"] = construction.cache_paths(draft, env, hf, mirror)
    return records


def decode_entries(api, lower_root):
    """在同一实例、两份 SWA 存储上执行 update_main_cache 与 decode_forward。"""
    draft = api._dflash
    meta_module = importlib.import_module("deepinfer.model_executor.input_metadata.dflash")
    kernel_ref = cache.sealed_def(api._sealed_root, FILES[0], "get_fused_dflash_get_input_ref", {"torch": torch})
    pools = [3, 1]
    with ExitStack() as s:
        sampler, _, _, _ = rounds.direct_fixture(draft, s)
        s.enter_context(patch.object(meta_module, "get_fused_dflash_get_input", kernel_ref))
        f = s.enter_context(forward.setup(draft, "plain", components_project=lower_root))
        configure_blocks(api, f)
        net = f.net
        for key in (
            "output_cpu",
            "output_gpu",
            "decode_graph_runner",
            "max_MTP_value",
            "max_num_seqs",
            "logprobs_dim",
            "vocab_size",
            "force_topk",
            "enable_markov",
            "enable_confidence",
            "mtp_info_pool",
        ):
            setattr(net, key, getattr(sampler, key))
        net.window_size = 2
        net.post_norm = f.ref.RMSNorm(4, 0.03125, torch.tensor([0.25, 1.5, 0.75, 1.0], dtype=torch.bfloat16))
        net.lm_head = NS(weight=forward.matrix(308, 16, 4))
        weight = torch.tensor([[0.25, -0.125, 0.625, -0.375]], dtype=torch.bfloat16)
        with patch.object(draft, "envs", NS(DEEPINFER_DFLASH_CONFIDENCE_HEAD_TEMPERATURE=(0.65, 1.45))):
            net.confidence_head = draft.ConfidenceHead(4, 0, 2, nn.Parameter(weight, requires_grad=False))

        # PyTorch's CPU index_copy_ requires int64; production metadata returns int32 physical slots.
        def transform(x, *, norm_args, rope_args, cast_args=None, out_args=None):
            if out_args is not None:
                out_args = NS(**{**vars(out_args), "slot": out_args.slot.long()})
            return forward.transformed(x, norm_args=norm_args, rope_args=rope_args, cast_args=cast_args, out_args=out_args)

        s.enter_context(patch.object(f.fixture.api, "fused_norm_rope_cast_store_kvcache", transform))

        source_meta = meta_module.DFlashMetadataMixin()
        source_meta.__dict__.update(vars(f.md))
        source_meta.block_tables = torch.empty((2, 0), dtype=torch.int32)
        source_meta.input_ids = torch.tensor([4, 2, 3, 1, 4, 5], dtype=torch.int32)
        source_meta.positions = torch.tensor([1, 2, 3, 0, 1, 2], dtype=torch.int32)
        source_meta.slot_mapping_store_swa = torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.int32)
        source_meta.valid_token_mask = torch.ones(6, dtype=torch.bool)
        source_meta.gate_force_random = None
        source_meta.mirror_cp_reverse_index = None
        source_meta.dflash_kv_index = None
        source_meta.dflash_newx_slot_mapping_store = None
        features = torch.cat([FEATURES, FEATURES[[1, 0]] * 0.5])

        class Caches(dict):
            swa_block_size_kvstore = 4

        caches = Caches(f.caches)
        net.update_main_cache(features, source_meta, caches)
        snapshots = {idx: c.swa_cache.clone() for idx, c in caches.items()}
        for i, l in enumerate(net.layers):
            keys = features if i == 0 else features.roll(-1, dims=1)
            rot = forward.rope(forward.rms(keys, l.self_attn.kv_norm.weight, 0.03125), source_meta.positions)
            forward.exact(snapshots[l.layer_idx][1:7, 0], rot.to(torch.float8_e4m3fn).bfloat16())

        inp = rounds.decode(draft, [2, 4], pools, [1, 1], [False, False], start=23)
        inp.first_token_positions.copy_(torch.tensor([0, 3], dtype=torch.int32))
        f.md = source_meta.build_dflash_input(inp.first_token_positions, inp.driver.last_valid_offset, 2, 2, swa_block_size=4)
        assert f.md.positions.tolist() == [3, 4, 2, 3] and f.md.dflash_newx_slot_mapping_store.tolist() == [3, 0, 6, 7]
        windows = [[1, 2, 3, 0]] * 2 + [[4, 5, 6, 7]] * 2
        assert f.md.dflash_kv_index[:, :4].tolist() == windows and (f.md.dflash_kv_index[:, 4:] == -1).all()
        _, oracle, expected_cache, _ = forward.oracle(f)
        h = forward.rms(oracle, net.post_norm.weight, 0.03125)
        expected = (h.float() @ net.lm_head.weight.float().T).argmax(-1).view(2, 2)
        out = net.decode_forward(source_meta, caches, inp)
        assert out.token_ids.tolist() == expected.tolist() == net.output_cpu.narrow(2).token_ids.tolist()
        assert source_meta.dflash_newx_slot_mapping_store is None and source_meta.dflash_kv_index is None
        for idx, c in caches.items():
            forward.exact(c.swa_cache, expected_cache[idx])
            overwritten = (c.swa_cache != snapshots[idx]).flatten(1).any(1).nonzero().flatten().tolist()
            assert overwritten == [0, 3, 6, 7]
        for i, slot in enumerate(pools):
            sl = slice(slot * 2, slot * 2 + 2)
            assert net.mtp_info_pool.token_ids[sl].tolist() == expected[i].tolist()
            assert net.mtp_info_pool.logprobs[sl].argmax(-1).tolist() == expected[i].tolist()
        return {
            "positions": f.md.positions.tolist(),
            "draft_writes": f.md.dflash_newx_slot_mapping_store.tolist(),
            "read_windows": windows,
            "historical_keys_retained": [1, 2, 4, 5],
            "rejected_main_keys_replaced": [3, 6],
            "pool_slots": pools,
            "drafts": out.token_ids.tolist(),
            "confidence": out.confidence_rates.tolist(),
        }


@torch.inference_mode()
def run(api, lower_root):
    results = {"weights_and_prefill": constructor(api)}
    for mode in ("plain", "shifted", "head"):
        results[mode] = chains(api, lower_root, mode, test_retry=mode == "plain")
    changed = chains(api, lower_root, "plain", omit_request=True)
    full = results["plain"]
    assert full["hidden"][:2] != changed["hidden"][:2] and full["hidden"][2:] == changed["hidden"][2:]
    results["omitted_first_request"] = {
        "main_slots_written": changed["main_slots_written"],
        "hidden": changed["hidden"],
        "untouched_request_rows": [2, 3],
    }
    # The previous trial samples the computed hidden states, then verifies proposals from the same pool.
    setup = installed_setup(api, lower_root)
    with patch.object(forward, "setup", setup):
        results["next_target"] = forward.joint(api._dflash)
    results["same_model_decode_forward"] = decode_entries(api, lower_root)
    return results


def cross(api, lower_root):
    """只跑同一个草稿模型的缓存写入、两层前向与池回写，供上下游独立换版。"""
    with torch.inference_mode():
        return decode_entries(api, lower_root)
