"""让原主模型构造并连续调用两个解码层，核对归一化、稀疏检索、注意力、专家、最终输出与物理写槽。"""

import os
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from attention_checks import forward as attention_fixture
from attention_checks import loader as attention_loader
from deepseek_checks import backbone as trunk
from deepseek_checks import layers as sparse
from index_attention_checks import loader as index_loader
from index_attention_checks import numerics as index_fixture
from mlp_checks import loader as expert_loader
from mlp_checks import numerics as expert_fixture

FILES = [*trunk.FILES, *sparse.FILES, "deepinfer/model_executor/models/v4_modules/hc.py", "deepinfer/model_executor/layers/layernorm.py"]


def values(tensor):
    return tensor.float().tolist()


def rms(x, module):
    return torch.nn.functional.rms_norm(x.float(), (4,), module.weight.float(), module.variance_epsilon).to(x.dtype) * module.out_scale


def scenario(api, idx, mlp, prompt, restricted, *, replay=False):
    deep, attention = api._deepseek, idx._attention
    fixture = attention_fixture.Fixture(attention)
    index = index_fixture.Fixture(idx, n=2, max_kv=640, logical_dim=128, heads=1, page=16)

    class Experts(expert_fixture.Fixture):
        hidden, intermediate = 4, 16

    experts = Experts(mlp)
    gen = torch.Generator().manual_seed(9731)
    packed = (torch.randn((640, 1, 4), generator=gen) * 18).bfloat16()
    q_proj = torch.randn((2, 128), generator=gen)
    k_proj = torch.randn((4, 128), generator=gen)
    _, _, index_cache, ind_meta = index.inputs(prompt)
    ind_meta.klen["2"] = torch.tensor([630, 625], dtype=torch.int32)
    ind_meta.ke["2"] = ind_meta.ks["2"] + ind_meta.klen["2"]
    caches = [fixture.cache(True, True) for _ in range(2)]
    for cache in caches:
        cache.ca_cache, cache.ica_cache = packed, index_cache
    caches[1].swa_cache.add_(32)
    meta = fixture.metadata(prompt, True, True)
    vars(meta).update(vars(ind_meta))
    meta.kv_swa_full_index = torch.tensor([[0, 1], [1, -1]], dtype=torch.int32)
    meta.kv_swa_index = meta.kv_swa_full_index.clone()
    meta.gate_force_random = meta.gate_force_random_cp = None
    meta.valid_token_mask = torch.ones(2, dtype=torch.bool)
    meta.images_seq_mask = torch.tensor([False, True])
    initial = attention_fixture.rows(2, 1)
    saved_input = initial.clone()
    old_swa = [c.swa_cache.clone() for c in caches]
    old_packed, old_index = packed.clone(), index_cache.clone()
    selected, routing, kernel, att_inputs, att_outputs, mlp_outputs = [], [], [], [], [], []
    shared = []
    layers_out = []

    def construct_attention(src, i, cfg, topology):
        producer = i == 0
        m = fixture.layer(swa=True, packed=True, sparse=True, source=producer, shared=True)
        m.src, m.topology, m.layer_idx = src, topology, i
        m.softmax_scale = 0.0002
        role = "source" if producer else ("consumer" if restricted else "ordinary")
        m.index_attn = index.layer(role=role, store_index_k=producer, shared=True)
        if producer:
            m.index_attn.index_k_module.forward_pre_norm = lambda k: (k.float() @ k_proj).bfloat16()
        m.index_n_head, m.index_head_dim = 1, 128

        def project(q):
            projected = ((1 if producer else -1) * q.float() @ q_proj).to(q.dtype)
            return torch.cat([q, q + 1, projected], -1)

        m.q_b_proj = project
        return m

    def observe_index(module, args, kw, out):
        weights, query, _ = args
        rt = kw["cross_layer_runtime"]
        candidate = rt.block_candidate_idxs if module.use_candidate_topk else None
        expect = index_fixture.independent(index, weights, query, index_cache, meta, candidate)
        assert out.dtype == expect.dtype and torch.equal(out, expect)
        selected.append(out.clone())

    def observe_routing(module, args, out):
        inputs, bf16, metadata = args
        assert inputs is bf16 and metadata is meta
        expected, ids, weights = experts.expected(bf16, meta)
        assert torch.equal(out, expected) and torch.equal(experts.gate_result[0], ids)
        routing.append((ids.clone(), weights.clone()))
        mlp_outputs.append(out.clone())

    def observe_attention(module, args, kw):
        a, b = kw["hidden_states"], kw["hidden_states_bf16"]
        assert a and b and a is not b and a._value is b._value
        assert kw["cross_layer_runtime"] is shared[-1]
        att_inputs.append(a._value.clone())

    def consume(i, args, kw):
        move, cache, metadata, residual = args
        assert move and cache is caches[i] and metadata is meta and kw["embed_hook"] is None
        runtime = kw["cross_layer_runtime"]
        if i == 0:
            assert residual is None and runtime.block_candidate_idxs is None
        else:
            assert residual is layers_out[0][1] and runtime is shared[0] and runtime.block_candidate_idxs is not None
        shared.append(runtime)

    def verify(out):
        assert len(kernel) == len(att_outputs) == len(routing) == len(mlp_outputs) == len(shared) == len(layers_out) == 2
        assert torch.equal(initial, saved_input)
        merged = saved_input
        normed = []
        for i, layer in enumerate(model.layers):
            if i:
                merged = merged + mlp_outputs[i - 1]
            # Reconstruct the residual at attention and FFN hand-offs, independently of HCLayerMixin.
            normalized = rms(merged, layer.attn_layernorm)
            assert torch.equal(att_inputs[i], normalized)
            normed.append(values(normalized))
            residual = merged + att_outputs[i]
            assert torch.equal(layers_out[i][1], residual) and torch.equal(layers_out[i][0], mlp_outputs[i])
            expected, ids, _ = experts.expected(rms(residual, layer.ffn_layernorm), meta)
            assert torch.equal(mlp_outputs[i], expected) and torch.equal(routing[i][0], ids)
            merged = residual
        expected = rms(mlp_outputs[-1] + merged, model.output_norm)
        assert torch.equal(out, expected)
        slots = meta.slot_mapping_store_swa.tolist()
        expected_packed = old_packed.clone()
        expected_packed[:2, 0] = (att_inputs[0] + 2) + 3
        assert torch.equal(packed, expected_packed)
        expected_index_cache = old_index.clone()
        data, scales = index.planes(expected_index_cache)
        keys = (expected_packed[:2, 0].float() @ k_proj).bfloat16()
        kv_values, kv_scale = index.pack(keys)
        physical = meta.slot_mapping_store_ca["2"].long()
        data[physical // index.page, physical % index.page] = kv_values
        scales[physical // index.page, physical % index.page] = kv_scale
        assert torch.equal(index_cache, expected_index_cache) and not torch.equal(index_cache, old_index)
        for k, c in enumerate(caches):
            changed = (c.swa_cache != old_swa[k]).flatten(1).any(-1).nonzero().flatten().tolist()
            assert changed == slots, (k, changed, slots)
            expected_swa = old_swa[k].clone()
            expected_swa[slots] = ((att_inputs[k] + 1) + meta.positions[:, None]).add(1).unsqueeze(1)
            assert torch.equal(c.swa_cache, expected_swa)
            expected_index = selected[k]
            seen = kernel[k][0]
            if prompt:
                assert torch.equal(seen[:, 2:], torch.where(expected_index == -1, expected_index, expected_index + 4))
            else:
                assert torch.equal(seen, expected_index)
        assert [r[0] for r in index.trace].count("store-index-k") == 1
        digest = sparse.digest
        return dict(
            slots=slots,
            attention_norm=normed,
            selected=[s.tolist() for s in selected],
            attention=[values(x) for x in att_outputs],
            residual=[values(r) for x, r in layers_out],
            experts=[values(x) for x in mlp_outputs],
            routes=[i.tolist() for i, w in routing],
            final=values(out),
            swa=[digest(c.swa_cache) for c in caches],
            stored=[values(c.swa_cache[slots]) for c in caches],
            compressed=digest(packed),
            compressed_untouched_sha256=digest(old_packed[2:]),
            compressed_written_rows=values(packed[:2, 0]),
            index_cache=digest(index_cache),
            candidate=digest(shared[0].block_candidate_idxs),
        )

    with torch.inference_mode(), ExitStack() as st:
        st.enter_context(experts.patches())
        st.enter_context(fixture.patches())
        st.enter_context(index.patches())
        st.enter_context(patch.object(attention, "_fixture_decoder_layer", api))
        sparse.install_backend(st, attention, fixture, kernel)
        rms_class = deep.convert_rmsnorm.__globals__["RMSNorm"]
        st.enter_context(patch.dict(rms_class.forward.__globals__, norm_forward=trunk.norm_kernel))
        st.enter_context(patch.object(deep, "PG", NS(context_parallel_group=lambda: NS(size=lambda: 1))))
        st.enter_context(patch.object(deep.envs, "DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE", "off"))
        cfg = trunk.fixed_config(deep)
        cfg.n_prefill_layer = 2
        with patch.object(api, "V4Attention", construct_attention), patch.object(api, "DeepseekMoE", lambda src, i, cfg: experts.layer()):
            model, _, _, _ = trunk.build(deep, cfg, st)
        st.enter_context(patch.object(api, "V4Attention", attention.V4Attention))
        assert deep.DeepseekDecoderLayer is api.DeepseekDecoderLayer
        assert deep.Movable is api.Movable
        for i, l in enumerate(model.layers):
            assert type(l) is api.DeepseekDecoderLayer and type(l.self_attn) is attention.V4Attention
            assert type(l.self_attn.index_attn) is idx.MQA and type(l.mlp) is mlp.DeepseekMoE
            assert type(l.attn_layernorm) is rms_class and type(l.ffn_layernorm) is rms_class
            st.callback(l.self_attn.index_attn.register_forward_hook(observe_index, with_kwargs=True).remove)
            st.callback(l.self_attn.register_forward_pre_hook(observe_attention, with_kwargs=True).remove)
            st.callback(l.self_attn.register_forward_hook(lambda _, a, result: att_outputs.append(result.clone())).remove)
            st.callback(l.mlp.register_forward_hook(observe_routing).remove)
            st.callback(l.register_forward_pre_hook(lambda _, a, k, j=i: consume(j, a, k), with_kwargs=True).remove)
            st.callback(l.register_forward_hook(lambda _, a, result: layers_out.append((result[0].clone(), result[1]))).remove)
        out = model(caches, meta, initial).hidden_states
        first = verify(out)
        if not replay:
            return first
        # Reuse these model and cache instances. Rewind the tensors for a second
        # decode so that the two trials differ in exactly one previously written key.
        assert prompt and restricted
        saved_swa = [c.swa_cache.clone() for c in caches]
        saved_ca, saved_keys = packed.clone(), index_cache.clone()
        prompt = False
        meta.is_prompt = False
        meta.positions = torch.tensor([8, 9])
        meta.positions_c = {"2": meta.positions}
        meta.slot_mapping_store_swa = torch.tensor([3, 4])
        meta.slot_mapping_store_ca = {"2": torch.tensor([2, 3], dtype=torch.int32)}
        meta.kv_swa_index = torch.tensor([[1, 3], [2, 4]], dtype=torch.int32)
        initial = torch.tensor([[4, 1, -2, 7], [3, 8, -5, 2]], dtype=torch.bfloat16)
        saved_input = initial.clone()
        reports = {}
        for label in ("intact", "changed_first_request"):
            for cache, snapshot in zip(caches, saved_swa, strict=True):
                cache.swa_cache.copy_(snapshot)
            packed.copy_(saved_ca)
            index_cache.copy_(saved_keys)
            if label == "changed_first_request":
                caches[0].swa_cache[1, 0] = torch.tensor([200, -200, 180, -180])
            old_swa = [c.swa_cache.clone() for c in caches]
            old_packed, old_index = packed.clone(), index_cache.clone()
            for listing in (selected, routing, kernel, att_inputs, att_outputs, mlp_outputs, shared, layers_out, index.trace):
                listing.clear()
            seen = []
            core = attention._fixture_backend
            kernel_decode = core.flash_mla_with_kvcache

            def checked_kernel(**kwargs):
                i = len(seen)
                address = kwargs["indices"].squeeze(1)
                bank = kwargs["k_cache"].reshape(-1, 4)
                assert torch.equal(address, meta.kv_swa_index) and bank.data_ptr() == caches[i].swa_cache.data_ptr()
                old_rows = bank[address[:, 0].long()]
                assert torch.equal(old_rows, old_swa[i][[1, 2], 0])
                seen.append(values(old_rows))
                return kernel_decode(**kwargs)

            with patch.object(core, "flash_mla_with_kvcache", checked_kernel):
                sample = verify(model(caches, meta, initial).hidden_states)
            assert len(seen) == 2
            reports[label] = {
                "history": seen,
                "read_slots": meta.kv_swa_index.tolist(),
                "write_slots": sample["slots"],
                "attention": sample["attention"],
                "final": sample["final"],
            }
        a, b = reports.values()
        assert a["history"][0][1:] == b["history"][0][1:] and a["history"][1] == b["history"][1]
        assert a["final"][0] != b["final"][0] and a["final"][1] == b["final"][1]
        return {"prefill_slots": first["slots"], "decode": reports}


def run(api, lower_root, *, replay=False):
    """Run both two-layer phases with independently selected attention, index and experts."""
    original = api._sealed_root
    lower_root = Path(lower_root).resolve()
    directory = lower_root / index_loader.REL
    result = {}
    with ExitStack() as owners:
        owners.enter_context(patch.dict(os.environ, {"DEEPINFER_TEST_FLASHMLA_REFERENCE": str(original / attention_loader.VENDOR)}))
        mlp = owners.enter_context(expert_loader.loaded(lower_root, directory, original))
        idx = owners.enter_context(index_loader.loaded(lower_root, directory, directory, original))
        for mod, name in ((mlp, "mlp.py"), (idx, "index_attn.py"), (idx._attention, "attn.py")):
            assert Path(mod.__file__).resolve() == directory / name
        for phase, prompt in (("prefill", True), ("decode", False)):
            free, restricted = (scenario(api, idx, mlp, prompt, limited) for limited in (False, True))
            assert free["selected"][0] == restricted["selected"][0] and free["experts"][0] == restricted["experts"][0]
            assert free["selected"][1] != restricted["selected"][1] and free["final"] != restricted["final"]
            result[phase] = {"unrestricted": free, "restricted": restricted}
        if replay:
            result["cross_step"] = scenario(api, idx, mlp, True, True, replay=True)
    return result
