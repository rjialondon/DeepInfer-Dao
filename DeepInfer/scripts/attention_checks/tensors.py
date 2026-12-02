"""在真实 PyTorch CPU 张量上观察 V4Attention 的缓存、投影、索引和 CP 预留字节。"""
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import patch
from weakref import ref

import torch


def layer(api, **state):
    obj = api.V4Attention.__new__(api.V4Attention)
    torch.nn.Module.__init__(obj)
    for name, value in state.items():
        setattr(obj, name, value)
    return obj


def tensor(value):
    if value is None:
        return None
    return {"dtype": str(value.dtype), "shape": list(value.shape), "stride": list(value.stride()),
            "offset": value.storage_offset(), "value": value.tolist()}


def shares_tensor_storage(left, right):
    return left.untyped_storage().data_ptr() == right.untyped_storage().data_ptr()


def failure(expected, func, *args):
    try:
        func(*args)
    except expected as exc:
        return {"type": type(exc).__name__, "message": str(exc)}
    raise AssertionError(f"expected {expected.__name__}")


def check_buffers(api):
    obj = layer(api, use_shared_kv=False, is_kv_source=True, qk_head_dim=3)
    old = torch.arange(12).reshape(4, 1, 3).bfloat16()
    state = NS(loaded_prefill_kv=old, loaded_prefill_kv_main_offset=2)
    cpu = torch.device("cpu")
    new = obj._prepare_prefill_kv(4, 2, cpu, state)
    new.fill_(-2)
    assert (state.loaded_prefill_kv is old and state.loaded_prefill_kv_main_offset == 2
            and not shares_tensor_storage(new, old))
    seen = {"private": tensor(new), "prior": tensor(old)}
    obj.use_shared_kv = True
    source = obj._prepare_prefill_kv(4, 2, cpu, state)
    assert state.loaded_prefill_kv is None and state.loaded_prefill_kv_main_offset == 0
    source.copy_(old * 2)
    state.loaded_prefill_kv, state.loaded_prefill_kv_main_offset = source, 2
    obj.is_kv_source = False
    reused = obj._prepare_prefill_kv(4, 2, cpu, state)
    assert reused is source
    reused[1].fill_(99)
    seen["reused"] = tensor(state.loaded_prefill_kv)
    seen["wrong-rows"] = failure(AssertionError, obj._prepare_prefill_kv, 3, 2, cpu, state)
    seen["wrong-main-offset"] = failure(AssertionError, obj._prepare_prefill_kv, 4, 1, cpu, state)
    state.loaded_prefill_kv = None
    seen["missing-source"] = failure(AttributeError, obj._prepare_prefill_kv, 4, 2, cpu, state)
    obj.is_kv_source = True
    seen["empty-source"] = tensor(obj._prepare_prefill_kv(0, 0, cpu, state))
    return seen


def check_projections(api):
    obj = layer(api, q_a_kv_swa_proj=lambda x: x, kv_swa_proj=lambda x: x * 2,
                use_swa=True, yoco_swa_share_hidden=False, layer_idx=7, q_lora_rank=3, qk_head_dim=2,
                num_heads=2, index_n_head=1, index_head_dim=2, use_fused_norm_rope_attn_rope_cast=True)
    # Both column/row strides and the nonzero storage offset survive basic split + unflatten.
    backing = torch.arange(32, dtype=torch.float32).reshape(4, 8)
    raw = backing[1:3, 1:6]
    q, swa = obj._project_q_and_swa(raw, None)
    assert shares_tensor_storage(q, backing) and shares_tensor_storage(swa, backing)
    swa[0, 0] = 77
    seen = {"local-q": tensor(q), "local-swa": tensor(swa), "write-through": tensor(raw)}
    obj.use_swa = False
    plain_q, plain_swa = obj._project_q_and_swa(raw, None)
    assert plain_q is raw and plain_swa is None
    seen["q-only"] = True
    shared = torch.tensor([[8., 9.], [3., 4.]])
    obj.use_swa, obj.yoco_swa_share_hidden = True, True
    shared_q, shared_swa = obj._project_q_and_swa(raw, shared)
    assert shared_q is raw
    seen["shared-swa"] = tensor(shared_swa)
    seen["missing-shared"] = failure(AssertionError, obj._project_q_and_swa, raw, None)
    obj.yoco_swa_share_hidden = False
    seen["bad-split"] = failure(RuntimeError, obj._project_q_and_swa, raw[:, :-1], None)
    obj.q_a_norm = lambda x: x
    obj.q_b_proj = lambda x: x
    positions = torch.tensor([3, 5])
    q_b_input = backing[1:3, 1:7]
    obj.has_local_index = True
    q_b, idx = obj._project_q_b(q_b_input, positions)
    assert shares_tensor_storage(q_b, q_b_input) and shares_tensor_storage(idx, q_b_input)
    seen["q-heads"], seen["index-heads"] = tensor(q_b), tensor(idx)
    obj.has_local_index = False
    heads, idx = obj._project_q_b(q_b_input[:, :4], positions)
    seen["q-heads-alone"] = tensor(heads)
    assert idx is None
    seen["bad-head-width"] = failure(RuntimeError, obj._project_q_b, q_b_input, positions)
    return seen


def check_hidden(api):
    obj = layer(api)
    raw = torch.arange(24, dtype=torch.float32).reshape(3, 8) + 0.003
    shared = raw.clone()
    result = {}
    for consumer, source, first, supplied in [
        (False, False, False, False), (False, True, False, False), (True, False, False, False),
        (True, True, True, False), (True, True, False, True), (False, True, False, True)
    ]:
        obj.is_yoco_hidden_consumer_layer, obj.is_first_yoco_consumer_layer = consumer, first
        obj.PackedWkv = object() if source else None
        item = obj._resolve_shared_hidden(raw, shared if supplied else None)
        identity = "shared" if item is shared else "current" if item is raw else "none" if item is None else "copy"
        expected = "shared" if supplied else "current" if consumer and source and first else "none"
        assert identity == expected
        result[f"resolve-{consumer}-{source}-{first}-{supplied}"] = identity
    obj.is_yoco_hidden_consumer_layer, obj.is_first_yoco_consumer_layer, obj.PackedWkv = True, False, object()
    result["uninitialised-yoco"] = failure(AssertionError, obj._resolve_shared_hidden, raw, None)
    obj.current_hidden_proj = None
    assert obj._project_current_hidden_inputs(raw) == (None, None)
    result["no-projection"] = [None, None]
    obj.current_hidden_proj = lambda x: x
    obj.current_hidden_proj_layout = (("index_kv", 1), ("index_weights", 2), ("kv", 5))
    kv, weights = obj._project_current_hidden_inputs(raw)
    assert shares_tensor_storage(kv, raw) and not shares_tensor_storage(weights, raw)
    result["split-kv"], result["weights-bf16"] = tensor(kv), tensor(weights)
    bfloat = raw.bfloat16()
    _, weights_bf = obj._project_current_hidden_inputs(bfloat)
    assert shares_tensor_storage(weights_bf, bfloat)
    result["existing-bf16-alias"] = tensor(weights_bf)
    obj.current_hidden_proj_layout = (("index_kv", 8),)
    assert obj._project_current_hidden_inputs(raw) == (None, None)
    result["unused-part"] = [None, None]
    obj.current_hidden_proj_layout = (("kv", 1), ("kv", 7))
    last, _ = obj._project_current_hidden_inputs(raw)
    result["duplicate-name-last-wins"] = tensor(last)
    obj.current_hidden_proj_layout = (("kv", 7),)
    result["mismatched-split"] = failure(RuntimeError, obj._project_current_hidden_inputs, raw)
    return result


def check_budgets(api):
    obj = layer(api, qk_head_dim=16, use_swa=True)
    result = {}
    for c1, packed, shared, swa in [
        (True, True, 0, True), (False, True, 12, True), (False, False, 0, False),
        (True, False, 8, False), (False, True, 0, False)
    ]:
        obj.is_c1, obj.kv_compress_ratio, obj.use_swa = c1, 1 if c1 else 4, swa
        obj.PackedWkv = object() if packed else None
        obj.current_hidden_proj_layout = (("index_kv", 2), ("kv", 5), ("index_weights", 3), ("kv", 2))
        obj.shared_hidden_kv_proj = NS(output_size=shared) if shared else None
        for n, tail in ((0, 0), (3, 2), (9, 1), (2**64 + 1, 0)):
            result[f"{int(c1)}-{int(packed)}-{shared}-{int(swa)}-{n}-{tail}"] = obj.get_max_ag_bytes_per_rank(n, tail)
    for n in (0, 1, 9, 2**64+1):
        result[f"base-{n}"] = api.V4AttentionBase.get_max_ag_bytes_per_rank(obj, n, 70)
    assert result["0-1-12-1-9-1"] == 9*16*4 + 9*2*4 + (9//4)*(19//2)*2 + 19*4
    return result


def check_indices(api):
    obj = layer(api, use_swa=True, has_packed_kv=True, is_sparse=False, ratio_key="4", layer_idx=3,
                use_fused_norm_rope_attn_rope_cast=False, attn_sink_params=None, softmax_scale=0.5)
    swa = torch.tensor([[0, 3, 2, -1], [1, 2, -1, -1]], dtype=torch.int32)
    main = torch.tensor([[2, -1, 0], [-1, 1, 3]], dtype=torch.int32)
    state = NS(prefill_kv_index=None)
    calls = []

    def cat(s, m, cached, current):
        calls.append([cached, current])
        # Host reference for the external index kernel: one padding column separates rows.
        merged = torch.cat([s, torch.where(m == -1, m, m + cached + current)], dim=1)
        out = torch.empty((len(s), 8), dtype=s.dtype)[:, :7]
        out.copy_(merged)
        return out

    with patch.object(api, "kv_index_cat", cat):
        first = obj._get_prefill_kv_index(swa, main, 2, 3, state)
        assert first is state.prefill_kv_index.indices
        again = obj._get_prefill_kv_index(swa, main, 4, 1, state)
        assert first is again and len(calls) == 1
        main[0, 0] = 11
        assert obj._get_prefill_kv_index(swa, main, 1, 4, state) is first
        same_contents = main.clone()
        rebuilt = obj._get_prefill_kv_index(swa, same_contents, 4, 1, state)
        assert rebuilt is not first and rebuilt[0, 4].item() == 16
        new_swa = swa.clone()
        rebuilt_swa = obj._get_prefill_kv_index(new_swa, same_contents, 4, 1, state)
        assert rebuilt_swa is not rebuilt
        changed = obj._get_prefill_kv_index(new_swa, same_contents, 5, 1, state)
        assert changed is not rebuilt_swa
        with patch.object(api, "kv_index_cat", side_effect=LookupError("index kernel unavailable")):
            error = failure(LookupError, obj._get_prefill_kv_index, new_swa, same_contents, 6, 1, state)
        assert state.prefill_kv_index is None
        seen = {"first": tensor(first), "after-copy": tensor(rebuilt), "new-offset": tensor(changed),
                "concat-calls": list(calls), "kernel-error": error, "failure-cleared-old-index": True}

        dense_lengths = torch.tensor([2, 3], dtype=torch.int32)
        positions = torch.tensor([5, 9])
        metadata = NS(kv_ca_index_len={"4": dense_lengths}, positions=positions)
        kv = torch.arange(24, dtype=torch.bfloat16).reshape(12, 1, 2)
        q = torch.ones(2, 1, 2, dtype=torch.bfloat16)
        backend_inputs = []

        def prefill(q_input, cache, index, scale, *, attn_sink, index_length, fused_norm_rope_cast_kwargs):
            assert q_input is q and cache is kv and scale == .5
            backend_inputs.append({"index": tensor(index), "lengths": tensor(index_length),
                                   "lengths-original": index_length is dense_lengths})
            return q_input, None

        timer = NS(record=lambda *a, **kw: nullcontext())
        with patch.object(api, "prefill_attn_varlen_sparse", prefill), patch.object(api, "cuda_timer", timer), \
                patch.object(api, "get_enable_timer_layer", return_value=(2, 3, [2,3])):
            for use_swa, packed, sparse in ((True,True,False), (False,True,False),
                                            (True,True,True), (True,False,False)):
                obj.use_swa, obj.has_packed_kv, obj.is_sparse = use_swa, packed, sparse
                out = obj._prefill_attention(q, kv, main if packed else None, swa if use_swa else None,
                                              4, 1, metadata, state)
                assert out is q and dense_lengths.tolist() == [2,3]
        assert backend_inputs[0]["lengths"]["value"] == [6,7] and backend_inputs[1]["lengths-original"]
        # The caller owns only the cache entry. The replaced tensors must be releasable
        # before the external kernel allocates space for the next merged index.
        obj._get_prefill_kv_index(swa, main, 4, 1, state)
        dead_entry = ref(state.prefill_kv_index)
        dead_tensor = ref(state.prefill_kv_index.indices)
        releases = []

        def check_release(s, m, cached, current):
            releases.append([dead_entry() is None, dead_tensor() is None])
            return cat(s, m, cached, current)

        with patch.object(api, "kv_index_cat", check_release):
            obj._get_prefill_kv_index(swa.clone(), main, 4, 1, state)
        assert releases == [[True, True]]
        seen["old-index-released-before-allocation"] = releases[0]
        seen["prefill-backend-inputs"] = backend_inputs
        return seen


def check_wv_projection(api):
    """External CUDA quantization and GEMM are substituted; reshape, writes, clamp and flatten use CPU tensor methods."""
    from contextlib import ExitStack
    import hashlib

    shape = (3, 8, 32)
    positions = torch.tensor([2, 4, 7])
    packed = torch.arange(3*256, dtype=torch.float32).remainder(7).reshape(shape).bfloat16()
    wv_weight = torch.arange(2*64*128).remainder(3).reshape(2,64,128).bfloat16()
    wv_weight.sf = torch.ones((2,64,1), dtype=torch.int32)
    obj = layer(api, n_wv_group=2, wv_group_dim=128, o_head_dim=64, qk_rope_head_dim=16,
                wv_weight=wv_weight)
    seen = {}

    def digest(t):
        # Byte views preserve the exact FP8 and BF16 bit patterns.
        payload = bytes(t.flatten().contiguous().view(torch.uint8).tolist())
        return {"shape": list(t.shape), "stride": list(t.stride()), "dtype": str(t.dtype),
                "bytes_sha256": hashlib.sha256(payload).hexdigest()}

    for fused, fast_output, specialized, clamp in [(False, False, False, 5.0), (True, False, False, None),
                                                     (True, True, False, None), (True, False, True, None)]:
        events = []
        raw = packed.clone()
        prequant = raw.reshape(3,2,128).to(torch.float8_e4m3fn)
        sf = torch.ones((3,2,1), dtype=torch.int32)
        context = (prequant, sf) if fused else raw
        obj.use_fused_norm_rope_attn_rope_cast = fused
        obj.use_fp8_einsum_output = fast_output
        obj.einsum_out_clamp_value = clamp

        def rope(pos, target, *, conjugate):
            assert pos is positions and conjugate and shares_tensor_storage(raw, target)
            target.add_(2)
            events.append(["rope", list(target.shape)])

        def quant(flat, **kwargs):
            assert kwargs == {"test_gran": 32}
            events.append(["quant", list(flat.shape)])
            return flat.to(torch.float8_e4m3fn), sf

        def use_fast(layer_obj, value, *, is_prompt):
            assert layer_obj is obj and is_prompt
            events.append(["can-specialize", list(value.shape)])
            return specialized

        def specialized_proj(layer_obj, value, scale):
            events.append(["specialized", scale is sf])
            return value.float().sum(-1)

        def einsum(eq, values, weights, out, *, recipe):
            assert eq == "bhr,hdr->bhd" and weights[0] is wv_weight and weights[1] is wv_weight.sf
            a, scale = values
            target = out[0] if isinstance(out, tuple) else out
            events.append(["einsum", list(a.shape), list(scale.shape), list(recipe), list(target.shape)])
            total = torch.einsum(eq, a.float(), weights[0].float())
            if isinstance(out, tuple):
                # Scale the fixture output into FP8 range. Values are verified across both entry paths.
                out[0].copy_(total * 0.125)
                out[1].copy_(torch.arange(out[1].numel()).reshape(out[1].shape))
            else:
                out.copy_(total)

        class Out:
            input_size = 128

            def __call__(self, value):
                components = value if isinstance(value, tuple) else (value,)
                events.append(["out", [list(t.shape) for t in components], [list(t.stride()) for t in components]])
                return value

        obj.out_proj = Out()
        obj.rotary_emb = rope
        with ExitStack() as st:
            st.enter_context(patch.object(api, "can_use_v41f_wv_o_proj", use_fast))
            st.enter_context(patch.object(api, "v41f_wv_o_proj", specialized_proj))
            st.enter_context(patch.object(api, "get_fp8_casting_granularity", return_value=32))
            st.enter_context(patch.object(api, "get_fp8_cast_params", return_value={"test_gran":32}))
            st.enter_context(patch.object(api, "tile_kernels", NS(quant=NS(per_token_cast=quant))))
            st.enter_context(patch.object(api, "deep_gemm", NS(fp8_einsum=einsum)))
            st.enter_context(patch.object(api, "PLATFORM", NS(is_gpu=False, fp8_sf_type=torch.int32)))
            out = obj._wv_and_o_proj(context, positions, is_prompt=True)
        components = out if isinstance(out, tuple) else (out,)
        if clamp is not None:
            assert float(out.abs().max()) == clamp
            assert torch.equal(raw[..., :16], packed[..., :16]) and torch.equal(raw[..., 16:], packed[..., 16:] + 2)
        if specialized:
            assert torch.equal(out, prequant.float().sum(-1))
        elif fast_output:
            assert components[0].shape == (3,128) and components[1].shape == (3,1)
        else:
            assert out.shape == (3,128)
        seen[f"fused-{fused}-fp8out-{fast_output}-specialized-{specialized}"] = {
            "events": events, "result": [digest(t) for t in components], "input-after": digest(raw)}
    return seen


def check_draft_cache_lifetime(api, expected_release=True):
    """Measure when the replaced temporary tensor ceases to own CP input memory."""
    obj = api.DFlashAttention.__new__(api.DFlashAttention)
    torch.nn.Module.__init__(obj)
    obj.qk_head_dim, obj.qk_rope_head_dim, obj.swa_cache_num_per_channels = 4, 2, 32
    obj.rotary_emb = NS(cos_sin_cache=torch.empty(2), is_neox_style=False)
    weak = []

    def temporary():
        t = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.bfloat16)
        weak.append(ref(t))
        return t

    def norm(t, *, out):
        assert weak[0]() is t
        return out.copy_(t * 2)

    released = []

    def all_gather(transformed):
        released.append(weak[0]() is None)
        return lambda: transformed

    def store(main_k, *, norm_args, rope_args, cast_args, out_args):
        assert norm_args is None
        out_args.kv_cache.index_copy_(0, out_args.slot_mapping, main_k.squeeze(1))
        return None

    obj.kv_norm = norm
    cp = NS(get_inplace_tensor=lambda shape,dtype:torch.empty(shape, dtype=dtype), all_gather=all_gather)
    cache = NS(swa_cache=torch.zeros((3,4), dtype=torch.bfloat16))
    slots = torch.tensor([0,2])
    reverse = torch.tensor([1,0])
    with patch.object(api, "userbuffer", NS(cp=cp, cp_session=lambda **kw: nullcontext())), \
            patch.object(api, "gather", lambda t, ids: t.index_select(0, ids)), \
            patch.object(api, "fused_norm_rope_cast_store_kvcache", store):
        obj.update_main_cache(temporary(), cache, torch.tensor([11,12]), slots, reverse)
    assert released == [expected_release] and cache.swa_cache[2, 0].item() == 2
    return {"input-released-before-gather": released[0], "selected-cache-rows":tensor(cache.swa_cache)}


def run(api):
    return {"prefill-buffer": check_buffers(api), "q-and-local-index": check_projections(api),
            "shared-and-current-hidden": check_hidden(api), "cp-payload-bytes": check_budgets(api),
            "prefill-index-and-lengths": check_indices(api), "wv-and-output": check_wv_projection(api),
            "dflash-cp-input-lifetime": check_draft_cache_lifetime(api)}
