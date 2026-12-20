"""Run native V4 metadata through the real runner, attention and YoCo boundary."""
from contextlib import ExitStack, nullcontext
from itertools import accumulate
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import check_tensor_input_base_callers as base


META = "deepinfer.model_executor.input_metadata.input_metadata"
YOCO_META = "deepinfer.model_executor.input_metadata.yoco"
YOCO_MODEL = "deepinfer/model_executor/models/v4_modules/yoco.py"
CP_META = base.OPS + "prepare_cp_prefill_metadata.py"
CP_MIRROR = base.OPS + "prepare_cp_mirror.py"
SWA = base.OPS + "swa_index.py"
GATHER = base.OPS + "gather.py"


def sources():
    return sorted(set(base.sources()) | {YOCO_MODEL, CP_META, CP_MIRROR, SWA, GATHER})


def tensor32(values):
    import torch
    return torch.tensor(values, dtype=torch.int32)


def lengths(prefix):
    return prefix.diff().tolist()


def patch_prefill_references(stack, original, group):
    import torch
    from deepseek_checks.backbone import row_gather
    from worker_checks.zos import functions

    gather = row_gather(original)
    cp = functions(original, CP_MIRROR, "prepare_cp_mirror_ref", "yoco_cp_boundary_fused_ref")
    cp.update(accumulate=accumulate)
    descriptors = functions(original, CP_META, "prepare_cp_prefill_metadata_ref")["prepare_cp_prefill_metadata_ref"]
    expanded = functions(original, SWA, "expand_swa_index_ref", "expand_swa_index_with_cp_remap_ref")
    compressed = functions(original, base.KV_INDEX, "get_kv_ca_index_prefill_ref")
    boundary = functions(original, YOCO_MODEL, "yoco_boundary_compact")

    class CPUAllocations:
        def __getattr__(self, name):
            return getattr(torch, name)

        def zeros(self, *args, **kwargs):
            return torch.zeros(*args, **(kwargs | {"device": "cpu"}))

        def arange(self, *args, **kwargs):
            return torch.arange(*args, **(kwargs | {"device": "cpu"}))

        def full(self, *args, **kwargs):
            return torch.full(*args, **(kwargs | {"device": "cpu"}))

    class UnusedPages:
        def __getitem__(self, index):
            return 0

    def make_cp_mirror(cu_q, cu_k, cp_size, rank, ratios, total_q, mirror_len, *, layout_compress_ratio=1):
        assert sum(lengths(cu_q)) == total_q
        index, reverse, ks, ke = cp["prepare_cp_mirror_ref"](
            lengths(cu_q), lengths(cu_k), cp_size, rank, ratios, layout_compress_ratio=layout_compress_ratio,
        )
        assert len(index) == mirror_len
        return tensor32(index), tensor32(reverse), tensor32(ks), tensor32(ke)

    def make_cp_boundary(cu_q, cu_k, cu_compact, size, rank, total, pad_len, *, layout_compress_ratio):
        q, k, keep = lengths(cu_q), lengths(cu_k), lengths(cu_compact)
        cached = [kn - qn for qn, kn in zip(q, k, strict=True)]
        contribs, reverse, pad = cp["yoco_cp_boundary_fused_ref"](
            q, keep, cached, size, layout_compress_ratio=layout_compress_ratio,
        )
        assert pad == pad_len and len(reverse) == total
        return tensor32(contribs[rank] + [-1] * (pad_len - len(contribs[rank]))), tensor32(reverse)

    def make_swa_metadata(cu_q, cu_k, states, info, total_q, window, ring):
        q, k = lengths(cu_q), lengths(cu_k)
        assert sum(q) == total_q
        parts = descriptors(q, k, states.tolist(), info.tolist(), UnusedPages(), window, ring, 1, 1)
        return tuple(tensor32(part) for part in parts[:3])

    def make_compressed_metadata(cu_q, cu_k, cu_cq, info, pages, total, block_size, ratio):
        q, k = lengths(cu_q), lengths(cu_k)
        assert sum(lengths(cu_cq)) == total
        parts = descriptors(q, k, [0] * len(q), info.tolist(), pages.tolist(), 1, 1, block_size, ratio)
        assert len(parts[4]) == total
        return tensor32(parts[3]), tensor32(parts[4])

    compressed["torch"] = CPUAllocations()
    meta = sys.modules[META]
    yoco = sys.modules[YOCO_META]
    stack.enter_context(patch.multiple(
        meta, PG=group, gather=gather, torch=CPUAllocations(), prepare_cp_mirror=make_cp_mirror,
        expand_swa_index=expanded["expand_swa_index_ref"],
        expand_swa_index_with_cp_remap=expanded["expand_swa_index_with_cp_remap_ref"],
        get_kv_ca_index_prefill=compressed["get_kv_ca_index_prefill_ref"],
    ))
    stack.enter_context(patch.multiple(
        yoco, PG=group, gather=gather, prepare_cp_mirror=make_cp_mirror, yoco_cp_boundary_fused=make_cp_boundary,
    ))
    adapter_name = CP_META.removesuffix(".py").replace("/", ".")
    adapter = ModuleType(adapter_name)
    adapter.prepare_cp_prefill_metadata = make_swa_metadata
    adapter.prepare_cp_compressed_metadata = make_compressed_metadata
    stack.enter_context(patch.dict(sys.modules, {adapter_name: adapter}))
    boundary["gather"] = gather
    return gather, boundary


def requests(lib):
    return [
        base.row(lib, 1, list(range(10, 20)), 6, 8, [7, 9], compressed=list(range(110, 120)), prompt=True),
        base.row(lib, 2, list(range(20, 27)), 4, 5, [11, 13], compressed=list(range(120, 127)), prompt=True),
    ]


def dense_view(metadata):
    metadata.compute_attn_info(64, 3, 4, swa_block_size=8)
    return metadata.kv_swa_full_index.tolist()


def observe_dp(runner, rows, opts, boundary):
    import torch

    obs = {}
    for mode in ("off", "mask", "compact"):
        opts.DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE = runner.yoco_prefill_truncation_mode = mode
        full, size, graph, cap, bucket = runner._prepare_input(rows, None)
        assert (size, graph, cap, bucket) == (10, False, None, 0)
        assert full.yoco_truncation_enabled == (mode != "off")
        assert full.yoco_mask_enabled == (mode == "mask")
        assert full.yoco_compaction_enabled == (mode == "compact")
        if mode == "mask":
            visible = full.get_mask_view()
            assert visible.input_ids is full.input_ids and visible.positions is full.positions
        elif mode == "compact":
            visible = full.get_consumer_view()
            assert visible.total_q == 4
            assert visible.positions.tolist() == [6, 7, 3, 4]
            assert visible.cu_seqlens_q.tolist() == [0, 2, 4]
            assert visible.input_ids is full.input_ids and visible.positions is not full.positions
        else:
            visible = full
        visible_rows = dense_view(visible)
        row = dict(positions=visible.positions.tolist(), visible_swa=visible_rows)
        if mode == "compact":
            qi = full.yoco_consumer_query_indices.tolist()
            assert qi == [4, 5, 8, 9]
            compact_hidden = boundary["yoco_boundary_compact"](visible, torch.arange(101, 111, dtype=torch.int32))
            assert compact_hidden.tolist() == [105, 106, 109, 110]
            # Compact produced new-KV indices use compact row numbers. Translate
            # them back to full query indices before comparing visible KV.
            history = full.total_k_swa
            remapped = [[history + qi[i - history] if i >= history else i for i in entry] for entry in visible_rows]
            assert remapped == [obs["mask"]["visible_swa"][i] for i in qi]
            row.update(kept_rows=qi, hidden=compact_hidden.tolist(), visible_swa_full_coordinates=remapped)
        else:
            assert visible.total_q == 10
            assert visible.positions.tolist() == [2, 3, 4, 5, 6, 7, 1, 2, 3, 4]
        obs[mode] = row
    assert obs["mask"]["visible_swa"][0] == [-1, -1, -1]
    assert obs["off"]["visible_swa"][0] != [-1, -1, -1]
    return obs


def observe_cp(api, runner, rows, opts, rank_state, gather, boundary, send_trace):
    import torch

    opts.DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE = runner.yoco_prefill_truncation_mode = "compact"
    original_hidden = torch.arange(101, 111, dtype=torch.int32)
    result = {}
    for keep, indices, owner, pad in (
        (4, [4, 5, 8, 9], 1, 4), (6, [2, 3, 4, 5, 6, 7, 8, 9], -1, 7),
    ):
        opts.DEEPINFER_YOCO_PREFILL_KEEP_TOKENS = keep
        rank_state.value = 0
        sent, size, graph, cap, bucket = runner._prepare_input(rows, None)
        assert (size, graph, cap, bucket) == (10, False, None, 0)
        assert sent.cp_layout_compress_ratio == 2 and sent.cp_mirror_len == 8
        assert sent.positions is None and sent.positions_c == {"2": None}
        assert sent.cp_prefill_seq_info.tolist() == [[0, 0, 0], [0, 0, 2]]
        assert sent.cp_prefill_store_blocks.tolist() == [7, 9, 11, 13]
        desc = sent.cp_prefill_seq_info.tolist()
        pages = sent.cp_prefill_store_blocks.tolist()
        rank_state.value = 1
        follower, _ = base.model_runner(api, api._bound_native)
        follower.is_driver_worker = False
        received, size, graph, cap, bucket = follower._prepare_input(None, None)
        assert type(received) is type(sent) and (size, graph, cap, bucket) == (10, False, None, 0)
        assert received.cp_prefill_store_blocks.tolist() == pages
        assert received.cp_prefill_store_blocks.data_ptr() != sent.cp_prefill_store_blocks.data_ptr()
        assert send_trace[-2:] == ["driver", "follower"]

        full, views = [], []
        for rank, meta in enumerate((sent, received)):
            rank_state.value = rank
            meta.prepare_for_mirror_cp(block_size=4, swa_block_size=8, window_size=3)
            assert meta.cp_prefill_seq_info is meta.cp_prefill_store_blocks is meta.cp_prefill_compressed_sizes is None
            assert meta.yoco_consumer_query_indices.tolist() == indices
            assert meta.yoco_consumer_cp_contrib_owner == owner and meta.yoco_consumer_cp_contrib_pad_len == pad
            assert meta.slot_mapping_store_ca["2"].tolist() == [15, 18, 19, 22, 23]
            view = meta.get_consumer_view()
            assert view.total_q == len(indices) and view.cp_mirror_len == 4
            assert view.input_ids is meta.input_ids and view.cu_seqlens_q is meta.yoco_consumer_cu_seqlens_q
            full.append(meta)
            views.append(view)

        # CPU values supplied to the production boundary are keyed by the
        # unsplit query row. The callback only simulates cross-rank transport.
        rank_hidden = [gather(original_hidden, meta.mirror_cp_index) for meta in full]
        contribs = [gather(x, v.yoco_cp_contrib_index) for x, v in zip(rank_hidden, views, strict=True)]
        all_contrib = torch.cat(contribs)
        compact_hidden = original_hidden[tensor32(indices).long()]
        restored = []
        for rank, view in enumerate(views):
            rank_state.value = rank
            wire = []

            def broadcast(tensor, src):
                assert src == owner and tensor.shape == contribs[owner].shape
                if rank == owner:
                    assert torch.equal(tensor, contribs[owner])
                wire.append("broadcast")
                return lambda: contribs[owner]

            def all_gather(tensor):
                assert owner == -1 and torch.equal(tensor, contribs[rank])
                wire.append("all_gather")
                return lambda: all_contrib

            boundary["userbuffer"] = SimpleNamespace(cp=SimpleNamespace(
                rank=rank, broadcast=broadcast, all_gather=all_gather,
            ), cp_session=nullcontext)
            # Boundary padding has no hidden-state semantics. Only valid
            # consumer rows enter this equality.
            hidden = boundary["yoco_boundary_compact"](view, rank_hidden[rank])
            mask = view.valid_token_mask
            expected = gather(compact_hidden, view.mirror_cp_index)
            assert hidden.shape == (4,) and torch.equal(hidden[mask], expected[mask])
            assert wire == (["broadcast"] if owner >= 0 else ["all_gather"])
            attention = dense_view(view)
            restored.append(dict(rank=rank, mirror=view.mirror_cp_index.tolist(), valid_hidden=hidden[mask].tolist(),
                                 contribute=view.yoco_cp_contrib_index.tolist(), collective=wire[0],
                                 positions=view.positions.tolist(), visible_swa=[v for v, ok in zip(attention, mask.tolist(), strict=True) if ok]))
        assert sorted(v for row in restored for v in row["valid_hidden"]) == sorted(compact_hidden.tolist())
        result[str(keep)] = dict(kept_rows=indices, owner=owner, pad=pad, cp_descriptors=desc, cache_pages=pages, ranks=restored)
    return result


def observe_callers(lib, original, project):
    import torch
    from model_runner_checks import loader as runners

    outcome = base.observe_callers(lib, original, project)
    rank_state = SimpleNamespace(value=0, size=1)
    group = SimpleNamespace(context_parallel_group=lambda: SimpleNamespace(
        size=lambda: rank_state.size, rank=lambda: rank_state.value,
    ))
    mode = lib.YocoPrefillTruncationMode
    modes = {"off": mode.OFF, "mask": mode.MASK, "compact": mode.COMPACT}
    opts = SimpleNamespace(DEEPINFER_FORCE_LOAD_BALANCE=True, DEEPINFER_ZERO_OVERHEAD_SCHEDULING=False,
                           DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE="off", DEEPINFER_YOCO_PREFILL_KEEP_TOKENS=4,
                           DEEPINFER_MAX_BACKTRACKING_TOKENS=0)
    transfer = None
    transfers = []

    def broadcast(data=None, *, src):
        nonlocal transfer
        assert src == 0
        if data is not None:
            assert rank_state.value == 0 and transfer is None
            assert "positions_c.2" in data and data["positions_c.2"] is None
            transfer = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in data.items()}
            transfers.append("driver")
        else:
            assert rank_state.value == 1 and transfer is not None
            data, transfer = transfer, None
            transfers.append("follower")
        return data

    lib.set_engram_lookup_table([])
    with ExitStack() as stack:
        api = stack.enter_context(runners.loaded(original, original, native=lib, metadata_project=project))
        model = sys.modules[base.MODEL_METADATA]
        tokenizer = SimpleNamespace(compressed_pad_token=base.PAD, IMAGE_SENTINEL=base.IMAGE)
        stack.enter_context(patch.multiple(
            model, PrepareArgs=lib.PrepareArgs, envs=opts, PG=group, CompressedTokenizer=tokenizer,
            YOCO_PREFILL_TRUNCATION_MODES=modes,
        ))
        stack.enter_context(patch.multiple(
            api, PG=group, envs=opts, broadcast_tensor_dict=broadcast,
            prepare_sampler_inputs=lib.prepare_sampler_inputs, YOCO_PREFILL_TRUNCATION_MODES=modes,
        ))
        stack.enter_context(patch.object(api.copy_streams, "to_device", lambda values: [v.clone() for v in values]))
        stack.enter_context(patch.object(torch.cuda, "current_stream", return_value=object()))
        gather, boundary = patch_prefill_references(stack, original, group)
        runner, _ = base.model_runner(api, lib)
        rows = requests(lib)
        outcome["yoco_dp_mode_switch"] = observe_dp(runner, rows, opts, boundary)
        rank_state.size = 2
        outcome["yoco_cp_keep_tokens_switch"] = observe_cp(api, runner, rows, opts, rank_state, gather, boundary, transfers)
    return outcome
