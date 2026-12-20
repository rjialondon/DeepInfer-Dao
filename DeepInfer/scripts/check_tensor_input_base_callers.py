"""Compare the native base through ModelRunner, V4 inputs and attention/Engram consumers."""
from contextlib import ExitStack
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch


OPS = "deepinfer/model_executor/layers/tilelang_ops/"
PREFILL = OPS + "prepare_prefill_ngram.py"
KV_INDEX = OPS + "get_kv_index.py"
MODEL_METADATA = "deepinfer.model_executor.model_metadata_utils"
PAD = -8
IMAGE = -1


def sources():
    from model_runner_checks import loader as runners
    from worker_checks import loader as workers

    return sorted({
        str(runners.REL / "model_runner.py"), str(workers.REL / "worker.py"),
        *runners.SUPPORT, *runners.SELECTIONS, *workers.SUPPORT, PREFILL, KV_INDEX,
    })


def row(lib, n, raw, q, k, blocks, *, compressed, prompt=False, drafts=(), placeholder=False):
    from worker_checks.native import make_seq

    owner = make_seq(lib, n, tokens=raw, draft=drafts, slot=n, cache=k-q)
    lib.configure_base(owner, list(blocks), list(compressed), n)
    meta = lib.metadata(owner, prompt, q, k)
    lib.set_placeholder(meta, placeholder)
    return meta


def decode_rows(lib, draft=30, first_page=7, *, reordered=False):
    a = row(lib, 1, [10, 11, 12, 13, 14], 3, 7, [first_page, 9],
            compressed=[110, 111, IMAGE, 113, 114], drafts=[draft, 31])
    b = row(lib, 2, [20, 21], 1, 2, [11],
            compressed=[120, 121], drafts=[41, 42], placeholder=reordered)
    return [b, a] if reordered else [a, b]


def prompt_rows(lib):
    return [
        row(lib, 1, [10, 11, 12, 13, 14], 3, 5, [7, 9],
            compressed=[110, 111, IMAGE, 113, 114], prompt=True),
        row(lib, 2, [20, 21, 22], 2, 3, [11],
            compressed=[120, 121, 122], prompt=True),
    ]


def model_runner(api, lib):
    lib_module = sys.modules[MODEL_METADATA]
    model = object.__new__(lib_module.ModelMetadata)
    model.engram_cfg = SimpleNamespace(engram_max_ngram_size=3)
    model.is_vl = False
    model.dense_compress_ratios = [2]
    model.sparse_compress_ratios = [2]
    (model.input_metadata_class, model.prepare_prompt,
     model.prepare_decode) = model.get_input_metadata_class_and_prepare_inputs_func()
    assert model.prepare_prompt is lib.prepare_prompt_v4 and model.prepare_decode is lib.prepare_decode_v4

    runner = object.__new__(api.ModelRunner)
    runner.is_driver_worker, runner.use_cuda_graph, runner.nextn = True, False, 2
    runner.block_size, runner.max_num_blocks, runner.swa_block_size, runner.window_size = 4, 4, 8, 3
    runner.model = SimpleNamespace(model_metadata=model)
    runner.yoco_prefill_truncation_mode = "off"
    return runner, model.input_metadata_class


def patch_kernel_references(stack, original):
    import torch
    from worker_checks.zos import functions

    prompt = functions(original, PREFILL, "prepare_prefill_ngram_ref")["prepare_prefill_ngram_ref"]
    module_name = PREFILL.removesuffix(".py").replace("/", ".")
    mod = ModuleType(module_name)

    def expand_prefill(packed, prefix, rows, ngram, pad, image):
        offsets = prefix.tolist()
        history = ngram - 1
        seqs = [packed[lo+i*history:hi+(i+1)*history].tolist()
                for i, (lo, hi) in enumerate(zip(offsets[:-1], offsets[1:], strict=True))]
        whole = prompt(seqs, [history]*len(seqs), ngram, pad, image)
        output = whole.new_zeros((rows.numel(), ngram))
        present = rows >= 0
        output[present] = whole[rows[present].long()]
        return output

    mod.prepare_prefill_ngram = expand_prefill
    stack.enter_context(patch.dict(sys.modules, {module_name: mod}))
    decode = functions(original, KV_INDEX, "get_kv_ca_index_decode_ref", "get_kv_swa_index_decode_ref")
    # The reference functions spell out device="cuda". Replace only those
    # allocations with CPU; all indexing and masking remain the sealed code.
    def cpu_full(*args, **kwargs):
        return torch.full(*args, **(kwargs | {"device": "cpu"}))

    def cpu_arange(*args, **kwargs):
        return torch.arange(*args, **(kwargs | {"device": "cpu"}))

    decode["torch"] = SimpleNamespace(full=cpu_full, arange=cpu_arange, int32=torch.int32, where=torch.where)
    metadata = sys.modules["deepinfer.model_executor.input_metadata.input_metadata"]
    stack.enter_context(patch.multiple(metadata,
        get_kv_ca_index_decode=decode["get_kv_ca_index_decode_ref"],
        get_kv_swa_index_decode=decode["get_kv_swa_index_decode_ref"]))


def run_prompt(lib, runner, metadata_type):
    requests = prompt_rows(lib)
    meta, size, graph, cap, bucket = runner._prepare_input(requests, None)
    assert type(meta) is metadata_type and (size, graph, cap, bucket) == (5, False, None, 0)
    assert meta.input_ids.tolist() == [12, 13, 14, 21, 22]
    assert meta.positions.tolist() == [2, 3, 4, 1, 2]
    assert meta.cu_seqlens_q.tolist() == [0, 3, 5]
    assert meta.cu_seqlens_k.tolist() == [0, 5, 8]
    assert meta.gate_force_random.tolist() == [True] * 5
    assert meta.load_segments_ca["2"].tolist() == [[7, 0, 2, 0], [11, 0, 1, 2]]
    packed = meta.prefill_ngram_tokens.tolist()
    assert packed == [110, 111, IMAGE, 113, 114, PAD, 120, 121, 122]
    ngram = meta.prepare_ngram_token_ids(ngram_size=3, pad_token=PAD, image_sentinel=IMAGE)
    expected = [[PAD, PAD, PAD], [113, PAD, PAD], [114, 113, PAD], [121, 120, PAD], [122, 121, 120]]
    assert ngram.tolist() == expected and meta.prefill_ngram_tokens is None
    sampler = runner.prepare_sampler_inputs(requests, meta)
    assert sampler.selected_token_indices.tolist() == [2, 4]
    return {"input_ids": meta.input_ids.tolist(), "positions": meta.positions.tolist(),
            "block_plan": meta.load_segments_ca["2"].tolist(), "compressed_k": meta.total_k_compressed["2"],
            "ngram_before_forward": packed, "ngram_for_engram": ngram.tolist(),
            "sampled_input_ids": meta.input_ids[sampler.selected_token_indices].tolist()}


def record_decode(meta, counts):
    meta.compute_attn_info(64, 3, 4, swa_block_size=8)
    width = max(meta.kv_ca_index_len["2"].tolist(), default=0)
    return {"input_ids": meta.input_ids.tolist(), "ngram": meta.ngram_token_ids.tolist(),
            "positions": meta.positions.tolist(), "context_lens": meta.context_lens.tolist(),
            "valid": meta.valid_token_mask.tolist(), "query_indices": meta.query_indices.tolist(),
            "pages": [r[:count] for r, count in zip(meta.block_tables.tolist(), counts, strict=True)],
            "compressed_attention_slots": meta.kv_ca_index["2"][:, :width].tolist(),
            "swa_attention_slots": meta.kv_swa_index.tolist()}


def clear_computed_attention(meta):
    for field in ("kv_ca_index", "kv_ca_index_len", "kv_swa_index"):
        setattr(meta, field, None)


def run_decode(lib, runner, metadata_type):
    rows = decode_rows(lib)
    meta, size, graph, cap, bucket = runner._prepare_input(rows, None)
    assert type(meta) is metadata_type and (size, graph, cap, bucket) == (4, False, None, 0)
    assert meta.input_ids.tolist() == [14, 30, 31, 21]
    assert meta.positions.tolist() == [4, 5, 6, 1]
    inputs = runner.prepare_sampler_inputs(rows, meta)
    assert inputs.selected_token_indices.tolist() == [0, 1, 2, 3]
    keys = "input_ids positions ngram_token_ids valid_token_mask context_lens block_tables query_indices".split()
    original = {key: getattr(meta, key) for key in keys}
    # The sealed planner only writes the active block-table columns. Initialize
    # all columns and refill on the ordinary preallocated-buffer path.
    out = meta.to_dict()
    sentinel = -177
    original["block_tables"].fill_(sentinel)
    assert runner._prepare_input_tensors(rows, out_dict=out) is None
    first = record_decode(meta, [2, 2, 2, 1])
    assert first["ngram"] == [[114, 113, PAD], [130, 114, 113], [131, 130, 114], [121, 120, PAD]]
    assert first["compressed_attention_slots"] == [[14, 15, -1], [14, 15, 18], [14, 15, 18], [22, -1, -1]]
    assert first["valid"] == [True]*4 and first["query_indices"] == [0, 0, 0, 1]

    # Perturb only one draft. It becomes the image sentinel after lookup.
    assert runner._prepare_input_tensors(decode_rows(lib, draft=29), out_dict=out) is None
    clear_computed_attention(meta)
    changed = record_decode(meta, [2, 2, 2, 1])
    assert changed["input_ids"] == [14, 29, 31, 21]
    assert changed["ngram"] == [[114, 113, PAD], [PAD, PAD, PAD], [131, PAD, PAD], [121, 120, PAD]]
    assert all(first[k] == changed[k] for k in first.keys()-{"input_ids", "ngram"})

    # A reordered batch overwrites the active prefix of existing storage.
    # The first request's old second page remains stored but is unreachable
    # from this request's lone compressed key. The consumer sees the new page ID.
    rows = decode_rows(lib, draft=29, first_page=17, reordered=True)
    assert runner._prepare_input_tensors(rows, out_dict=out) is None
    clear_computed_attention(meta)
    reordered = record_decode(meta, [1, 2, 2, 2])
    assert reordered["input_ids"] == [21, 14, 29, 31]
    assert reordered["positions"] == [1, 4, 5, 6]
    assert reordered["valid"] == [False, True, True, True]
    assert reordered["query_indices"] == [998244353, 1, 1, 1]
    assert reordered["context_lens"] == [2, 5, 6, 7]
    assert reordered["compressed_attention_slots"] == [[22, -1, -1], [34, 35, -1], [34, 35, 18], [34, 35, 18]]
    raw_pages = original["block_tables"].tolist()
    assert raw_pages == [[11, 9, sentinel, sentinel], [17, 9, sentinel, sentinel],
                         [17, 9, sentinel, sentinel], [17, 9, sentinel, sentinel]]
    assert all(out[k] is v and out[k].data_ptr() == v.data_ptr() for k, v in original.items())
    return {"original": first, "change_one_draft": changed, "reordered_with_placeholder": reordered,
            "initialized_block_storage": raw_pages, "reused_fields": keys}


def observe_callers(lib, original, project):
    import torch
    from model_runner_checks import loader as runners

    lookup = [100+i for i in range(48)]
    lookup[29] = IMAGE
    lib.set_engram_lookup_table(lookup)
    copies = []

    def copy_on_cpu(values):
        clone = [v.clone() for v in values]
        assert all(not v.numel() or v.data_ptr() != w.data_ptr() for v, w in zip(values, clone, strict=True))
        copies.append(len(clone))
        return clone

    try:
        with ExitStack() as stack:
            # Pin ModelRunner and device adapters, then exercise the selected metadata and native inputs.
            api = stack.enter_context(runners.loaded(original, original, native=lib, metadata_project=project))
            model_meta = sys.modules[MODEL_METADATA]
            group = SimpleNamespace(context_parallel_group=lambda: SimpleNamespace(size=lambda: 1))
            flags = SimpleNamespace(DEEPINFER_FORCE_LOAD_BALANCE=True, DEEPINFER_ZERO_OVERHEAD_SCHEDULING=False,
                DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE="off", DEEPINFER_YOCO_PREFILL_KEEP_TOKENS=4,
                DEEPINFER_MAX_BACKTRACKING_TOKENS=0)
            choices = {"off": lib.YocoPrefillTruncationMode.OFF}
            tokenizer = SimpleNamespace(compressed_pad_token=PAD, IMAGE_SENTINEL=IMAGE)
            stack.enter_context(patch.multiple(model_meta, PrepareArgs=lib.PrepareArgs, envs=flags, PG=group,
                CompressedTokenizer=tokenizer, YOCO_PREFILL_TRUNCATION_MODES=choices))
            stack.enter_context(patch.multiple(api, envs=flags, PG=group, prepare_sampler_inputs=lib.prepare_sampler_inputs,
                YOCO_PREFILL_TRUNCATION_MODES=choices))
            stack.enter_context(patch.object(api.copy_streams, "to_device", copy_on_cpu))
            stack.enter_context(patch.object(torch.cuda, "current_stream", return_value=object()))
            patch_kernel_references(stack, original)
            runner, metadata_type = model_runner(api, lib)
            prompt = run_prompt(lib, runner, metadata_type)
            decode = run_decode(lib, runner, metadata_type)
            assert len(copies) == 2 and min(copies) > 0
            prompt["cpu_batch_fields"] = copies[0]
            decode["cpu_batch_fields"] = copies[1]
            return {"prefill_through_runner_and_engram": prompt, "decode_reuse_through_runner_and_attention": decode}
    finally:
        lib.set_engram_lookup_table([])
