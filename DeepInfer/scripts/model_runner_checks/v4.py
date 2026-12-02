"""在 ModelRunner 正式入口核对封存 V4 输入准备、YOCO 采样位置和预分配缓冲。"""
from contextlib import ExitStack
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch


FILES = []


def seq(api, native, i, prompt, raw, q, k, blocks, draft=()):
    param = api.SamplingParams(temperature=0., seq_seed=17)
    return native.SequenceMetadata(str(i), i, prompt, native.SequenceData(raw), native.SequenceData(raw),
                                   None, param, blocks, q, k, raw[-1], [], list(draft), i, i)


def run(api, native):
    library = sys.modules["deepinfer.model_executor.model_metadata_utils"]
    model = library.ModelMetadata.__new__(library.ModelMetadata)
    model.engram_cfg = {}
    model.is_vl = False
    model.dense_compress_ratios = [2]
    model.sparse_compress_ratios = [2]
    model.prepare_prompt = native.prepare_prompt_v4
    model.prepare_decode = native.prepare_decode_v4
    model.input_metadata_class = library.InputMetadataV4
    runner = api.ModelRunner.__new__(api.ModelRunner)
    runner.is_driver_worker, runner.use_cuda_graph, runner.nextn = True, False, 2
    runner.block_size, runner.max_num_blocks, runner.swa_block_size, runner.window_size = 4, 4, 8, 2
    runner.model = NS(model_metadata=model)
    choices = {n: getattr(native.YocoPrefillTruncationMode, n.upper()) for n in ("off","mask","compact")}
    group = NS(context_parallel_group=lambda: NS(size=lambda: 1))
    flags = NS(DEEPINFER_FORCE_LOAD_BALANCE=False, DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE="off",
               DEEPINFER_YOCO_PREFILL_KEEP_TOKENS=4, DEEPINFER_MAX_BACKTRACKING_TOKENS=0)
    prompts = [seq(api,native,1,True,list(range(10,18)),3,5,[7,9]),
               seq(api,native,2,True,list(range(20,23)),2,3,[11])]
    decodes = [seq(api,native,1,False,[10,11,12,13,14],3,7,[7,9],[30,31]),
               seq(api,native,2,False,[20,21],1,2,[11])]
    seen = []
    result = {}
    def copy_to_cpu(values):
        copies = [v.clone() for v in values]
        assert all(v.numel()==0 or clone.data_ptr()!=v.data_ptr() for clone,v in zip(copies,values,strict=True))
        seen.append(len(copies))
        return copies
    with ExitStack() as stack:
        stack.enter_context(patch.multiple(library,PrepareArgs=native.PrepareArgs,envs=flags,PG=group,
                                          CompressedTokenizer=NS(compressed_pad_token=0,IMAGE_SENTINEL=-1),
                                          YOCO_PREFILL_TRUNCATION_MODES=choices))
        stack.enter_context(patch.multiple(api,envs=flags,PG=group,prepare_sampler_inputs=native.prepare_sampler_inputs,
                                          YOCO_PREFILL_TRUNCATION_MODES=choices))
        stack.enter_context(patch.object(api.copy_streams,"to_device",copy_to_cpu))
        stack.enter_context(patch.object(torch.cuda,"current_stream",return_value=object()))
        for mode in choices:
            flags.DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE = runner.yoco_prefill_truncation_mode = mode
            meta, size, graph, captured, bucket = runner._prepare_input(prompts,None)
            assert type(meta) is library.InputMetadataV4 and size == 5 and not graph and captured is None and bucket == 0
            assert meta.input_ids.tolist()==[12,13,14,21,22] and meta.positions.tolist()==[2,3,4,1,2]
            assert meta.slot_mapping_store_swa.tolist()==[10,11,12,17,18]
            assert meta.cu_seqlens_q.tolist()==[0,3,5] and meta.cu_seqlens_k.tolist()==[0,5,8]
            assert meta.positions_c["2"].tolist()==[2,0]
            sample = runner.prepare_sampler_inputs(prompts,meta)
            record = dict(input_ids=meta.input_ids.tolist(),positions=meta.positions.tolist(),
                          swa_slots=meta.slot_mapping_store_swa.tolist(),
                          selected=sample.selected_token_indices.tolist(), tensors_copied=seen[-1])
            if mode=="compact":
                idx = meta.yoco_consumer_query_indices.tolist()
                assert idx==[2,3,4] and meta.yoco_consumer_positions.tolist()==[4,1,2]
                assert meta.yoco_consumer_cu_seqlens_q.tolist()==[0,1,3]
                record["consumer_indices"]=idx
            elif mode=="mask":
                assert meta.yoco_mask_swa_index_pivots.shape==(5,4)
                record["pivots"]=meta.yoco_mask_swa_index_pivots.tolist()
            result[mode]=record
        assert result["off"]["selected"]==result["mask"]["selected"]
        assert result["off"]["selected"]==[2,4] and result["compact"]["selected"]==[0,2],result
        meta, size, *_ = runner._prepare_input(decodes,None)
        assert size==4 and meta.input_ids.tolist()==[14,30,31,21] and meta.positions.tolist()==[4,5,6,1]
        assert meta.slot_mapping_store_swa.tolist()==[12,13,14,17]
        assert meta.klen["2"].tolist()==[2,3,3,1]
        # Decode reads only the active physical page prefix. Pre-fill other columns with a sentinel for the reuse test.
        out = meta.to_dict()
        buf = out["input_ids"]
        tables = out["block_tables"]
        tables.fill_(-177)
        fresh = [seq(api,native,2,False,[28,29],1,2,[12]),
                 seq(api,native,1,False,[10,11,12,13,19],3,7,[2,6],[32,33])]
        assert runner._prepare_input_tensors(fresh,out_dict=out) is None
        assert out["input_ids"] is buf and tables is out["block_tables"] and buf.tolist()==[29,19,32,33]
        assert out["positions"].tolist()==[1,4,5,6]
        assert tables.tolist()==[[12,-177,-177,-177]]+[[2,6,-177,-177]]*3
        assert out["slot_mapping_store_swa"].tolist()==[17,12,13,14]
        result["reordered_decode"] = dict(tokens=buf.tolist(),tables=tables.tolist(),positions=out["positions"].tolist(),
                                          swa_slots=out["slot_mapping_store_swa"].tolist())
    return result
