"""Run two requests through Worker, ModelRunner, DeepSeek and both samplers, recording real draft-cache slots."""
from contextlib import ExitStack
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import torch

from dflash_checks import rounds as dflash_rounds
from target_sampling_checks import rounds as sampling_rounds
from worker_checks import feedback
from worker_checks.native import make_seq


FILES = ["deepinfer/model_executor/layers/tilelang_ops/get_kv_index.py","deepinfer/model_executor/input_metadata/dflash.py","deepinfer/worker/model_runner.py", "deepinfer/model_config_loader.py",
         "deepinfer/model_executor/models/deepseek.py",
         "deepinfer/model_executor/layers/tilelang_ops/gather_input_ids_zos.py",
         "deepinfer/model_executor/layers/tilelang_ops/compute_seqlens_k_zos.py", "csrc/engine/scheduler.hpp"]


class DraftCacheMismatch(AssertionError):
    def __init__(self, slots, tokens):
        self.slots = slots.tolist()
        self.expected_tokens = tokens.tolist()
        super().__init__(f"Missing main-cache write for slots {self.slots} and tokens {self.expected_tokens}")


class Cache:
    swa_block_size_kvstore = 16
    def __init__(self):
        self.tokens = torch.full((3,16), -1, dtype=torch.int64)
        self.draft_keys = torch.full((48,16), -1, dtype=torch.bfloat16)
        self.writes, self.reads = [], []

    def __getitem__(self, layer):
        assert layer in (0,7)
        return self


class NumericalLayer(torch.nn.Module):
    def forward(self, hidden, cache, meta, residual, *, embed_hook, cross_layer_runtime, dflash_input):
        value = hidden.move()
        assert residual is None and embed_hook is None
        ids = meta.input_ids.long()
        torch.testing.assert_close(value,torch.nn.functional.one_hot(ids,16).bfloat16())
        dflash_input.copy_(value)
        averages = []
        for seq_id, tokens, end in zip(meta.seq_ids, ids.split(meta.q), meta.k, strict=True):
            begin = end - len(tokens)
            row = cache.tokens[seq_id]
            row[begin:end] = tokens
            assert (row[:end]>=0).all()
            history = torch.nn.functional.one_hot(row[:end],16).float()[None,None]
            query = torch.zeros(1,1,len(tokens),16)
            mask = torch.arange(end)[None,:] <= torch.arange(begin,end)[:,None]
            context = torch.nn.functional.scaled_dot_product_attention(query,torch.zeros_like(history),history,attn_mask=mask)[0,0]
            expected = torch.stack([torch.bincount(row[:n],minlength=16).float()/n for n in range(begin+1,end+1)])
            torch.testing.assert_close(context,expected)
            averages.append(context)
        return value.roll(1,dims=-1)*24-12, torch.cat(averages).bfloat16()


def build_fixture(deep, sampler, draft, cache):
    nn = torch.nn
    backbone = deep.DeepseekModel.__new__(deep.DeepseekModel)
    nn.Module.__init__(backbone)
    backbone.embed_tokens = nn.Embedding.from_pretrained(torch.eye(16,dtype=torch.bfloat16))
    backbone.hidden_size = backbone.dflash_input_size = 16
    backbone.num_layers = 1
    backbone.layers = nn.ModuleList([NumericalLayer()])
    backbone.yoco_boundary_layer_idx = backbone.engram_runtime = None
    backbone.hc_enabled,backbone.hc_shifted = False,False
    backbone.output_norm = nn.Identity()
    model = deep.DeepseekForCausalLM.__new__(deep.DeepseekForCausalLM)
    nn.Module.__init__(model)
    model.model, model.MTP_module, model.sampler = backbone,draft,sampler
    model.lm_head = nn.Linear(16,16,bias=False,dtype=torch.bfloat16)
    model.lm_head.weight.copy_(torch.eye(16,dtype=torch.bfloat16))
    class DraftCacheLayer(type(draft.layers[0])):
        def update_main_cache(self, *, main_k, kv_cache, main_positions, slot_mapping_store_swa, mirror_cp_reverse_index):
            assert kv_cache is cache and mirror_cp_reverse_index is None
            slots = slot_mapping_store_swa.long()
            assert torch.equal(main_positions,slots%16)
            want = cache.tokens.flatten()[slots]
            torch.testing.assert_close(main_k,torch.nn.functional.one_hot(want,16).bfloat16())
            cache.draft_keys.index_copy_(0,slots,main_k)
            cache.writes.append([slots.tolist(),want.tolist()])

        def forward_drafts(self, *, draft_hiddens, kv_cache, input_metadata, residual):
            # The fourth window column is the last accepted main token. Both draft rows of a request see the same window.
            matrix = input_metadata.dflash_kv_index
            assert torch.equal(matrix[0::2],matrix[1::2])
            slots = matrix[::2,3].long()
            got = kv_cache.draft_keys[slots]
            tokens = cache.tokens.flatten()[slots]
            if not torch.equal(got,torch.nn.functional.one_hot(tokens,16).bfloat16()):
                raise DraftCacheMismatch(slots, tokens)
            cache.reads.append([slots.tolist(),tokens.tolist()])
            return super().forward_drafts(draft_hiddens=draft_hiddens,kv_cache=kv_cache,input_metadata=input_metadata,residual=residual)
    draft.MTP_num_layers,draft.qk_head_dim = 1,16
    draft.projection = draft.projection_norm = draft.main_kv_proj = nn.Identity()
    draft.layers = nn.ModuleList([DraftCacheLayer()])
    scratch = model.allocate_output(3)
    assert tuple(scratch.hidden_states.shape)==(3,16) and not scratch.hidden_states.count_nonzero()
    return model


class Balance:
    def __init__(self):
        self.flags,self.pending,self.reads=[],[],[]

    def step(self,prompt):
        self.flags.append(prompt)
        self.pending.append(len(self.flags))

    def take_moe_load_balance_ratio(self):
        report=self.pending.pop(0)
        self.reads.append(report)
        return report


def one(deep, native, zos, prompt_last):
    module, dflash = deep._runner, deep._dflash
    api, sealed = module._worker, module._sealed_root
    target = dflash._target
    meta_module = sys.modules["deepinfer.model_executor.input_metadata.dflash"]
    class Metadata(feedback.Metadata):
        build_dflash_input = meta_module.DFlashMetadataMixin.build_dflash_input
    timer = feedback.Timer()
    env = dict(torch=torch, Movable=module.Movable, eplb=module.eplb)
    method = feedback.method
    gather = method(sealed, feedback.FILES[2], "gather_input_ids_zos_ref", env)
    k_ref = method(sealed, feedback.FILES[3], "compute_seqlens_k_zos_ref", env)
    max_nextn = method(sealed, "deepinfer/model_config_loader.py", "get_max_nextn", env)
    histories = {1:[1,prompt_last],2:[8]}
    owners={k:make_seq(native,k,tokens=v,slot=k,cache=0,draft=[15,15],eos=15) for k,v in histories.items()}
    events, observations, inputs = [],[],[]
    draft_state={k:[15,15] for k in histories}

    def prepare_features(block, seqs, out, *, max_num_blocks,window_size,swa_block_size,metadata_zos):
        assert out is None and (block,max_num_blocks,window_size,swa_block_size)==(4,64,4,16)
        ids=[s.seq_id for s in seqs]
        lengths=[s.seqlen_q for s in seqs]
        if seqs[0].is_prompt:
            values=torch.tensor([token for i in ids for token in histories[i]],dtype=torch.int32)
        else:
            fresh=torch.tensor([[histories[i][-1],*draft_state[i]] for i in ids],dtype=torch.int32)
            if metadata_zos is None:
                values=torch.cat([row[:n] for row,n in zip(fresh,lengths,strict=True)])
            else:
                m=metadata_zos
                values=torch.full((int(m.seqlens_q.sum()),),-1,dtype=torch.int32)
                gather(fresh,m.prev_sampled_token_ids,m.prev_predict_token_ids,m.remap,m.seqlens_q,
                       m.seqlens_q.cumsum(0).int(),values,max_seqlen_q=3)
        k = [s.seqlen_k for s in seqs] if metadata_zos is None else metadata_zos.seqlens_k.tolist()
        inputs.append(dict(ids=ids,q=lengths,k=k,tokens=values.tolist(),remap=None if metadata_zos is None else metadata_zos.remap.tolist()))
        events.append("forward")
        positions = [p for end,n in zip(k,lengths,strict=True) for p in range(end-n,end)]
        slots = [i*16+p for i,end,n in zip(ids,k,lengths,strict=True) for p in range(end-n,end)]
        return dict(input_ids=values,k=k,q=lengths,seq_ids=ids,positions=torch.tensor(positions),
                    slot_mapping_store_swa=torch.tensor(slots),mirror_cp_reverse_index=None,block_tables=torch.empty((len(ids),0)),
                    valid_token_mask=torch.ones(len(slots),dtype=torch.bool),gate_force_random=torch.zeros(len(slots),dtype=torch.bool))

    with ExitStack() as stack:
        stack.enter_context(torch.inference_mode())
        stack.enter_context(patch.multiple(target.envs, create=True, DEEPINFER_USE_NEXTN_DECODE=2,
            DEEPINFER_MAX_TOP_LOGPROBS=2, DEEPINFER_COMPUTE_SUM_SMALLER_PROBS=True,
            DEEPINFER_DECODE_TOKEN_BLACKLIST=None))
        drafts, _, _, _ = dflash_rounds.direct_fixture(dflash,stack,cap=3)
        stack.enter_context(sampling_rounds.stream_and_capture())
        # The real host batch verifies that its exiting stream is the same object.
        stack.enter_context(patch.multiple(torch.cuda, Event=feedback.Event, current_stream=lambda:timer))
        stack.enter_context(patch.object(api.copy_streams,"to_device",lambda xs:[x.clone() for x in xs]))
        registry=dict(torch=torch, DRAFT_POS_HASH_MUL=dflash.DRAFT_POS_HASH_MUL, _BITS_PER_BLOCK=32,Self=object)
        for path,names in ((sampling_rounds.PREPARE,["prepare_verification_input_ref"]),(sampling_rounds.MASK,["apply_token_bitmask_ref"])):
            sampling_rounds.definitions(sealed,path,names,registry)
        stack.enter_context(patch.multiple(target,gather=sampling_rounds.cpu_gather,prepare_verification_input=registry["prepare_verification_input_ref"],
                                          apply_token_bitmask=registry["apply_token_bitmask_ref"]))
        stack.enter_context(patch.object(target._sampler_utils,"bf16_gemm_nt",lambda x,w,out:out.copy_(x.float()@w.float().T)))
        stack.enter_context(patch.object(sys.modules[target.SoMaskBuffer.__module__],"prepare_so_rows",native.prepare_so_rows))
        sampler=target._sampler.Sampler(16,3)
        kernel = method(sealed, "deepinfer/model_executor/layers/tilelang_ops/get_kv_index.py",
                        "get_fused_dflash_get_input_ref", {"torch":torch})
        stack.enter_context(patch.object(meta_module,"get_fused_dflash_get_input",kernel))
        cache = Cache()
        balancer = Balance()
        cp = NS(context_parallel_group=lambda:NS(size=lambda:1))
        stack.enter_context(patch.multiple(deep,PG=cp,eplb=NS(current=lambda:balancer,destroy_current=lambda:None)))
        model=build_fixture(deep,sampler,drafts,cache)
        model.model_metadata=NS(prepare_inputmetadata_dict=prepare_features,input_metadata_class=Metadata)
        # The sealed cache geometry uses window size plus twelve history tokens.
        cfg_type = type("ModelConfigFields", (dict,), {"__getattr__":dict.__getitem__})
        model.cfg = cfg_type(window_size=(4,4), dflash_cfg={"dspark_block_size":2})
        settings = dict(DEEPINFER_USE_NEXTN_DECODE=2, DEEPINFER_ENFORCE_EAGER=True,
                        DEEPINFER_ZERO_OVERHEAD_SCHEDULING=zos, DEEPINFER_ENABLE_MTP_VARLEN=False,
                        DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE="off", DEEPINFER_MAX_BACKTRACKING_TOKENS=12,
                        DEEPINFER_PREFILL_STORE_EXTRA_STATE=False, DEEPINFER_DISABLE_SYNC_GUARD=True,
                        DEEPINFER_PROFILE_TORCH_CUDA_MEMORY=None)
        stack.enter_context(patch.multiple(module.envs, **settings))
        stack.enter_context(patch.dict(module.get_kvstore_swa_block_size.__globals__, get_max_nextn=max_nextn))
        stack.enter_context(patch.multiple(module, PG=NS(context_parallel_group=lambda:NS(size=lambda:1)),
                                          get_model=lambda cfg,skip:model, cuda_timer=timer))
        base = api._base
        # Replace device/process initialization at the WorkerBase boundary.
        stack.enter_context(patch.multiple(api.WorkerBase, _init_torch=lambda self:None,
                                          init_model=lambda self:None,init_dist=lambda self:None))
        stack.enter_context(patch.multiple(base, gc=NS(disable=lambda:None, collect=lambda:None),
                                          PG=NS(wait_device_groups=lambda:None)))
        stack.enter_context(patch.object(base.dist,"get_rank",lambda:0))
        stack.enter_context(patch.multiple(api, prepare_zos_inputs=native.prepare_zos_inputs,compute_seqlens_k_zos=k_ref))
        pc=NS(engine_type=api.EngineType.NORMAL, data_parallel_rank=0, engine_rank=0, context_parallel_size=1)
        mc=NS(get_vocab_size=lambda:16, runtime_max_model_len=16, use_compressed_tokenizer=False)
        worker = api.Worker(api.EngineType.NORMAL, mc, pc, NS(max_num_seqs=3), NS(block_size=4),0,0,
                            "cpu-fixture", is_driver_worker=True)
        assert type(worker.model_runner) is module.ModelRunner
        old_pool = drafts.mtp_info_pool
        worker.load_model(skip_load=True)
        runner = worker.model_runner
        assert runner.model is model and runner.window_size==4 and runner.swa_block_size==16
        assert drafts.mtp_info_pool is not old_pool and runner.nextn==2
        worker.gpu_cache=cache
        def deliver(state):
            assert not state.sampler_output.post_funcs and state.sample_end_evt.waited
            out=state.sampler_output
            final=out.token_ids.tolist()
            row_ids = [s.seq_id for s in state.seq_metadata_list]
            verified, cache_lengths = [], []
            if state.is_prompt:
                assert out.predict_tokens.token_ids is None and out.num_accepted_tokens_gpu is None
                new_drafts = None
                accept = [0] * len(row_ids)
            else:
                new_drafts = out.predict_tokens.token_ids.tolist()
                assert out.predict_token_ids_gpu.tolist() == new_drafts
                accept = out.num_accepted_tokens_gpu.tolist()
            for j, req in enumerate(row_ids):
                taken = []
                if not state.is_prompt:
                    offset = out.first_token_positions[j].item()
                    taken = out.accepted_token_ids[offset:offset + accept[j]].tolist()
                    assert taken == draft_state[req][:accept[j]]
                    draft_state[req] = new_drafts[j]
                cache_len = len(histories[req]) + len(taken)
                appended = [*taken, final[j]]
                native.feedback(owners[req], cache_len, req, final[j], draft_state[req], taken, None, append=appended)
                histories[req].extend(appended)
                assert state.seq_metadata_list[j].full_len == len(histories[req])
                cache_lengths.append(owners[req].cache_len)
                verified.append(taken)
            observations.append(dict(ids=row_ids, final=final, drafts=new_drafts, accepted=accept,
                                     verified=verified, cache_lengths=cache_lengths))
            assert out.moe_load_balance_ratio == len(observations)
            observations[-1]["load_balance_report"] = out.moe_load_balance_ratio
            events.append("post")
            # Callback values are opaque uint64 handles. Distinguish the two requests even when reordered.
            return np.array([2**63 + 16 * req + token for req, token in zip(row_ids, final, strict=True)], dtype=np.uint64)
        worker.engine_callbacks=api.EngineCallbacks(deliver,lambda scheduler:events.append("pre-sync"))
        results=[]
        reserved = {}
        scheduler_source = (sealed/feedback.FILES[-1]).read_text()
        assert "seq->cache.num_tokens + seq->schedule.total_inflight_tokens + seqlen_q" in scheduler_source
        assert "start_inflight_step(scheduler_outputs.prompt_run ? seqlen_q : max_seqlen_q)" in scheduler_source
        for is_prompt,seq_ids,qs in ((True,[1,2],[2,1]),(False,[1,2],[1,1]),(False,[2,1],[3,3]),(False,[1,2],[2,2])):
            requests=[owners[i] for i in seq_ids]
            metas=[native.metadata(owners[i],is_prompt,q,owners[i].cache_len+reserved.get(i,0)+q)
                   for i,q in zip(seq_ids,qs,strict=True)]
            sched=native.schedule(requests,qs,is_prompt)
            response=worker.execute_model_step(is_prompt,False,metas,sched)
            assert response.dtype==np.uint64
            results.append(response.tolist())
            reserved = {i:(q if is_prompt else 3) for i,q in zip(seq_ids,qs,strict=True)} if zos else {}
        flushed = worker.flush_inflight_reqs()
        results.append(flushed.tolist())
        assert worker.prev_step_state is None and worker.flush_inflight_reqs().size==0
    caches = {i:cache.tokens[i][cache.tokens[i]>=0].tolist() for i in (1,2)}
    record = dict(inputs=inputs, outputs=observations, return_arrays=results, events=events,
                  histories=histories, attention_cache=caches, draft_gold=drafts.observed_gold,
                  draft_reads=cache.reads, draft_writes=cache.writes)
    feedback.verify_steps(record, zos, prompt_last)
    assert balancer.flags == [True,False,False,False] and balancer.reads == [1,2,3,4] and not balancer.pending
    assert [row[0] for row in cache.writes] == [[16,17,32], [18,33], [34,35,36,19,20,21], [21,22,36,37]]
    assert [row[1] for row in cache.writes] == [item["tokens"] for item in inputs]
    assert cache.reads == [[[18,33],[prompt_last+1,9]], [[35,20],[11,prompt_last+3]],
                           [[22,37],[prompt_last+5,13]]], cache.reads
    return record


def run(deep, native):
    variants = {}
    for name, prompt_last in (("baseline", 2), ("intervention", 3)):
        modes = {mode: one(deep, native, zos, prompt_last)
                 for mode, zos in (("immediate", False), ("deferred", True))}
        for key in ("outputs", "histories", "attention_cache", "draft_gold", "draft_reads", "draft_writes"):
            assert modes["immediate"][key] == modes["deferred"][key], key
        variants[name] = modes
    for mode, control in variants["baseline"].items():
        changed = variants["intervention"][mode]
        assert feedback.request_trace(control, 2) == feedback.request_trace(changed, 2)
        assert control["attention_cache"][2] == changed["attention_cache"][2]
        for old, new in zip(feedback.request_trace(control, 1), feedback.request_trace(changed, 1), strict=True):
            assert new["final"] == old["final"] + 1
            if old["drafts"] is not None:
                assert new["drafts"] == [v + 1 for v in old["drafts"]]
    with patch.object(deep.DFlash, "update_main_cache", lambda *args, **kwargs: None):
        try:
            one(deep, native, False, 2)
        except DraftCacheMismatch as exc:
            assert exc.slots == [18,33] and exc.expected_tokens == [3,9]
            missing = {"first_unwritten_slots": exc.slots, "expected_tokens": exc.expected_tokens}
        else:
            raise AssertionError("Skipped cache writes were not detected by draft reads")
    return {**variants["baseline"], "intervention": variants["intervention"], "missing_write_control": missing}
