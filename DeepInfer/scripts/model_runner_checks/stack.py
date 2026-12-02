"""Exercise the selected ModelRunner from Worker construction through four steps and the final flush."""
from contextlib import ExitStack
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import torch

from dflash_checks import loader as dflash_loader, rounds as dflash_rounds
from target_sampling_checks import rounds as sampling_rounds
from worker_checks import feedback
from worker_checks.native import make_seq


CONFIG = "deepinfer/model_config_loader.py"
FILES = [CONFIG, *feedback.FILES]


def one(module, native, dflash, zos, prompt_last):
    api, sealed = module._worker, module._sealed_root
    target = dflash._target
    timer = feedback.Timer()
    env = dict(torch=torch, Movable=module.Movable, eplb=module.eplb)
    gather = feedback.method(sealed, feedback.FILES[2], "gather_input_ids_zos_ref", env)
    k_ref = feedback.method(sealed, feedback.FILES[3], "compute_seqlens_k_zos_ref", env)
    max_nextn = feedback.method(sealed, CONFIG, "get_max_nextn", env)
    model_type = type("Causal", (feedback.TinyModel,), {
        name: feedback.method(module._project_root, feedback.CAUSAL, name, env, "DeepseekForCausalLM")
        for name in ("forward", "sample")
    })
    histories = {1: [1, prompt_last], 2: [8]}
    owners={k:make_seq(native,k,tokens=v,slot=k,cache=0,draft=[15,15],eos=15) for k,v in histories.items()}
    events, observations, inputs = [], [], []
    draft_state={k:[15,15] for k in histories}

    def prepare_features(block, seqs, out, *, max_num_blocks,window_size,swa_block_size,metadata_zos):
        assert out is None and (block, max_num_blocks, window_size, swa_block_size) == (4, 64, 4, 16)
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
        inputs.append(dict(ids=ids, q=lengths, k=k, tokens=values.tolist(),
                           remap=None if metadata_zos is None else metadata_zos.remap.tolist()))
        events.append("forward")
        return dict(input_ids=values,k=k,q=lengths,seq_ids=ids)

    with ExitStack() as stack:
        stack.enter_context(torch.inference_mode())
        stack.enter_context(patch.multiple(target.envs, create=True, DEEPINFER_USE_NEXTN_DECODE=2,
            DEEPINFER_MAX_TOP_LOGPROBS=2, DEEPINFER_COMPUTE_SUM_SMALLER_PROBS=True,
            DEEPINFER_DECODE_TOKEN_BLACKLIST=None))
        drafts, _, _, _ = dflash_rounds.direct_fixture(dflash, stack, cap=3)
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
        model=model_type(torch.eye(16,dtype=torch.bfloat16),sampler,drafts)
        model.model_metadata=NS(prepare_inputmetadata_dict=prepare_features,input_metadata_class=feedback.Metadata)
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
        worker.gpu_cache=dflash_rounds.Cache(swa_block_size_kvstore=16)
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
            events.append("post")
            # Callback values are opaque uint64 handles. Distinguish the two requests even when reordered.
            return np.array([2**63 + 16 * req + token for req, token in zip(row_ids, final, strict=True)], dtype=np.uint64)
        worker.engine_callbacks=api.EngineCallbacks(deliver,lambda scheduler:events.append("pre-sync"))
        results=[]
        reserved = {}
        scheduler_source = (sealed/FILES[-1]).read_text()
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
    caches = {req: model.token_cache[req][model.token_cache[req] >= 0].tolist() for req in owners}
    record = dict(inputs=inputs, outputs=observations, return_arrays=results, events=events,
                  histories=histories, attention_cache=caches, draft_gold=drafts.observed_gold)
    feedback.verify_steps(record, zos, prompt_last)
    return record


def run(api, native):
    variants = {}
    with dflash_loader.loaded(api._sampling_root, api._sealed_root, native=native) as dflash:
        for name, prompt_last in (("baseline", 2), ("intervention", 3)):
            modes = {mode: one(api, native, dflash, zos, prompt_last)
                     for mode, zos in (("immediate", False), ("deferred", True))}
            for key in ("outputs", "histories", "attention_cache", "draft_gold"):
                assert modes["immediate"][key] == modes["deferred"][key], key
            for req in (1, 2):
                assert feedback.request_trace(modes["immediate"], req) == feedback.request_trace(modes["deferred"], req)
            variants[name] = modes
    for mode, control in variants["baseline"].items():
        changed = variants["intervention"][mode]
        a, b = feedback.request_trace(control, 1), feedback.request_trace(changed, 1)
        assert a[0]["tokens"] == [1, 2] and b[0]["tokens"] == [1, 3]
        assert all(new["final"] == old["final"] + 1 for old, new in zip(a, b, strict=True))
        for old, new in zip(a[1:], b[1:], strict=True):
            assert new["drafts"] == [token + 1 for token in old["drafts"]]
        assert feedback.request_trace(control, 2) == feedback.request_trace(changed, 2)
        assert control["attention_cache"][2] == changed["attention_cache"][2]
        assert control["histories"][2] == changed["histories"][2]
    return {**variants["baseline"], "intervention": variants["intervention"]}



def zero_attention(api, native):
    observed = []

    def zeros(query, key, value, *, attn_mask):
        observed.append([list(query.shape), list(value.shape)])
        return torch.zeros((*query.shape[:-1], value.shape[-1]), dtype=query.dtype, device=query.device)

    with dflash_loader.loaded(api._sampling_root, api._sealed_root, native=native) as dflash, \
            patch.object(torch.nn.functional, "scaled_dot_product_attention", zeros):
        try:
            one(api, native, dflash, False, 2)
        except AssertionError as error:
            if not observed or "not close" not in str(error):
                raise
            return {"detected": True, "attention_calls": observed,
                    "checkpoint": "per-prefix attention frequencies before sampler"}
    raise AssertionError("Zeroing all causal attention unexpectedly passed the prefix-frequency comparison")
