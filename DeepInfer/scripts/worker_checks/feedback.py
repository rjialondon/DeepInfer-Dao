"""Run target sampling and DFlash feedback through four real Worker steps on CPU."""
import __future__
import ast
from contextlib import ExitStack, nullcontext, contextmanager
from dataclasses import dataclass
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import torch

from dflash_checks import loader as dflash_loader, rounds as dflash_rounds
from target_sampling_checks import rounds as sampling_rounds
from worker_checks.native import make_seq


RUNNER = "deepinfer/worker/model_runner.py"
CAUSAL = "deepinfer/model_executor/models/deepseek.py"
OPS = "deepinfer/model_executor/layers/tilelang_ops/"
FILES = [RUNNER, CAUSAL, OPS+"gather_input_ids_zos.py", OPS+"compute_seqlens_k_zos.py", "csrc/engine/scheduler.hpp"]



def method(owner, path, name, env, cls=None):
    nodes = ast.parse((owner/path).read_bytes()).body
    if cls:
        nodes = next(node.body for node in nodes if getattr(node,"name",None)==cls)
    node = next(n for n in nodes if getattr(n,"name",None)==name)
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(owner/path),"exec",flags=__future__.annotations.compiler_flag),env)
    return env[name]


class Metadata(NS):
    def recursive_async_copy(self, batch):
        batch.async_copy(self, "input_ids")

    def build_dflash_input(self, first, last, width, window, *, swa_block_size):
        assert width==2 and window==4 and swa_block_size==16
        self.draft_offsets=last.tolist()
        return self


class TinyModel(torch.nn.Module):
    """A fixed vocabulary transition at the backbone boundary; sampling consumes the resulting logits."""
    def __init__(self, embedding, sampler, draft):
        super().__init__()
        self.lm_head = NS(weight=embedding)
        self.sampler, self.MTP_module = sampler, draft
        self.register_buffer("token_cache", torch.full((3,16),-1,dtype=torch.int64))
        self.transitions = torch.nn.Embedding.from_pretrained(torch.eye(16).roll(1,dims=1)*24 - 12)

    def model(self, caches, meta, hidden, head):
        assert head is self.MTP_module and hidden is None
        tiles = []
        for seq_id, tokens, end in zip(meta.seq_ids, meta.input_ids.split(meta.q), meta.k, strict=True):
            begin = end - tokens.numel()
            cache = self.token_cache[seq_id]
            cache[begin:end].copy_(tokens)
            assert (cache[:end] >= 0).all()
            history = torch.nn.functional.one_hot(cache[:end],num_classes=16).float()[None,None,:,:]
            # Uniform causal attention over real cached token values biases the fixed transition logits.
            q = torch.zeros((1,1,tokens.numel(),16))
            mask = torch.arange(end)[None,:] <= torch.arange(begin,end)[:,None]
            context = torch.nn.functional.scaled_dot_product_attention(q, torch.zeros_like(history), history, attn_mask=mask)
            counts = [0] * 16
            frequencies = []
            for pos, token in enumerate(cache[:end].tolist()):
                counts[token] += 1
                if pos >= begin:
                    frequencies.append([count / (pos + 1) for count in counts])
            expected = torch.tensor(frequencies, dtype=torch.float32)
            torch.testing.assert_close(context[0, 0], expected, rtol=1e-6, atol=1e-7)
            tiles.append(self.transitions(tokens.long()) + context[0,0])
        return NS(hidden_states=torch.cat(tiles).bfloat16())


class Timer:
    def __init__(self):
        self.flushes=[]
    @contextmanager
    def record(self,*args,**kwargs):
        yield
    def flush_out(self,*,non_blocking):
        self.flushes.append(non_blocking)


class Event:
    def __init__(self, *args, **kwargs):
        self.records, self.waited = 0, False
    def record(self, stream=None):
        self.records += 1
    def synchronize(self):
        assert self.records
        self.waited=True
    def query(self):
        return True


def one(api, native, dflash, zos, prompt_last):
    sealed = api._sealed_root
    target = dflash._target
    timer=Timer()
    env=dict(torch=torch, dataclass=dataclass, Movable=target.Movable, cpu_timer=timer,
             cuda_timer=timer, forbid_cuda_sync=nullcontext, copy_streams=api.copy_streams,
             PG=NS(context_parallel_group=lambda:NS(size=lambda:1)), envs=NS(
                 DEEPINFER_ZERO_OVERHEAD_SCHEDULING=zos,DEEPINFER_YOCO_PREFILL_KEEP_TOKENS=0),
             YOCO_PREFILL_TRUNCATION_MODES={"off":int(native.YocoPrefillTruncationMode.OFF.value)},
             eplb=NS(current=lambda:None))
    method(api._worker_root,RUNNER,"MainModelOutput",env)
    gather = method(sealed,FILES[2],"gather_input_ids_zos_ref",env)
    k_ref = method(sealed,FILES[3],"compute_seqlens_k_zos_ref",env)
    functions = {name:method(api._worker_root,RUNNER,name,env,"ModelRunner") for name in (
        "_prepare_input_tensors","_prepare_input","_prepare_input_driver","prepare_sampler_inputs",
        "execute_main_model","execute_sample","post_process")}
    env["prepare_sampler_inputs"] = lambda seqs,width,mode,keep,sched: native.prepare_sampler_inputs(
        seqs,width,native.YocoPrefillTruncationMode(mode),keep,sched)
    env["update_prompt_logprobs"] = native.update_prompt_logprobs
    runner = type("Runner", (), functions)()
    model_type = type("Causal", (TinyModel,), {fn:method(api._worker_root,CAUSAL,fn,env,"DeepseekForCausalLM") for fn in ("forward","sample")})
    histories = {1: [1, prompt_last], 2: [8]}
    owners={k:make_seq(native,k,tokens=v,slot=k,cache=0,draft=[15,15],eos=15) for k,v in histories.items()}
    events, observations, inputs = [], [], []
    draft_state={k:[15,15] for k in histories}

    def prepare_features(block, seqs, out, *, max_num_blocks,window_size,swa_block_size,metadata_zos):
        assert out is None and block==4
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
        stack.enter_context(patch.multiple(torch.cuda, Event=Event, current_stream=lambda:timer))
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
        model.model_metadata=NS(prepare_inputmetadata_dict=prepare_features,input_metadata_class=Metadata)
        runner.model=model
        runner.is_driver_worker,runner.nextn,runner.use_cuda_graph,runner.yoco_prefill_truncation_mode=True,2,False,"off"
        runner.block_size,runner.max_num_blocks,runner.window_size,runner.swa_block_size=4,64,4,16
        worker=api.Worker.__new__(api.Worker)
        worker.prev_step_state=None
        worker.is_driver_worker,worker.nextn,worker.step,worker.gc_interval_step=True,2,0,10000
        worker.model_runner,worker.gpu_cache=runner,dflash_rounds.Cache(swa_block_size_kvstore=16)
        stack.enter_context(patch.multiple(api, envs=NS(DEEPINFER_ENABLE_MTP_VARLEN=False,DEEPINFER_ZERO_OVERHEAD_SCHEDULING=zos),
                                          prepare_zos_inputs=native.prepare_zos_inputs,compute_seqlens_k_zos=k_ref))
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
    verify_steps(record, zos, prompt_last)
    return record


def verify_steps(record, zos, prompt_last):
    inputs, outputs = record["inputs"], record["outputs"]
    p = prompt_last
    assert [r["tokens"] for r in inputs] == [
        [1, p, 8], [p+1, 9], [10, 11, 13, p+2, p+3, p+5], [p+4, p+5, 12, 13]
    ], inputs
    assert [r["k"] for r in inputs] == [[2, 1], [3, 2], [5, 6], [7, 6]], inputs
    assert [r["remap"] for r in inputs] == ([None, [0, 1], [1, 0], [1, 0]] if zos else [None] * 4)
    assert record["histories"] == {1: [1, *range(p, p+7)], 2: list(range(8, 15))}
    assert record["attention_cache"] == {1: [1, *range(p, p+6)], 2: list(range(8, 14))}
    assert [r["final"] for r in outputs] == [[p+1, 9], [p+2, 10], [12, p+4], [p+6, 14]]
    assert [r["accepted"] for r in outputs] == [[0, 0], [0, 0], [1, 1], [1, 1]]
    assert [r["cache_lengths"] for r in outputs] == [[2, 1], [3, 2], [4, 5], [7, 6]]
    assert record["draft_gold"] == [out["final"] for out in outputs[1:]]
    for prev, step in zip(outputs[:-1], inputs[1:], strict=True):
        offset = 0
        for req, qlen in zip(step["ids"], step["q"], strict=True):
            pos = prev["ids"].index(req)
            feedback = [prev["final"][pos]]
            if prev["drafts"] is not None:
                feedback.extend(prev["drafts"][pos][:qlen - 1])
            assert step["tokens"][offset:offset + qlen] == feedback
            offset += qlen
        assert offset == len(step["tokens"])
    callbacks = [[2**63 + 16 * req + token for req, token in zip(out["ids"], out["final"], strict=True)]
                 for out in outputs]
    assert record["return_arrays"] == ([[]] + callbacks if zos else callbacks + [[]])
    assert record["events"] == (["forward", "pre-sync"] + ["forward", "post", "pre-sync"] * 3 + ["post"]
                                if zos else ["forward", "pre-sync", "post"] * 4)


def request_trace(record, req):
    trace = []
    for inp, out in zip(record["inputs"], record["outputs"], strict=True):
        row = inp["ids"].index(req)
        assert row == out["ids"].index(req)
        start = sum(inp["q"][:row])
        trace.append(dict(tokens=inp["tokens"][start:start+inp["q"][row]], k=inp["k"][row],
                          final=out["final"][row], drafts=None if out["drafts"] is None else out["drafts"][row],
                          verified=out["verified"][row], cache_len=out["cache_lengths"][row]))
    return trace


def exercise(api, native):
    variants = {}
    with dflash_loader.loaded(api._sampling_root, api._sealed_root, native=native) as dflash:
        for name, prompt_last in (("baseline", 2), ("intervention", 3)):
            modes = {mode: one(api, native, dflash, zos, prompt_last)
                     for mode, zos in (("immediate", False), ("deferred", True))}
            for key in ("outputs", "histories", "attention_cache", "draft_gold"):
                assert modes["immediate"][key] == modes["deferred"][key], key
            for req in (1, 2):
                assert request_trace(modes["immediate"], req) == request_trace(modes["deferred"], req)
            variants[name] = modes
    for mode, control in variants["baseline"].items():
        changed = variants["intervention"][mode]
        a, b = request_trace(control, 1), request_trace(changed, 1)
        assert a[0]["tokens"] == [1, 2] and b[0]["tokens"] == [1, 3]
        assert all(new["final"] == old["final"] + 1 for old, new in zip(a, b, strict=True))
        for old, new in zip(a[1:], b[1:], strict=True):
            assert new["drafts"] == [token + 1 for token in old["drafts"]]
        assert request_trace(control, 2) == request_trace(changed, 2)
        assert control["attention_cache"][2] == changed["attention_cache"][2]
        assert control["histories"][2] == changed["histories"][2]
    return {**variants["baseline"], "intervention": variants["intervention"]}
