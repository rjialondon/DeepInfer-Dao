"""Exercise ZOS through consecutive Worker steps, the V4 input builder and the target sampler."""
from contextlib import ExitStack
import hashlib
import importlib.util
import json
import sys
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import patch


BUILDER = "deepinfer/model_executor/input_metadata/prepare_tensor_input_zos.py"
OPS = "deepinfer/model_executor/layers/tilelang_ops/"
KERNELS = ("gather_input_ids_zos", "gather_engram_tokens_zos", "prepare_v4_decode_metadata")
ENGRAM = "deepinfer.model_executor.models.v4_modules.engram"
SOURCE_SIGNATURE = "5b35f5f8825c786d3cc17e40535f8dd26620dd0c2b39356727b7643886e650c6"


def sources():
    from check_prepare_sample_callers import sources as sampler_sources
    paths = [BUILDER, *(OPS + k + ".py" for k in KERNELS), OPS + "schedule_mtp_varlen.py",
             OPS + "compute_seqlens_k_zos.py", ENGRAM.replace(".", "/") + ".py"]
    return sorted(set(paths + sampler_sources()))


def load_builder(stack, lib, project, original):
    from worker_checks.zos import functions

    # Select the full V4 input builder. Replace only the three device kernels
    # with the numerical functions supplied alongside them in the sealed tree.
    engine = sys.modules["deepinfer._C.engine"]
    stack.enter_context(patch.multiple(engine, PrepareArgs=lib.PrepareArgs,
        prepare_decode_zos_inputs=lib.prepare_decode_zos_inputs, create=True))
    for key in KERNELS:
        ref = functions(original, OPS + key + ".py", key + "_ref")[key + "_ref"]
        name = "deepinfer.model_executor.layers.tilelang_ops." + key
        mod = ModuleType(name)
        if key == "gather_engram_tokens_zos":
            def gather(*args, _ref=ref, **kwargs):
                out = args[-1]
                out.copy_(_ref(*args[:-1], out.shape[0], **kwargs))
            setattr(mod, key, gather)
        else:
            setattr(mod, key, ref)
        stack.enter_context(patch.dict(sys.modules, {name: mod}))
    spec = importlib.util.spec_from_file_location("_zos_input_builder", project / BUILDER)
    api = importlib.util.module_from_spec(spec)
    stack.enter_context(patch.dict(sys.modules, {spec.name: api}))
    spec.loader.exec_module(api)
    assert api.prepare_decode_zos_inputs is lib.prepare_decode_zos_inputs
    return api


def rounds_case(lib, runner_api, target, builder, stack, last_a):
    import numpy as np
    import torch
    from target_sampling_checks import rounds
    from worker_checks import zos
    from worker_checks.feedback import Event
    from worker_checks.native import make_seq

    worker_api = runner_api._worker
    runner = object.__new__(runner_api.ModelRunner)
    runner.is_driver_worker, runner.nextn, runner.yoco_prefill_truncation_mode = True, 2, "off"
    runner.use_cuda_graph = True
    runner.cuda_graph_runner = NS(select=lambda n: (n + 1, None))
    worker = object.__new__(worker_api.Worker)
    worker.nextn, worker.step, worker.gc_interval_step = 2, 0, 10000
    worker.prev_step_state, worker.is_driver_worker = None, True
    worker.model_runner, worker.gpu_cache = runner, None

    lookup = [x + 20 for x in range(16)]
    lookup[9] = -1  # Upstream image sentinel; later lookbacks are padded.
    lib.set_engram_lookup_table(lookup)
    stack.callback(lib.set_engram_lookup_table, [])
    engram = ModuleType(ENGRAM)
    engram.CompressedTokenizer = NS(IMAGE_SENTINEL=-1,
        lookup_table_gpu=torch.tensor(lookup, dtype=torch.int32))
    stack.enter_context(patch.dict(sys.modules, {ENGRAM: engram}))
    inputs = {1: [1, last_a], 2: [3, 7], 3: [2, 10]}
    owners = {i: make_seq(lib, i, tokens=tokens, slot=i, cache=1, draft=[0, 0])
              for i, tokens in inputs.items()}
    for i, seq in owners.items():
        lib.configure(seq, [i*10+b for b in range(4)], [lookup[t] for t in inputs[i]], 40+i)
    pad_seq = make_seq(lib, 0, tokens=[0], slot=0, cache=0, draft=[0,0])
    lib.configure(pad_seq, [0], [lookup[0]], -1)
    pad = lib.metadata(pad_seq, False, 1, 1)
    lib.set_placeholder(pad, True)
    pool = target.MTPInfoPool(3, 2, 16, 0, True)
    sampler = target._sampler.Sampler(16, 3)
    head = torch.eye(16, dtype=torch.bfloat16)

    forward, samples = [], []
    def run_model(entries, unused_cache, *, metadata_zos, total_q):
        args = lib.PrepareArgs()
        args.seq_metadata_list = [*entries, pad]
        args.block_size, args.max_num_blocks = 4, 4
        args.window_size, args.swa_block_size = 4, 4
        args.max_ngram_size, args.engram_compressed_pad_token, args.image_sentinel = 3, -8, -1
        args.dense_compress_ratios, args.sparse_compress_ratios = [1], [2]
        args.is_prompt = False
        features = builder.prepare_decode_v4_zos(args, metadata_zos)
        ids = features["input_ids"]
        assert len(ids) == total_q + 1 and features["valid_token_mask"].tolist() == [True]*total_q + [False]
        assert features["block_tables"][:,0].tolist() == [
            m.seq_id*10 for m in entries for _ in range(m.seqlen_q)] + [0]
        record = {"requests":[m.seq_id for m in entries], "remap":None if metadata_zos is None else metadata_zos.remap.tolist(),
                  "input_ids":ids.tolist(), "ngram":features["ngram_token_ids"].tolist(),
                  "positions":features["positions"].tolist(), "valid":features["valid_token_mask"].tolist(),
                  "state":features["state_block_idx"].tolist(), "block0":features["block_tables"][:,0].tolist()}
        forward.append(record)
        # A deterministic transition head turns each input token into its successor.
        # The real target sampler still gathers, verifies drafts and selects the request token.
        hidden = rounds.score([int(x+1)%16 for x in ids[:total_q].tolist()])
        meta = NS(is_prompt=False, num_reqs=len(entries))
        return NS(input_metadata=meta, model_output=hidden, graph_size=0)

    def run_sample(entries, input_metadata, model_output, unused_cache, *, scheduler_outputs):
        prepared = runner.prepare_sampler_inputs(entries, input_metadata, scheduler_outputs)
        out, context = sampler.target_sampling(head, target.Movable(model_output.move()), prepared,
            is_prompt=False, req_cnt=len(entries), mtp_info_pool=pool, seq_metadata_list=entries)
        predicted = (out.sampled_token_ids_gpu[:,None] + torch.tensor([1,2], dtype=torch.int32)) % 16
        out.predict_token_ids_gpu = predicted
        for req, preds in zip(entries, predicted, strict=True):
            sl = slice(2*req.write_slot, 2*req.write_slot+2)
            pool.token_ids[sl].copy_(preds)
            pool.logprobs[sl].fill_(-torch.inf).scatter_(1, preds.long()[:,None], 0.)
        samples.append({"tokens":out.sampled_token_ids_gpu.tolist(), "drafts":predicted.tolist(),
                        "accepted":context.last_valid_offset.tolist(),
                        "positions":prepared.driver.kernel.sample_positions.tolist(),
                        "reads":prepared.driver.speculative.mtp_info_read_rows.tolist(),
                        "metadata_qk":[[e.seqlen_q,e.seqlen_k] for e in entries]})
        return out

    def deliver(state):
        out = state.sampler_output
        for row, m in enumerate(state.seq_metadata_list):
            accepted = out.num_accepted_tokens_gpu[row].item()
            offset = out.first_token_positions[row].item()
            valid = out.accepted_token_ids[offset:offset+accepted].tolist()
            token = out.token_ids[row].item()
            owner = owners[m.seq_id]
            cache = owner.cache_len + 1 + accepted
            lib.feedback(owner, cache, m.seq_id, token, out.predict_token_ids_gpu[row].tolist(),
                         valid, None, append=[*valid, token])
            inputs[m.seq_id].extend([*valid, token])
            # The CPU adapter retains raw appended IDs. Restore their compressed representation.
            lib.configure(owner, [m.seq_id*10+b for b in range(4)], [lookup[t] for t in inputs[m.seq_id]], 40+m.seq_id)
        return np.array(out.token_ids.tolist(), dtype=np.uint64)

    runner.execute_main_model, runner.execute_sample = run_model, run_sample
    worker.engine_callbacks = worker_api.EngineCallbacks(deliver, lambda scheduler: None)
    flags = dict(DEEPINFER_ENABLE_MTP_VARLEN=False, DEEPINFER_ZERO_OVERHEAD_SCHEDULING=True)
    stack.enter_context(patch.multiple(worker_api.envs, **flags))
    stack.enter_context(patch.multiple(builder.envs, DEEPINFER_USE_NEXTN_DECODE=2, DEEPINFER_FORCE_LOAD_BALANCE=False))
    stack.enter_context(patch.object(torch.cuda, "Event", Event))
    stack.enter_context(zos.patches(worker_api, lib))
    delivered, previous = [], set()
    for ids, qs in (([1,2],[1,1]), ([2,3,1],[2,1,2]), ([1,2],[2,2])):
        seqs = [owners[i] for i in ids]
        meta = [lib.metadata(s, False, q, s.cache_len + (3 if i in previous else 0) + q)
                for i,s,q in zip(ids, seqs, qs, strict=True)]
        scheduler = lib.schedule(seqs, qs)
        delivered.append(worker.execute_model_step(False, False, meta, scheduler).tolist())
        previous = set(ids)
    delivered.append(worker.flush_inflight_reqs().tolist())
    assert worker.prev_step_state is None
    assert [r["remap"] for r in forward] == [None, [1,-1,0,-1], [2,0,-1]]
    assert [r["input_ids"] for r in forward] == [[last_a,7,0], [8,9,10,last_a+1,last_a+2,0],
                                                [last_a+3,last_a+4,10,11,0]]
    assert [r["tokens"] for r in samples] == [[last_a+1,8], [10,11,last_a+3], [last_a+5,12]]
    assert [r["accepted"] for r in samples] == [[0,0], [1,0,1], [1,1]]
    assert delivered == [[], *[r["tokens"] for r in samples]]
    assert forward[1]["positions"] == [2,3,1,2,3,0]
    assert forward[1]["state"] == [42,42,43,41,41,-1]
    assert forward[1]["ngram"] == [[28,27,23], [-8,-8,-8], [30,22,-8],
                                    [21+last_a,20+last_a,21], [22+last_a,21+last_a,20+last_a], [-8,-8,-8]]
    return {"forward":forward, "samples":samples, "delivered":delivered}


def observe_callers(lib, original, project):
    import torch
    from model_runner_checks import loader as runners
    from target_sampling_checks import loader, numerics, rounds

    signatures = {p:hashlib.sha256((original/p).read_bytes()).hexdigest() for p in sources()}
    assert hashlib.sha256(json.dumps(signatures,sort_keys=True).encode()).hexdigest() == SOURCE_SIGNATURE
    results = {}
    for name, token in (("baseline", 2), ("change_first_request", 3)):
        with ExitStack() as stack:
            runner_api = stack.enter_context(runners.loaded(project, original, native=lib))
            assert runner_api.prepare_sampler_inputs is lib.prepare_sampler_inputs
            builder = load_builder(stack, lib, project, original)
            api = stack.enter_context(loader.loaded(project, original, lib, sampler_project=project, sampler_utils_project=project))
            import deepinfer.structure_output.mask as masks
            stack.enter_context(patch.object(masks, "prepare_so_rows", lib.prepare_so_rows))
            stack.enter_context(api._cpu_storage())
            stack.enter_context(rounds.stream_and_capture())
            stack.enter_context(torch.inference_mode())
            stack.enter_context(numerics.patches(api))
            stack.enter_context(patch.multiple(api.envs, DEEPINFER_USE_NEXTN_DECODE=2, DEEPINFER_MAX_TOP_LOGPROBS=0,
                                              DEEPINFER_COMPUTE_SUM_SMALLER_PROBS=False))
            stack.enter_context(patch.multiple(runner_api, PG=NS(context_parallel_group=lambda:NS(size=lambda:1)),
                cuda_timer=NS(flush_out=lambda **kw: None)))
            stack.enter_context(patch.object(api._sampler_utils, "bf16_gemm_nt", lambda x,w,out:out.copy_(x.float() @ w.float().T)))
            ns = {"torch":torch, "DRAFT_POS_HASH_MUL":rounds.integer_constant(original,rounds.COMMON,"DRAFT_POS_HASH_MUL")}
            rounds.definitions(original, rounds.PREPARE, ["prepare_verification_input_ref"], ns)
            ns["_BITS_PER_BLOCK"] = 32
            rounds.definitions(original, rounds.MASK, ["apply_token_bitmask_ref"], ns)
            stack.enter_context(patch.multiple(api, prepare_verification_input=ns["prepare_verification_input_ref"],
                apply_token_bitmask=ns["apply_token_bitmask_ref"], gather=rounds.cpu_gather))
            results[name] = rounds_case(lib, runner_api, api, builder, stack, token)
    assert results["baseline"]["samples"][1]["tokens"][:2] == results["change_first_request"]["samples"][1]["tokens"][:2]
    return results
