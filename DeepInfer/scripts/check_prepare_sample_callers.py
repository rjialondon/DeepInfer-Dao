"""CPU caller cases for check_prepare_sample.py, using its isolated native extension."""
from contextlib import ExitStack
import hashlib
import json
from types import SimpleNamespace
from unittest.mock import patch


def sources():
    """Sealed Python callers, imports and CPU kernel references used by both variants."""
    paths = {
        "deepinfer": "attrdict config copy_streams environ sampling_params sequence timer utils",
        "deepinfer/engine": "engine_type",
        "deepinfer/model_executor": "layer_utils model_metadata_utils model_output sampling_inputs utils",
        "deepinfer/model_executor/eplb": "__init__",
        "deepinfer/model_executor/input_metadata": "__init__ dflash input_metadata yoco",
        "deepinfer/model_executor/layers": "mtp_info_pool sampler sampler_utils target_sampling",
        "deepinfer/model_executor/layers/tilelang_ops":
            "common cuda/fused_sample cuda/random_sampling cuda/sampler fused_sample mapped_host_memory "
            "prepare_verification_input random_sampling sampler structure_output sum_smaller_probs",
        "deepinfer/model_executor/models/v4_modules": "cross_layer",
        "deepinfer/model_executor/parallel_utils": "communication_op",
        "deepinfer/structure_output": "mask",
        "deepinfer/worker":
            "base cache_engine cuda_graph_runner decode_perf_cache dflash_cuda_graph_runner model_runner "
            "target_sampling_cuda_graph_runner worker zos_status",
    }
    return sorted(f"{directory}/{name}.py" for directory, names in paths.items() for name in names.split())


SOURCE_SIGNATURE = "39068bbd53ac3ff07c9064caab49ce0e91048759b96fa55ea6d2248297decda5"


def observe_callers(lib, original, project):
    import torch
    from check_flops_callers import metadata as model_metadata
    from model_runner_checks import loader as runners
    from target_sampling_checks import loader, numerics, prefill, rounds

    hashes = {p: hashlib.sha256((original / p).read_bytes()).hexdigest() for p in sources()}
    assert hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest() == SOURCE_SIGNATURE
    results = {}
    with ExitStack() as stack:
        runner_api = stack.enter_context(runners.loaded(project, original, worker_project=original, native=lib))
        runner = object.__new__(runner_api.ModelRunner)
        runner.is_driver_worker, runner.nextn = True, 2
        runner.yoco_prefill_truncation_mode = "off"
        assert runner_api.prepare_sampler_inputs is lib.prepare_sampler_inputs
        opts = SimpleNamespace(DEEPINFER_YOCO_PREFILL_KEEP_TOKENS=2, DEEPINFER_ZERO_OVERHEAD_SCHEDULING=False)
        stack.enter_context(patch.multiple(runner_api, envs=opts,
            PG=SimpleNamespace(context_parallel_group=lambda: SimpleNamespace(size=lambda: 1)),
            cuda_timer=SimpleNamespace(flush_out=lambda **kw: None)))

        api = stack.enter_context(loader.loaded(project, original, lib, sampler_project=project, sampler_utils_project=project))
        import deepinfer.structure_output.mask as masks
        stack.enter_context(api._cpu_storage())
        stack.enter_context(rounds.stream_and_capture())
        stack.enter_context(torch.inference_mode())
        stack.enter_context(numerics.patches(api))
        stack.enter_context(patch.object(masks, "prepare_so_rows", lib.prepare_so_rows))
        stack.enter_context(patch.multiple(api.envs, DEEPINFER_USE_NEXTN_DECODE=2, DEEPINFER_MAX_TOP_LOGPROBS=0,
                                          DEEPINFER_COMPUTE_SUM_SMALLER_PROBS=False))
        backend = {"torch": torch, "DRAFT_POS_HASH_MUL": rounds.integer_constant(original, rounds.COMMON, "DRAFT_POS_HASH_MUL"),
                   "_BITS_PER_BLOCK": 32}
        rounds.definitions(original, rounds.PREPARE, ["prepare_verification_input_ref"], backend)
        rounds.definitions(original, rounds.MASK, ["apply_token_bitmask_ref"], backend)
        stack.enter_context(patch.multiple(api, prepare_verification_input=backend["prepare_verification_input_ref"],
                                           apply_token_bitmask=backend["apply_token_bitmask_ref"], gather=rounds.cpu_gather))
        stack.enter_context(patch.object(api._sampler_utils, "bf16_gemm_nt", lambda x, w, out: out.copy_(x.float() @ w.float().T)))

        sampler = api._sampler.Sampler(16, 2)
        embedding = torch.eye(16, dtype=torch.bfloat16)
        pool = api.MTPInfoPool(2, 2, 16, 0, True)
        for slot, ids in ((1, [9, 11]), (2, [5, 6])):
            sl = slice(2*slot, 2*slot+2)
            pool.token_ids[sl] = torch.tensor(ids)
            pool.logprobs[sl].fill_(-torch.inf).scatter_(1, torch.tensor(ids)[:, None], 0.)

        def sequence(i, tokens, *, slot=1, draft=(), suppress=False, prompt_probs=False, top_k=1):
            params = SimpleNamespace(temperature=1., top_p=1., top_k=top_k, seq_seed=17+i, top_logprobs=0,
                                     prompt_logprobs=prompt_probs, first_n_token_no_eos=int(suppress),
                                     eos_id=14, ignore_eos=False, max_tokens=64)
            return lib.make_sequence(i, list(tokens), slot, params, None, list(draft), 0)

        def prompt(entries, hidden):
            meta = SimpleNamespace(is_prompt=True, num_reqs=len(entries))
            prepared = runner.prepare_sampler_inputs(entries, meta, None)
            output = sampler(None, embedding, api.Movable(hidden), prepared, meta, seq_metadata_list=entries)
            runner.post_process(entries, output, True)
            return prepared, output

        for suppress, first_token in ((False, 14), (True, 11)):
            events = []
            a = sequence(1, [1, 4, 3], suppress=suppress, prompt_probs=True)
            b = sequence(2, [2, 8, 1, 4, 5], prompt_probs=True)
            matcher = prefill.Matcher("first", events, [11, 14])
            lib.feedback(a, 0, 1, 3, [], [], None, 1, matcher)
            entries = [lib.metadata(a, True, 3, 3), lib.metadata(b, True, 2, 2)]
            hidden = rounds.score([4, 3, 14, 8, 1])
            hidden[2, 11] = 7.
            prepared, out = prompt(entries, hidden)
            assert prepared.selected_token_indices.tolist() == [2, 4]
            assert prepared.selected_prompt_indices.tolist() == [0, 1, 3, 4]
            assert prepared.driver.prefill.prompt_logprobs.prompt_tokens.tolist() == [4, 3, 8, 1]
            assert out.token_ids.tolist() == [first_token, 1] and out.so_status == [2, 0]
            assert out.prompt_logprobs == [[0., 0.], []] and ["mask", "first", 0] in events
            final = lib.metadata(b, True, 3, 5)
            _, follow = prompt([final], rounds.score([4, 5, 7]))
            assert follow.token_ids.tolist() == [7] and follow.prompt_logprobs == [[0.] * 4]
            results[f"prefill.eos{int(suppress)}"] = {
                "selected": prepared.selected_token_indices.tolist(), "prompt_rows": prepared.selected_prompt_indices.tolist(),
                "prompt_ids": prepared.driver.prefill.prompt_logprobs.prompt_tokens.tolist(), "tokens": out.token_ids.tolist(),
                "status": out.so_status, "matcher": events, "logprobs": out.prompt_logprobs,
                "next_chunk_logprobs": follow.prompt_logprobs,
            }

        # The requested token wins the first row and comes second in the next.
        seq = sequence(9, [2, 7, 3], prompt_probs=True, top_k=2)
        entry = lib.metadata(seq, True, 3, 3)
        lib.set_golden(entry, [12])
        hidden = rounds.score([7, 8, 12])
        hidden[0, 1] = hidden[1, 3] = 7.
        prepared, out = prompt([entry], hidden)
        assert prepared.driver.prefill.prompt_logprobs.prompt_tokens.tolist() == [7, 3]
        expected_logprobs = torch.log_softmax(torch.tensor([8., 7.]), dim=0)
        actual_logprobs = torch.tensor(out.prompt_logprobs[0])
        torch.testing.assert_close(actual_logprobs, expected_logprobs, rtol=1.e-5, atol=1.e-6)
        assert out.token_ids.tolist() == [12]
        results["prefill.ranked_prompt_logprobs"] = {
            "prompt_ids": [7, 3], "logprobs": out.prompt_logprobs, "tokens": out.token_ids.tolist(),
        }

        runner.yoco_prefill_truncation_mode = "compact"
        for keep, last_row in ((2, 2), (3, 3)):
            opts.DEEPINFER_YOCO_PREFILL_KEEP_TOKENS = keep
            entries = [lib.metadata(sequence(3, range(7)), True, 4, 4), lib.metadata(sequence(4, range(4)), True, 4, 4)]
            prepared, out = prompt(entries, rounds.score([5, 6, 7, 8][:last_row + 1]))
            assert prepared.selected_token_indices.tolist() == [0, last_row] and out.token_ids.tolist() == [5, 5+last_row]
            results[f"compact.keep{keep}"] = {"selected": prepared.selected_token_indices.tolist(), "tokens": out.token_ids.tolist()}

        # The runner still requests compact prefill. Decode must select full rows.
        for label, read_slot, gold, expected, accepted in (
            ("draft_match", 2, None, 7, 2), ("other_slot", 1, None, 5, 0), ("gold_override", 2, [5, 4], 4, 1),
        ):
            a = sequence(5, range(7), slot=2, draft=[5, 6])
            b = sequence(6, range(4), slot=1, draft=[9, 11])
            entries = [lib.metadata(a, False, 3, 7), lib.metadata(b, False, 1, 4)]
            lib.set_slots(entries[0], read_slot, 2)
            lib.set_golden(entries[0], gold)
            meta = SimpleNamespace(is_prompt=False, num_reqs=2)
            schedule = lib.schedule([a, b], [3, 1])
            lib.attach_metrics(schedule, model_metadata(), "off", 2)
            prepared = runner.prepare_sampler_inputs(entries, meta, schedule)
            metrics = [round(schedule.attn_tflops * 1e12), round(schedule.total_tflops * 1e12)]
            assert 0 < metrics[0] < metrics[1]
            out, context = sampler.target_sampling(embedding, api.Movable(rounds.score([5, 6, 7, 8])), prepared,
                is_prompt=False, req_cnt=2, mtp_info_pool=pool, seq_metadata_list=entries)
            runner.post_process(entries, out, False)
            assert prepared.driver.speculative.mtp_info_read_rows.tolist() == [2*read_slot, 2*read_slot+1, 0, 0]
            assert context.golden_tokens.tolist() == [expected, 8] and context.last_valid_offset.tolist() == [accepted, 0]
            verified = [5, 6][:accepted] + [-1] * (4-accepted)
            assert out.verified_tokens.token_ids.tolist() == verified and out.first_token_positions.tolist() == [0, 3]
            results[f"decode.{label}"] = {
                "read_rows": prepared.driver.speculative.mtp_info_read_rows.tolist(), "flops": metrics,
                "tokens": out.token_ids.tolist(), "accepted": context.last_valid_offset.tolist(),
                "verified": verified, "first": out.first_token_positions.tolist(),
                "generated": out.num_generated_tokens, "checked": out.num_verified_tokens,
            }
    return results
