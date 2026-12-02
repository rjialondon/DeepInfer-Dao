"""DFlash 原调用方三轮交接、两进程广播、图分桶与失败后重跑。"""
import argparse
from contextlib import ExitStack
from datetime import timedelta
import json
import os
import socket
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dflash_checks import loader
from target_sampling_checks import numerics, rounds as sampling_rounds
COPY = "deepinfer/model_executor/layers/tilelang_ops/dflash_copy.py"
GRAPH = "deepinfer/worker/dflash_cuda_graph_runner.py"
DFLASH = "deepinfer/model_executor/models/mtp/dflash.py"
FILES = [COPY, GRAPH, DFLASH]
VOCAB, STEPS = 16, 2


class Cache(SimpleNamespace):
    def __getitem__(self, layer_idx):
        assert layer_idx == 7
        return self


class Embed(nn.Module):
    def __init__(self, model, score):
        super().__init__()
        self.seen = model.observed_gold
        self.noise = model.noise_token_id
        self.score = score

    def forward(self, ids):
        pairs = ids.reshape(-1, STEPS)
        assert pairs.dtype == torch.int32 and (pairs[:, 1] == self.noise).all()
        golden = pairs[:, 0]
        self.seen.append(golden.tolist())
        targets = ((golden.long()[:, None] + torch.tensor([1, 3])) % VOCAB).flatten()
        return self.score(targets)


class Layer(nn.Module):
    layer_idx = 7

    def forward_drafts(self, *, draft_hiddens, kv_cache, input_metadata, residual):
        assert kv_cache.swa_block_size_kvstore == 16 and residual is None
        return draft_hiddens, torch.zeros_like(draft_hiddens)


class Confidence(nn.Module):
    def forward(self, hidden, w1, *, out, step_i):
        assert out.shape == (len(hidden),) and step_i in (0, 1)
        return out.fill_(0.75 if step_i == 0 else 0.5)


class MarkovProjection(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("weight", torch.eye(VOCAB).roll(2, dims=1) * 128)

    def forward(self, w1, *, out_acc):
        return out_acc.add_(w1 @ self.weight)


def draft_fixture(api, ref, pool, embedding, env, stack):
    def topk(x, k, sorted, indices_type, output_idx):
        values, indices = ref.topk(x, k, sorted, indices_type=indices_type)
        output_idx.copy_(indices)
        return values, output_idx

    stack.enter_context(patch.multiple(api, get_logits=env["get_logits"], fused_sample=ref.fused_sample,
                                       topk=topk, cp_broadcast_multi_tensor=env["cp_broadcast_multi_tensor"], PG=env["PG"]))
    m = api.DFlash.__new__(api.DFlash)
    nn.Module.__init__(m)
    m.output_cpu = m.output_gpu = m.decode_graph_runner = None
    m.max_MTP_value = m.dflash_block_size = STEPS
    m.max_num_seqs, m.logprobs_dim, m.vocab_size = sampling_rounds.CAP, VOCAB, VOCAB
    m.force_topk, m.enable_markov, m.enable_confidence = 0, False, True
    m.post_norm, m.lm_head, m.mtp_info_pool = nn.Identity(), SimpleNamespace(weight=embedding), pool
    m.observed_gold = []
    m.hc_enabled = False
    m.noise_token_id, m.window_size = VOCAB - 1, 4
    m.embed_tokens = Embed(m, sampling_rounds.score)
    m.layers = nn.ModuleList([Layer()])
    m.confidence_head = Confidence()
    return m


def handoff(api, *, target_graph=False, rank=0, world=1, second_round_golden=-1):
    target = api._target
    driver_results = []
    with ExitStack() as stack:
        stack.enter_context(torch.inference_mode())
        stack.enter_context(api._cpu_storage())
        ref = stack.enter_context(numerics.patches(target))

        def construct(target_api, refs, pool, embedding, env):
            assert target_api is target and refs is ref
            model = draft_fixture(api, refs, pool, embedding, env, stack)
            run_drafts = model.run_drafts

            def observed(metadata, decode_input, caches):
                output = run_drafts(metadata, decode_input, caches)
                driver = decode_input.driver
                if driver is not None:
                    driver_results.append({
                        "final": driver.golden_tokens.tolist(),
                        "offsets": driver.last_valid_offset.tolist(),
                        "stopped": driver.emitted_stop_token.tolist(),
                        "drafts": output.token_ids.tolist(),
                        "write_slots": driver.sampling.mtp_info_write_slots.tolist(),
                    })
                return output

            stack.enter_context(patch.object(model, "run_drafts", observed))
            return model

        stack.enter_context(patch.multiple(sampling_rounds, dflash_module=construct, NS=Cache))
        rounds = sampling_rounds.scenario(target, ref, graph=target_graph, rank=rank, world=world,
                                          second_round_golden=second_round_golden)
    if rank == 0:
        assert len(rounds) == len(driver_results)
        for record, observed in zip(rounds, driver_results, strict=True):
            for name in ("final", "offsets", "stopped", "drafts"):
                assert observed[name] == record[name], (name, observed, record)
            record.update(observed)
    else:
        assert not driver_results
    return rounds


def direct_fixture(api, stack, *, cap=5, force=0, markov=False, confidence=True):
    stack.enter_context(torch.inference_mode())
    stack.enter_context(api._cpu_storage())
    ref = stack.enter_context(numerics.patches(api._target))
    env = {"torch":torch, "bf16_gemm_nt":lambda x,w,out:out.copy_(x.float() @ w.float().T)}
    sampling_rounds.definitions(api._sealed_root, sampling_rounds.UTIL, ["get_logits"], env)
    sampling_rounds.definitions(api._sealed_root, sampling_rounds.STORE, ["store_mtp_info_ref"], env)
    sampling_rounds.definitions(api._sealed_root, COPY, ["_mtp_sampling_tensors","_mtp_decode_tensors","copy_dflash_decode_input_ref"], env)
    env["PG"] = SimpleNamespace(context_parallel_group=lambda:SimpleNamespace(size=lambda:1))
    sampling_rounds.definitions(api._sealed_root, sampling_rounds.COMM, ["cp_broadcast_multi_tensor"], env)
    pool_mod = sys.modules[api.MTPInfoPool.__module__]
    stack.enter_context(patch.multiple(pool_mod, MappedHostMemoryTensor=lambda x:x,
                                       store_mtp_info=sampling_rounds.store_wrapper(env["store_mtp_info_ref"])))
    pool = api.MTPInfoPool(cap, STEPS, VOCAB, force, confidence)
    pool.logprobs[STEPS:].fill_(-91)
    if pool.logprobs_index is not None:
        pool.logprobs_index[STEPS:].fill_(-19)
    model = draft_fixture(api, ref, pool, torch.eye(VOCAB,dtype=torch.bfloat16), env, stack)
    model.max_num_seqs = cap
    model.force_topk, model.logprobs_dim = force, force or VOCAB
    model.enable_markov, model.enable_confidence = markov, confidence
    if markov:
        model.markov_w1 = nn.Embedding.from_pretrained(torch.eye(VOCAB))
        model.markov_w2 = MarkovProjection()
    return model, sampling_rounds, ref, env


class Metadata:
    def __init__(self):
        self.seen = []

    def build_dflash_input(self, first, offset, block_size, window, *, swa_block_size):
        assert block_size == STEPS and window == 4 and swa_block_size == 16
        self.seen.append((first.tolist(), offset.tolist()))
        return self


def decode(api, gold, slots, offset, stop, *, start=0):
    n = len(gold)
    si = api._sampling_inputs
    t = lambda xs: torch.tensor(xs, dtype=torch.int32)
    kernel = si.SamplingKernelInputs(
        logits=si.LogitsTransformInputs(temperatures=torch.ones(n), top_ps=torch.ones(n), top_ks=t([1]*n)),
        seq_seeds=torch.arange(973, 973+n).to(torch.uint64), sample_positions=torch.arange(start,start+n,dtype=torch.int32))
    driver = si.MTPDriverInput(t(offset), t(gold), si.MTPSamplingInput(kernel_inputs=kernel, mtp_info_write_slots=t(slots)),
                               None if stop is None else torch.tensor(stop,dtype=torch.bool))
    return si.MTPDecodeInput(t([2*i for i in range(n)]), driver)


def graph_rounds(api):
    with ExitStack() as stack:
        model, _, ref, env = direct_fixture(api, stack)
        active = stack.enter_context(sampling_rounds.stream_and_capture())
        gm = api._dflash_graph
        stack.enter_context(patch.object(gm.envs,"DEEPINFER_DFLASH_CUDAGRAPH_BATCH_SIZE_INTERVAL",4,create=True))
        stack.enter_context(patch.object(gm,"copy_dflash_decode_input",env["copy_dflash_decode_input_ref"]))
        runner = gm.DFlashCudaGraphRunner(5,do_sample=True)
        model.decode_graph_runner = runner
        base = model.run_drafts
        def track(meta, inputs, caches):
            if active:
                active[0].call = lambda:base(meta, inputs, caches)
            return base(meta, inputs, caches)
        stack.enter_context(patch.object(model,"run_drafts",track))
        meta, caches = Metadata(), Cache(swa_block_size_kvstore=16)
        runner.capture(model,caches,meta,(0,0),sampling_rounds.CPUStream())
        assert runner.batch_sizes == [1,2,4,5]
        assert all(g.graph.call for g in runner.graphs.values())
        assert [g.decode_input.req_cnt for g in runner.graphs.values()] == [5,4,2,1]
        pointers = {g.decode_input.first_token_positions.data_ptr() for g in runner.graphs.values()}
        assert len(pointers) == 1
        for g in runner.graphs.values():
            assert g.output.token_ids.data_ptr() == model.output_gpu.token_ids.data_ptr()
            assert g.decode_input.driver.golden_tokens.data_ptr() == runner.graphs[5].decode_input.driver.golden_tokens.data_ptr()
        token = model.mtp_info_pool.token_ids.clone().view(-1,STEPS)
        pad = (model.mtp_info_pool.logprobs[:STEPS].clone(), model.mtp_info_pool.confidence[:STEPS].clone())
        records = []
        for gold, slots, offset, stop in [([2,5,7],[1,0,3],[0,2,1],[True,False,False]),
                                         ([11],[4],[2],None),
                                         ([12,3,1],[2,4,0],[1,0,2],None)]:
            inp = decode(api,gold,slots,offset,stop)
            out = model.decode_forward(meta,caches,inp)
            n = len(gold)
            size,data = runner.select(n)
            expected = [[(g+1)%VOCAB,(g+3)%VOCAB] for g in gold]
            assert out.token_ids.shape == (n,STEPS) and out.token_ids.tolist() == expected
            assert out.token_ids.data_ptr() == model.output_gpu.token_ids.data_ptr()
            assert model.output_cpu.narrow(n).token_ids.tolist() == expected
            expected_conf = [[0.,0.] if flag else [.75,.5] for flag in (stop or [False]*n)]
            assert out.confidence_rates.tolist() == expected_conf
            assert model.output_cpu.narrow(n).confidence_rates.tolist() == expected_conf
            for slot,drafts in zip(slots,expected,strict=True):
                if slot:
                    token[slot] = torch.tensor(drafts)
                    assert model.mtp_info_pool.confidence[slot*STEPS:(slot+1)*STEPS].tolist() == [.75,.5]
            assert torch.equal(token,model.mtp_info_pool.token_ids.view(-1,STEPS))
            assert torch.equal(pad[0],model.mtp_info_pool.logprobs[:STEPS])
            assert torch.equal(pad[1],model.mtp_info_pool.confidence[:STEPS])
            padding = size-n
            assert meta.seen[-1] == (inp.first_token_positions.tolist()+[-1]*padding, offset+[0]*padding)
            assert model.observed_gold[-1] == gold+[model.noise_token_id]*padding
            assert data.decode_input.driver.sampling.mtp_info_write_slots.tolist() == slots+[0]*padding
            assert data.decode_input.driver.emitted_stop_token.tolist() == (stop or [False]*n)+[False]*padding
            records.append({"reqs":n,"bucket":size,"gold_with_padding":model.observed_gold[-1],"drafts":out.token_ids.tolist(),
                            "cpu_confidence":model.output_cpu.narrow(n).confidence_rates.tolist(),"pool_tokens":model.mtp_info_pool.token_ids.view(-1,STEPS).tolist()})
        assert [r["bucket"] for r in records] == [4,1,4]
        assert runner.graphs[4].graph.replays == 2 and runner.graphs[1].graph.replays == 1
        try:
            model.decode_forward(meta,caches,decode(api,[3]*6,[0]*6,[0]*6,None))
        except ValueError as exc:
            message = str(exc)
            assert "maximum captured batch size is 5" in message
        else:
            raise AssertionError("oversize DFlash graph selected")
        retry = model.decode_forward(meta,caches,decode(api,[5],[0],[0],None)).token_ids.tolist()[0]
        assert retry == [6,8]
        old = runner.graphs[4]
        runner.destroy()
        assert runner.graphs is runner.decode_input_padding is old.graph is old.output is old.decode_input is None
        return {"rounds":records,"oversize_then_valid":message,"after_retry":retry,"shared_storage_and_destroy":True}


def sample_paths(api):
    results = {}
    for force,markov,confidence in [(3,True,True),(0,True,False),(3,False,False)]:
        with ExitStack() as stack:
            model, _, ref, env = direct_fixture(api,stack,force=force,markov=markov,confidence=confidence)
            meta, caches = Metadata(), Cache(swa_block_size_kvstore=16)
            # A follower must reject single-rank execution before allocating driver outputs.
            follower = api._sampling_inputs.MTPDecodeInput(torch.tensor([1],dtype=torch.int32),None)
            try:
                model.decode_forward(meta,caches,follower)
            except AssertionError as exc:
                assert str(exc) == "DFlash MTP follower ranks require context parallelism"
            else:
                raise AssertionError("single-rank follower entered decode")
            assert model.output_gpu is model.output_cpu is None
            inp = decode(api,[3,9,11],[3,1,0],[2,0,1],[True,False,False],start=181)
            model.allocate_decode_buffers()
            saved = (model.output_gpu.token_ids.data_ptr(),model.output_cpu.token_ids.data_ptr())
            model.allocate_decode_buffers()
            assert saved == (model.output_gpu.token_ids.data_ptr(),model.output_cpu.token_ids.data_ptr())
            model.output_gpu.token_ids.fill_(-7)
            model.output_cpu.token_ids.fill_(-8)
            pool = model.mtp_info_pool
            snapshots = {name:buf.clone() for name,buf in pool.named_buffers()}
            steps = []
            def fused(logits,kernel,**kwargs):
                step = kwargs["sample_position_delta"]
                steps.append(step)
                assert kernel.sample_positions.tolist() == [181,182,183]
                assert kwargs["sample_position_offsets"] is inp.driver.last_valid_offset
                assert kwargs["candidate_token_ids_out"].data_ptr() == model.output_gpu.token_ids[:,step-1].data_ptr()
                assert (kwargs["token_index"] is None) == (force == 0)
                if steps == [1,2]:
                    raise RuntimeError("第二步采样测试中断")
                return ref.fused_sample(logits,kernel,**kwargs)
            stack.enter_context(patch.object(api,"fused_sample",fused))
            try:
                model.decode_forward(meta,caches,inp)
            except RuntimeError as exc:
                assert str(exc)=="第二步采样测试中断"
            else:
                raise AssertionError("sampling interruption lost")
            assert all(torch.equal(snapshots[k],v) for k,v in pool.named_buffers())
            assert (model.output_cpu.token_ids==-8).all()
            first = [5,11,13] if markov else [4,10,12]
            assert model.output_gpu.token_ids[:3,0].tolist()==first and (model.output_gpu.token_ids[:3,1]==-7).all()
            out = model.decode_forward(meta,caches,inp)
            assert steps == [1,2,1,2]
            assert out.token_ids.data_ptr() == saved[0] and model.output_cpu.token_ids.data_ptr() == saved[1]
            expected = [[(g+2)%VOCAB,(g+4)%VOCAB] if markov else [(g+1)%VOCAB,(g+3)%VOCAB] for g in (3,9,11)]
            assert out.token_ids.tolist()==expected and model.output_cpu.narrow(3).token_ids.tolist()==expected
            assert (model.output_gpu.token_ids[3:]==-7).all() and (model.output_cpu.token_ids[3:]==-8).all()
            predicted = model.allocate_output(len(expected))
            host = predicted.allocate_cpu_buffers()
            h = model.forward_drafts(inp.driver.golden_tokens,meta,caches)
            with patch.object(api,"fused_sample",ref.fused_sample):
                again = model.sample_drafts(h,inp.driver,out=predicted,host_out=host)
            assert again is predicted and host.token_ids.tolist()==predicted.token_ids.tolist()==expected
            if confidence:
                assert host.confidence_rates.tolist() == [[0.,0.],[.75,.5],[.75,.5]]
            else:
                assert host.confidence_rates is None and pool.confidence is None
            for row,slot in enumerate((3,1)):
                sl = slice(slot*STEPS,(slot+1)*STEPS)
                assert pool.token_ids[sl].tolist()==expected[row]
                logps=pool.logprobs[sl]
                winners=logps.argmax(-1,keepdim=True)
                if force:
                    winners=pool.logprobs_index[sl].gather(-1,winners.long())
                assert winners.flatten().tolist()==expected[row]
                assert (logps.max(-1).values==0).all() and torch.isneginf(logps).sum()==STEPS*(logps.shape[1]-1)
                if confidence:
                    assert pool.confidence[sl].tolist()==[.75,.5]
            assert all(torch.equal(snapshots[k][:STEPS],v[:STEPS]) for k,v in pool.named_buffers())
            results[f"top{force}-markov{int(markov)}-confidence{int(confidence)}"] = {
                "drafts":out.token_ids.tolist(),"steps_for_failure_and_retry":steps,
                "confidence":None if not confidence else host.confidence_rates.tolist(),
                "pool_width":pool.logprobs.shape[-1],"stable_outputs":True,"partial_step_and_retry":True}
    return results


def run(api):
    eager = handoff(api)
    graph = handoff(api, target_graph=True)
    assert [{k: v for k, v in row.items() if k != "bucket"} for row in graph] == [
        {k: v for k, v in row.items() if k != "bucket"} for row in eager]
    changed = handoff(api, second_round_golden=11)
    assert changed[0] == eager[0]
    assert changed[1]["final"] == [11, 2] and changed[1]["offsets"] == [0, 0]
    assert eager[1]["next_pool"][2] == [7, 9] and changed[1]["next_pool"][2] == [12, 14]
    assert eager[2]["final"] == [9, 8] and changed[2]["final"] == [9, 7]
    return {"sampler_eager": eager, "target_graph_buckets": [r["bucket"] for r in graph],
            "changed_second_golden": changed, "dflash_graph": graph_rounds(api), "sample_paths": sample_paths(api)}


def worker(project, original, target_project, rank, store):
    torch.set_num_threads(1)
    dist = torch.distributed
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=store.as_uri(), timeout=timedelta(seconds=90))
    try:
        assert dist.get_backend() == "gloo" and dist.get_world_size() == 2 and dist.get_rank() == rank
        with loader.loaded(project, original, target_project=target_project) as api:
            pairs = ((api, project / loader.REL / "dflash.py"), (api._target, target_project / loader.TARGET / "target_sampling.py"))
            bridges = {}
            calls = {"dflash": set(), "target_sampling": set()}
            for module, path in pairs:
                assert Path(module.__file__).resolve() == path
                driver = path.parent / ("_" + path.stem + "_driver.dao")
                host_name = "_" + path.stem + "_runtime"
                runtime = sys.modules.get(module.__package__ + "." + host_name)
                if driver.is_file():
                    assert runtime is not None and runtime.invoke is module._dao_invoke
                    assert Path(runtime.__file__).resolve() == path.with_name(host_name + ".py")
                    assert runtime._host._DRIVER.resolve() == driver
                    assert Path(runtime._host.__file__).resolve() == (project if module is api else target_project) / loader.SHARED
                    bridges[runtime.invoke.__code__] = (module.__dict__, calls[path.stem])
                else:
                    assert runtime is None

            def profile(frame, event, arg):
                if event == "call" and frame.f_code in bridges:
                    namespace, names = bridges[frame.f_code]
                    if frame.f_locals.get("namespace") is namespace:
                        names.add(frame.f_locals["name"])

            prior = sys.getprofile()
            try:
                sys.setprofile(profile)
                rows = handoff(api, rank=rank, world=2)
            finally:
                sys.setprofile(prior)
            expected = {"dflash": {"DFlash.decode_forward","DFlash.run_drafts","DFlash.forward_drafts"},
                        "target_sampling": {"TargetSampling.forward","TargetSampling._decode"}}
            driver_only = {"dflash": "DFlash.sample_drafts", "target_sampling": "TargetSampling.sample"}
            for module, path in pairs:
                if hasattr(module, "_dao_invoke"):
                    assert expected[path.stem] <= calls[path.stem] and (driver_only[path.stem] in calls[path.stem]) == (rank == 0)
            return rows
    finally:
        dist.destroy_process_group()


def run_gloo(project, original, *, target_project=None):
    if not torch.distributed.is_available() or not torch.distributed.is_gloo_available():
        raise RuntimeError("CPU PyTorch with Gloo is required")
    project, original = Path(project).resolve(), Path(original).resolve()
    target_project = Path(target_project or project).resolve()
    env = dict(os.environ)
    if not env.get("GLOO_SOCKET_IFNAME"):
        for _, name in socket.if_nameindex():
            if name in ("lo", "lo0"):
                env["GLOO_SOCKET_IFNAME"] = name
                break
    with tempfile.TemporaryDirectory(prefix="deepinfer-dflash-gloo-") as scratch:
        work = Path(scratch).resolve()
        processes = []
        try:
            for rank in (0, 1):
                command = [sys.executable, "-I", "-B", str(Path(__file__).resolve()),
                           "--project", str(project), "--original", str(original), "--target-project", str(target_project), "--rank", str(rank),
                           "--store", str(work / "store"), "--report", str(work / f"{rank}.json")]
                with (work / f"{rank}.log").open("wb") as log:
                    child = subprocess.Popen(command, cwd=work, stdout=log, stderr=subprocess.STDOUT,
                                             env={**env, "DEEPINFER_TEST_ATTENTION_RANK": str(rank)})
                processes.append(child)
            for rank, proc in enumerate(processes):
                if proc.wait(timeout=120):
                    logs = "\n".join((work / f"{r}.log").read_text(errors="replace") for r in (0, 1))
                    raise RuntimeError(f"DFlash Gloo rank {rank} exited with {proc.returncode}\n{logs}")
            ranks = [json.loads((work / f"{rank}.json").read_bytes()) for rank in (0, 1)]
        finally:
            for proc in processes:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
    sampling_rounds.verify_exchange(ranks)
    return {"world_size": 2, "collective": "Gloo _broadcast_coalesced", "ranks": ranks}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--target-project", type=Path)
    parser.add_argument("--rank", type=int, choices=(0, 1), help=argparse.SUPPRESS)
    parser.add_argument("--store", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    project, original = args.project.resolve(), args.original.resolve()
    if args.rank is None:
        result = run_gloo(project, original, target_project=args.target_project)
    else:
        result = worker(project, original, (args.target_project or project).resolve(), args.rank, args.store.resolve())
    args.report.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
