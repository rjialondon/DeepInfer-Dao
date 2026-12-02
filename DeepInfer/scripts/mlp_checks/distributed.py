"""Exercise decoder-to-expert routing and DeepEP reference transfers with two CPU Gloo ranks."""
import argparse
import ast
from contextlib import ExitStack, nullcontext
from datetime import timedelta
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist


# Workers start with -I, outside the checkout and the relocated wheel.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlp_checks.loader import PACKAGE, loaded
from mlp_checks.numerics import Fixture

EP_REFERENCE = "vendor/DeepEP/deep_ep/utils/refs.py"


def signature(x):
    raw = x.detach().cpu().contiguous().view(torch.uint8).flatten().numpy().tobytes()
    return {"shape": list(x.shape), "dtype": str(x.dtype), "sha256": hashlib.sha256(raw).hexdigest()}


@lru_cache(maxsize=2)
def ep_reference(path):
    text = path.read_text()
    defs = [obj for obj in ast.parse(text).body if isinstance(obj, ast.FunctionDef)
            and obj.name in {"dispatch", "ordered_accumulate", "combine"}]
    assert len(defs) == 3
    namespace = {"torch": torch, "dist": dist}
    math_path = path.with_name("math.py")
    math_source = math_path.read_text()
    ceil_div = next(f for f in ast.parse(math_source).body if isinstance(f, ast.FunctionDef) and f.name=="ceil_div")
    exec(compile(ast.get_source_segment(math_source, ceil_div), str(math_path), "exec"), namespace)
    for definition in defs:
        code = "from __future__ import annotations\n" + ast.get_source_segment(text, definition)
        exec(compile(code, str(path), "exec"), namespace)
    return SimpleNamespace(**{d.name: namespace[d.name] for d in defs})


def row_digests(value):
    if not isinstance(value, tuple):
        return [signature(row)["sha256"] for row in value]
    return [[signature(row)["sha256"], signature(scale)["sha256"]]
            for row, scale in zip(*value, strict=True)]


def packed_samples(pair):
    values, scales = pair
    return [{"fp8_head8": row.contiguous().view(torch.uint8)[:8].tolist(),
             "scale_bytes": sf.contiguous().view(torch.uint8).flatten().tolist()}
            for row, sf in zip(values, scales, strict=True)]


class Deferred:
    def __init__(self, name, callback, events):
        self.name, self.callback, self.events = name, callback, events

    def current_stream_wait(self):
        assert self.callback is not None
        callback, self.callback = self.callback, None
        self.events.append("wait-" + self.name)
        return callback()


class Exchange:
    """Use sealed DeepEP reference dispatch, expand by expert, then return contributions by Gloo."""
    def __init__(self, api, rank):
        self.ref = ep_reference(api._reference_root / EP_REFERENCE)
        self.rank = rank
        self.world = dist.get_world_size()
        self.events = []
        self.observations = {}
        self.before_combine = object()

    def capture(self):
        self.events.append("capture")
        return self.before_combine

    def dispatch(self, **kw):
        x, idx, weights = (kw[key] for key in ("x", "topk_idx", "topk_weights"))
        packed = isinstance(x, tuple)
        if packed:
            assert x[0].dtype == torch.float8_e4m3fn and x[1].dtype == torch.int32
        else:
            assert x.dtype == torch.bfloat16
        assert kw["do_expand"] and kw["defer_epilogue"]
        assert kw["async_with_compute_stream"] and kw["previous_event"] is None
        assert not kw["allocate_on_comm_stream"] and not kw["do_handle_copy"]
        bound = kw["num_max_tokens_per_rank"]
        total, stride = kw["num_experts"], kw["expert_alignment"]
        assert len(idx) <= bound and stride > 0
        self.events.append("dispatch")
        self.observations.update(topk=idx.tolist(), input_rows=row_digests(x),
                                 packed_activations=packed,
                                 token_bound=bound, cpu_sync=kw["do_cpu_sync"])
        if packed:
            self.observations["sent_packed_bytes"] = packed_samples(x)
        def receive():
            # Use a bit view for FP8 only while indexing and transporting on CPU.
            wire = (x[0].view(torch.uint8), x[1]) if packed else x
            recv, local_idx, local_weights, src_ids, peers = self.ref.dispatch(wire, idx, weights, bound, total)
            nlocal = total // self.world
            indices, slots, starts, psum, counts = [], [], [], [], []
            end = 0
            for expert in range(nlocal):
                start = (end + stride - 1) // stride * stride
                row, slot = (local_idx == expert).nonzero(as_tuple=True)
                starts.append(start)
                indices.append(row)
                slots.append(slot)
                counts.append(len(row))
                end = start + len(row)
                psum.append(end)
            planes = recv if packed else (recv,)
            expanded_planes = [plane.new_zeros((end, *plane.shape[1:])) for plane in planes]
            expanded_weights = weights.new_zeros(end)
            assignments = []
            for eid, (row, slot, start) in enumerate(zip(indices, slots, starts, strict=True)):
                for src, dst in zip(planes, expanded_planes, strict=True):
                    dst[start:start+len(row)] = src[row]
                expanded_weights[start:start+len(row)] = local_weights[row, slot]
                for j, global_id in enumerate(src_ids[row].tolist()):
                    assignments.append([global_id, slot[j].item(), start+j, self.rank*nlocal+eid])
            count = torch.tensor(counts, dtype=torch.int32)
            kw["cumulative_local_expert_recv_stats"].add_(count)
            decoded = (recv[0].view(torch.float8_e4m3fn), recv[1]) if packed else recv
            if packed:
                self.observations["received_packed_bytes"] = list(zip(src_ids.tolist(), packed_samples(decoded), strict=True))
            expanded = (expanded_planes[0].view(torch.float8_e4m3fn), expanded_planes[1]) if packed else expanded_planes[0]
            self.observations.update(received=list(zip(src_ids.tolist(), row_digests(decoded), strict=True)),
                                     per_peer=peers.tolist(), expanded_per_expert=counts,
                                     psum=psum, alignment=stride,
                                     assignments=[a[:2]+a[3:] for a in assignments])
            handle = SimpleNamespace(psum_num_recv_tokens_per_expert=torch.tensor(psum, dtype=torch.int32),
                                     source=assignments, idx=idx, bound=bound, total=total)
            return expanded, None, expanded_weights, handle
        return Deferred("dispatch", receive, self.events)

    def combine(self, **kw):
        assert kw["async_with_compute_stream"] and kw["allocate_on_comm_stream"] and kw["defer_epilogue"]
        assert kw["previous_event"] is self.before_combine
        self.events.append("combine")
        def collect():
            handle, x = kw["handle"], kw["x"]
            idx, bound = handle.idx, handle.bound
            # Send every real expert output back to its own (source rank, local token, gate slot).
            rows = sorted(handle.source, key=lambda a: (a[0]//bound, a[0]%bound, a[1]))
            index = torch.tensor([a[2] for a in rows], dtype=torch.int64)
            values = x.index_select(0, index).contiguous()
            tags = torch.tensor([[a[0]%bound, a[1]] for a in rows], dtype=torch.int64).reshape(-1, 2)
            sends = torch.tensor([sum(a[0]//bound == rank for a in rows) for rank in range(self.world)], dtype=torch.int64)
            recvs = torch.empty_like(sends)
            dist.all_to_all_single(recvs, sends)
            n = int(recvs.sum().item())
            ordered = x.new_empty((n, x.shape[1]))
            recv_tags = tags.new_empty((n, 2))
            for target, data in ((recv_tags, tags), (ordered, values)):
                dist.all_to_all_single(target, data, recvs.tolist(), sends.tolist())
            tokens, slots = recv_tags.unbind(1)
            expected_slots = {(i, j) for i, row in enumerate(idx.tolist()) for j, e in enumerate(row) if e >= 0}
            assert len(expected_slots) == len(tokens) and expected_slots == set(zip(tokens.tolist(), slots.tolist()))
            out = x.new_zeros((*idx.shape, x.shape[1]))
            out[tokens, slots] = ordered
            y = self.ref.combine(out, idx, 1, self.world, handle.total, kw["bias"], False, False)
            self.observations.update(returned_by_peer=recvs.tolist(), bias_present=kw["bias"] is not None,
                                     contributions=signature(out), combined=signature(y))
            return y, None
        return Deferred("combine", collect, self.events)


def decoder_entry(api, model, meta, bf16, draft=False, hidden=None):
    dec = api._fixture_decoder_layer
    assert dec.DeepseekMoE is api.DeepseekMoE and isinstance(model, dec.DeepseekMoE)
    cls = dec.DFlashDecoderLayer if draft else dec.DeepseekDecoderLayer
    layer = cls.__new__(cls)
    torch.nn.Module.__init__(layer)
    layer.layer_idx = model.layer_idx
    layer.num_mlp_layers, layer.num_prefill_mlp_layers = 3, 2
    layer.yoco_captures_shared_hidden = False
    layer.engram = layer.dflash_input_index = None
    layer.mlp = model
    observed = []
    def norm(x, residual, *extra):
        return x, x, x if residual is None else residual
    class Attention(torch.nn.Module):
        def forward(self, hidden_states, hidden_states_bf16, **kw):
            y = hidden_states.move()
            assert hidden_states_bf16.move() is y
            return y

        def forward_drafts(self, draft_hiddens, **kw):
            return draft_hiddens
    def timer(name, **kw):
        observed.append([name, kw.get("scale"), kw.get("enabled")])
        return nullcontext()
    prepared = bf16 if hidden is None else hidden
    layer.self_attn = Attention()
    layer.attn_norm_forward = norm
    layer.ffn_norm_forward = lambda x, residual: (prepared, x, residual)
    timer_object = SimpleNamespace(record=timer)
    calls = []
    h = model.register_forward_pre_hook(lambda _, args: calls.append((args[0] is prepared, args[1] is bf16, args[2] is meta)))
    try:
        with patch.object(dec, "cuda_timer", timer_object), patch.object(dec, "cuda_graph_timer", timer_object), \
                patch.object(dec, "get_enable_timer_layer", lambda i: (i, i, [i])):
            if draft:
                out, residual = layer.forward_drafts(bf16, None, meta, None)
            else:
                start = dec.Movable(bf16)
                out, residual = layer(start, None, meta, None)
                assert not start
    finally:
        h.remove()
    assert residual is bf16 and calls == [(True, True, True)]
    return out, observed


def scenario(api, *, rank=0, world=1, prompt=False, shared=True, draft=False, inactive=False, fmt="bf16"):
    fixture = Fixture(api, rank=rank, size=world, shared=shared, fmt=fmt)
    with fixture.patches(), torch.no_grad():
        model = fixture.layer()
        _, bf16, meta = fixture.inputs(prompt=prompt)
        if rank:
            # Peer traffic has distinguishable bytes even for equal source token positions.
            bf16 = (-bf16.roll(1, dims=0)).contiguous()
        if fmt == "fp4":
            # Distinct scales expose wrong scale-plane order even if FP8 bytes travel intact.
            factors = torch.tensor([.25, .5, 1., 2.])
            group = (torch.arange(len(bf16))[:,None] + torch.arange(4)[None,:] + 2*rank) % 4
            bf16 = (bf16 * factors[group].repeat_interleave(32, 1)).bfloat16()
        if inactive and rank == 1:
            meta.valid_token_mask.zero_()
        if world > 1:
            exchange = Exchange(api, rank)
            model.ep_buffer = exchange
        expected, physical, weights = fixture.expected(bf16, meta)
        out, timers = decoder_entry(api, model, meta, bf16, draft=draft, hidden=fixture.pack_act(bf16) if fmt!="bf16" else bf16)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        assert torch.isfinite(out).all() and torch.equal(fixture.gate_result[0], physical)
        torch.testing.assert_close(fixture.gate_result[1], weights, atol=1e-7, rtol=1e-7)
        record = {"output": signature(out), "row0": out[0, :8].float().tolist(), "expected": signature(expected),
                  "source": signature(bf16), "timers": timers, "finish": list(fixture.finish)}
        if world > 1:
            assert exchange.events == ["dispatch", "wait-dispatch", "capture", "combine", "wait-combine"]
            record["ep"] = exchange.observations
            record["events"] = exchange.events
        return record


def run(api):
    cases = {label: scenario(api, **options) for label, options in (
        ("main-prefill", {"prompt": True}), ("main-decode", {}), ("draft-decode", {"draft": True}),
        ("main-decode-no-shared", {"shared": False}))}
    assert cases["main-decode"]["output"] != cases["main-decode-no-shared"]["output"]
    assert cases["main-decode"]["output"] == cases["draft-decode"]["output"]
    return cases


def worker(project, impl_dir, original, rank, store):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=store.as_uri(),
                            timeout=timedelta(seconds=60))
    try:
        assert dist.get_world_size() == 2 and dist.get_rank() == rank and dist.get_backend() == "gloo"
        with loaded(project, impl_dir, original) as api:
            assert Path(api.__file__).resolve() == impl_dir / "mlp.py"
            runtime = sys.modules.get(PACKAGE + "._mlp_runtime")
            if (impl_dir / "_mlp_driver.dao").is_file():
                assert Path(runtime.__file__).resolve() == impl_dir / "_mlp_runtime.py"
                assert Path(runtime._host.__file__).resolve() == impl_dir / "_attn_runtime.py"
            else:
                assert runtime is None
            calls = set()
            def profile(frame, event, arg):
                if event == "call" and runtime is not None and frame.f_code is runtime.invoke.__code__:
                    calls.add(frame.f_locals["name"])

            prior = sys.getprofile()
            try:
                sys.setprofile(profile)
                observations = {name: scenario(api, rank=rank, world=2, **opts) for name, opts in (
                    ("main-prefill", {"prompt": True}), ("draft-decode", {"draft": True}),
                    ("one-rank-masked", {"inactive": True, "shared": False}),
                    ("fp8-activation-fp4-weight", {"fmt": "fp4"}))}
            finally:
                sys.setprofile(prior)
            if runtime is not None:
                needed = {f"DeepseekMoE.{op}" for op in ("forward", "gate_forward", "dispatch",
                                                         "routed_experts_forward", "combine")}
                assert needed <= calls, f"Missing rank {rank} expert calls: {needed - calls}"
            return observations
    finally:
        dist.destroy_process_group()


def verify_transfers(ranks):
    for name in ranks[0]:
        seen_cross = set()
        for dest, rank in enumerate(ranks):
            row = rank[name]["ep"]
            bound = row["token_bound"]
            expected_assignments = []
            for src, sender in enumerate(ranks):
                state = sender[name]["ep"]
                for token, ids in enumerate(state["topk"]):
                    for slot, eid in enumerate(ids):
                        if eid >= 0 and eid//2 == dest:
                            expected_assignments.append([src*bound+token, slot, eid])
            assert sorted(row["assignments"]) == sorted(expected_assignments)
            assert len(row["received"]) == len({a[0] for a in expected_assignments})
            for key, digest in row["received"]:
                src, token = divmod(key, bound)
                assert digest == ranks[src][name]["ep"]["input_rows"][token]
                if src != dest:
                    seen_cross.add((src, dest))
            if row["packed_activations"]:
                assert len(row["received_packed_bytes"]) == len(row["received"])
                for key, bits in row["received_packed_bytes"]:
                    src, token = divmod(key, bound)
                    assert bits == ranks[src][name]["ep"]["sent_packed_bytes"][token]
                    assert len(bits["fp8_head8"]) == 8 and len(bits["scale_bytes"]) == 4 and len(set(bits["scale_bytes"])) >= 3
            assert row["returned_by_peer"] == [
                sum(eid >= 0 and eid//2 == owner for ids in row["topk"] for eid in ids) for owner in (0, 1)]
        if name == "one-rank-masked":
            assert seen_cross == {(0, 1)}
            assert ranks[1][name]["ep"]["returned_by_peer"] == [0, 0]
        else:
            assert seen_cross == {(0, 1), (1, 0)}
            assert ranks[0][name]["output"] != ranks[1][name]["output"]


def run_gloo(project, impl_dir, original):
    if not dist.is_available() or not dist.is_gloo_available():
        raise RuntimeError("CPU PyTorch with Gloo is required")
    project, impl_dir, original = (Path(p).resolve() for p in (project, impl_dir, original))
    env = dict(os.environ)
    if not env.get("GLOO_SOCKET_IFNAME"):
        for _, name in socket.if_nameindex():
            if name in ("lo", "lo0"):
                env["GLOO_SOCKET_IFNAME"] = name
                break
    with tempfile.TemporaryDirectory(prefix="deepinfer-mlp-gloo-") as name:
        work = Path(name).resolve()
        children = []
        try:
            for rank in (0, 1):
                cmd = [sys.executable, "-I", "-B", str(Path(__file__).resolve()),
                       "--project", str(project), "--implementation-dir", str(impl_dir),
                       "--original", str(original), "--rank", str(rank), "--store", str(work/"store"),
                       "--report", str(work/f"{rank}.json")]
                with (work/f"{rank}.log").open("wb") as log:
                    child = subprocess.Popen(cmd, cwd=work, stdout=log, stderr=subprocess.STDOUT,
                                             env={**env, "DEEPINFER_TEST_ATTENTION_RANK": str(rank)})
                children.append(child)
            for rank, child in enumerate(children):
                if child.wait(timeout=120):
                    logs = "\n".join((work/f"{i}.log").read_text(errors="replace") for i in (0, 1))
                    raise RuntimeError(f"Expert Gloo rank {rank} exited with {child.returncode}\n{logs}")
            ranks = [json.loads((work/f"{rank}.json").read_bytes()) for rank in (0, 1)]
        finally:
            for child in children:
                if child.poll() is None:
                    child.kill()
                child.wait()
    verify_transfers(ranks)
    return {"backend": "gloo", "world_size": 2, "ranks": ranks}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--implementation-dir", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--rank", type=int, choices=(0, 1), help=argparse.SUPPRESS)
    parser.add_argument("--store", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    roots = [p.resolve() for p in (args.project, args.implementation_dir, args.original)]
    if args.rank is None:
        report = run_gloo(*roots)
    else:
        report = worker(*roots, args.rank, args.store.resolve())
    args.report.write_text(json.dumps(report, indent=2) + "\n")
