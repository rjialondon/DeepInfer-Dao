"""Run frozen CPU and Gloo policy cases against one import tree. Compare two JSON outputs."""

import argparse
from datetime import timedelta
import hashlib
import importlib
import json
from pathlib import Path
import sys
import tempfile
import types
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


EP = "deepinfer.model_executor.eplb"
TILE = "deepinfer.model_executor.layers.tilelang_ops"


def load_policy(tree):
    """Import the actual policy and CPU leaves without running unrelated accelerator package initializers."""
    tree = Path(tree).resolve()
    for name in ("deepinfer", "deepinfer.model_executor", "deepinfer.model_executor.layers", TILE, EP):
        module = types.ModuleType(name)
        module.__path__ = [str(tree.joinpath(*name.split(".")))]
        sys.modules[name] = module
    # The leaf module imports the platform-specific GPU ops registry. Its CPU branches use pure Torch.
    sys.modules[TILE + ".ops"] = types.ModuleType(TILE + ".ops")
    return importlib.import_module(EP + ".policy")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def snapshot(tensor):
    flat = tensor.detach().cpu().contiguous().reshape(-1)
    result = {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "device": str(tensor.device),
        "stride": list(tensor.stride()),
        "offset": tensor.storage_offset(),
        "sha256": digest(bytes(flat.view(torch.uint8).tolist())),
    }
    if tensor.numel() <= 24:
        result["values"] = tensor.tolist()
    return result


def storage_groups(tensors):
    groups = []
    result = []
    for t in tensors:
        storage = t.untyped_storage()
        if storage not in groups:
            groups.append(storage)
        result.append(groups.index(storage))
    return result


def run_upstream_tests(tree):
    class Outcomes:
        def __init__(self):
            self.results = {}

        def pytest_runtest_logreport(self, report):
            if report.when == "call" or (report.when == "setup" and report.skipped):
                self.results[report.nodeid.split("::", 1)[1]] = report.outcome

    outcomes = Outcomes()
    suite = Path(tree).resolve() / "tests/models/test_eplb_policy.py"
    status = pytest.main([str(suite), "--noconftest", "-p", "no:cacheprovider", "-q", "--disable-warnings"],
                         plugins=[outcomes])
    if status or not outcomes.results:
        raise AssertionError((status, outcomes.results))
    return outcomes.results


def schedule_case(policy, tokens, physical, capacity, damage=None):
    """Observe the original two CPU kernel calls, retaining the exact tensors returned by replication."""
    replica, greedy = policy.eplb_replicate, policy.eplb_batch_greedy
    calls = []
    replica_results = []
    state = {"input": snapshot(tokens), "physical": physical, "capacity": capacity, "calls": calls}

    def watch_replica(history, n):
        calls.append("replicate")
        out = replica(history, n)
        forward, inverse, counts = out
        if damage == "invalid_index":
            inverse[0, 0, 0] = n
        elif damage == "noncontiguous_inverse":
            inverse = inverse.transpose(-1, -2).contiguous().transpose(-1, -2)
            out = (forward, inverse, counts)
        state["replica_before"] = [snapshot(t) for t in out]
        replica_results.extend(out)
        return out

    def watch_greedy(vectors, physical_order, expert_order, c):
        calls.append("greedy")
        state["greedy_input"] = [snapshot(t) for t in (vectors, physical_order, expert_order)]
        state["history_shares_vectors"] = tokens.untyped_storage() == vectors.untyped_storage()
        return greedy(vectors, physical_order, expert_order, c)

    with patch.object(policy, "eplb_replicate", watch_replica), patch.object(policy, "eplb_batch_greedy", watch_greedy):
        try:
            result = policy.schedule_experts(tokens, physical, capacity)
        except (ValueError, RuntimeError, AssertionError, IndexError) as exc:
            state["error"] = [type(exc).__name__, str(exc)]
        else:
            state["output"] = [snapshot(t) for t in result]
            state["same_object_as_replica"] = [a is b for a, b in zip(result, replica_results, strict=True)]
            state["storage_groups"] = storage_groups([*replica_results, *result])
    state["replica_after"] = [snapshot(t) for t in replica_results]
    assert snapshot(tokens) == state["input"]
    return state


def local_cases(policy):
    tied = torch.ones((1, 2, 4), dtype=torch.int32)
    striped = torch.arange(72, dtype=torch.float64).div(7).reshape(3, 2, 12)[:, :, 1::3]
    above_f32 = torch.tensor([2**24 + 1, 2**24 + 2, 2**24, 2**24 - 1]).reshape(1, 1, 4)
    fp16 = torch.tensor([[[1.5, 2.25, 0.125]], [[2.5, 0.75, 0.25]]], dtype=torch.float16)
    results = {}
    for label, history, physical, capacity, damage in (
        ("direct_leaf_objects", tied, 6, 1, None),
        ("zero_capacity_takes_direct_branch", tied, 6, 0, None),
        ("stable_equal_scores", tied, 6, 2, None),
        ("fractional_noncontiguous", striped, 8, 4, None),
        ("fp16_fractional", fp16, 6, 2, None),
        ("int64_fp32_rounding", above_f32, 4, 2, None),
        ("many_copies", torch.tensor([[[150, 4]], [[210, 1]]]), 8, 4, None),
        ("wrong_rank_before_replicate", tied[0], 6, 3, None),
        ("reject_before_greedy", tied, 6, 4, None),
        ("insufficient_physical_in_leaf", tied, 3, 1, None),
        ("empty_history_in_leaf", tied[:0], 4, 2, None),
        ("partial_write_before_index_error", tied, 6, 2, "invalid_index"),
        ("partial_write_before_view_error", tied, 6, 2, "noncontiguous_inverse"),
    ):
        results[label] = schedule_case(policy, history, physical, capacity, damage)

    assert results["direct_leaf_objects"]["same_object_as_replica"] == [True, True, True]
    assert results["stable_equal_scores"]["same_object_as_replica"] == [False, False, True]
    assert results["reject_before_greedy"]["calls"] == ["replicate"]
    assert results["wrong_rank_before_replicate"]["calls"] == []
    for label in ("partial_write_before_index_error", "partial_write_before_view_error"):
        case = results[label]
        assert "error" in case and case["replica_before"][1] != case["replica_after"][1]

    history = torch.tensor([[[0., 0., 0.]], [[0., 0., 0.]]])
    physical = torch.tensor([[2, 0, 1, 0, 2, 1]], dtype=torch.int32)
    counts = torch.full((1, 3), 2, dtype=torch.int64)
    result = policy._batch_greedy_indices(history, physical, counts, 3)
    assert result.tolist() == [[0, 1, 2, 3, 4, 5]]
    results["direct_greedy_shuffled_ties"] = {
        "inputs": [snapshot(t) for t in (history, physical, counts)], "capacity": 3, "output": snapshot(result)
    }
    return results


def gloo_worker(rank, tree, temp):
    torch.set_num_threads(1)
    policy = load_policy(tree)
    rendezvous = (Path(temp) / "store").as_uri()
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=60))
    group = dist.group.WORLD
    report = {}
    try:
        for n in (1, 4, 5, 0):
            physical, capacity, logical = 6, 3, 4
            # Each layer's hot expert and each step's background vary independently.
            grid = torch.arange(3 * n * logical, dtype=torch.int32).reshape(3, n, logical)
            global_history = (grid * 31 + 47).remainder(97)
            local = global_history[:, rank::2, :]
            trace = {"layers": n, "local": snapshot(local)}
            recv_ref = []
            collect = dist.all_gather_into_tensor
            expected = policy.schedule_experts(global_history, physical, capacity) if n else None

            def observe(receive, send, **kwargs):
                trace["send"] = snapshot(send)
                collect(receive, send, **kwargs)
                trace["receive"] = snapshot(receive)
                recv_ref.append(receive)

            with patch.object(dist, "all_gather_into_tensor", observe), patch.object(
                policy, "schedule_experts", wraps=policy.schedule_experts
            ) as schedule:
                try:
                    output = policy.schedule_experts_distributed(local, physical, capacity, n, group)
                except RuntimeError as exc:
                    if n:
                        raise
                    trace["error"] = [type(exc).__name__, str(exc)]
                else:
                    assert expected is not None and all(torch.equal(a, b) for a, b in zip(output, expected, strict=True))
                    trace["output"] = [snapshot(t) for t in output]
                    trace["storage_groups"] = storage_groups([*recv_ref, *output])
                trace["local_schedule_calls"] = schedule.call_count
                assert trace["local_schedule_calls"] == int(local.size(1) > 0)
            report[str(n)] = trace
    finally:
        dist.destroy_process_group()
    (Path(temp) / f"rank{rank}.json").write_text(json.dumps(report, sort_keys=True), encoding="utf-8")


def run_gloo(tree):
    with tempfile.TemporaryDirectory(prefix="policy-gloo-") as temp:
        mp.spawn(gloo_worker, args=(str(tree), temp), nprocs=2)
        return [json.loads((Path(temp) / f"rank{rank}.json").read_text()) for rank in range(2)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tree", required=True, type=Path, help="directory containing deepinfer, including unpacked wheel")
    parser.add_argument("--tests", type=Path, help="snapshot root containing tests/models/test_eplb_policy.py")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("local", "gloo", "all"), default="all")
    parser.add_argument("--expect", type=Path, help="compare with a prior source run and fail on any differing case")
    args = parser.parse_args()
    torch.set_num_threads(1)
    results = {}
    if args.mode in ("local", "all"):
        policy = load_policy(args.tree)
        results["local"] = local_cases(policy)
        results["upstream"] = run_upstream_tests(args.tests or args.tree)
    if args.mode in ("gloo", "all"):
        results["gloo"] = run_gloo(args.tree.resolve())
    args.output.write_text(json.dumps(results, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
    if args.expect:
        expected = json.loads(args.expect.read_text())
        for section in sorted(expected.keys() | results.keys()):
            if expected.get(section) == results.get(section):
                continue
            if section == "local":
                for case in expected[section]:
                    if expected[section][case] != results[section].get(case):
                        raise AssertionError(f"{section}.{case} differs; see {args.output}")
            raise AssertionError(f"{section} differs; see {args.output}")
        print(f"Matched {args.expect.name} ({digest(args.output.read_bytes())})")


if __name__ == "__main__":
    main()
