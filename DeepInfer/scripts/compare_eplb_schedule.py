"""Compare the ten frozen EPLB scheduling entries on real CPU tensors, including their embedded tests."""

import argparse
import hashlib
import importlib
import inspect
import json
from pathlib import Path
import sys
from types import ModuleType
from unittest.mock import patch

import torch


TILE = "deepinfer.model_executor.layers.tilelang_ops"
ENTRIES = ("eplb_replicate_ref", "eplb_replicate", "eplb_batch_greedy_ref", "eplb_batch_greedy",
           "_make_tokens", "_make_place_inputs", "_replicate_objective", "_place_objective",
           "test_eplb_schedule", "test_eplb_schedule_benchmark")


def load(tree):
    for name in ("deepinfer", "deepinfer.model_executor", "deepinfer.model_executor.layers", TILE):
        parent = ModuleType(name)
        parent.__path__ = [str(tree.joinpath(*name.split(".")))]
        sys.modules[name] = parent
    sys.modules[TILE + ".ops"] = ModuleType(TILE + ".ops")
    module = importlib.import_module(TILE + ".eplb_schedule")
    assert Path(module.__file__).resolve() == tree.joinpath(*TILE.split("."), "eplb_schedule.py")
    return module


def observe(x):
    if isinstance(x, torch.Tensor):
        return dict(values=x.tolist(), shape=list(x.shape), dtype=str(x.dtype), device=str(x.device),
                    stride=list(x.stride()), offset=x.storage_offset())
    if isinstance(x, (tuple, list)):
        return [observe(t) for t in x]
    return x


def same_storage(x, y):
    return x.untyped_storage() == y.untyped_storage()


def layout(mod, tokens, physical, capacity):
    original = observe(tokens)
    forward, inverse, counts = mod.eplb_replicate(tokens, physical)
    direct = mod.eplb_replicate_ref(tokens, physical)
    assert observe((forward, inverse, counts)) == observe(direct)
    for layer, mapping in enumerate(forward.tolist()):
        for logical, slots in enumerate(inverse[layer].tolist()):
            occupied = [i for i, expert in enumerate(mapping) if expert == logical]
            assert slots[:len(occupied)] == occupied
            assert slots[len(occupied):] == [-1] * (len(slots) - len(occupied))
            assert counts[layer, logical].item() == len(occupied)

    inputs = mod._make_place_inputs(tokens, physical)
    vectors, phy2log, physical_order, expert_order = inputs
    before = observe(inputs)
    indices = mod.eplb_batch_greedy(vectors, physical_order, expert_order, capacity)
    assert observe(indices) == observe(mod.eplb_batch_greedy_ref(vectors, physical_order, expert_order, capacity))
    assert sorted(indices[0].tolist()) == list(range(physical))
    replicate_score = mod._replicate_objective(tokens, counts)
    placement_score = mod._place_objective(vectors, phy2log, indices, capacity)
    assert observe(tokens) == original and observe(inputs) == before
    return dict(input=original, physical=physical, capacity=capacity, replication=observe(direct),
                place_inputs=before, indices=observe(indices), replicate_score=observe(replicate_score),
                place_score=observe(placement_score), vectors_share_history=same_storage(vectors, tokens))


def layout_cases(mod):
    hot = torch.tensor([[[80, 1, 3, 2], [0, 6, 78, 5]], [[81, 3, 2, 1], [2, 5, 83, 3]]])
    fractional = torch.arange(48, dtype=torch.float64).reshape(3, 2, 8).div(9)[:, :, 1::2]
    cases = [("hot", hot, 8, 2), ("switch_hot", hot.roll(2, -1), 8, 2),
             ("ties", torch.ones(2, 1, 4, dtype=torch.int32), 6, 2),
             ("zero", torch.zeros(2, 1, 4), 8, 4), ("no_redundancy", hot, 4, 1),
             ("one_expert", torch.tensor([[[3]], [[8]]]), 4, 2),
             ("fractional_noncontiguous", fractional, 6, 3),
             ("fp32_rounds_integer", torch.tensor([[[2**24 + 1, 2**24, 2**24 + 2, 1]]]), 6, 2)]
    results = {name: layout(mod, t, n, c) for name, t, n, c in cases}
    assert results["hot"]["replication"][0] != results["switch_hot"]["replication"][0]
    # The placement routine must preserve job order within each rank on exact score ties.
    physical = torch.tensor([[3, 1, 2, 0]], dtype=torch.int64)
    vectors = torch.zeros(1, 4, 2)
    ordered = mod.eplb_batch_greedy_ref(vectors, physical, physical, 2)
    assert torch.equal(ordered, physical)
    results["equal_jobs_shuffled"] = dict(vectors=observe(vectors), physical=observe(physical), result=observe(ordered))
    return results


def capture_error(fn, *args):
    try:
        fn(*args)
    except (RuntimeError, ZeroDivisionError, ValueError, IndexError, AssertionError, NameError) as exc:
        return [type(exc).__name__, str(exc)]
    raise AssertionError("expected failure from " + fn.__name__)


def errors(mod):
    t = torch.tensor([[[3, 2, 1, 0]]], dtype=torch.int32)
    v, phy, order, expert = mod._make_place_inputs(t, 6)
    bad = expert.clone()
    bad[0, -1] = 71
    rows = {}
    for name, op, args in (
        ("wrong_rank", mod.eplb_replicate, (t[0], 6)),
        ("empty_history", mod.eplb_replicate, (t[:0], 6)),
        ("negative_redundancy", mod.eplb_replicate, (t, 2)),
        ("zero_capacity", mod.eplb_batch_greedy, (v, order, expert, 0)),
        ("uneven_capacity", mod.eplb_batch_greedy, (v, order, expert, 4)),
        ("bad_job_index", mod.eplb_batch_greedy, (v, order, bad, 2)),
        ("unreshapeable_objective", mod._place_objective, (v, phy, order, 4)),
    ):
        before = observe(args)
        rows[name] = dict(input=before, error=capture_error(op, *args))
        assert observe(args) == before

    # Keep the real allocation objects alive across a dtype error during replication.
    allocated = []
    class CaptureTorch:
        def __getattr__(self, name):
            fn = getattr(torch, name)
            if name not in ("empty", "full", "ones"):
                return fn
            def allocate(*args, **kwargs):
                out = fn(*args, **kwargs)
                allocated.append(out)
                return out
            return allocate

    with patch.object(mod, "torch", CaptureTorch()):
        token = t.half()
        error = capture_error(mod.eplb_replicate, token, 6)
    forward, inverse, counts = allocated
    # The forward tail is uninitialized here. Read only the slots already assigned by the source.
    rows["fp16_partial_state"] = dict(error=error, history=observe(token), forward_prefix=observe(forward[:, :4]),
                                     inverse=observe(inverse), counts=observe(counts))
    return rows


class CpuFactories:
    """Map the frozen tests' explicit CUDA factories to CPU; leave Torch operations intact."""
    def __init__(self):
        self.redirected = []

    def __getattr__(self, name):
        fn = getattr(torch, name)
        if name not in ("arange", "zeros", "ones", "Generator", "randint"):
            return fn

        def call(*args, **kwargs):
            if kwargs.get("device") == "cuda":
                self.redirected.append(name)
                kwargs["device"] = "cpu"
            return fn(*args, **kwargs)
        return call


def generation(mod):
    before = torch.get_rng_state()
    results = {}
    for mode in ("zeros", "ties", "random", "other"):
        token = mod._make_tokens(2, 4, 3, 6, mode, device="cpu")
        assert torch.equal(token, mod._make_tokens(2, 4, 3, 6, mode, device="cpu"))
        results[mode] = observe(token)
    assert torch.equal(before, torch.get_rng_state())
    assert results["random"] == results["other"]
    return results


def embedded_tests(mod):
    data = {}
    for op in ("replicate", "place"):
        for mode, steps in (("random", 3), ("zeros", 4), ("ties", 18), ("random", 18)):
            shape = (2, 4, steps, 6, 2)
            factory = CpuFactories()
            with patch.object(mod, "torch", factory):
                assert mod.test_eplb_schedule(op, shape, mode) is None
            data[f"{op}/{mode}/{steps}"] = dict(shape=shape, cuda_factory_redirects=factory.redirected)
    return data


def benchmark(mod, operation):
    # A timer can retain the two callables after the benchmark returns.
    callbacks, records = [], []
    def timer(call):
        callbacks.append(call)
        return (4.0, 10.0)[len(callbacks) - 1]

    factory = CpuFactories()
    with patch.object(mod, "torch", factory):
        assert mod.test_eplb_schedule_benchmark(operation, (1, 4, 3, 6, 2), timer,
                                                lambda **record: records.append(record)) is None
        assert len(callbacks) == 2 and len(records) == 1
        assert records[0]["extras"]["speedup"] == 2.5
        out = [observe(callbacks[i]()) for i in (1, 0, 1)]
        assert out[0] == out[1] == out[2]
        name = "eplb_replicate" if operation == "replicate" else "eplb_batch_greedy"
        sentinel = object()
        # The production lambda resolves the callable by global name at invocation time.
        with patch.object(mod, name, return_value=sentinel) as rebound:
            assert callbacks[0]() is sentinel
            rebound.assert_called_once()
        cells = [dict(zip(fn.__code__.co_freevars, fn.__closure__, strict=True)) for fn in callbacks]
        assert cells[0].keys() == cells[1].keys()
        assert all(cells[0][key] is cell for key, cell in cells[1].items())
        key = "num_physical" if operation == "replicate" else "capacity"
        # Editing either lambda's cell after return must change the other lambda's argument.
        cells[0][key].cell_contents = 7
        with patch.object(mod, name + "_ref", return_value=sentinel) as ref:
            assert callbacks[1]() is sentinel and ref.call_args.args[-1] == 7
            del cells[1][key].cell_contents
            empty_error = capture_error(callbacks[0])
            assert empty_error[0] == "NameError"
        error = capture_error(mod.test_eplb_schedule_benchmark, operation, (1, 4, 3, 6, 2),
                              lambda call: 0.0, lambda **kw: records.append(kw))
        assert len(records) == 1
    return dict(record=records[0], callback_output=out[0], rebound_arity=len(rebound.call_args.args),
                zero_timer_error=error, shared_free_vars=sorted(cells[0]), empty_cell_error=empty_error,
                cuda_factory_redirects=factory.redirected)


def compare(report, expected, path):
    if report == expected:
        return
    if isinstance(expected, dict) and isinstance(report, dict) and report.keys() == expected.keys():
        for key in report:
            compare(report[key], expected[key], f"{path}.{key}")
    raise AssertionError(f"source and project differ at {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tree", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--expect", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    mod = load(args.tree.resolve())
    api = {name: str(inspect.signature(getattr(mod, name))) for name in ENTRIES}
    marks = {name: [(m.name, m.args, m.kwargs) for m in getattr(mod, name).pytestmark] for name in ENTRIES[-2:]}
    report = dict(api=api, pytest_marks=marks, generation=generation(mod), layouts=layout_cases(mod),
                  errors=errors(mod), embedded_tests=embedded_tests(mod),
                  benchmark={op: benchmark(mod, op) for op in ("replicate", "place")})
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.expect:
        compare(json.loads(args.output.read_bytes()), json.loads(args.expect.read_bytes()), "schedule")
    print(f"{len(api)} entries, {hashlib.sha256(args.output.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
