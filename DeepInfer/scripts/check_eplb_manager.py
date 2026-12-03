"""Compare real EPLB manager steps, layer views and cross-rank weight transfers on CPU."""
import argparse
from collections import Counter
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

BASELINE = "e52cbddcc2450e04804bb551eaa28ef675ab6871"
BASE = Path("deepinfer/model_executor")
EPLB = BASE / "eplb"
LEAVES = BASE / "layers/tilelang_ops"
SOURCE = {
    EPLB / "__init__.py": "24cc9f84d3385b0a5fdd7c84b7214df6765f85b656a7b541115820b92361a0af",
    EPLB / "policy.py": "2a19136bf3aa6601d6337b1ed827def39a0d49b5d9cae8f4fcb70f02682f9b7b",
    EPLB / "shuffle.py": "62d7b6a4fd251cda7134d193c3671621b3e0278230f06691b3a140eadbd0487c",
    EPLB / "shuffle_ops.py": "4e9d9c508361451dfe2a6950de105376199b7733bc7f205aae7ff65867ad8e60",
    LEAVES / "update_eplb_step.py": "d78406229049cf86a50cd9b8a82df72eb6b3d757da7f38112600f9e75373762c",
    LEAVES / "eplb_schedule.py": "281afbfdab6f0cf89a73dc983b90391e0b8fd08e1f18f04050f30022b9ff5fdd",
}
POLICY_ENTRY = ("schedule_experts_distributed", "schedule_experts", "_batch_greedy_indices")
SCHEDULE_ENTRY = ("eplb_replicate", "eplb_replicate_ref", "eplb_batch_greedy", "eplb_batch_greedy_ref")
SCHEDULE_FILES = ("eplb_schedule.py", "_eplb_schedule_runtime.py", "_eplb_schedule_driver.dao", "eplb_schedule.dao")
POLICY_FILES = ("policy.py", "_policy_runtime.py", "_policy_driver.dao", "policy.dao")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def marker(layer, logical, column):
    return 1000 * (layer + 1) + 10 * logical + column


def run_rank(rank, tree, scratch, dao):
    torch.set_num_threads(1)
    sys.path.insert(0, str(tree))
    if sys.platform == "darwin" and not hasattr(os, "sched_getaffinity"):
        os.sched_getaffinity = lambda pid: {0}
    os.environ.update(DEEPINFER_ACCELERATOR="nvidia", DEEPINFER_EXPERT_COUNT_WINDOW_SIZE="2",
                      DEEPINFER_EXPERT_REARRANGEMENT_STEP_INTERVAL="4", DEEPINFER_MOE_LB_STAT_INTERVAL="16",
                      DEEPINFER_REARRANGE_P2P_GROUPS="1", DEEPINFER_SHOW_EPLB_DETAIL="0")
    import deepinfer
    # Select the generic P2P route. No hardware discovery, TileLang device kernel or GPU timing is available here.
    deepinfer.PLATFORM = SimpleNamespace(is_npu=False)
    pg_path = "deepinfer.model_executor.parallel_utils.parallel_state"
    pg = sys.modules[pg_path] = ModuleType(pg_path)
    pg.PG = SimpleNamespace(is_within_nvl_domain=lambda group: False)
    ops = "deepinfer.model_executor.layers.tilelang_ops.ops"
    sys.modules[ops] = ModuleType(ops)
    from deepinfer.model_executor import eplb
    from deepinfer.model_executor.eplb import policy, shuffle
    from deepinfer.model_executor.layers.tilelang_ops import eplb_schedule
    from deepinfer.model_executor.layers.tilelang_ops.update_eplb_step import update_eplb_step_ref

    assert Path(deepinfer.__file__).resolve() == tree / "deepinfer/__init__.py"
    assert Path(eplb.__file__).resolve() == tree / EPLB / "__init__.py"
    assert Path(policy.__file__).resolve() == tree / EPLB / "policy.py"
    assert eplb.schedule_experts_distributed is policy.schedule_experts_distributed
    assert eplb.expert_model_parallel_shuffle_inplace is shuffle.expert_model_parallel_shuffle_inplace
    assert Path(shuffle.__file__).resolve() == tree / EPLB / "shuffle.py"
    assert Path(eplb_schedule.__file__).resolve() == tree / LEAVES / "eplb_schedule.py"
    assert policy.eplb_replicate is eplb_schedule.eplb_replicate
    assert policy.eplb_batch_greedy is eplb_schedule.eplb_batch_greedy
    launched, called = [], Counter()
    entries = {getattr(module, name).__code__: name for module, names in
               ((policy, POLICY_ENTRY), (eplb_schedule, SCHEDULE_ENTRY)) for name in names}
    bridges = ()
    if dao:
        from deepinfer.model_executor.eplb import _policy_runtime
        from deepinfer.model_executor.layers.tilelang_ops import _eplb_schedule_runtime

        assert Path(_policy_runtime.__file__).resolve() == tree / EPLB / POLICY_FILES[1]
        assert _policy_runtime._host._DRIVER == tree / EPLB / POLICY_FILES[2]
        assert Path(_policy_runtime._host.__file__).resolve() == tree / BASE / "models/v4_modules/_attn_runtime.py"
        assert Path(_eplb_schedule_runtime.__file__).resolve() == tree / LEAVES / SCHEDULE_FILES[1]
        bridges = (policy._dao_invoke, eplb_schedule._dao_invoke)
        drivers = {tree / EPLB / POLICY_FILES[2], tree / LEAVES / SCHEDULE_FILES[2]}

        def record_start(event, args):
            if event == "subprocess.Popen":
                executable, argv, _, _ = args
                assert Path(executable) == Path(os.environ["DEEPINFER_DAO_FURNACE"]).resolve()
                assert len(argv) == 2 and Path(argv[1]) in drivers, argv
                launched.append(Path(argv[1]).name)
        sys.addaudithook(record_start)

    def profile(frame, event, arg):
        if event == "call":
            if frame.f_code in entries:
                called[entries[frame.f_code]] += 1
            for bridge in bridges:
                if frame.f_code is bridge.__code__ and frame.f_globals is bridge.__globals__:
                    called["dao:" + frame.f_locals["name"]] += 1
                    break
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=(scratch / "store").as_uri(),
                            timeout=timedelta(seconds=90))
    try:
        layout = [0, 1, 2, 3, 0, 1]
        slots = slice(rank * 3, (rank + 1) * 3)
        weights = [[torch.tensor([[marker(layer, logical, col) for col in columns] for logical in layout[slots]])
                    for columns in ((0, 1), (2,))] for layer in range(3)]
        lb = eplb.ExpertLoadBalancer(weights, 3, 4, 6, dist.group.WORLD, 4, 2, False)
        manager = eplb.ExpertLoadBalancerManager([(lb, [2, 0, 1])], 3)
        # Capture routing views before either rearrangement. Production code updates them in place.
        global_indices = (2, 0, 1)
        views = [manager.layer(i) for i in global_indices]
        observations, transfers = [], []
        real_p2p = dist.batch_isend_irecv
        def p2p(operations):
            transfers.extend(op.op.__name__ for op in operations)
            return real_p2p(operations)
        with patch.object(eplb, "update_eplb_step", update_eplb_step_ref), \
             patch.object(torch.cuda, "get_sync_debug_mode", return_value=0), \
             patch.object(torch.cuda, "set_sync_debug_mode"), patch.object(torch.cuda, "synchronize"), \
             patch.object(dist, "batch_isend_irecv", p2p):
            sys.setprofile(profile)
            try:
                for tick in range(5):
                    # Switch the hot logical expert on all three layers after the first placement.
                    for layer, view in enumerate(views):
                        hot = (layer + (0 if tick == 0 else 2)) % 4
                        local = lb.physical_to_logical_map[layer, slots].tolist()
                        view.expert_count.copy_(torch.tensor([90 + tick if e == hot else e + 1 for e in local]))
                    manager.update_step(is_prompt=False)
                    manager.step(is_prompt=False)
                    if tick not in (0, 4):
                        continue
                    forward = lb.physical_to_logical_map.tolist()
                    inverse = [view.logical_to_physical_map.tolist() for view in views]
                    counts = [view.logical_count.tolist() for view in views]
                    payloads = [[table.tolist() for table in layer_weights] for layer_weights in weights]
                    for layer, row in enumerate(forward):
                        for logical in range(4):
                            routes = inverse[layer][logical]
                            assert sorted(routes[:counts[layer][logical]]) == [i for i, expert in enumerate(row) if expert == logical]
                            assert all(i == -1 for i in routes[counts[layer][logical]:])
                        for slot, logical in enumerate(row[slots]):
                            assert payloads[layer][0][slot] == [marker(layer, logical, i) for i in (0, 1)]
                            assert payloads[layer][1][slot] == [marker(layer, logical, 2)]
                    observations.append(dict(forward=forward, inverse=inverse, counts=counts, weights=payloads))
            finally:
                sys.setprofile(None)
        for layer in range(3):
            assert observations[0]["counts"][layer] != observations[1]["counts"][layer]
        assert set(transfers) == {"isend", "irecv"}
        expected = dict.fromkeys((*POLICY_ENTRY, *SCHEDULE_ENTRY), 2)
        if dao:
            expected.update({"dao:" + name: 2 for name in (*POLICY_ENTRY, *SCHEDULE_ENTRY)})
            assert set(launched) == {driver.name for driver in drivers}
        assert called == expected
        result = dict(observations=observations, p2p=dict(Counter(transfers)), calls=dict(called), launches=launched)
        (scratch / f"rank-{rank}.json").write_text(json.dumps(result))
    finally:
        dist.destroy_process_group()


def pair(tree, dao):
    with tempfile.TemporaryDirectory(prefix="eplb-gloo-") as tmp:
        scratch = Path(tmp).resolve()
        mp.spawn(run_rank, args=(tree, scratch, dao), nprocs=2)
        ranks = [json.loads((scratch / f"rank-{rank}.json").read_bytes()) for rank in range(2)]
    for first, second in zip(ranks[0]["observations"], ranks[1]["observations"], strict=True):
        for field in ("forward", "inverse", "counts"):
            assert first[field] == second[field]
    return ranks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    project, original = args.project.resolve(), args.original.resolve()
    for path, expected in SOURCE.items():
        assert sha(original / path) == expected, path
        if path not in (EPLB / "policy.py", LEAVES / "eplb_schedule.py"):
            assert sha(project / path) == expected, path
    source, installed = pair(original, False), pair(project, True)
    for expected, actual in zip(source, installed, strict=True):
        for field in ("observations", "p2p"):
            assert expected[field] == actual[field]
    output = dict(baseline=BASELINE, project=str(project), source_sha256={str(k):v for k,v in SOURCE.items()},
                  furnace_sha256=sha(Path(os.environ["DEEPINFER_DAO_FURNACE"])),
                  runtime_sha256={name:sha(project / path / name) for path, names in
                                  ((EPLB, POLICY_FILES), (LEAVES, SCHEDULE_FILES)) for name in names},
                  source=source, dao=installed)
    args.report.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
