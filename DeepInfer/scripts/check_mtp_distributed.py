"""Exercise the native scheduler's MTP length decisions on two CPU Gloo ranks."""
import argparse
from datetime import timedelta
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace


ALGORITHMS = ("disable", "simple", "complex")
EXPECTED = {"disable": [1, 8], "simple": [8, 8], "complex": [4, 4]}


def schedule_request(engine, group, rank, algorithm):
    import numpy as np
    import torch
    from deepinfer.sampling_params import SamplingParams

    config = SimpleNamespace(max_model_len=64, runtime_max_model_len=80, max_num_batched_tokens=32,
                             max_num_seqs=4, stop_preempted_request=False, chunked_prefill=True,
                             engine_type=0, prefill_attempt_interval=1, prefill_any_attempt_interval=1,
                             mtp_dp_sync_algorithm=algorithm)
    pool = engine.SequenceMetadataPool()
    scheduler = engine.Scheduler(16, engine.BlockManager(32), None, 2, group, config, 0, 0, 128, None, [], 1, 128, False)
    prompt = np.array([4, 5, 6], dtype=np.int32)
    params = SamplingParams(max_tokens=3, ignore_eos=True)
    params.eos_id = 2
    seq = engine.Sequence(rank + 1, prompt, prompt, None, 16, str(rank), "cpu", params, 0., [])
    scheduler.add_sequence(seq)
    # process_MTPInfo multiplies these per-token confidences cumulatively. Only the peer's inputs differ.
    confidences = [0.] * 7 if rank == 0 else [1., 1., 1., .8, 1., 1., 1.]
    rates = torch.tensor([confidences], dtype=torch.float32)
    drafts = torch.arange(7, 14, dtype=torch.int32).reshape(1, 7)
    no_accepted = torch.empty(0, dtype=torch.int32)
    lengths = []
    for step in range(3):
        if step == 2:
            # Both prior confidence slots now contain the rank's supplied confidence values.
            scheduler.decode_perf_curve = [(1, 1.), (2, 1.25), (4, 1.75), (8, 3.)]
        rows, outputs = scheduler.schedule(pool)
        assert len(rows) == 1 and rows[0].seq_id == rank + 1 and outputs.prompt_run == (step == 0)
        lengths.append(rows[0].seqlen_q)
        engine.process_MTPInfo(outputs, True, drafts, rates)
        _, counts = scheduler.process_outputs(outputs, no_accepted, torch.tensor([20 + step], dtype=torch.int32), None)
        assert counts.tolist() == [1]
        pool.release(rows)
    assert lengths[:2] == [len(prompt), 8] and seq.data.get_token_ids() == [4, 5, 6, 20, 21, 22]
    return lengths[-1]


def worker(project, build, rendezvous, rank):
    import torch
    import torch.distributed as dist

    torch.set_num_threads(1)
    os.environ["DEEPINFER_USE_NEXTN_DECODE"] = "7"
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    sys.path.insert(0, str(project))
    if sys.platform == "darwin":
        top = ModuleType("deepinfer")
        top.__path__ = [str(project / "deepinfer")]
        sys.modules["deepinfer"] = top
        top.envs = importlib.import_module("deepinfer.environ").envs
    else:
        top = importlib.import_module("deepinfer")
    top.__path__.insert(0, str(build))
    engine = importlib.import_module("deepinfer._C.engine")
    params = importlib.import_module("deepinfer.sampling_params")
    assert Path(params.__file__).resolve() == project / "deepinfer/sampling_params.py"
    dist.init_process_group("gloo", init_method=(rendezvous / "store").as_uri(),
                            rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        group = dist.distributed_c10d._get_default_group()
        assert dist.get_backend(group) == "gloo" and group.size() == 2 and group.rank() == rank
        lengths = {algorithm: schedule_request(engine, group, rank, algorithm) for algorithm in ALGORITHMS}
        (rendezvous / f"rank-{rank}.json").write_text(json.dumps(lengths))
    finally:
        dist.destroy_process_group()


def run_distributed(project, work):
    """Reuse the compiled upstream pybind extension and inherit the caller's driver/host overrides."""
    with tempfile.TemporaryDirectory(prefix="mtp-gloo-", dir=work) as folder:
        rendezvous = Path(folder).resolve()
        children = []
        try:
            for rank in range(2):
                command = [sys.executable, "-I", "-B", str(Path(__file__).resolve()), "--project", str(project),
                           "--build", str(work), "--rendezvous", str(rendezvous), "--rank", str(rank)]
                children.append(subprocess.Popen(command, cwd=rendezvous))
            for rank, child in enumerate(children):
                if child.wait(timeout=150):
                    raise RuntimeError(f"MTP Gloo rank {rank} exited with {child.returncode}")
        finally:
            for child in children:
                if child.poll() is None:
                    child.kill()
                child.wait()
        ranks = [json.loads((rendezvous / f"rank-{rank}.json").read_text()) for rank in range(2)]
    observed = {name: [rank[name] for rank in ranks] for name in ALGORITHMS}
    if observed != EXPECTED:
        raise AssertionError(f"MTP lengths by rank: actual {observed}, expected {EXPECTED}")
    return {"backend": "gloo", "world_size": 2, "seqlens_by_rank": observed}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--report", type=Path, help="output JSON for a standalone run")
    parser.add_argument("--rank", type=int, choices=(0, 1), help=argparse.SUPPRESS)
    parser.add_argument("--rendezvous", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--build", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    project = args.project.resolve()
    if args.rank is not None:
        worker(project, args.build.resolve(), args.rendezvous.resolve(), args.rank)
    else:
        if args.report is None:
            parser.error("--report is required for a standalone run")
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from check_scheduler import build
        with tempfile.TemporaryDirectory(prefix="deepinfer-mtp-test-", dir="/tmp") as directory:
            work = Path(directory).resolve()
            build(project, work)
            result = run_distributed(project, work)
        args.report.write_text(json.dumps(result, indent=2) + "\n")
