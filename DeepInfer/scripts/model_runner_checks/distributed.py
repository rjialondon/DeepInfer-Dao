"""Launch independent CPU ModelRunner ranks for input broadcasts and curve reductions."""
import argparse
from contextlib import ExitStack
from datetime import timedelta
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def run_pair(case, project, original, worker_root, runner_root, sampling_root, *, native_path=None):
    env = os.environ.copy()
    env.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    roots = [Path(path).resolve() for path in (project, original, worker_root, runner_root, sampling_root)]
    with tempfile.TemporaryDirectory(prefix="model-runner-gloo-") as folder, ExitStack() as logs:
        work = Path(folder).resolve()
        (work / "cache").mkdir()
        args = [sys.executable, "-I", "-B", str(Path(__file__).resolve()), case, *map(str, roots), str(work)]
        if native_path is not None:
            args.extend(["--native", str(Path(native_path).resolve())])
        processes = []
        try:
            for rank in range(2):
                log = logs.enter_context((work / f"{rank}.log").open("wb"))
                rank_env = env | {"DEEPINFER_TEST_ATTENTION_RANK": str(rank)}
                processes.append(subprocess.Popen([*args, "--rank", str(rank)], cwd=work, env=rank_env,
                                                  stdout=log, stderr=log))
            for process in processes:
                if process.wait(timeout=100):
                    tails = [(work / f"{rank}.log").read_text()[-3500:] for rank in range(2)]
                    raise RuntimeError(f"Gloo {case} comparison failed\n" + "\n".join(tails))
        finally:
            for process in processes:
                if process.poll() is None:
                    process.kill()
                process.wait()
        observations = [json.loads((work / f"{rank}.json").read_bytes()) for rank in range(2)]
    primitive = "Gloo all_reduce" if case == "curve" else "Gloo broadcast_object_list/broadcast/_broadcast_coalesced"
    return {"world_size": len(observations), "collective": primitive, "ranks": observations}


def run_rank(args):
    from model_runner_checks import graph, ipc, loader, native

    extension = native.load_binary(args.native) if args.case == "input" else None
    torch.set_num_threads(1)
    dist = torch.distributed
    dist.init_process_group("gloo", rank=args.rank, world_size=2, init_method=(args.work / "store").as_uri(),
                            timeout=timedelta(seconds=75))
    try:
        with loader.loaded(args.project, args.original, worker_project=args.worker_root,
                           runner_project=args.runner_root, sampling_project=args.sampling_root,
                           native=extension) as api:
            if args.case == "curve":
                return graph.profile_case(api, args.work / "cache", dist.group.WORLD, rank=args.rank)
            return ipc.scenario(api, extension, args.rank, 2)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("curve", "input"))
    for arg in ("project", "original", "worker_root", "runner_root", "sampling_root", "work"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--native", type=Path)
    arguments = parser.parse_args()
    result = run_rank(arguments)
    (arguments.work / f"{arguments.rank}.json").write_text(json.dumps(result, allow_nan=False) + "\n")
