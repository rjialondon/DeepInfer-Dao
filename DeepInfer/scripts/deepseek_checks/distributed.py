"""Observe mirrored BF16 prefills and expert counts on two actual Gloo processes."""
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

from deepseek_checks import experts, mirror


def run_pair(case, project, original, model, execution, sampling):
    if case not in ("mirror", "experts"):
        raise ValueError(f"Unknown DeepSeek communication test: {case}")
    env = os.environ.copy()
    env.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    roots = [str(Path(path).resolve()) for path in (project, original, model, execution, sampling)]
    with tempfile.TemporaryDirectory(prefix="deepinfer-deepseek-gloo-") as folder, ExitStack() as logs:
        work = Path(folder).resolve()
        processes = []
        try:
            for rank in (0, 1):
                log = logs.enter_context((work / f"{rank}.log").open("wb"))
                args = [sys.executable, "-I", "-B", str(Path(__file__).resolve()), case, *roots, str(work), str(rank)]
                processes.append(subprocess.Popen(args, cwd=work, env=env | {"DEEPINFER_TEST_ATTENTION_RANK": str(rank)},
                                                  stdout=log, stderr=log))
            for process in processes:
                if process.wait(timeout=120):
                    tails = [(work / f"{rank}.log").read_text()[-2800:] for rank in range(2)]
                    raise RuntimeError(f"Gloo {case} failed\n" + "\n".join(tails))
        finally:
            for process in processes:
                if process.poll() is None:
                    process.kill()
                process.wait()
        ranks = [json.loads((work / f"{rank}.json").read_bytes()) for rank in range(2)]
    if case == "mirror":
        mirror.validate(ranks)
        collective = mirror.COLLECTIVE
    else:
        assert ranks[0]["two_step_stat"] == ranks[1]["two_step_stat"]
        assert ranks[0]["local_route_counts"] != ranks[1]["local_route_counts"]
        collective = experts.COLLECTIVE
    return {"world_size": len(ranks), "collective": collective, "ranks": ranks}


def run_rank(args):
    from deepseek_checks import loader

    dist = torch.distributed
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=args.rank, world_size=2, init_method=(args.work / "store").as_uri(),
                            timeout=timedelta(seconds=65))
    try:
        with loader.loaded(args.project, args.original, model_project=args.model,
                           execution_project=args.execution, sampling_project=args.sampling) as api:
            if args.case == "mirror":
                return mirror.scenario(api, args.rank)
            return experts.collective_case(api, args.rank)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("mirror", "experts"))
    for arg in ("project", "original", "model", "execution", "sampling", "work"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("rank", type=int, choices=(0, 1))
    args = parser.parse_args()
    (args.work / f"{args.rank}.json").write_text(json.dumps(run_rank(args), allow_nan=False) + "\n")
