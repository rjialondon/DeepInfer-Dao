"""Run both decoder blocks on two real Gloo ranks with independently selected model and decoder files."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from contextlib import ExitStack
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from decoder_layer_checks import loader, mirror
from deepseek_checks.mirror import COLLECTIVE


def run_pair(project, original, model, decoder=None):
    roots = [str(Path(root).resolve()) for root in (project, original, model, decoder or model)]
    env = os.environ.copy()
    env.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    with tempfile.TemporaryDirectory(prefix="deepinfer-decoder-gloo-") as folder, ExitStack() as resources:
        work = Path(folder).resolve()
        processes = []
        try:
            for rank in (0, 1):
                log = resources.enter_context((work / f"{rank}.log").open("wb"))
                command = [sys.executable, "-I", "-B", str(Path(__file__).resolve()), *roots, str(work), str(rank)]
                processes.append(
                    subprocess.Popen(command, cwd=work, env=env | {"DEEPINFER_TEST_ATTENTION_RANK": str(rank)}, stdout=log, stderr=log)
                )
            for status in (p.wait(timeout=120) for p in processes):
                if status:
                    logs = [(work / f"{rank}.log").read_text()[-4000:] for rank in (0, 1)]
                    raise RuntimeError("Decoder Gloo rank failed\n" + "\n".join(logs))
        finally:
            for process in processes:
                if process.poll() is None:
                    process.kill()
                process.wait()
        ranks = [json.loads((work / f"{rank}.json").read_bytes()) for rank in (0, 1)]
    mirror.validate(ranks)
    return {"world_size": len(ranks), "collective": COLLECTIVE, "ranks": ranks}


def run_rank(args):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=args.rank, world_size=2, init_method=(args.work / "store").as_uri(), timeout=timedelta(seconds=65))
    try:
        with loader.loaded(
            args.project,
            args.original,
            model_project=args.model,
            decoder_project=args.decoder,
            execution_project=args.model,
            sampling_project=args.model,
        ) as api:
            return mirror.rank_trial(api, args.rank)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("project", "original", "model", "decoder", "work"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("rank", type=int, choices=(0, 1))
    args = parser.parse_args()
    (args.work / f"{args.rank}.json").write_text(json.dumps(run_rank(args), allow_nan=False) + "\n")
