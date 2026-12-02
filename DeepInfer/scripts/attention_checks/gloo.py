"""Run V4 prefill and DFlash cache updates on two CPU Gloo ranks."""
import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import weakref

import torch
import torch.distributed as dist

# Workers start in isolated Python mode in a fresh directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from forward import Fixture, Move, rows, value
from loader import loaded


class GlooFixture(Fixture):
    def __init__(self, api, rank):
        super().__init__(api, cp=True)
        self.rank = rank
        self.gathers = []
        self.main_input_ref = None
        self.released_before_gather = None

    def all_gather(self, tensor):
        if self.main_input_ref is not None:
            self.released_before_gather = self.main_input_ref() is None
        sent = tensor.contiguous()
        buffers = [torch.empty_like(sent) for _ in range(dist.get_world_size())]
        self.mark("gloo-start", self.rank)
        request = dist.all_gather(buffers, sent, async_op=True)

        def wait():
            request.wait()
            received = torch.cat(buffers)
            self.gathers.append({"sent": value(sent), "received": value(received),
                                 "members": [value(buf) for buf in buffers]})
            self.mark("gloo-complete", self.rank)
            return received

        return wait

    def main_input(self):
        original = rows(2, self.rank * 15 + 7)
        self.main_input_ref = weakref.ref(original)
        return original


def worker(project, implementation, original, rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=rendezvous.as_uri(),
                            timeout=timedelta(seconds=45))
    try:
        assert dist.get_backend() == "gloo" and dist.get_world_size() == 2
        with loaded(project, implementation, original) as api:
            assert Path(api.__file__).resolve() == (implementation / "attn.py").resolve()
            fixture = GlooFixture(api, rank)
            with fixture.patches():
                cache = fixture.cache(True, False)
                metadata = fixture.metadata(True, False, True)
                hidden = rows(2, rank * 15 + 1)
                prefill = fixture.layer()(Move(hidden), cache, metadata, Move(hidden.clone()), fixture.runtime())
                prefill_cache = cache.swa_cache.clone()
                draft = fixture.layer(draft=True)
                main_slots = torch.tensor([5, 3, 1, 2])
                draft.update_main_cache(fixture.main_input(), cache, torch.tensor([4, 2, 1, 3]),
                                        main_slots, torch.tensor([3, 0, 1, 2]))
                main_cache = cache.swa_cache.clone()
                draft_metadata = fixture.metadata(False, False, True)
                drafts = draft.forward_drafts(hidden, cache, draft_metadata)

            changed_slots = (cache.swa_cache != main_cache).flatten(1).any(dim=1).nonzero().flatten().tolist()
            assert changed_slots == sorted(draft_metadata.dflash_newx_slot_mapping_store.tolist())
            assert len(fixture.gathers) == 2 and fixture.released_before_gather is True
            return {"rank": rank, "prefill": value(prefill), "drafts": value(drafts),
                    "prefill_cache": value(prefill_cache), "main_cache": value(main_cache),
                    "cache_after_drafts": value(cache.swa_cache), "main_slots": main_slots.tolist(),
                    "draft_changed_slots": changed_slots, "input_released_before_gather": fixture.released_before_gather,
                    "gathers": fixture.gathers, "trace": fixture.trace}
    finally:
        dist.destroy_process_group()


def run(project, impl_dir, original=None):
    if not dist.is_available() or not dist.is_gloo_available():
        raise RuntimeError("CPU PyTorch with Gloo is required")
    project = Path(project).resolve()
    implementation = Path(impl_dir).resolve()
    original = Path(original or project).resolve()
    env = os.environ.copy()
    if not env.get("GLOO_SOCKET_IFNAME"):
        for _, name in socket.if_nameindex():
            if name in ("lo", "lo0"):
                env["GLOO_SOCKET_IFNAME"] = name
                break
    with tempfile.TemporaryDirectory(prefix="attention-gloo-") as folder:
        work = Path(folder).resolve()
        children = []
        try:
            for rank in (0, 1):
                cmd = [sys.executable, "-I", "-B", str(Path(__file__).resolve()), "--rank", str(rank),
                       "--project", str(project), "--original", str(original), "--implementation-dir", str(implementation),
                       "--rendezvous", str(work / "store"), "--report", str(work / f"{rank}.json")]
                with (work / f"{rank}.log").open("wb") as log:
                    child = subprocess.Popen(cmd, cwd=work, stdout=log, stderr=subprocess.STDOUT,
                                             env={**env, "DEEPINFER_TEST_ATTENTION_RANK": str(rank)})
                children.append(child)
            for rank, child in enumerate(children):
                if child.wait(timeout=120):
                    detail = (work / f"{rank}.log").read_text(errors="replace")
                    raise RuntimeError(f"Gloo rank {rank} exited with {child.returncode}\n{detail}")
            ranks = [json.loads((work / f"{rank}.json").read_bytes()) for rank in (0, 1)]
        finally:
            for child in children:
                if child.poll() is None:
                    child.kill()
                child.wait()

    assert [r["rank"] for r in ranks] == [0, 1]
    for op in (0, 1):
        sent = [r["gathers"][op]["sent"] for r in ranks]
        assert sent[0] != sent[1]
        assert [s["data"][0][0][0] for s in sent] == ([4, 19] if op == 0 else [8, 23])
        assert all(r["gathers"][op]["members"] == sent for r in ranks)
        assert ranks[0]["gathers"][op]["received"] == ranks[1]["gathers"][op]["received"]
    assert ranks[0]["prefill_cache"] == ranks[1]["prefill_cache"]
    assert ranks[0]["main_cache"] == ranks[1]["main_cache"]
    assert ranks[0]["prefill"] != ranks[1]["prefill"]
    assert ranks[0]["drafts"] != ranks[1]["drafts"]
    return {"backend": "gloo", "world_size": 2, "ranks": ranks}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--original", type=Path, help="fixed original caller directory (defaults to --project)")
    parser.add_argument("--implementation-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--rank", type=int, choices=(0, 1), help=argparse.SUPPRESS)
    parser.add_argument("--rendezvous", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.rank is None:
        result = run(args.project, args.implementation_dir, args.original)
    else:
        result = worker(args.project, args.implementation_dir, args.original, args.rank, args.rendezvous)
    args.report.write_text(json.dumps(result, indent=2) + "\n")
