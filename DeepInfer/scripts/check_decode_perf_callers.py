"""Run the model runner's decode curve through two Gloo ranks, CPU graph fixtures and a real cache."""
import argparse
from collections import Counter
from contextlib import ExitStack
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch


SCRIPT = Path(__file__).resolve()
sys.path.insert(0, str(SCRIPT.parent))
MODULES = {"deepinfer.worker.model_runner": "model_runner",
           "deepinfer.worker.decode_perf_cache": "decode_perf_cache",
           "deepinfer.model_executor.model_output": "model_output"}


def require(value, detail):
    if not value:
        raise AssertionError(detail)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def products():
    paths = []
    for module, stem in MODULES.items():
        folder = Path(*module.split(".")[:-1])
        paths.extend(str(folder / file) for file in
                     (stem + ".py", stem + ".dao", "_" + stem + "_runtime.py", "_" + stem + "_driver.dao"))
    return paths


def observe(api, folder, rank):
    import torch
    import torch.distributed as dist
    from model_runner_checks import graph

    group = dist.group.WORLD
    with torch.inference_mode(), graph.main_graph(api, group) as fixture, ExitStack() as stack:
        runner = graph.capture_main(fixture)
        graph.env(stack, api.envs, DEEPINFER_DECODE_PERF_CACHE_DIR=str(folder), DEEPINFER_DECODE_PERF_CACHE_TTL_SEC=600)
        counts = Counter()
        elapsed = 0
        for size, data in runner.graphs.items():
            def replay(call=data.graph.call, size=size):
                nonlocal elapsed
                call()
                cycle = counts[size] % 6
                if cycle:
                    elapsed += graph.samples(size, rank)[cycle - 1]
                counts[size] += 1
            stack.enter_context(patch.object(data.graph, "call", replay))

        class Clock:
            def __init__(self, **kwargs): pass
            def record(self): self.stamp = elapsed
            def synchronize(self): pass
            def elapsed_time(self, other): return other.stamp - self.stamp

        def reduce(tensor, *, group, op=dist.ReduceOp.SUM):
            nonlocal reductions
            reductions += 1
            dist.all_reduce(tensor, op=op, group=group)

        stack.enter_context(patch.object(torch.cuda, "Event", Clock))
        stack.enter_context(patch.object(api, "dist", SimpleNamespace(all_reduce=reduce, ReduceOp=dist.ReduceOp)))
        steps = []
        files = {}
        events = []
        reductions = 0
        active = False

        def audit(event, arguments):
            if not active or event not in ("open", "os.mkdir", "os.listdir", "os.remove", "os.rename"):
                return
            path = arguments[0]
            if not isinstance(path, (str, bytes, os.PathLike)):
                return
            path = Path(os.fsdecode(path))
            if path != folder and path.parent != folder:
                return
            if event == "open":
                mode = arguments[1]
                event = "read" if mode == "r" else "write"
            events.append((event, path.name))

        sys.addaudithook(audit)
        sizes = runner.batch_sizes
        expected = []
        for size in sizes:
            averages = [sum(sorted(graph.samples(size, r))[1:-1]) / 3 for r in range(2)]
            expected.append((size, torch.tensor(averages, dtype=torch.float32).sum().item() / 2))
        newer = [(size, ms + 100) for size, ms in expected]

        def profile(label, curve):
            nonlocal active
            old_replays, old_reductions = sum(counts.values()), reductions
            events.clear()
            active = True
            try:
                actual = fixture.owner.profile_decode_perf()
            finally:
                active = False
            require(actual == curve, (rank, label, actual, curve))
            replays = sum(counts.values()) - old_replays
            collectives = reductions - old_reductions
            require((replays, collectives) == ((24, 28) if label == "miss" else (0, 0)), (label, replays, collectives))
            io = Counter(event for event, _ in events)
            reads = [files.get(name, name) for event, name in events if event == "read"]
            if rank == 0:
                require(io["os.listdir"] == 2, (label, events))
                require((io["write"], io["os.rename"]) == ((1, 1) if label == "miss" else (0, 0)), (label, events))
                want_reads = {"miss": [], "hit": ["old"], "newest": ["new"], "fallback": ["new", "old"]}
                require(reads == want_reads[label], (label, reads, want_reads[label]))
            else:
                require(not events, ("non-root touched cache directory", label, events))
            steps.append(dict(phase=label, curve=actual, replays=replays, reductions=collectives,
                              io=dict(io), read_order=reads))

        profile("miss", expected)
        dist.barrier()
        if rank == 0:
            entries = list(folder.iterdir())
            require(len(entries) == 1 and not entries[0].name.endswith(".tmp"), entries)
            old = entries[0]
            require(json.loads(old.read_bytes()) == [list(row) for row in expected], old)
            key, _, timestamp = old.name.split(".")
            latest = folder / f"{key}.{'f' * 32}.{int(timestamp) + 1}"
            files.update({old.name: "old", latest.name: "new"})
        profile("hit", expected)
        if rank == 0:
            latest.write_text(json.dumps(newer))
        dist.barrier()
        profile("newest", newer)
        if rank == 0:
            latest.write_bytes(b"[truncated")
        dist.barrier()
        profile("fallback", expected)
        return steps


def run_rank(args):
    import torch
    import torch.distributed as dist
    from model_runner_checks import loader

    root, original, folder = args.worker.resolve(), args.original.resolve(), args.work.resolve()
    torch.set_num_threads(1)
    rank = args.rank
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=(folder / "store").as_uri(),
                            timeout=timedelta(seconds=100))
    try:
        dispatch, starts = Counter(), Counter()
        with loader.loaded(root, original, graph_subjects=True) as api, ExitStack() as stack:
            active = root != original
            for name, stem in MODULES.items():
                module = sys.modules[name]
                path = Path(*name.split(".")).with_suffix(".py")
                require(Path(module.__file__).resolve() == root / path, (module.__file__, root / path))
                if active:
                    def track(scope, method, arguments, invoke=module._dao_invoke):
                        dispatch[method] += 1
                        return invoke(scope, method, arguments)
                    stack.enter_context(patch.object(module, "_dao_invoke", track))
            require(api.DecodePerfCache is sys.modules["deepinfer.worker.decode_perf_cache"].DecodePerfCache, "cache binding")
            output = sys.modules["deepinfer.model_executor.model_output"].CausalLMForwardOutput
            require(api.CausalLMForwardOutput is output and
                    sys.modules[api.CudaGraphRunner.__module__].CausalLMForwardOutput is output, "output binding")
            if active:
                def audit(event, arguments):
                    if event == "subprocess.Popen" and Path(arguments[0]).resolve() == args.furnace:
                        driver = Path(arguments[1][1]).resolve().relative_to(root)
                        starts[str(driver)] += 1
                sys.addaudithook(audit)
            rows = observe(api, folder / "cache", rank)
            if active:
                require(dispatch["ModelRunner.profile_decode_perf"] == 4, dispatch)
                require(dispatch["DecodePerfCache.load_decode_perf_cache"] == 4, dispatch)
                require(dispatch["DecodePerfCache.write_decode_perf_cache"] == 1, dispatch)
                require(all(dispatch["CausalLMForwardOutput." + name] for name in ("narrow", "copy_")), dispatch)
                require(set(starts) == {p for p in products() if p.endswith("_driver.dao")}, starts)
            return dict(rows=rows, dispatch=dict(dispatch), furnace_starts=dict(starts))
    finally:
        dist.destroy_process_group()


def run_pair(args, project, work):
    work.mkdir()
    (work / "cache").mkdir()
    env = os.environ.copy()
    env.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    workers = []
    try:
        with ExitStack() as logs:
            for rank in range(2):
                cmd = [sys.executable, "-I", "-B", str(SCRIPT), "--rank", str(rank), "--work", str(work),
                       "--worker", str(project), "--original", str(args.original), "--report", str(work / f"{rank}.json")]
                if args.furnace:
                    cmd.extend(["--furnace", str(args.furnace)])
                    env["DEEPINFER_DAO_FURNACE"] = str(args.furnace)
                log = logs.enter_context((work / f"{rank}.log").open("wb"))
                workers.append(subprocess.Popen(cmd, cwd=work, env=env, stdout=log, stderr=log))
            for worker in workers:
                if worker.wait(timeout=180):
                    raise RuntimeError("\n".join((work / f"{r}.log").read_text()[-6500:] for r in range(2)))
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.kill()
            worker.wait()
    return [json.loads((work / f"{rank}.json").read_bytes()) for rank in range(2)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("original", "project", "furnace", "report", "canon", "work", "worker"):
        parser.add_argument("--" + flag, type=Path)
    parser.add_argument("--list-sources", action="store_true")
    parser.add_argument("--rank", type=int)
    args = parser.parse_args()
    from check_model_runner import source_paths, digest, BASELINE_MANIFEST
    if args.list_sources:
        print("\n".join(source_paths()))
        return
    if not __debug__:
        parser.error("run the Gloo integration in ordinary Python mode; the graph fixture requires assertions")
    if not args.original or not args.report:
        parser.error("--original and --report are required")
    args.original = args.original.resolve()
    if args.furnace or os.environ.get("DEEPINFER_DAO_FURNACE"):
        args.furnace = Path(args.furnace or os.environ["DEEPINFER_DAO_FURNACE"]).resolve()
    if args.worker:
        report = run_rank(args)
    else:
        hashes = {p: sha(args.original / p) for p in source_paths()}
        require(digest(hashes) == BASELINE_MANIFEST, "original ModelRunner manifest")
        with tempfile.TemporaryDirectory(prefix="deepinfer-decode-perf-callers-") as folder:
            work = Path(folder).resolve()
            expected = run_pair(args, args.original, work / "sealed")
            rows = [row["rows"] for row in expected]
            require([r["curve"] for r in rows[0]] == [r["curve"] for r in rows[1]], "unequal rank curves")
            report = dict(rows=rows, cases=4, world_size=2, backend="gloo", optimized=not __debug__, script_sha256=sha(SCRIPT),
                          sources_sha256=hashes, sealed_sha256=hashes["deepinfer/worker/decode_perf_cache.py"])
            if args.project:
                project = args.project.resolve()
                require(project != args.original and args.furnace and args.furnace.is_file(),
                        "--project requires a separate product and --furnace")
                actual = run_pair(args, project, work / "candidate")
                require([row["rows"] for row in actual] == rows, ("candidate observations", actual))
                counts = {key: dict(sum((Counter(r[key]) for r in actual), Counter()))
                          for key in ("dispatch", "furnace_starts")}
                report.update(verification_ok=True, project_root=str(project), direct_project_import=True,
                              product_sha256={p: sha(project / p) for p in products()},
                              furnace_sha256=sha(args.furnace), **counts)
            if args.canon:
                report["canon_sha256"] = sha(args.canon)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    if not args.worker:
        print(json.dumps({k: report[k] for k in ("cases", "world_size", "verification_ok", "furnace_starts") if k in report}))


if __name__ == "__main__":
    main()
