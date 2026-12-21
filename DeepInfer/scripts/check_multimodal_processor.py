"""Compare the original and delivered multimodal worker, including fork, abort and late results."""
from collections import Counter
from contextlib import nullcontext, suppress
from copy import copy, deepcopy
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import argparse
import io
import json
import multiprocessing
import os
import queue
import subprocess
import sys
import tempfile
import time

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_deepseek_vl import load, signature, result
from check_layer_utils import digest, require, stub
from check_processor import BASE, methods as select

MODEL = Path("deepinfer/ve/multimodal_processor.py")
DRIVER = MODEL.with_suffix(".dao")
SOURCE = "da58ac1d1ee2ce8787da9fbfc86ab518fbb926fc5cce3690495bb751b06d08e6"
ENGINE = Path("deepinfer/engine/llm_engine.py")
ENGINE_SOURCE = "3ce932c13858116eca7169bf4f4ef4dae573d3a82997f3e8c83d3591fc3c881c"


def module(root, trace):
    _, cls = load(root, [])
    stub("transformers", PreTrainedTokenizer=object)
    stub("deep_cluster.hardware", get_actual_num_gpus=lambda: 2, physical_device_id=lambda i: i+3,
         visible_device_ids=lambda: [3, 7])
    stub("deepinfer.utils", MULTIMODAL_PROCESS_NCPUS=1, get_multimodal_cpu_partition=lambda i: [i+2],
         set_pdeathsig=lambda sig: trace.append("guard"))
    stub("deepinfer.config", ModelConfig=object)
    stub("deepinfer.model_executor.model_loader", _get_model_architecture=lambda _: cls)
    import deepinfer
    deepinfer.PLATFORM = NS(is_npu=False)
    import deepinfer.ve.multimodal_processor as m
    require(Path(m.__file__).resolve() == root/MODEL, m)
    m.envs = NS(DEEPINFER_USE_MULTIMODAL_POOL=False, DEEPINFER_MULTIMODAL_POOL_SIZE_GB=1,
                DEEPINFER_MULTI_MODAL_WORKER_TIMEOUT=5, DEEPINFER_MULTI_MODAL_BUFFER_SIZE=8)
    m.os = NS(getpid=os.getpid, getppid=os.getppid, abort=lambda: trace.append("abort"))
    m.PLATFORM = NS(is_npu=False)
    m.signal = NS(SIGKILL=9, SIGTERM=15, SIG_DFL=0, signal=lambda *a: trace.append(["signal", *a]))
    def log(kind):
        return lambda msg, *a, **kw: trace.append([kind, str(msg) % a if a else str(msg)])
    m.logger = NS(**{k: log(k) for k in ("error", "warning", "exception")}, info=lambda *a: None)
    m.get_multi_modal_pool = lambda: None
    stub("deep_cluster.topology", set_cpu_affinity=lambda x: trace.append(["cpu", x]),
         numa_nodes_for_logical_cpus=lambda x: [2], bind_memory_numa=lambda x: trace.append(["mem", x]))
    return m


def make(m, n=0, rank=0):
    tok = NS(vocab={"<image>": 60}, convert_ids_to_tokens=lambda _: "<image>")
    return m.MultimodalProcessor(NS(model="model"), tok, 100, rank, n)


def live(m, rows):
    # No GPU, tensor reducers or native thread-pool work after fork.
    parent = os.getpid()
    def mapper(data):
        if data["x"] < 0:
            raise ValueError("input")
        return dict(value=2*data["x"], child=os.getpid() != parent)
    seen = []
    with patch.dict(os.environ, DEEPINFER_DAO_SEGMENT_IDLE_MS="0"):
        m.mp = multiprocessing.get_context("fork")
        worker = make(m)
        worker.multi_modal_mapper = mapper
        worker.scheduler = NS(set_schedulable=seen.append)
        worker._worker_timeout = 0
        worker.input_queue.close()
        worker.output_queue.close()
        worker._start_workers(1)
        try:
            for i, x in enumerate((7, -1, 8)):
                worker.add(str(i), {"x": x})
            # Read the real multiprocessing queue with a bounded wait per expected reply.
            # One drain for all three results keeps API call counts independent of timing.
            replies = worker.output_queue
            slots = iter(range(3))
            def receive():
                if next(slots, None) is None:
                    raise queue.Empty()
                try:
                    return replies.get(timeout=20)
                except queue.Empty:
                    raise AssertionError("worker did not reply") from None
            with patch.object(worker, "output_queue", NS(get_nowait=receive)):
                worker.fetch()
            bad = worker.fetch_to_abort_requests()
            first, last = (worker.multi_modal_dict[k] for k in ("0", "2"))
            require(not worker.has_pending() and seen == ["0", "2"] and bad == ["1"] and
                    first == dict(value=14, child=True) and last == dict(value=16, child=True), (seen, bad))
            rows["fork.queue"] = [seen, bad, first, last]
        finally:
            worker.stop()
            for w in worker.workers:
                w.join(5)
                if w.is_alive():
                    w.kill()
                    w.join(5)
                    raise AssertionError("worker failed to stop")
            for q in (worker.input_queue, worker.output_queue):
                q.close()
                q.join_thread()


def inputs(m, rows):
    u = make(m)
    for i, (token, vocab) in enumerate([(None, {}), ("x", {"x": 61}), ("x", {"x": 60}), ("", {"": 60})]):
        tok = NS(vocab=vocab, convert_ids_to_tokens=lambda tid: str(tid))
        obj = object.__new__(m.MultimodalProcessor)
        res = result(lambda: obj._resolve_processor(NS(model="model"), tok, 100, 1, token))
        rows[f"token.{i}"] = [res, list(vars(obj))]
    u.mm_processor = NS(image_processor=NS(estimate_num_tokens=lambda img: img.width))
    for i, (ids, widths, raw) in enumerate([
        ([], [], []), ([3, 4], [], []), ([1, 60, 60, 2, 60], [3, 0], []),
        ([60, 60], [np.int64(2), 3], [b"a", b"b"]), ([60, 3, 60], [0, 1], None),
        ([60, 60], [2, 3], [b"a"]), ([60], [-1], []), ([60], [0], []),
        ([60, 5, 60], [np.int64(2), 3], []), ([60], [], []),
    ]):
        data = dict(image_sizes=[(w, 2) for w in widths], image_bytes=raw, extra=9)
        buf = np.frombuffer(np.asarray(ids, np.int32).tobytes(), dtype=np.int32)
        def expand():
            out = u.overwrite_prompt(buf, data)
            require(not np.shares_memory(out, buf) and out.flags.writeable and buf.tolist() == ids, i)
            return [str(out.dtype), out.tolist()]
        rows[f"expand.{i}"] = [result(expand), repr(data)]
    for i, budget in enumerate([-1, 0, 1, 3, 4, 5, 6, 7, 8, np.int64(8), 2**70]):
        data = dict(image_sizes=[(3, 1), (2, 1)], image_bytes=[b"a", b"b"])
        u.overwrite_prompt([1, 60, 2, 60, 3], data)
        u._compute_and_strip_cached_images(data, budget)
        rows[f"cache.{i}"] = repr(data)
        require(data.get("_num_cached_images", 0) == int(budget >= 4) + int(budget >= 7), budget)
    for i, spans in enumerate([[], [(0,)], [(2**70, 1)], [(-2, 4)], [(np.int64(3), 2)], [(6, 1), (1, 2)]]):
        data = dict(segment_input=m.SegmentInput(dict(image_spans=spans), [m.ImageInput(1, 1, b"a")]))
        rows[f"cache.special{i}"] = [result(lambda: u._compute_and_strip_cached_images(data, 5)), repr(data)]
    for i, data in enumerate([{}, dict(segment_input=m.SegmentInput(dict(image_spans=[(0, 1)]), []))]):
        u._compute_and_strip_cached_images(data, 5)
        rows[f"cache.empty{i}"] = repr(data)


class Pool:
    def __init__(self, trace):
        self.trace, self.blocks, self.index, self.fail = trace, {}, 0, None

    def alloc_tensor(self, shape, dtype):
        self.index += 1
        i = self.index
        self.trace.append(["alloc", i])
        if self.fail == ("alloc", i):
            raise MemoryError()
        t = self.blocks[i] = torch.empty(shape, dtype=dtype)
        if self.fail == ("copy", i):
            def fail(src):
                raise ValueError("copy")
            return i, NS(copy_=fail)
        return i, t

    def get_tensor(self, key, shape, dtype):
        self.trace.append(["view", key])
        t = self.blocks[key]
        require(t.shape == shape and t.dtype == dtype, key)
        return t

    def free(self, key):
        self.trace.append(["free", key])
        del self.blocks[key]

    def close(self):
        self.trace.append("closed")
        self.blocks.clear()


def drain(m, worker, pool=None):
    requests = worker.input_queue
    def get():
        try:
            return deepcopy(requests.get_nowait())
        except queue.Empty:
            raise EOFError()
    with patch.object(worker, "input_queue", NS(get=get)), suppress(EOFError):
        worker._processor(pool, os.getppid())


def life(m, rows, trace):
    import deepinfer.ve.schema as schema
    class Worker:
        def __init__(self, target, name, args, daemon):
            self.name = name
            trace.append([name, target.__name__, bool(args[0]), args[1] == os.getpid(), daemon])
        def start(self):
            trace.append("start")
        def terminate(self):
            trace.append(["terminate", self.name])
        def join(self):
            trace.append(["join", self.name])
    m.ForkProcessWithCrashHeader = Worker
    m.mp = NS(Queue=queue.Queue)
    now = [10.]
    m.time = NS(time=lambda: now[0])
    u = make(m, 2)
    u.add("empty", None)
    now[0] = 20.
    u.add("a", {})
    now[0] = 24.999
    u.add("b", {})
    u.abort(["b", "absent", "b"])
    u.fetch()
    require("abort" not in trace and u.has_pending() is True, trace)
    now[0] = 25.
    u.fetch()
    u._worker_timeout = 0
    u.fetch()
    require(trace.count("abort") == 1, trace)
    u.output_queue.put(("a", None))
    u.output_queue.put(("b", None))
    before = u.to_abort_ids
    u.fetch()
    require(u.fetch_to_abort_requests() is before and not u.has_pending(), before)
    u.stop()
    rows["queue.timeout"] = [list(trace), u._last_output_ts, before, u.fetch_to_abort_requests()]
    trace.clear()
    m.envs.DEEPINFER_USE_MULTIMODAL_POOL = True
    pool = Pool(trace)
    m.get_multi_modal_pool = schema.get_multi_modal_pool = lambda: pool
    m.get_multi_modal_pool.cache_clear = lambda: trace.append("clear")
    u = make(m, 2)
    u.scheduler = NS(set_schedulable=lambda k: trace.append(["ready", k]))
    u.multi_modal_mapper = lambda d: dict(a=torch.arange(3), b=torch.tensor([.25]), c=torch.empty(0), tag="rgb")
    u._processor(pool, -1)
    keep = {}
    u.add("ok", keep)
    u.add("late", {})
    u.abort(["late"])
    m.PLATFORM.is_npu = True
    drain(m, u, pool)
    m.PLATFORM.is_npu = False
    u.fetch()
    require(keep is u.multi_modal_dict["ok"] and keep["a"] is pool.blocks[1] and list(pool.blocks) == [1, 2], trace)
    rows["queue.pool"] = [list(trace), keep["a"].tolist(), keep["b"].tolist(), list(keep["handle"]), keep["c"].numel()]
    m.free_multi_modal_pool_handles(keep)
    for stage in ("alloc", "copy", "invalid"):
        trace.clear()
        pool.fail = (stage, pool.index+2)
        if stage == "invalid":
            u.multi_modal_mapper = lambda d: []
        u.add(stage, {})
        drain(m, u, pool)
        u.fetch()
        ids = u.fetch_to_abort_requests()
        require(ids == [stage], ids)
        rows["queue."+stage] = [list(trace), ids, list(pool.blocks)]
    trace.clear()
    u.add("lost", {})
    u.output_queue.put(("lost", {}))
    rows["queue.no_handle"] = [result(u.fetch), u.has_pending(), list(u.multi_modal_dict["lost"])]
    u.abort(["lost"])
    u.add("stale", {})
    u.output_queue.put(("stale", {"handle": {"t": (91, (1,), torch.int64)}}))
    rows["queue.stale"] = [result(u.fetch), u.has_pending(), list(u.multi_modal_dict["stale"])]
    u.abort(["stale"])
    def fail():
        raise RuntimeError("join")
    u.workers[0].join = fail
    rows["queue.stop"] = [result(u.stop), result(u.stop), u._pool_closed, list(trace)]
    require(trace.count("closed") == 1 and trace.count("clear") == 1, trace)
    m.envs.DEEPINFER_USE_MULTIMODAL_POOL = False


def engine(m, root, rows, trace):
    trace.clear()
    seqs = {}
    def sequence(**kw):
        s = NS(**kw, so_matcher=None, status="new", schedulable=False)
        s.is_finished = lambda: s.status != "new"
        s.get_len = lambda: len(s.prompt_token_ids)
        return s
    timer = NS(record=lambda name: (lambda fn: fn) if name == "add_request" else nullcontext(), add_time=lambda *a: None)
    cls = select(root/ENGINE, "LLMEngine", ("add_request", "step", "abort_request", "close"),
                 dict(globals(), logger=m.logger, Sequence=sequence, ImageTokenOffset=m.ImageTokenOffset,
                      SequenceStatus=NS(FINISHED_VE_FAILED="failed"), cpu_timer=timer,
                      free_multi_modal_pool_handles=m.free_multi_modal_pool_handles))
    e = cls()
    e.model_config = NS(get_vocab_size=lambda: 100, use_compressed_tokenizer=False)
    e.cache_config = NS(block_size=8)
    e.eos_id, e.seq_counter, e.yoco_prefill_truncation_mode = 99, iter(range(20)), "off"
    e.multi_modal_processor = u = make(m)
    e.scheduler = u.scheduler = NS(
        add_sequence=lambda s: seqs.update({s.request_id: s}), prefill_inflight=[],
        abort_sequence=lambda ids: [seqs.pop(k) for k in ids if k in seqs],
        set_schedulable=lambda k: setattr(seqs[k], "schedulable", True),
        schedule=lambda p: ([], NS(prompt_run=False, has_clone_or_zero=False, is_empty=lambda: True)))
    e.prev_step_start = e.profile_manager = e.sequence_metadata_pool = e.copy_state = None
    e.log_stats = e.closed = False
    e.generate_step = 0
    e.post_schedule = lambda s: None
    e._execute_model_async_step = lambda *args: []
    e._run_workers = trace.append
    e._close_so_matcher_builder = lambda: None
    png = io.BytesIO()
    Image.new("RGB", (12, 16), (12, 21, 254)).save(png, format="PNG")
    for k, raw in [("ok", [png.getvalue()]), ("cancel", [png.getvalue()]), ("bad", [b"broken"]), ("none", None)]:
        data = dict(image_bytes=raw, image_sizes=[(12, 16)])
        s = e.add_request("u", k, NS(so_args=None, golden_token_ids=[]), np.array([1, 60, 2], np.int32),
                          extra={"multi_modal_data": data})
        rows["engine."+k] = [s.prompt_token_ids.tolist(), s.status, s.schedulable, sorted(u._pending)]
    counts = e.abort_request("cancel")
    drain(m, u)
    e.step()
    require(list(seqs) == ["ok", "none"] and seqs["ok"].schedulable and not u.has_pending(), (list(seqs), trace))
    data = seqs["ok"].multi_modal_data
    rows["engine.step"] = [counts, list(seqs), sorted(data), data["mm_token_type"].tolist(),
                           data["images_raw"].tolist(), e.generate_step, list(trace)]
    e.close()
    rows["engine.close"] = e.closed


def collect(root, furnace):
    starts, calls, rows, events = set(), Counter(), {}, []
    def audit(event, args):
        if event == "subprocess.Popen" and Path(args[0]).resolve() == furnace:
            starts.add(Path(args[1][1]).resolve().relative_to(root).as_posix())
    sys.addaudithook(audit)
    Path("model").mkdir(exist_ok=True)
    Path("model/config.json").write_text(json.dumps(BASE))
    m = module(root, events)
    if hasattr(m, "_dao_invoke"):
        invoke = m._dao_invoke
        def trace(name, **refs):
            calls[name] += 1
            return invoke(name, **refs)
        m._dao_invoke = trace
    m.torch = NS(Tensor=torch.Tensor, set_num_threads=lambda n: events.append(["threads", n]))
    live(m, rows)
    life(m, rows, events)
    inputs(m, rows)
    engine(m, root, rows, events)
    return dict(rows=rows, starts=sorted(starts), calls=dict(calls))
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--original", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--furnace", type=Path, default=os.environ.get("DEEPINFER_DAO_FURNACE"))
    args = parser.parse_args()
    root, furnace = args.project.resolve(), args.furnace.resolve()
    if not args.original:
        args.report.write_text(json.dumps(collect(root, furnace)))
        return
    original = args.original.resolve()
    require(digest(original / MODEL) == SOURCE, "MM reference changed")
    require(digest(original/ENGINE) == digest(root/ENGINE) == ENGINE_SOURCE, ENGINE)
    methods = signature(original / MODEL)
    require(len(methods) == 13 and signature(root / MODEL) == methods, "MM API changed")
    with tempfile.TemporaryDirectory() as work:
        def observe(project, name):
            path = Path(work)/name
            subprocess.run([sys.executable, "-I", "-B", *([] if __debug__ else ["-O"]), str(Path(__file__).resolve()),
                            "--project", project, "--furnace", furnace, "--report", path], cwd=work, check=True,
                           env=dict(os.environ, DEEPINFER_DAO_FURNACE=str(furnace)), timeout=180)
            return json.loads(path.read_bytes())
        ref, actual = observe(original, "reference"), observe(root, "candidate")
    require(not ref["starts"] and not ref["calls"], ref["starts"])
    require(DRIVER.as_posix() in actual["starts"] and methods.keys() | {"bind_worker"} == actual["calls"].keys(), actual["calls"])
    require(ref["rows"]["queue.copy"][-1] == [8] and not ref["rows"]["queue.alloc"][-1], "pool probe")
    require(ref["rows"].keys() == actual["rows"].keys(), "lost case")
    for k, v in ref["rows"].items():
        require(v == actual["rows"][k], (k, v, actual["rows"][k]))
    report = dict(verification_ok=True, direct_project_import=True, optimized=not __debug__, project_root=str(root),
                  source_sha256=SOURCE, engine_sha256=ENGINE_SOURCE, product_sha256={str(p): digest(root / p) for p in (MODEL, DRIVER)},
                  furnace_sha256=digest(furnace), drivers=actual["starts"], calls=actual["calls"],
                  failure_blocks={k: actual["rows"]["queue."+k][-1] for k in ("copy", "alloc")},
                  cases=Counter(k.partition(".")[0] for k in ref["rows"]),
                  observations_sha256=sha256(json.dumps(ref["rows"], sort_keys=True).encode()).hexdigest())
    print(report)
    args.report.write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
