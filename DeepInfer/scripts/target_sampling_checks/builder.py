"""Exercise the asynchronous SO builder and the original engine's queue transitions."""
import ast
from concurrent.futures import wait
from copy import copy
from itertools import count
import logging
import os
from threading import Event, get_ident
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np

REGEX = dict(schema_type="regex", schema="ab")


def require(ok, detail):
    if not ok:
        raise AssertionError(detail)


def error(fn, *args):
    try:
        fn(*args)
    except Exception as exc:
        return [type(exc).__name__, str(exc)]
    raise AssertionError("expected an exception")


def finish(tasks):
    _, pending = wait(tasks, timeout=45)
    require(not pending, "worker did not finish")


def engine_flow(original, tokenizer):
    """Compile complete unmodified caller methods without loading device modules."""
    path = original/"deepinfer/engine/llm_engine.py"
    cls = next(n for n in ast.parse(path.read_bytes()).body if isinstance(n, ast.ClassDef) and n.name == "LLMEngine")
    names = {"so_matcher_builder", "so_builder_has_pending", "get_num_unfinished_requests",
             "add_request", "pre_sampler_sync", "_close_so_matcher_builder"}
    methods = [f for f in cls.body if isinstance(f, ast.FunctionDef) and f.name in names]
    require(len(methods) == len(names), names)

    class Sequence(NS):
        so_matcher = None
        schedulable = False
        status = "waiting"

        def is_finished(self):
            return self.status == "failed"

    env = dict(np=np, cpu_timer=NS(record=lambda name: lambda f: f), copy=copy,
               Sequence=Sequence, SequenceStatus=NS(FINISHED_SO_FAILED="failed"),
               logger=logging.getLogger("engine"), get_idle_cpus=lambda device: [],
               EngineType=NS(COMPLETION=1, NORMAL=2))
    text = "from __future__ import annotations\n"+ast.unparse(ast.Module(body=methods, type_ignores=[]))
    exec(compile(text, str(path), "exec"), env)
    engine = type("Engine", (), {k: env[k] for k in names})()
    queue = []
    engine.scheduler = NS(waiting=queue, add_sequence=queue.append, get_num_unfinished_seqs=lambda: len(queue))
    engine.tokenizer, engine.eos_id, engine.driver_gpu_id = tokenizer, 95, 0
    engine._so_matcher_builder = engine.multi_modal_processor = None
    engine.model_config = NS(get_vocab_size=lambda: 96, use_compressed_tokenizer=False)
    engine.cache_config = NS(block_size=16)
    engine.seq_counter, engine.yoco_prefill_truncation_mode = count(), "off"
    engine.engine_type, engine.deferred_release = 2, NS(release=lambda: None)
    engine.pe_prepare_save_kvcache = lambda *_: None

    def add(name, args, enqueue=True):
        params = NS(so_args=args, golden_token_ids=None)
        return engine.add_request("cpu", name, params, np.array([65], dtype=np.int32),
                                  arrival_time=1.5, enqueue=enqueue)

    def state():
        return [engine.so_builder_has_pending(), engine.get_num_unfinished_requests(),
                [[s.request_id, s.status, s.schedulable] for s in queue]]

    before = state()
    try:
        sync = add("sync", REGEX, False)
        require(sync.so_matcher.accept_token(65) and not queue, state())
        sync.so_matcher.release()
        valid = add("valid", REGEX)
        invalid = add("invalid", dict(REGEX, trigger_token_ids=[-1]))
        add("plain", None)
        pending = state()
        require(pending[:2] == [True, 3] and len(queue) == 1, pending)
        finish([f.task for _, f, _ in engine.so_matcher_builder._pending])
        engine.pre_sampler_sync(NS(prompt_run=True, scheduled_seqs=[], finished_seqs=[]))
        ready = state()
        require(ready == [False, 3, [["plain", "waiting", False], ["valid", "waiting", False],
                                     ["invalid", "failed", True]]], ready)
        require(valid.so_matcher.accept_token(65) and invalid.so_matcher.is_aborted(), ready)
    finally:
        engine._close_so_matcher_builder()
    require(valid.so_matcher.inner_matcher is None and engine.so_matcher_builder._compiler is None, ready)
    return [before, pending, ready]


def concurrent_flow(b, tokenizer):
    """Gate a real compile so the second request is guaranteed to finish first."""
    driver = get_ident()
    builder = b.SOMatcherBuilder(tokenizer, 96, 95, max_workers=2)
    events, entered, proceed = [], Event(), Event()
    original = builder._compiler.dispatch_and_compile

    def delayed(kind, schema):
        require(get_ident() != driver, "compile on driver")
        if schema == "ab":
            entered.set()
            require(proceed.wait(45), "compile gate expired")
        return original(kind, schema)

    def ready(seq):
        require(get_ident() == driver and not seq.so_matcher.is_aborted(), seq.name)
        events.append([seq.name, seq.so_matcher.tokens_in_matcher, builder.get_num_pending()])

    first, second = NS(name="first"), NS(name="second")
    try:
        with patch.object(builder._compiler, "dispatch_and_compile", delayed):
            builder.submit(first, REGEX, ready, replay_tokens=["65"])
            require(entered.wait(30), "first task did not start")
            builder.submit(second, dict(REGEX, schema="ac"), ready, replay_tokens=[65, 67])
            finish([builder._pending[1][1].task])
            builder.pump()
            require(events == [["second", 2, 2]] and builder.get_num_pending() == 1, events)
            proceed.set()
            finish([builder._pending[0][1].task])
            builder.pump()
            empty = builder._pending
            builder.pump()
            require(events[-1] == ["first", 1, 1] and empty is builder._pending and not builder.has_pending(), events)
            require(first.so_matcher.accept_token(66) and second.so_matcher.accept_token(95), events)
            first.so_matcher.release()
            second.so_matcher.release()
    finally:
        proceed.set()
        builder.shutdown()
    return events


def boundaries(b, tokenizer):
    builder = b.SOMatcherBuilder(tokenizer, 96, 95)
    result = {}
    try:
        result["invalid"] = [error(builder.build, args) for args in
                             ({"serialized": None, "bound_token_ids": []}, {"bound_token_ids": None}, {})]
        result["async"] = []
        for args, replay in (({"schema": "ab"}, []), (REGEX, [65, 65, 66]), (REGEX, ["bad"]),
                             (dict(REGEX, trigger_token_ids=[5, 6], bound_token_id=4), [4, 5, 7])):
            future = builder.build(args, replay)
            finish([future.task])
            result["async"].append([error(future.task.result), future.result().aborted_msg])
            future.release()
        future = builder.build(dict(REGEX, trigger_token_ids=[5, 6], bound_token_id=4), [4, 5, 6, 65])
        matcher = future.result()
        require(not matcher.is_aborted(), matcher.aborted_msg)
        result["replay"] = [matcher.trigger_progress, matcher.tokens_after_bound, matcher.tokens_in_matcher]
        future.release()
        # A ready callback appends another already-resolved item while the list is being traversed.
        args = dict(REGEX, bound_token_id=0)
        rows = []

        def ready(seq):
            rows.append([seq.name, seq.so_matcher.aborted_msg])
            if seq.name == "outer":
                builder.submit(NS(name="inner"), args, ready)
        builder.submit(NS(name="outer"), args, ready)
        builder.pump()
        require(len(rows) == 2 and not builder.has_pending(), rows)
        result["nested"] = rows

        def fail(seq):
            raise RuntimeError("ready callback failed")
        seq = NS()
        builder.submit(seq, args, fail)
        old = builder._pending
        result["interrupted"] = [error(builder.pump), seq.so_matcher.is_aborted(),
                                 builder._pending is old, builder.get_num_pending()]
        builder.submit(NS(), REGEX, fail)
        tasks = [future for _, future, _ in builder._pending]
    finally:
        builder.shutdown()
    result["closed"] = [builder.get_num_pending(), builder._compiler is None, builder._tokenizer_info is None,
                        all(f.task is None and f.res is None for f in tasks), error(builder.build, REGEX)]
    builder.shutdown()
    return result


def affinity(b, tokenizer):
    # No process or device affinity is modified. Observe worker identity and both NUMA outcomes.
    driver, rows = get_ident(), []

    def record(*args):
        rows.append([get_ident() != driver, *args])
    for failed in (False, True):
        logger = NS(info=lambda *args: record("info", *args), warning=lambda *args: record("warning", *args))
        with patch.object(os, "sched_setaffinity", lambda pid, cpus: record("cpu", pid, sorted(cpus)), create=True), \
             patch.object(b, "numa_nodes_for_logical_cpus", lambda cpus: [3]), \
             patch.object(b, "bind_memory_numa", lambda nodes: record("numa", nodes) or failed), \
             patch.object(b, "logger", logger):
            builder = b.SOMatcherBuilder(tokenizer, 96, 95, bind_cpus=[1, 2, 1])
            builder.shutdown()
    require([row[:2] for row in rows if row[1] == "cpu"] == [[True, "cpu"]]*2, rows)
    return rows


def check(original):
    import deepinfer.structure_output.so_matcher_builder as b
    from tokenizers import Tokenizer, models, decoders
    from transformers import PreTrainedTokenizerFast

    vocab = {chr(n+32): n for n in range(95)} | {"<eos>": 95}
    t = Tokenizer(models.WordLevel(vocab, unk_token="<eos>"))
    t.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=t, eos_token="<eos>")
    return dict(engine=engine_flow(original, tokenizer), concurrent=concurrent_flow(b, tokenizer),
                boundaries=boundaries(b, tokenizer), affinity=affinity(b, tokenizer))
