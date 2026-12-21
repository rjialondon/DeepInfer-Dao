"""Differential CPU regression for the full structured-output matcher and its callers."""
import argparse
import ast
import faulthandler
from hashlib import sha256
from itertools import product
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import patch

DIR = Path("deepinfer/structure_output")
MASK_SOURCE = "7ba2d4d01b201d419bd53ffa73fd274194d943ab6cfe5f9349e468e982f5e171"
COMPILER_SOURCE = "05ae22caf6faddff075102f33e6e77aff32391c9f60f2f99047dfc68f104bbe8"
BUILDER_SOURCE = "ddfeebfa66c885b7f6cdfbb123e7ebe941f4d9fc9eaae518b125335a85adde39"
ENGINE_SOURCE = "3ce932c13858116eca7169bf4f4ef4dae573d3a82997f3e8c83d3591fc3c881c"
SOURCE = "83b69010567a4306d6d435c88d019a302e7ee2d89af01eb037a59e40c0e67ce1"


def require(ok, detail):
    if not ok:
        raise AssertionError(detail)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def capture(fn, *args):
    try:
        return ["ok", fn(*args)]
    except Exception as exc:
        return [type(exc).__name__, str(exc)]


def snapshot(w):
    return [w.trigger_progress, w._progress_history[:], w.tokens_after_bound,
            w.tokens_in_matcher, w.tokens_after_eos, w.aborted_msg, w.constrained(),
            w.finished(), w.is_aborted(), w.ctx is None, w.inner_matcher is None,
            w.mask_after_eos is None, w.trigger_tokens[:], w.bound_token_id,
            w.eos_token_id, w._trigger_failure[:]]


def primitives(m):
    big = 2**80
    patterns = [list(p) for n in range(6) for p in product((0, 1), repeat=n)]
    patterns += [[big, big+1, big, big+1, big, 3], [1, 2, 1, 2, 1, 3], [-1, 0, -1]]
    tables = []
    for pattern in patterns:
        table = m._kmp_failure(pattern)
        expected = [max(k for k in range(i) if pattern[:k] == pattern[i-k:i])
                    for i in range(1, len(pattern)+1)]
        require(table == expected, (pattern, table, expected))
        tables.append(table)
    valid = [([], None), ([0], 0), ([big], big), ([1, 1], None)]
    invalid = [((), None), ([-1], None), ([True], 1), (["1"], None), (None, None),
               ([], 0), ([1], False), ([0], -1), ([1], 1.0)]
    checks = [capture(m.validate_trigger_bound, *v) for v in valid+invalid]
    require([r[0] for r in checks] == ["ok"]*len(valid)+["ValueError"]*len(invalid), checks)
    masks = []
    for width in (1, 31, 32, 33, 64, 96, 97):
        for full in (False, True):
            t = m.allocate_vocab_mask(2, width, False, full)
            require(t.shape == (2, (width+31)//32) and (not full or t.eq(-1).all()), t)
            masks.append([list(t.shape), str(t.dtype), t.tolist() if full else None])
    return dict(tables=tables, checks=checks, masks=masks)


def streams(m, grammar):
    cls = m.XGrammarMatcher
    big = 2**80
    out = {"invalid": capture(cls.from_compiled, None, 96, 95, [])}
    w = cls.from_compiled(grammar, 96, 95, [5, 31, 32], 4)
    mask = m.allocate_vocab_mask(2, 96, False, True)
    history = []
    for token in (4, 5, 6, 31, 32, 65, 66, 95, 9, 10):
        ok = w.accept_token(token)
        require(ok == (token != 6), token)
        require(w.fill_vocab_mask(mask, 1) and mask[0].eq(-1).all(), token)
        history.append([ok, snapshot(w), mask[1].tolist()])
    require(history[1][-1] == [-2147483648, 0, 0] and history[3][-1] == [0, 1, 0], history)
    out["forced"] = history
    w.set_aborted("abort")
    c = w.copy_without_status()
    out["copy"] = [snapshot(c), c.ctx is w.ctx, c.trigger_tokens is w.trigger_tokens,
                   c.mask_after_eos is w.mask_after_eos, c.inner_matcher is not w.inner_matcher]
    out["undo"] = []
    for count in (0, 1, 1, 3, 2):
        w.rollback(count)
        out["undo"].append(snapshot(w))
    w.release()
    w.__del__()
    out["released"] = snapshot(w)
    out["set_none"] = capture(c.set_aborted, None)

    def aborted():
        return cls.aborted_matcher(None).aborted_msg
    out["none"] = capture(aborted)
    w = cls.from_compiled(grammar, 96, 95, [big, 2, big, 2, 3])
    out["overlap"] = [[w.accept_token(t), snapshot(w)] for t in (big, 2, big, 2, big, 2, 3, 66, 65)]
    require(w.trigger_progress == 5 and w.tokens_in_matcher == 1, out["overlap"])
    with patch.object(m, "MAX_ROLLBACK_TOKENS", 3):
        for count in (4, big):
            w = cls.from_compiled(grammar, 96, 95, [1])
            for token in (1, 65, 66, 95, 8):
                require(w.accept_token(token), token)
            before = snapshot(w)
            err = capture(w.rollback, count+1)
            require(err[0] == "RuntimeError" and str(count) in err[1] and w.tokens_in_matcher == 0, err)
            out[str(count)] = [before, err, snapshot(w)]
    return out


def errors(m):
    logs, cases = [], []
    w = m.XGrammarMatcher(None, None, None, [])
    with patch.object(m, "logger", NS(info=logs.append)), patch.object(m, "DEBUG_PRINT", True):
        for exc in (RuntimeError("regarded as a special token"), RuntimeError("!IsStopTokenAccepted()"),
                    RuntimeError("other"), ValueError("bad")):
            def fail(*args, **kwargs):
                raise exc
            w.inner_matcher = NS(accept_token=fail, fill_next_token_bitmask=fail)
            cases.append([capture(w.accept_token, 12), capture(w.fill_vocab_mask, None, 0), snapshot(w)])
        w = m.XGrammarMatcher(None, None, None, [96], 0)
        w.accept_token(0)
        mask = m.allocate_vocab_mask(1, 96, False, True)
        cases.append([capture(w.fill_vocab_mask, mask, 0), mask.tolist()])
    require(cases[0][0] == cases[1][1] == ["ok", False] and mask.eq(0).all(), cases)
    return [cases, logs]


def futures(m):
    class Task:
        def __init__(self, outcome, done=True):
            self.outcome, self.ready, self.calls = outcome, done, []

        def done(self):
            return self.ready

        def cancel(self):
            self.calls.append("cancel")

        def result(self, timeout):
            self.calls.append(timeout)
            if isinstance(self.outcome, Exception):
                raise self.outcome
            return self.outcome

    clock, logs, rows = NS(now=0), [], []
    with patch.object(m, "time", NS(monotonic=lambda: clock.now)), patch.object(m, "logger", NS(debug=logs.append)):
        for mode in ("result", "try_result"):
            for outcome in (TimeoutError("late"), RuntimeError("compile"), ValueError("bad"), 3,
                            m.XGrammarMatcher.aborted_matcher("invalid"), m.XGrammarMatcher(None, 95, None, [1])):
                task = Task(outcome)
                clock.now = 0
                f = m.XGrammarMatcherFuture(task, timeout=3)
                clock.now = 4 if isinstance(outcome, TimeoutError) else 0.25

                def resolve():
                    value = getattr(f, mode)()
                    return [snapshot(value), f.result() is value, f.try_result() is value]
                row = [mode, capture(resolve), f.has_printed_error]
                f.release()
                row.extend([task.calls, getattr(f, mode)().aborted_msg, f.has_printed_error])
                rows.append(row)
        for done, outcome in ((True, RuntimeError("busy")), (True, m.XGrammarMatcher(None, 1, None, [1])),
                              (False, None)):
            task = Task(outcome, done)
            f = m.XGrammarMatcherFuture(task)
            f.release()
            rows.append([task.calls, snapshot(outcome) if isinstance(outcome, m.XGrammarMatcher) else None])
        clock.now = 0
        task = Task(None, False)
        f = m.XGrammarMatcherFuture(task, timeout=2)
        clock.now = 2
        require(f.try_result() is None, "deadline is exclusive")
        clock.now = 2.125
        rows.append([f.try_result().aborted_msg, f.result().aborted_msg, task.calls])
        f.release()
    require(rows[0][3] == [1e-5] and rows[-1][-1] == ["cancel"], rows)
    return [rows, logs]


def caller(m, original, grammar, root):
    from target_sampling_checks.mask import check as check_mask
    import torch
    from tokenizers import Tokenizer, models, decoders
    from transformers import PreTrainedTokenizerFast
    from deepinfer.structure_output.so_matcher_builder import SOMatcherBuilder
    from target_sampling_checks.prefill import native_functions

    vocab = {chr(i+32): i for i in range(95)} | {"<eos>": 95}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<eos>"))
    tokenizer.decoder = decoders.ByteLevel()
    builder = SOMatcherBuilder(PreTrainedTokenizerFast(tokenizer_object=tokenizer, eos_token="<eos>"), 96, 95)
    args = dict(schema_type="regex", schema="ab")
    try:
        replay = builder.build(args, [65]).result()
        require(replay.tokens_in_matcher == 1 and replay.accept_token(66) and replay.accept_token(95), snapshot(replay))
        invalid = builder.build(dict(args, trigger_token_ids=[True])).result()
        rejected = builder.build(args, [66]).result()
        require(invalid.is_aborted() and rejected.is_aborted(), "expected abort")
        seq, ready = NS(), []
        builder.submit(seq, args, ready.append)
        deadline = time.monotonic()+45
        while builder.has_pending() and time.monotonic() < deadline:
            builder.pump()
            time.sleep(0.01)
        require(ready == [seq] and builder.get_num_pending() == 0, ready)
        live = seq.so_matcher
        require(not live.is_aborted(), live.aborted_msg)
        result = dict(replay=snapshot(replay), invalid=snapshot(invalid), rejected=snapshot(rejected))
    finally:
        builder.shutdown()

    def stub(name, **attrs):
        mod = ModuleType(name)
        vars(mod).update(attrs)
        sys.modules[name] = mod

    with native_functions(original) as native:
        stub("deepinfer._C.engine", prepare_so_rows=native.prepare_so_rows)
        stub("deepinfer.sequence", SequenceMetadata=native.SequenceMetadata)
        stub("deepinfer.logger", init_logger=logging.getLogger)
        stub("deepinfer.model_executor.sampling_inputs", SamplerInputs=NS)
        stub("deepinfer.timer", cpu_timer=NS(record=lambda name: lambda fn: fn))
        from deepinfer.structure_output.mask import SoMaskBuffer
        result["mask"], calls = check_mask(root, original, native)
        buf = SoMaskBuffer(96, 3, 2)
        buf.bitmask = torch.full((buf.capacity, 3), -1, dtype=torch.int32)
        buf.row_mask = torch.zeros(buf.capacity, dtype=torch.bool)

        def row(matcher, status, last, draft):
            r = native.SequenceMetadata()
            r.so_matcher, r.so_status, r.request_id = matcher, status, "row"
            r.last_output_token, r.last_accepted_token, r.last_next_n_token = last, [], draft
            r.seqlen_q = len(draft)+1
            return r

        def prepare(rows, prompt=False):
            size = len(rows) if prompt else sum(r.seqlen_q for r in rows)
            inputs = NS(selected_token_indices=torch.arange(size))
            statuses = buf.prepare_so_masks(inputs, rows, is_prompt=prompt)
            return [statuses, buf.row_mask.tolist(), buf.bitmask[buf.row_mask].tolist(), snapshot(live)]

        bad = m.XGrammarMatcher.from_compiled(grammar, 96, 95, [])
        logging.disable(logging.ERROR)
        result["draft"] = prepare([row(live, 1, 0, [65, 66]), row(bad, 2, 66, []), row(invalid, 1, 0, [])])
        require(result["draft"][0] == [2, -1, -1] and live.tokens_in_matcher == 0 and bad.is_aborted(), result)
        require(result["draft"][2] == [[0, 0, 2], [0, 0, 4], [0, 0, -2147483648]], result)
        result["prefill"] = prepare([row(live, 2, 65, []), row(bad, 1, -1, [])], True)
        require(live.tokens_in_matcher == 1 and sum(result["prefill"][1]) == 1, result)
        result["inactive"] = prepare([row(live, 0, 0, [])])
        result["bad"] = snapshot(bad)
    return result, calls


def check_idle_start(cache):
    """Model a matcher finalizer taking the cache lock before Thread.start can return."""
    import threading

    pool = cache._IdleSessions()
    entered = threading.Event()
    workers, closed = [], []

    def sessions(label):
        return {0: NS(close=lambda: closed.append(label))}

    class Reenter(threading.Thread):
        def start(self):
            workers.append(self)
            super().start()
            require(entered.wait(3), "idle thread startup blocked by the cache lock")

        def run(self):
            pool.take("finalizer", (), True)
            pool.release("finalizer", (), sessions("finalizer"), 0.01)
            entered.set()
            super().run()

    with patch.object(cache, "threading", NS(Thread=Reenter)):
        pool.release("outer", (), sessions("outer"), 0.01)
        workers[0].join(3)
    require(len(workers) == 1 and not workers[0].is_alive(), "expected a single idle worker")
    require(sorted(closed) == ["finalizer", "outer"] and not pool.pending and pool.worker is None, closed)

    class Unavailable(threading.Thread):
        def start(self):
            pool.release("concurrent", (), sessions("concurrent"), 10)
            raise RuntimeError("cannot start a new thread")

    with patch.object(cache, "threading", NS(Thread=Unavailable)):
        pool.release("retry", (), sessions("retry"), 10)
    require(sorted(closed) == ["concurrent", "finalizer", "outer", "retry"], closed)
    require(not pool.pending and pool.worker is None, "failed worker still owns pools")


def worker(root, original, furnace):
    # The parent enforces 240 seconds for the entire worker, including interpreter shutdown.
    # Leave the watchdog active until process exit so stalled destructors also leave a trace.
    faulthandler.dump_traceback_later(100, repeat=True)
    start = time.monotonic()
    side = "baseline" if root == original else "candidate"

    def phase(name):
        print(f"matcher {side} optimized={not __debug__} +{time.monotonic() - start:.2f}s {name}",
              file=sys.stderr, flush=True)

    phase("imports")
    if not hasattr(os, "sched_getaffinity"):
        os.sched_getaffinity = lambda pid: {0}
    sys.path[:0] = [str(root), str(Path(__file__).resolve().parent)]
    starts, calls, builder_calls, compiler_calls = [], set(), set(), set()

    def audit(event, args):
        if event == "subprocess.Popen" and Path(args[0]).resolve() == furnace:
            starts.append(Path(args[1][1]).resolve())
    sys.addaudithook(audit)
    import xgrammar as x
    import deepinfer.structure_output.matcher as m
    import deepinfer.structure_output.so_matcher_builder as b
    import deepinfer.structure_output.compiler as c
    from target_sampling_checks.builder import check as check_builder
    from target_sampling_checks.compiler import check as check_compiler
    require(Path(c.__file__).resolve() == root/DIR/"compiler.py", c.__file__)
    require(Path(b.__file__).resolve() == root/DIR/"so_matcher_builder.py", b.__file__)
    require(Path(m.__file__).resolve() == root/DIR/"matcher.py", m.__file__)
    if root != original:
        from deepinfer.structure_output import _matcher_runtime
        check_idle_start(_matcher_runtime._cache)
        invoke = m._dao_invoke

        def traced(namespace, name, arguments):
            calls.add(name)
            return invoke(namespace, name, arguments)
        m._dao_invoke = traced
        from deepinfer.structure_output import _so_matcher_builder_runtime as runtime
        builder_invoke = runtime.invoke

        def traced_builder(namespace, name, arguments):
            builder_calls.add(name)
            return builder_invoke(namespace, name, arguments)
        runtime.invoke = b._dao_invoke = traced_builder
        compiler_invoke = c._dao_invoke

        def traced_compiler(namespace, name, arguments):
            compiler_calls.add(name)
            return compiler_invoke(namespace, name, arguments)
        c._dao_invoke = traced_compiler
    tokens = x.TokenizerInfo([chr(i+32) for i in range(95)]+["<eos>"], stop_token_ids=[95])
    grammar = x.GrammarCompiler(tokens, max_threads=1).compile_regex("ab")
    groups = {}
    for name, check, args in (("compiler", check_compiler, (tokens,)), ("builder", check_builder, (original,)),
                              ("primitives", primitives, (m,)), ("streams", streams, (m, grammar)),
                              ("errors", errors, (m,)), ("futures", futures, (m,))):
        phase(name)
        groups[name] = check(*args)
    phase("caller and mask")
    groups["caller"], mask_calls = caller(m, original, grammar, root)
    groups["mask"] = groups["caller"].pop("mask")
    phase("audit")
    expected = set() if root == original else {root/DIR/"mask.dao", root/DIR/"compiler.dao", root/DIR/"matcher.dao", root/DIR/"so_matcher_builder.dao"}
    require(set(starts) == expected, starts)
    return dict(groups=groups, mask_calls=mask_calls, starts={p.name: starts.count(p) for p in expected},
                calls=sorted(calls), builder_calls=sorted(builder_calls), compiler_calls=sorted(compiler_calls))


def compare(root, original, furnace):
    path = original/DIR/"matcher.py"
    require(digest(path) == SOURCE, path)
    mask = original/DIR/"mask.py"
    require(digest(mask) == MASK_SOURCE, mask)
    mask_names = {n.name for n in ast.walk(ast.parse(mask.read_bytes())) if isinstance(n, ast.FunctionDef)}
    mask_names.remove("update_so_status")
    compiler = original/DIR/"compiler.py"
    require(digest(compiler) == COMPILER_SOURCE, compiler)
    compiler_names = {n.name for n in ast.walk(ast.parse(compiler.read_bytes())) if isinstance(n, ast.FunctionDef)}
    builder = original/DIR/"so_matcher_builder.py"
    require(digest(builder) == BUILDER_SOURCE, builder)
    require(digest(original/"deepinfer/engine/llm_engine.py") == ENGINE_SOURCE, "engine source changed")
    builder_names = {n.name for n in ast.walk(ast.parse(builder.read_bytes())) if isinstance(n, ast.FunctionDef)}
    names = set()
    for node in ast.parse(path.read_bytes()).body:
        if isinstance(node, ast.FunctionDef):
            names.add(node.name)
        if isinstance(node, ast.ClassDef):
            names.update(node.name+"."+f.name for f in node.body if isinstance(f, ast.FunctionDef))
    results = []
    with tempfile.TemporaryDirectory(prefix="matcher-") as tmp:
        env = dict(os.environ, DEEPINFER_ACCELERATOR="nvidia", DEEPINFER_DAO_FURNACE=str(furnace),
                   HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", DEEPINFER_USE_NEXTN_DECODE="5")
        for project in (original, root):
            output = Path(tmp)/"result.json"
            subprocess.run([sys.executable, "-I", "-B", *([] if __debug__ else ["-O"]), str(Path(__file__).resolve()),
                            "--worker", "--project", str(project), "--original", str(original),
                            "--furnace", str(furnace), "--report", str(output)], check=True, cwd=tmp, env=env, timeout=240)
            results.append(json.loads(output.read_bytes()))
    source, candidate = results
    require(set(candidate["calls"]) == names and len(names) == 25, names.symmetric_difference(candidate["calls"]))
    require(set(candidate["builder_calls"]) == builder_names and len(builder_names) == 9,
            builder_names.symmetric_difference(candidate["builder_calls"]))
    require(set(candidate["compiler_calls"]) == compiler_names and len(compiler_names) == 5,
            compiler_names.symmetric_difference(candidate["compiler_calls"]))
    require(set(candidate["mask_calls"]) == mask_names and len(mask_names) == 6, candidate["mask_calls"])
    hashes = {}
    for name, data in source["groups"].items():
        other = candidate["groups"][name]
        expected = json.dumps(data, sort_keys=True)
        actual = json.dumps(other, sort_keys=True)
        if expected != actual:
            at = next((i for i, pair in enumerate(zip(expected, actual)) if pair[0] != pair[1]), min(len(expected), len(actual)))
            raise AssertionError((name, at, expected[max(0, at-80):at+150], actual[max(0, at-80):at+150]))
        hashes[name] = sha256(expected.encode()).hexdigest()
    files = [DIR/name for name in ("mask.py", "mask.dao", "_mask_runtime.py",
                                   "compiler.py", "compiler.dao", "_compiler_runtime.py",
                                   "matcher.py", "matcher.dao", "_matcher_runtime.py",
                                   "so_matcher_builder.py", "so_matcher_builder.dao", "_so_matcher_builder_runtime.py")]
    return dict(verification_ok=True, direct_project_import=True, project_root=str(root), optimized=not __debug__,
                source_sha256=SOURCE, furnace_sha256=digest(furnace), furnace_starts=candidate["starts"],
                mask_source_sha256=MASK_SOURCE, mask_calls=sorted(mask_names), mask=source["groups"]["mask"],
                compiler_source_sha256=COMPILER_SOURCE, compiler_calls=sorted(compiler_names),
                compiler=source["groups"]["compiler"],
                builder_source_sha256=BUILDER_SOURCE, engine_source_sha256=ENGINE_SOURCE,
                builder_calls=sorted(builder_names), builder=source["groups"]["builder"],
                product_sha256={str(p): digest(root/p) for p in files}, calls=sorted(names), groups=hashes,
                patterns=len(source["groups"]["primitives"]["tables"]), draft=source["groups"]["caller"]["draft"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--furnace", type=Path, default=os.getenv("DEEPINFER_DAO_FURNACE"))
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    result = (worker if args.worker else compare)(args.project.resolve(), args.original.resolve(), args.furnace.resolve())
    args.report.write_text(json.dumps(result, indent=2)+"\n")
