"""Compare buffer state, event order and per-request matcher calls using the sealed native row selector."""
from contextlib import ExitStack
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from .loader import MASK, cpu_storage
from .prefill import definition


def capture(fn):
    try:
        return ["ok", fn()]
    except Exception as exc:
        return [type(exc).__name__, str(exc)]


def check(root, original, native):
    from deepinfer.structure_output import mask

    if Path(mask.__file__).resolve() != root / MASK or mask.prepare_so_rows is not native.prepare_so_rows:
        raise AssertionError(mask.__file__)
    calls, events, logs, trace = set(), [], [], []
    env = NS(DEEPINFER_DECODE_TOKEN_BLACKLIST="")
    parse = definition(original, "deepinfer/model_executor/utils.py", "parse_values", {})

    class Event:
        done = False
        fail = False

        def record(self, stream):
            events.append(["record", stream])

        def query(self):
            events.append(["query", self.done])
            return self.done

        def synchronize(self):
            events.append(["sync", self.fail])
            if self.fail:
                raise RuntimeError("reader failed")

    def allocation(fn):
        def invoke(*args, **kwargs):
            events.append([fn.__name__, kwargs["device"], kwargs["pin_memory"]])
            return fn(*args, **kwargs)
        return invoke

    def exception(fmt, *args):
        exc = sys.exc_info()[1]
        logs.append([fmt % args, type(exc).__name__, str(exc)])

    def row(name, length=1, status=1, last=7, draft=(), accepted=(), reject=None, fault=None):
        def call(op, *args):
            trace.append([name, op, *args])
            if op == fault:
                raise RuntimeError(op)

        def fill(tensor, index):
            call("fill", index, list(tensor.shape))
            tensor[index] = 100 + index
            return fault != index

        r = native.SequenceMetadata()
        r.request_id, r.seqlen_q, r.so_status = name, length, status
        r.last_output_token, r.last_next_n_token, r.last_accepted_token = last, list(draft), list(accepted)
        r.so_matcher = None if fault == "missing" else NS(
            is_aborted=lambda: call("aborted") or fault == "dead",
            constrained=lambda: call("constrained") or fault != "free",
            accept_token=lambda token: call("accept", token) or token != reject,
            fill_vocab_mask=fill, rollback=lambda count: call("rollback", count),
            set_aborted=lambda reason: call("abort", reason))
        return r

    with ExitStack() as stack:
        if root != original:
            invoke = mask._dao_invoke

            def traced(namespace, name, args):
                calls.add(name)
                return invoke(namespace, name, args)
            stack.enter_context(patch.object(mask, "_dao_invoke", traced))
        stack.enter_context(patch.dict(sys.modules, {"deepinfer.model_executor.utils": NS(parse_values=parse)}))
        stack.enter_context(patch.object(mask, "logger", NS(exception=exception, warning=lambda f, *a: logs.append(f % a))))
        stack.enter_context(patch.object(mask, "envs", env))
        stack.enter_context(cpu_storage())
        stack.enter_context(patch.object(torch.cuda, "Event", Event))
        stack.enter_context(patch.object(torch.cuda, "current_stream", lambda: "stream"))
        for name in ("full", "zeros"):
            stack.enter_context(patch.object(torch, name, allocation(getattr(torch, name))))
        shapes, blacklist = [], []
        for size in (31, 32, 33, 65):
            buf = mask.SoMaskBuffer(size, 4, 2)
            buf.allocate()
            before = (buf.bitmask, buf.row_mask, buf.read_done)
            buf.allocate()
            if not all(a is b for a, b in zip(before, (buf.bitmask, buf.row_mask, buf.read_done))):
                raise AssertionError("allocate replaced an existing buffer")
            shapes.append([buf.capacity, list(buf.bitmask.shape), str(buf.bitmask.dtype), str(buf.row_mask.dtype),
                           buf.bitmask.unique().tolist(), buf.row_mask.any().item(), list(buf.state_dict())])
        for value in ("0..2,32", "33", "3,1"):
            env.DEEPINFER_DECODE_TOKEN_BLACKLIST = value
            blacklist.append(capture(lambda: mask.SoMaskBuffer(33, 1, 0).blacklist.tolist()))
        env.DEEPINFER_DECODE_TOKEN_BLACKLIST = ""
        empty = mask.SoMaskBuffer(32, 1, 0)
        errors = [capture(empty.reset), capture(empty.record_read)]
        buf.record_read()
        buf.read_done.done = True
        buf.wait_for_read()
        buf.wait_for_read()
        buf.record_read()
        buf.read_done.done, buf.read_done.fail = False, True
        errors.append(capture(buf.wait_for_read))
        if buf.pending_read is not buf.read_done:
            raise AssertionError("lost failed read")
        buf.read_done.fail = False

        cases = {}

        def run(key, rows, prompt=False, size=None):
            trace.clear()
            logs.clear()
            buf.row_mask.fill_(True)
            buf.bitmask.fill_(73)
            if size is None:
                size = len(rows) if prompt else sum(r.seqlen_q for r in rows)
            inputs = NS(selected_token_indices=torch.arange(size))
            answer = capture(lambda: buf.prepare_so_masks(inputs, rows, is_prompt=prompt))
            cases[key] = [answer, buf.row_mask.tolist(), buf.bitmask.tolist(), buf.pending_read is None,
                          trace.copy(), logs.copy()]

        run("none", None, size=0)
        run("overflow", None, size=13)
        run("inactive", [row("off", status=0)])
        run("mismatch", [row("short")], size=2)
        run("prompt", [row("chunk", last=-1), row("prompt", 4, draft=[4, 5]), row("missing", fault="missing"),
                       row("dead", fault="dead")], True)
        run("offsets", [row("gap", 2, 0), row("prefix", 4, 2, draft=[8, 9, 10], accepted=[5, 6], reject=9),
                        row("free", 1, fault="free"), row("tail", 2, draft=[9, 10])])
        run("isolation", [row("first", 3, draft=[1, 2]), row("bad", 3, 2, reject=7), row("next", 3, draft=[3, 4])])
        run("invalid", [row("status", status=3), row("history", status=2, accepted=[8], reject=8)])
        run("guard", [row("initial", fault=0), row("draft", 2, draft=[3], fault=2)])
        for fault in ("accept", "constrained", "fill", "rollback", "aborted"):
            run(fault, [row("fail", status=2, fault=fault), row("next")])
        if cases["isolation"][0] != ["ok", [2, -1, 2]] or cases["offsets"][1].count(True) != 4:
            raise AssertionError((cases["isolation"], cases["offsets"]))
        return dict(cases=cases, errors=errors, events=events, shapes=shapes, blacklist=blacklist), sorted(calls)
