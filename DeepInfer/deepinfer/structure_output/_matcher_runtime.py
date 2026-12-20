"""Borrow a bounded Dao session. Keep native grammar, tensor, clock and Future objects in Python."""
import concurrent.futures
import importlib.util
import os
from pathlib import Path
import sys


def _load(name):
    path = Path(__file__).resolve().parents[1] / "model_executor/models/v4_modules" / (name + ".py")
    spec = importlib.util.spec_from_file_location(__name__ + "." + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_host = _load("_attn_runtime")
_cache = _load("_cross_layer_runtime")
_timeout = "DEEPINFER_DAO_MATCHER_TIMEOUT_MS"
_host._DRIVER = Path(__file__).with_name("matcher.dao").resolve()
_host._TIMEOUT_SETTINGS[_host._DRIVER.name] = _timeout


def _token_kind(value):
    # Tag by Python type, including bool, without narrowing arbitrary precision IDs.
    if type(value) is not int:
        return 0
    return -1 if value < 0 else 1


class _Frame:
    def __init__(self, namespace, arguments):
        self.api = namespace
        self.args = arguments
        self.obj = arguments.get("self")
        self.objects = dict(arguments, null=None, false=False, true=True)
        self.error = None

    def request(self, op, *args):
        api, a, obj, refs = self.api, self.args, self.obj, self.objects
        if op == "set":
            setattr(obj, args[0], args[1])
        elif op == "assign":
            setattr(obj, args[0], refs[args[1]])
        elif op == "empty":
            setattr(obj, args[0], [])
        elif op == "read":
            return getattr(obj, args[0])
        elif op == "count":
            return len(getattr(obj, args[0]))
        elif op == "truth":
            return int(bool(getattr(obj, args[0])))
        elif op == "present":
            return int(getattr(obj, args[0]) is not None)
        elif op == "given":
            return int(a[args[0]] is not None)
        elif op == "predicate":
            return int(bool(getattr(obj, args[0])()))
        elif op == "list_type":
            return int(isinstance(a["trigger_tokens"], list))
        elif op == "kinds":
            return [_token_kind(v) for v in a["trigger_tokens"]]
        elif op == "bound_kind":
            return _token_kind(a["bound_token_id"])
        elif op == "symbols":
            # Intern equality classes rather than passing large token integers through JSON.
            symbols = {}
            return [symbols.setdefault(token, len(symbols)) for token in a["seq"]]
        elif op == "allocate":
            refs["mask"] = api["torch"].empty(api["get_bitmask_shape"](a["batch_size"], a["vocab_size"]),
                                             dtype=api["bitmask_dtype"], pin_memory=a["pin_memory"])
        elif op == "full":
            return int(bool(a["fill_with_full_mask"]))
        elif op == "fill":
            refs["mask"].fill_(api["_FULL_MASK"])
        elif op == "validate":
            api["validate_trigger_bound"](obj.trigger_tokens, a["bound_token_id"])
        elif op == "failure":
            obj._trigger_failure = api["_kmp_failure"](obj.trigger_tokens)
        elif op == "inner":
            obj.inner_matcher = api["InnerMatcher"](a["ctx"], max_rollback_tokens=api["MAX_ROLLBACK_TOKENS"])
        elif op == "compiled":
            return int(isinstance(a["compiled"], api["CompiledGrammar"]))
        elif op == "eos_mask":
            refs["mask"] = api["allocate_vocab_mask"](1, a["vocab_size"], pin_memory=False,
                                                     fill_with_full_mask=True).squeeze_()
        elif op == "construct":
            refs["ret"] = a["cls"](a["compiled"], a["eos_token_id"], refs["mask"],
                                   a["trigger_tokens"], a["bound_token_id"])
        elif op == "blank":
            refs["ret"] = api["XGrammarMatcher"](None, None, None, [])
        elif op == "copy":
            refs["ret"] = api["XGrammarMatcher"](obj.ctx, obj.eos_token_id, obj.mask_after_eos,
                                                  obj.trigger_tokens, obj.bound_token_id)
        elif op == "copy_message":
            refs["ret"].aborted_msg = obj.aborted_msg
        elif op == "message":
            refs["ret"].aborted_msg = a["msg"]
        elif op == "release":
            obj.release()
        elif op == "record":
            obj._record_progress()
        elif op == "append":
            obj._progress_history.append(obj.trigger_progress)
        elif op == "shift":
            del obj._progress_history[0]
        elif op == "restore":
            obj.trigger_progress = obj._progress_history[args[0]]
            del obj._progress_history[args[0]:]
        elif op == "fallback":
            return obj._trigger_failure[args[0]]
        elif op == "equal":
            return int(bool(a["token"] == obj.trigger_tokens[args[0]]))
        elif op == "different":
            return int(bool(a["token"] != obj.trigger_tokens[args[0]]))
        elif op == "matches":
            return int(bool(a["token"] == getattr(obj, args[0])))
        elif op == "steps":
            # For oversized requests only the error text needs the full magnitude.
            # Preserve the excess across Dao's subtraction of post-EOS tokens.
            steps = a["steps"]
            if steps > (1 << 60):
                refs["excess"] = steps - (1 << 60)
                return 1 << 60
            return steps
        elif op == "rollback":
            obj.inner_matcher.rollback(args[0])
        elif op == "accept":
            refs["answer"] = obj.inner_matcher.accept_token(a["token"], debug_print=api["DEBUG_PRINT"])
            return int(bool(refs["answer"]))
        elif op == "expected":
            refs["expected"] = obj.trigger_tokens[obj.trigger_progress]
        elif op == "zero":
            a["vocab_mask"][a["idx"]].zero_()
        elif op == "bit":
            return int(refs["expected"] & 31)
        elif op == "enable":
            a["vocab_mask"][a["idx"]][refs["expected"] >> 5] |= api["np"].int32(args[0])
        elif op == "copy_mask":
            a["vocab_mask"][a["idx"]].copy_(obj.mask_after_eos)
        elif op == "grammar_mask":
            obj.inner_matcher.fill_next_token_bitmask(a["vocab_mask"], a["idx"], debug_print=api["DEBUG_PRINT"])
        elif op == "debug":
            return int(bool(api["DEBUG_PRINT"]))
        elif op == "contains":
            return int(args[0] in str(self.error))
        elif op == "log":
            api["logger"].info(args[0].format(token=a.get("token"), error=self.error))
        elif op == "started":
            obj.start_time = api["time"].monotonic()
        elif op == "remaining":
            refs["remaining"] = obj.timeout - (api["time"].monotonic() - obj.start_time)
        elif op == "floor":
            refs["remaining"] = max(refs["remaining"], 1 / args[0])
        elif op == "poll_timeout":
            refs["poll"] = obj.timeout
        elif op == "expired":
            return int(api["time"].monotonic() - obj.start_time > obj.timeout)
        elif op == "resolve":
            obj._resolve(refs[args[0]])
        elif op == "wait":
            obj.res = obj.task.result(timeout=a["timeout"])
        elif op == "valid_result":
            return int(isinstance(obj.res, api["XGrammarMatcher"]))
        elif op == "done":
            return int(obj.task.done())
        elif op == "cached":
            refs["res"] = obj.res
        elif op == "aborted":
            return int(obj.res.is_aborted())
        elif op == "log_abort":
            obj._log_abort()
        elif op == "debug_abort":
            api["logger"].debug(args[0].format(msg=obj.res.aborted_msg))
        elif op == "abort":
            obj.res = api["XGrammarMatcher"].aborted_matcher(args[0].format(error=self.error))
        elif op == "abort_elapsed":
            elapsed = api["time"].monotonic() - obj.start_time
            obj.res = api["XGrammarMatcher"].aborted_matcher(args[0].format(elapsed=elapsed))
        elif op == "save":
            refs["res"], refs["task"] = obj.res, obj.task
        elif op == "saved":
            return int(refs[args[0]] is not None)
        elif op == "ready":
            return int(refs["task"].done())
        elif op == "collect":
            refs["res"] = refs["task"].result(timeout=0)
        elif op == "owns_matcher":
            return int(isinstance(refs["res"], api["XGrammarMatcher"]))
        elif op == "dispose":
            refs["res"].release()
        elif op == "cancel":
            refs["task"].cancel()
        else:
            raise RuntimeError(f"Unknown matcher callback: {op}")
        return 0

    def run(self, name, session):
        session.send([name, int(__debug__), self.api["MAX_ROLLBACK_TOKENS"]])
        while True:
            op, *args = session.receive()
            if op == "return":
                return self.objects[args[0]]
            if op == "list":
                return args[0]
            if op == "fail":
                kind, template, *values = args
                if kind == "runtime" and "excess" in self.objects:
                    values[0] += self.objects["excess"]
                message = template.format(*values, result_type=type(getattr(self.obj, "res", None)))
                raise {"assert": AssertionError, "runtime": RuntimeError,
                       "type": TypeError, "value": ValueError}[kind](message)
            if op == "rethrow":
                raise self.error
            if op == "try":
                try:
                    reply = self.request(*args)
                except Exception as error:
                    self.error = error
                    if isinstance(error, concurrent.futures.TimeoutError):
                        reply = -1
                    elif isinstance(error, RuntimeError):
                        reply = -2
                    else:
                        reply = -3
            else:
                reply = self.request(op, *args)
            session.send([reply])


def _invoke(namespace, name, arguments):
    state = _host._ACTIVE
    level = getattr(state, "level", 0)
    session = _host._borrow(level)
    state.level = level + 1
    try:
        return _Frame(namespace, arguments).run(name, session)
    except BaseException:
        session.close()
        raise
    finally:
        state.level = level


def invoke(namespace, name, arguments):
    if name == "XGrammarMatcher.__del__" and sys.is_finalizing():
        return
    state = _host._ACTIVE
    if getattr(state, "level", 0):
        return _invoke(namespace, name, arguments)
    idle = _cache._setting("DEEPINFER_DAO_MATCHER_IDLE_MS", 1500, 0)
    settings = (os.getenv("DEEPINFER_DAO_FURNACE"), os.getenv(_timeout, "120000"))
    if not hasattr(state, "idle_key"):
        state.idle_key = object()
    key = state.idle_key
    state.pool = _cache._idle.take(key, settings, idle)
    reuse = 0
    try:
        result = _invoke(namespace, name, arguments)
        reuse = idle / 1000
        return result
    finally:
        pool = getattr(state, "pool", {})
        state.pool = {}
        _cache._idle.release(key, settings, pool, reuse)
