"""Execute compiler callbacks on the calling thread with the original native objects."""
import os
from pathlib import Path
import sys

from ._matcher_runtime import _load

_host = _load("_attn_runtime")
_cache = _load("_cross_layer_runtime")
_timeout = "DEEPINFER_DAO_COMPILER_TIMEOUT_MS"
_host._DRIVER = Path(__file__).with_name("compiler.dao").resolve()
_host._TIMEOUT_SETTINGS[_host._DRIVER.name] = _timeout


def _request(api, a, refs, op, arg=None, template=None):
    obj = a["self"]
    if op == "vocab_size":
        obj.vocab_size = a["tokenizer_info"].vocab_size
    elif op == "disable_cache":
        obj.disable_cache = api["envs"].DEEPINFER_XGRAMMAR_DISABLE_CACHE
    elif op == "cache_limit_bytes":
        obj.cache_limit_bytes = api["envs"].DEEPINFER_XGRAMMAR_CACHE_LIMIT_BYTES
    elif op == "disabled":
        return int(bool(obj.disable_cache))
    elif op == "nonpositive":
        return int(obj.cache_limit_bytes <= 0)
    elif op == "info":
        api["logger"].info(arg)
    elif op == "warning":
        api["logger"].warning(arg, obj.cache_limit_bytes)
    elif op == "size_info":
        api["logger"].info(template.format(obj.cache_limit_bytes // arg // arg))
    elif op == "threads":
        api["logger"].info(arg.format(a["num_threads"]))
    elif op == "construct":
        obj.inner_compiler = api["InnerCompiler"](
            tokenizer_info=a["tokenizer_info"], cache_enabled=bool(arg),
            max_threads=a["num_threads"], cache_limit_bytes=obj.cache_limit_bytes)
    elif op == "inner":
        refs["inner"] = getattr(obj, "inner_compiler", None)
        return int(refs["inner"] is not None)
    elif op == "clear_cache":
        refs["inner"].clear_cache()
    elif op == "clear":
        obj.clear()
    elif op == "detach":
        obj.inner_compiler = None
    elif op == "close":
        obj.close()
    elif op == "matches":
        return int(bool(a["schema_type"] == arg))
    elif op == "compile_json_schema":
        refs["ctx"] = obj.inner_compiler.compile_json_schema(a["schema"], strict_mode=bool(arg))
    elif op in ("compile_regex", "compile_grammar"):
        refs["ctx"] = getattr(obj.inner_compiler, op)(a["schema"])
    elif op == "invalid":
        raise ValueError(arg)
    else:
        raise RuntimeError(f"Unknown compiler callback: {op}")
    return 1


def _run(api, name, args, session):
    refs = {"none": None}
    session.send([name])
    while True:
        op, *values = session.receive()
        if op == "return":
            return refs[values[0]]
        try:
            reply = _request(api, args, refs, op, *values)
        except Exception as error:
            if name != "dispatch_and_compile":
                raise
            # Keep the exception active while Dao selects the original message.
            tag = -1 if isinstance(error, RuntimeError) else -2 if isinstance(error, ValueError) else -3
            session.send([tag])
            action, prefix = session.receive()
            if action != "raise":
                raise RuntimeError("Invalid compiler error response") from error
            raise RuntimeError(f"{prefix}{error}") from error
        session.send([reply])


def _invoke(api, name, args):
    state = _host._ACTIVE
    level = getattr(state, "level", 0)
    session = _host._borrow(level)
    state.level = level + 1
    try:
        return _run(api, name, args, session)
    except BaseException:
        session.close()
        raise
    finally:
        state.level = level


def invoke(api, name, args):
    if name == "__del__" and sys.is_finalizing():
        return
    state = _host._ACTIVE
    if getattr(state, "level", 0):
        return _invoke(api, name, args)
    idle = _cache._setting("DEEPINFER_DAO_COMPILER_IDLE_MS", 1500, 0)
    settings = (os.getenv("DEEPINFER_DAO_FURNACE"), os.getenv(_timeout, "120000"))
    if not hasattr(state, "idle_key"):
        state.idle_key = object()
    key = state.idle_key
    state.pool = _cache._idle.take(key, settings, idle)
    reuse = 0
    try:
        result = _invoke(api, name, args)
        reuse = idle / 1000
        return result
    finally:
        pool = getattr(state, "pool", {})
        state.pool = {}
        _cache._idle.release(key, settings, pool, reuse)
