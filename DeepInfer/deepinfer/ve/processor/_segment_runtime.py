"""Bounded per-thread sessions for segment processors. All live objects stay with the caller."""
import importlib.util
import os
from pathlib import Path


def _load(name):
    path = Path(__file__).resolve().parents[2] / "model_executor/models/v4_modules" / (name + ".py")
    spec = importlib.util.spec_from_file_location(__name__ + "." + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_cache = _load("_cross_layer_runtime")
_TIMEOUT = "DEEPINFER_DAO_SEGMENT_TIMEOUT_MS"


def bind(module_file, request):
    host = _load("_attn_runtime")
    host._DRIVER = Path(module_file).resolve().with_suffix(".dao")
    host._TIMEOUT_SETTINGS[host._DRIVER.name] = _TIMEOUT

    def call(name, refs):
        state = host._ACTIVE
        level = getattr(state, "level", 0)
        session = host._borrow(level)
        state.level = level + 1
        try:
            session.send([name])
            while True:
                op, *params = session.receive()
                if op == "return":
                    key, = params
                    return refs[key]
                session.send([request(refs, op, *params)])
        except BaseException:
            # Discard partial frames. A handler may have already changed caller state.
            session.close()
            raise
        finally:
            state.level = level

    def invoke(name, **refs):
        refs["none"] = None
        state = host._ACTIVE
        if getattr(state, "level", 0):
            return call(name, refs)
        idle = _cache._setting("DEEPINFER_DAO_SEGMENT_IDLE_MS", 1500, 0)
        settings = (os.getenv("DEEPINFER_DAO_FURNACE"), os.getenv(_TIMEOUT, "120000"))
        if not hasattr(state, "idle_key"):
            state.idle_key = object()
        key = state.idle_key
        state.pool = _cache._idle.take(key, settings, idle)
        reuse = 0
        try:
            result = call(name, refs)
            reuse = idle / 1000
            return result
        finally:
            pool = getattr(state, "pool", {})
            state.pool = {}
            _cache._idle.release(key, settings, pool, reuse)

    return invoke
