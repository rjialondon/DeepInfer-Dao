"""Keep configuration objects, tensors and callbacks in the caller's Python frame."""
import importlib.util
import os
from pathlib import Path

_directory = Path(__file__).resolve().parent


def _load(name):
    path = _directory / "models/v4_modules" / (name + ".py")
    spec = importlib.util.spec_from_file_location(__name__ + "." + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Isolated instances keep driver paths, nested sessions and fork cleanup separate.
_host = _load("_attn_runtime")
_cache = _load("_cross_layer_runtime")
_timeout = "DEEPINFER_DAO_MODEL_METADATA_TIMEOUT_MS"
_host._DRIVER = _directory / "model_metadata_utils.dao"
_host._TIMEOUT_SETTINGS[_host._DRIVER.name] = _timeout


def _evaluate(namespace, arguments, session):
    # Only handles, lengths and predicates cross the pipe. Handles expire at return.
    objects = dict(arguments)
    objects.update(none=None, false=False, true=True, zero=0, one=1, window=(-1, -1),
                   empty=[], mapping={}, off="off",
                   list=list, set=set, sorted=sorted, bool=bool, any=any)

    def ref(key):
        return objects[key] if key in objects else namespace[key]

    def execute(op, x, *args):
        if op == "literal":
            return x
        if op == "error":
            if x == "value":
                raise ValueError(args[0])
            if x == "assert":
                raise AssertionError(*args)
            if x == "unique":
                raise AssertionError(args[0] + str(ref(args[1])))
            raise RuntimeError(f"unknown metadata exception {x}")
        obj = ref(x)
        if op == "attr":
            return getattr(obj, args[0], *(ref(k) for k in args[1:]))
        if op == "get":
            return obj.get(args[0], ref(args[1]))
        if op == "setattr":
            return setattr(obj, args[0], ref(args[1]))
        if op == "call":
            return obj(*(ref(k) for k in args))
        if op == "method":
            return getattr(obj, args[0])(*(ref(k) for k in args[1:]))
        if op == "tuple":
            return (obj, *(ref(k) for k in args))
        if op == "item":
            return obj[ref(args[0])]
        if op == "index":
            return obj[args[0]]
        if op == "len":
            return len(obj)
        if op == "project":
            return [getattr(row, args[0]) for row in obj]
        if op == "column":
            return [getattr(row, args[0], ref(args[1])) for row in obj]
        if op == "flag_column":
            return [bool(getattr(row, args[0], ref(args[1]))) for row in obj]
        if op == "positive_column":
            return [getattr(row, args[0], ref(args[1])) > 0 for row in obj]
        if op == "unzip":
            # Consume the original iterator once, preserving tuple unpacking and order.
            if args:
                return [getattr(row, args[0]) for _, _, row in obj]
            return [row for _, _, row in obj]
        if op == "unpack2":
            a, b = obj
            return a, b
        if op == "unpack3":
            a, b, c = obj
            return a, b, c
        if op == "less":
            return obj < ref(args[0])
        raise RuntimeError(f"unknown metadata operation {op}")

    def predicate(op, x, *args):
        obj = ref(x)
        if op == "truth":
            return bool(obj)
        if op == "missing":
            return obj is None
        if op == "positive":
            return obj > 0
        if op == "equal":
            return obj == ref(args[0])
        if op == "different":
            return obj != ref(args[0])
        if op == "contains":
            return args[0] in obj
        if op == "subset":
            return set(obj) <= set(args)
        raise RuntimeError(f"unknown metadata predicate {op}")

    token = 0
    while True:
        op, *args = session.receive()
        if op == "return":
            return ref(args[0])
        if op == "test":
            reply = int(bool(predicate(*args)))
        elif op == "count":
            reply = len(ref(args[0]))
        else:
            token += 1
            objects[token] = execute(op, *args)
            reply = token
        session.send([reply])


def _invoke(namespace, name, arguments):
    # A property or an overridden method can re-enter while the outer driver waits.
    level = getattr(_host._ACTIVE, "level", 0)
    session = _host._borrow(level)
    _host._ACTIVE.level = level + 1
    try:
        session.send([name, int(__debug__)])
        return _evaluate(namespace, arguments, session)
    except BaseException:
        session.close()
        raise
    finally:
        _host._ACTIVE.level = level


def invoke(namespace, name, arguments):
    state = _host._ACTIVE
    if getattr(state, "level", 0):
        return _invoke(namespace, name, arguments)
    idle = _cache._setting("DEEPINFER_DAO_MODEL_METADATA_IDLE_MS", 1500, 0)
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
