"""Keep thread-affine Python objects local to each Dao builder invocation."""
import os
from pathlib import Path

from ._matcher_runtime import _load

# Isolate the builder's pipes from nested matcher calls and from pool workers.
_host = _load("_attn_runtime")
_cache = _load("_cross_layer_runtime")
_timeout = "DEEPINFER_DAO_SO_BUILDER_TIMEOUT_MS"
_host._DRIVER = Path(__file__).with_name("so_matcher_builder.dao").resolve()
_host._TIMEOUT_SETTINGS[_host._DRIVER.name] = _timeout


def _request(api, obj, a, refs, op, arg=None, template=None):
    if op == "tokenizer_info":
        obj._tokenizer_info = api["TokenizerInfo"].from_huggingface(a["tokenizer"], vocab_size=a["vocab_size"])
    elif op == "save":
        setattr(obj, "_"+arg, a[arg])
    elif op == "bind_cpus":
        return int(bool(a["bind_cpus"]))
    elif op == "initializer":
        cpus = a["bind_cpus"]

        def _bind_cpu_affinity():
            invoke(api, "_bind_cpu_affinity", {"bind_cpus": cpus})
        refs["initializer"] = _bind_cpu_affinity
    elif op == "affinity":
        os.sched_setaffinity(0, set(a["bind_cpus"]))
    elif op == "nodes":
        refs["nodes"] = api["numa_nodes_for_logical_cpus"](a["bind_cpus"])
    elif op == "numa":
        return int(bool(api["bind_memory_numa"](refs["nodes"])))
    elif op == "warning":
        api["logger"].warning(arg, a["bind_cpus"])
    elif op == "bound":
        api["logger"].info(arg, a["bind_cpus"], refs["nodes"])
    elif op == "pool":
        obj._pool = api["ThreadPoolExecutor"](max_workers=a["max_workers"], initializer=refs.get("initializer"))
    elif op == "compiler":
        obj._compiler = obj._pool.submit(api["XGrammarCompiler"], obj._tokenizer_info, num_threads=arg).result()
    elif op == "created":
        api["logger"].info(arg, a["max_workers"], a["bind_cpus"])
    elif op == "has_replay":
        return int(bool(a["replay_tokens"]))
    elif op == "empty":
        refs[arg] = []
    elif op == "contains":
        return int(arg in a["so_args"])
    elif op == "invalid":
        raise ValueError(arg)
    elif op == "schema":
        refs["schema"] = a["so_args"]["schema"]
    elif op == "option":
        refs[arg] = a["so_args"].get(arg)
        return int(refs[arg] is not None)
    elif op == "validate":
        try:
            api["validate_trigger_bound"](refs["trigger_token_ids"], refs["bound_token_id"])
        except ValueError as exc:
            refs["invalid"] = exc
            return 0
        return 1
    elif op == "failed_task":
        refs["task"] = api["Future"]()
    elif op == "abort":
        refs["task"].set_result(api["XGrammarMatcher"].aborted_matcher(str(refs.pop("invalid"))))
    elif op == "submit_worker":
        # Snapshot bindings only. schema_type is intentionally looked up on the worker.
        captured = {k: refs[k] for k in ("self", "so_args", "schema", "trigger_token_ids",
                                         "bound_token_id", "replay_tokens")}

        def _build():
            return invoke(api, "_build", captured)
        refs["task"] = obj._pool.submit(_build)
    elif op == "wrap":
        refs["future"] = api["XGrammarMatcherFuture"](task=refs["task"])
    elif op == "compile":
        refs["ctx"] = obj._compiler.dispatch_and_compile(a["so_args"]["schema_type"], a["schema"])
    elif op == "from_compiled":
        refs["matcher"] = api["XGrammarMatcher"].from_compiled(
            refs["ctx"], obj._vocab_size, obj._eos_id, a["trigger_token_ids"], bound_token_id=a["bound_token_id"])
    elif op == "replay_iter":
        refs["tokens"] = iter(a["replay_tokens"])
    elif op == "next_token":
        try:
            refs["token"] = next(refs["tokens"])
        except StopIteration:
            return 0
        return 1
    elif op == "accept":
        return int(bool(refs["matcher"].accept_token(int(refs["token"]))))
    elif op == "rejected":
        raise RuntimeError(template.format(token=refs["token"], index=arg, length=len(a["replay_tokens"])))
    elif op == "build":
        refs["future"] = obj.build(a["so_args"], replay_tokens=a["replay_tokens"])
    elif op == "enqueue":
        obj._pending.append((a["seq"], refs["future"], a["on_ready"]))
    elif op == "has_pending":
        return int(bool(obj._pending))
    elif op == "count":
        refs["count"] = len(obj._pending)
    elif op == "pending_iter":
        refs["requests"] = iter(obj._pending)
    elif op == "next_request":
        try:
            item = next(refs["requests"])
        except StopIteration:
            return 0
        refs["seq"], refs["future"], refs["callback"] = item
        return 1
    elif op == "try_result":
        refs["matcher"] = refs["future"].try_result()
        return int(refs["matcher"] is not None)
    elif op == "retain":
        refs["pending"].append((refs["seq"], refs["future"], refs["callback"]))
    elif op == "attach":
        refs["seq"].so_matcher = refs["matcher"]
    elif op == "on_ready":
        refs["callback"](refs["seq"])
    elif op == "replace_pending":
        obj._pending = refs["pending"]
    elif op == "wait_pool":
        obj._pool.shutdown(wait=True)
    elif op == "release":
        refs["future"].release()
    elif op == "has_compiler":
        return int(obj._compiler is not None)
    elif op == "close":
        obj._compiler.close()
    elif op == "clear":
        setattr(obj, arg, None)
    elif op == "closed":
        api["logger"].info(arg)
    else:
        raise RuntimeError(f"Unknown builder callback: {op}")
    return 0


def _invoke(api, name, args):
    state = _host._ACTIVE
    level = getattr(state, "level", 0)
    session = _host._borrow(level)
    state.level = level + 1
    try:
        refs = dict(args, none=None, true=True, false=False, pending=[])
        session.send([name])
        while True:
            op, *values = session.receive()
            if op == "return":
                return refs[values[0]]
            session.send([_request(api, args.get("self"), args, refs, op, *values)])
    except BaseException:
        session.close()
        raise
    finally:
        state.level = level


def invoke(api, name, args):
    state = _host._ACTIVE
    if getattr(state, "level", 0):
        return _invoke(api, name, args)
    idle = _cache._setting("DEEPINFER_DAO_SO_BUILDER_IDLE_MS", 1500, 0)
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
