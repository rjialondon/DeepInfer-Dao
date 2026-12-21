"""Keep live tensor views, native metadata, CUDA events and matcher objects on their owning thread."""
import os
from pathlib import Path

from ._matcher_runtime import _load

_host = _load("_attn_runtime")
_cache = _load("_cross_layer_runtime")
_timeout = "DEEPINFER_DAO_SO_MASK_TIMEOUT_MS"
_host._DRIVER = Path(__file__).with_name("mask.dao").resolve()
_host._TIMEOUT_SETTINGS[_host._DRIVER.name] = _timeout


def _request(api, args, refs, op, *values):
    obj = args["self"]
    torch = api["torch"]
    if op == "save_vocab":
        obj.vocab_size = args["vocab_size"]
    elif op == "nextn":
        return args["nextn"]
    elif op == "max_seqs":
        return args["max_num_seqs"]
    elif op == "capacity":
        obj.capacity = values[0]
    elif op == "capacity_value":
        return obj.capacity
    elif op == "buffer":
        obj.register_buffer(values[0], None, persistent=False)
    elif op == "unset":
        setattr(obj, values[0], None)
    elif op == "blacklist":
        refs["blacklist"] = api["envs"].DEEPINFER_DECODE_TOKEN_BLACKLIST
        return int(bool(refs["blacklist"]))
    elif op == "vocab_size":
        return obj.vocab_size
    elif op == "parse_values":
        from deepinfer.model_executor.utils import parse_values
        refs["ids"] = parse_values(refs["blacklist"], values[0], values[1], env_key=values[2])
    elif op == "upload":
        obj.blacklist = torch.tensor(refs["ids"], dtype=torch.long).cuda()
    elif op == "present":
        return int(getattr(obj, values[0]) is not None)
    elif op == "full":
        obj.bitmask = torch.full((obj.capacity, values[0]), values[1], dtype=torch.int32, device="cpu", pin_memory=True)
    elif op == "zeros":
        obj.row_mask = torch.zeros(obj.capacity, dtype=torch.bool, device="cpu", pin_memory=True)
    elif op == "event":
        obj.read_done = torch.cuda.Event()
    elif op == "require":
        if getattr(obj, values[0]) is None:
            raise AssertionError
    elif op == "zero":
        obj.row_mask.zero_()
    elif op == "record":
        obj.read_done.record(torch.cuda.current_stream())
    elif op == "pending":
        obj.pending_read = obj.read_done
    elif op == "query":
        return int(bool(obj.pending_read.query()))
    elif op == "sync":
        obj.pending_read.synchronize()
    elif op == "wait_for_read":
        obj.wait_for_read()
    elif op == "reset":
        obj.reset()
    elif op == "total_q":
        return args["sampler_inputs"].selected_token_indices.numel()
    elif op == "invalid":
        raise AssertionError
    elif op == "has_metadata":
        return int(args["seq_metadata_list"] is not None)
    elif op == "prepare_so_rows":
        refs["so_rows"] = api["prepare_so_rows"](args["seq_metadata_list"])
        return int(refs["so_rows"] is not None)
    elif op == "views":
        refs["mask"] = obj.bitmask[:values[0]]
        refs["flags"] = obj.row_mask[:values[0]]
        refs["active"], refs["statuses"] = refs["so_rows"]
    elif op == "prompt":
        return int(bool(args["is_prompt"]))
    elif op == "rows":
        refs["rows"] = iter(args["seq_metadata_list"])
    elif op == "next_row":
        try:
            refs["row"] = next(refs["rows"])
        except StopIteration:
            return 0
    elif op == "row_length":
        return refs["row"].seqlen_q
    elif op == "next_active":
        if "items" not in refs:
            refs["items"] = iter(refs["active"])
        try:
            item = next(refs["items"])
        except StopIteration:
            return 0
        refs["index"], refs["seq"] = item
    elif op == "index":
        return refs["index"]
    elif op == "length":
        return refs["seq"].seqlen_q
    elif op == "chunk":
        return int(refs["seq"].last_output_token == -1)
    elif op == "matcher":
        refs["matcher"] = refs["seq"].so_matcher
        return int(refs["matcher"] is not None)
    elif op == "warning":
        api["logger"].warning(values[0], refs["seq"].request_id)
    elif op == "aborted":
        return int(bool(refs["matcher"].is_aborted()))
    elif op in ("guard", "end_guard"):
        refs["guarded"] = op == "guard"
    elif op == "is_status":
        return int(refs["statuses"][refs["index"]] == values[0])
    elif op == "set_status":
        refs["statuses"][refs["index"]] = values[0]
    elif op == "accepted_tokens":
        seq = refs["seq"]
        refs["tokens"] = iter(seq.last_accepted_token + [seq.last_output_token])
    elif op == "draft_tokens":
        refs["tokens"] = iter(refs["seq"].last_next_n_token)
    elif op == "next_token":
        try:
            refs["token"] = next(refs["tokens"])
        except StopIteration:
            return 0
    elif op == "accept":
        return int(bool(refs["matcher"].accept_token(refs["token"])))
    elif op == "rejected":
        raise RuntimeError(values[0].format(refs["token"]))
    elif op == "unexpected":
        raise RuntimeError(values[0].format(refs["statuses"][refs["index"]]))
    elif op == "constrained":
        return int(bool(refs["matcher"].constrained()))
    elif op == "fill":
        result = refs["matcher"].fill_vocab_mask(refs["mask"], values[0])
        return int(bool(result)) if __debug__ else 1
    elif op == "assertion":
        raise AssertionError(values[0].format(*values[1:]))
    elif op == "mark":
        refs["flags"][values[0]] = True
    elif op == "rollback":
        refs["matcher"].rollback(values[0])
    else:
        raise RuntimeError(f"Unknown mask callback: {op}")
    return 1


def _run(api, name, args, session):
    refs = {"none": None}
    session.send([name, int(__debug__)])
    while True:
        op, *values = session.receive()
        if op == "return":
            key, = values
            return refs[key]
        try:
            reply = _request(api, args, refs, op, *values)
        except Exception:
            if not refs.get("guarded"):
                raise
            # Keep the original exception active for logger.exception. Only the
            # current request's matcher operations are inside this boundary.
            refs["guarded"] = False
            session.send([-1])
            action, message, reason = session.receive()
            if action != "abort":
                raise RuntimeError(f"Invalid mask error response: {action}")
            api["logger"].exception(message, refs["seq"].request_id, refs["statuses"][refs["index"]])
            refs["matcher"].set_aborted(reason)
            reply = 1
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
    state = _host._ACTIVE
    if getattr(state, "level", 0):
        return _invoke(api, name, args)
    idle = _cache._setting("DEEPINFER_DAO_SO_MASK_IDLE_MS", 1500, 0)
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
