import operator

import numpy as np
import torch

from deepinfer.ve.processor._segment_runtime import bind as _bind


def prepare_downsample_metadata(crops: list[tuple[int, int]], ratio: int, device: torch.device) -> torch.Tensor:
    """Pack int64 input/output patch prefixes and output image IDs, retaining zero crop rows."""
    return _dao_invoke("prepare_downsample_metadata", crops=crops, ratio=ratio, device=device)


def downsample_with_metadata(
    features: torch.Tensor,
    crops: torch.Tensor,
    ratio: int,
    num_downsampled: int,
    metadata: torch.Tensor,
    mode: str,
) -> torch.Tensor:
    """Concatenate or mean-pool ratio × ratio patch groups using precomputed GPU metadata."""
    return _dao_invoke("downsample_with_metadata", **locals())


_MATH = dict(add=operator.add, sub=operator.sub, mul=operator.mul, div=operator.floordiv)


def _number(r, value):
    if type(value) is int and -2147483648 <= value <= 2147483647:
        return value
    slot = f"scalar_{len(r)}"
    r[slot] = value
    return slot


def _value(r, key):
    return r[key] if isinstance(key, str) else key


def _request(r, op, *args):
    if op == "number":
        return _number(r, r[args[0]])
    if op in _MATH:
        return _number(r, _MATH[op](_value(r, args[0]), _value(r, args[1])))
    if op == "begin":
        r[args[0]] = []
        r["it"] = iter(r["crops"])
    elif op == "next_crop":
        try:
            pair = next(r["it"])
        except StopIteration:
            return 0
        r["w"], r["h"] = pair
    elif op == "append":
        r[args[0]].append(_value(r, args[1]))
    elif op == "size":
        return len(r["crops"])
    elif op == "sum":
        return _number(r, sum(r["downsampled"]))
    elif op == "empty":
        r["packed"] = np.empty(_value(r, args[0]), dtype=np.dtype(args[1]))
    elif op == "zero":
        r["packed"][args[0]] = 0
    elif op == "prefix":
        seq, start, end = args
        np.cumsum(r[seq], out=r["packed"][start:end])
    elif op == "ids":
        r["packed"][args[0]:] = np.repeat(np.arange(len(r["crops"]), dtype=np.dtype(args[1])), r["downsampled"])
    elif op == "transfer":
        r["output"] = torch.from_numpy(r["packed"]).to(r["device"], non_blocking=True)
    elif op == "ops":
        from deepinfer.model_executor.layers.tilelang_ops import ops
        r["ops"] = ops
    elif op == "match":
        return int(r["mode"] in args)
    elif op == "bad_mode":
        raise ValueError(f"Unsupported downsample mode: {r['mode']}")
    elif op == "dim":
        r["dim"] = r["features"].shape[-1]
        return _number(r, r["dim"])
    elif op == "allocate":
        x = r["features"]
        r["output"] = torch.empty((r["num_downsampled"], _value(r, args[0])), dtype=x.dtype, device=x.device)
        return int(bool(r["num_downsampled"]))
    elif op == "view":
        r["crops"] = r["crops"].view(*args)
        return r["crops"].shape[0]
    elif op == "kernel":
        r["kernel"] = r["ops"].batch_downsample_tl(r["ratio"], r["dim"], bool(args[0]), r["features"].dtype)
        r["concat"], r["pool"] = None, r["output"]
    elif op == "tail":
        r["ids"] = r["metadata"][args[0]:]
    elif op == "middle":
        r["down"] = r["metadata"][args[0]:args[1]]
    elif op == "head":
        r["up"] = r["metadata"][:args[0]]
    elif op == "reshape":
        r["concat"] = r["output"].view(r["num_downsampled"], r["dim"], r["ratio"], r["ratio"])
        r["pool"] = None
    elif op == "launch":
        r["kernel"](r["features"], r["ids"], r["crops"], r["down"], r["up"], r["concat"], r["pool"])
    else:
        raise RuntimeError(f"Unknown downsample request: {op}")
    return 1


_dao_invoke = _bind(__file__, _request)
