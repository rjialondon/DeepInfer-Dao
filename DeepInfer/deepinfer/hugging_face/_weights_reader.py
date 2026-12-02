"""Filesystem and PyTorch primitives used by the Dao tensor reader."""
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path


class _ReaderFiles:
    def __init__(self, root):
        self.root = Path(root)
        self.stack = ExitStack()
        self.handles = {}
        self.pending = {}
        self.data = None

    def close(self):
        self.data = None
        self.pending.clear()
        self.stack.close()


def _shape(host, reference):
    state, shard, key = reference
    return host.get(state).handles[shard][1][key]["shape"]


def _entry(files, state, shard, key):
    entry = files.handles[shard][1][key]
    value = {}
    if "dtype" in entry:
        value["dtype"] = entry["dtype"]
    if "shape" in entry:
        # Keep the original shape in the cached header, including integers outside the furnace range.
        value["shape"] = [state, shard, key]
    if "data_offsets" in entry:
        offsets = entry["data_offsets"]
        wide = (isinstance(offsets, list)
                and any(type(i) is int and not -(1 << 63) <= i < 1 << 63 for i in offsets))
        value["wide_offsets"] = int(wide)
        value["data_offsets"] = [hex(i) if type(i) is int else i for i in offsets] if wide else offsets
    return value


def reader_op(host, op, args):
    if not op.startswith("reader."):
        raise NotImplementedError(op)
    method = op.removeprefix("reader.")
    if method == "new":
        files = _ReaderFiles(args[0])
        host.stack.callback(files.stack.close)
        return host.put(files)
    if method == "drop":
        host.drop(args[0])
        return 0
    if method == "close":
        files = host.get(args[0])
        files.close()
        host.drop(args[0])
        return 0
    if method in {"cached", "open", "prefix", "discard", "json", "bounds", "select", "entry", "seek", "readinto"}:
        state, shard, *params = args
        files = host.get(state)
        if method == "cached":
            return int(shard in files.handles)
        if method == "open":
            resource = files.stack.enter_context((files.root / shard).open("rb"))
            files.pending[shard] = resource
            return os.fstat(resource.fileno()).st_size
        if method == "prefix":
            return list(files.pending[shard].read(8))
        if method == "discard":
            files.pending.pop(shard, None)
            return 0
        if method == "json":
            header_size, data_start, size = params
            resource = files.pending.pop(shard)
            header = json.loads(resource.read(header_size))
            files.handles[shard] = (resource, header, data_start, size)
            return 0
        if method == "bounds":
            return list(files.handles[shard][2:])
        if method == "select":
            header = files.handles[shard][1]
            return [name for name in params[0] if name in header]
        if method == "entry":
            return _entry(files, state, shard, params[0])
        if method == "seek":
            return files.handles[shard][0].seek(params[0])
        return files.handles[shard][0].readinto(memoryview(files.data)[params[0]:])
    if method == "allocate":
        host.get(args[0]).data = bytearray(args[1])
        return 0
    if method == "clear":
        host.get(args[0]).data = None
        return 0
    if method == "unpack_pair":
        first, second = args[0]
        return [first, second]
    if method == "repr":
        return repr(args[0])
    if method == "prod_bytes":
        value = math.prod(_shape(host, args[0])) * args[1]
        return hex(value) if type(value) is int and value.bit_length() > 63 else str(value)
    import torch
    if method == "width":
        return getattr(torch, args[0]).itemsize
    if method == "empty":
        shape, dtype, device = args
        return host.put(torch.empty(_shape(host, shape), dtype=getattr(torch, dtype), device=host.get(device)))
    if method == "frombuffer":
        files = host.get(args[0])
        data, files.data = files.data, None
        with torch.device("cpu"):
            return host.put(torch.frombuffer(data, dtype=getattr(torch, args[1])))
    if method == "reshape":
        return host.put(host.get(args[0]).reshape(_shape(host, args[1])))
    if method == "to_device":
        return host.put(host.get(args[0]).to(device=host.get(args[1])))
    if method == "cat":
        return host.put(torch.cat([host.get(i) for i in args[0]], dim=args[1]))
    if method == "dtype":
        return str(host.get(args[0]).dtype)
    if method == "view":
        return host.put(host.get(args[0]).view(getattr(torch, args[1])))
    if method == "to_dtype":
        return host.put(host.get(args[0]).to(getattr(torch, args[1])))
    if method == "sub":
        return host.put(host.get(args[0]) - args[1])
    if method == "ones_like":
        return host.put(torch.ones_like(host.get(args[0]), dtype=getattr(torch, args[1])))
    if method == "ldexp":
        return host.put(torch.ldexp(host.get(args[0]), host.get(args[1])))
    raise NotImplementedError(op)
