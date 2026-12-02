from contextlib import ExitStack
from pathlib import Path


def engram_op(host, op, args):
    if not op.startswith("engram."):
        raise NotImplementedError(op)
    if op == "engram.require_safetensors":
        from safetensors import safe_open
        return 0
    if op == "engram.present":
        return int(host.get(args[0]) is not None)
    if op == "engram.flag":
        return int(bool(getattr(host.get(args[0]), "is_engram", False)))
    if op == "engram.element_size":
        return host.get(args[0]).data.element_size()
    if op == "engram.row_start":
        return int(getattr(host.get(args[0]), "row_start", 0))
    if op == "engram.param_dim":
        param, dimension = args
        return host.get(param).data.shape[dimension]
    if op == "engram.open":
        import torch
        from safetensors import safe_open
        directory, shard = args
        context = ExitStack()
        host.stack.callback(context.close)
        context.enter_context(torch.device("cpu"))
        handle = context.enter_context(safe_open(str(Path(directory) / shard), framework="pt", device="cpu"))
        return host.put((context, handle))
    if op == "engram.keys":
        return list(host.get(args[0])[1].keys())
    if op == "engram.view":
        handle, key = args
        return host.put(host.get(handle)[1].get_slice(key))
    if op == "engram.view_shape":
        return list(host.get(args[0]).get_shape())
    if op == "engram.slice":
        view, start, stop = args
        return host.put(host.get(view)[start:stop])
    if op == "engram.scale_on_device":
        scale, param = args
        return host.put(host.get(scale).to(device=host.get(param).sf.device))
    if op == "engram.copy_weight":
        param, start, stop, weight = args
        host.get(param).data[start:stop].copy_(host.get(weight))
    elif op == "engram.copy_sf":
        param, start, stop, scale = args
        host.get(param).sf.data[start:stop].copy_(host.get(scale))
    elif op == "engram.zero_tail":
        param, start = args
        host.get(param).data[start:].zero_()
    elif op == "engram.unit_tail":
        param, start = args
        host.get(param).sf.data[start:].fill_(1)
    elif op == "engram.close":
        host.get(args[0])[0].close()
    else:
        raise NotImplementedError(op)
    return 0
