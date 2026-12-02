def expert_op(host, op, args):
    """Native object, tensor and topology operations used by the expert loader."""
    if not op.startswith("expert."):
        raise NotImplementedError(op)
    if op == "expert.rank":
        from deepinfer.model_executor.parallel_utils.parallel_state import PG
        return PG.expert_parallel_group().rank()
    if op == "expert.initial_map":
        from deepinfer.model_executor.eplb import get_initial_global_physical_to_logical_map
        return get_initial_global_physical_to_logical_map(*args)
    if op == "expert.sorted_layers":
        # The second element is the opaque module handle. Preserve ties in traversal order.
        return [pair[1] for pair in sorted(args[0], key=lambda pair: pair[0])]
    if op == "expert.tuple_repr":
        return str(tuple(args[0]))
    if op == "expert.slice":
        sequence, start, stop = args
        return sequence[start:stop]
    obj = host.get(args[0])
    if op == "expert.identity":
        return str(id(obj))
    if op == "expert.modules":
        return [host.put(child) for child in obj.modules()]
    if op == "expert.is_fused":
        from deepinfer.model_executor.models.v4_modules.moe import FusedExperts
        return int(isinstance(obj, FusedExperts))
    if op == "expert.integer_attr":
        key = args[1]
        if key not in ("layer_id", "n_logical_routed_experts", "n_routed_experts", "n_local_routed_experts"):
            raise ValueError(key)
        return int(getattr(obj, key))
    if op == "expert.weight_identity":
        if args[1] not in ("linear1", "linear2"):
            raise ValueError(args[1])
        return str(id(getattr(obj, args[1]).weight))
    if op == "expert.shape":
        return list(obj.shape)
    if op == "expert.shape_repr":
        return str(obj.shape)
    if op == "expert.dtype":
        return str(obj.dtype)
    if op == "expert.sf":
        return host.put(obj.sf)
    if op == "expert.device":
        return host.put(obj.device)
    if op == "expert.data_row":
        return host.put(obj.data[args[1]])
    if op == "expert.row":
        return host.put(obj[args[1]])
    if op == "expert.view_as_dtype":
        return host.put(obj.view(host.get(args[1]).dtype))
    if op == "expert.copy":
        obj.copy_(host.get(args[1]))
        return 0
    if op == "expert.mark_mxfp4":
        obj.mxfp4 = True
        return 0
    raise NotImplementedError(op)
