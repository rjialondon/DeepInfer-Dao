"""VL prefill 批准备：把各 seq 的 multi_modal_data 按 chunk 切片并 batch 成 InputMetadataVL 字段。"""

from __future__ import annotations

import bisect
import operator
from typing import Any

import numpy as np
import torch

from deepinfer import PLATFORM
from deepinfer.model_executor.layers.tilelang_ops.image_embed_ops import prepare_image_attn_pos_id
from deepinfer.model_executor.models.vision_encoder.downsample import prepare_downsample_metadata
from deepinfer.timer import cpu_timer
from deepinfer.utils import batch_tensor_dict_list
from deepinfer.ve.processor._segment_runtime import bind as _bind
from deepinfer.ve.schema import MM_IMAGE_KEYS, MM_IMAGE_SPAN_KEYS, MM_METADATA_KEYS, MM_TOKEN_KEYS, defer_expiring_pool_handles


def _chunk_bounds(seq_metadata: Any) -> tuple[int, int]:
    return _dao_invoke("_chunk_bounds", **locals())


def _slice_or_none(x: torch.Tensor | list | None, start: int | torch.Tensor, end: int | torch.Tensor) -> torch.Tensor | list | None:
    return _dao_invoke("_slice_or_none", **locals())


def _drop_image_metadata(metadata: dict) -> dict:
    return _dao_invoke("_drop_image_metadata", **locals())


@cpu_timer.record("chunk_inline_ve_metadata")
def _chunk_mm_metadata(metadata: dict, start_idx: int, end_idx: int) -> dict:
    """按 token 区间切出 inline VE 路径的 mm 元数据（浅拷贝，不改原 dict）。"""
    return _dao_invoke("_chunk_mm_metadata", **locals())


@cpu_timer.record("prepare_vl_inline_ve")
def prepare_input_metadata_vl(
    seq_metadata_list: list,
    aligner_downsample_ratio: int = -1,
) -> dict:
    return _dao_invoke("prepare_input_metadata_vl", **locals())


@cpu_timer.record("prepare_vl_raw_image_inputs")
def _prepare_raw_image_transform_inputs(multi_modal_dict: dict, total_image_patches: int) -> None:
    """在 CPU 准备有效图片的 raw 尺寸和 int64 字节前缀和，供 rgb_pad_to_patches 使用。"""
    return _dao_invoke("_prepare_raw_image_transform_inputs", **locals())


_ARITHMETIC = dict(add=operator.add, sub=operator.sub, mul=operator.mul, div=operator.floordiv)
_COMPARE = dict(eq=operator.eq, gt=operator.gt)


def _number(refs, obj):
    # Keep native scalars and large integers out of the JSON number channel.
    if type(obj) is int and -2147483648 <= obj <= 2147483647:
        return obj
    key = f"scalar_{len(refs)}"
    refs[key] = obj
    return key


def _value(refs, arg):
    return refs[arg] if isinstance(arg, str) else arg


def _advance(refs, source, target):
    try:
        refs[target] = next(refs[source])
    except StopIteration:
        return 0
    return 1


def _request(r, op, *args):
    if op in _ARITHMETIC:
        return _number(r, _ARITHMETIC[op](*[_value(r, v) for v in args]))
    if op in _COMPARE:
        return int(bool(_COMPARE[op](*[_value(r, v) for v in args])))
    if op == "number":
        return _number(r, r[args[0]])
    if op == "present":
        return int(r[args[0]] is not None)
    if op == "read":
        return _number(r, getattr(r["seq_metadata"], args[0]))
    if op == "bounds":
        r["bounds"] = (_value(r, args[0]), r["seq_metadata"].seqlen_k)
    elif op == "slice":
        r["view"] = r["x"][r["start"]:r["end"]]
    elif op == "keys":
        r["keys"] = iter({"images": MM_IMAGE_KEYS, "tokens": MM_TOKEN_KEYS, "spans": MM_IMAGE_SPAN_KEYS}[args[0]])
    elif op == "next_key":
        return _advance(r, "keys", "key")
    elif op == "clear_key":
        r["metadata"][r["key"]] = None
    elif op == "pop_key":
        r["metadata"].pop(r["key"])
    elif op == "item":
        r[args[0]] = r["metadata"][args[0]]
        return int(r[args[0]] is not None)
    elif op == "copy":
        r["metadata"] = r["metadata"].copy()
    elif op == "slice_token":
        key = r["key"]
        r["metadata"][key] = _slice_or_none(r["metadata"][key], r["start_idx"], r["end_idx"])
    elif op == "nonempty":
        return int(bool(r["end_idx"] > r["start_idx"]))
    elif op == "starts":
        r["starts"] = r["image_starts"].tolist()
    elif op == "ends":
        r["ends"] = (r["image_starts"] + r["image_lens"]).tolist()
    elif op == "bisect_right":
        return bisect.bisect_right(r["ends"], r["start_idx"])
    elif op == "bisect_left":
        return bisect.bisect_left(r["starts"], r["end_idx"])
    elif op == "range":
        r["range"] = args
    elif op == "slice_image":
        key, = args
        r["metadata"][key] = _slice_or_none(r["metadata"][key], *r["range"])
    elif op == "drop":
        r["metadata"] = _drop_image_metadata(r["metadata"])
    elif op == "raw_range":
        a, b = r["range"]
        offsets = r["metadata"]["cu_raw_bytes"]
        r["range"] = offsets[a], offsets[b]
    elif op == "pop":
        r[args[0]] = r["metadata"].pop(args[0], None)
        return int(r[args[0]] is not None)
    elif op == "get":
        r[args[0]] = r["metadata"].get(args[0])
        return int(r[args[0]] is not None)
    elif op == "clear":
        r["metadata"][args[0]] = None
    elif op == "set":
        r["metadata"][args[0]] = _value(r, args[1])
    elif op == "batch_begin":
        r.update(rows=iter(r["seq_metadata_list"]), chunks=[], valid=[], prefix=[0], all_crops=[], raw_sizes=[])
        return _number(r, r["aligner_downsample_ratio"])
    elif op == "next_seq":
        return _advance(r, "rows", "row")
    elif op == "chunk_bounds":
        r["bounds"] = _chunk_bounds(r["row"])
    elif op == "data":
        r["data"] = r["row"].multi_modal_data
        return int(r["data"] is not None)
    elif op == "profile":
        r["data"] = dict.fromkeys(MM_METADATA_KEYS)
    elif op == "chunk":
        r["metadata"] = _chunk_mm_metadata(r["data"], *r["bounds"])
    elif op == "tolist":
        r[args[0]] = r[args[0]].tolist()
    elif op == "collect":
        r["all_crops"].extend(r["images_spatial_crop"])
        r["crops"] = enumerate(r["images_spatial_crop"])
    elif op == "next_crop":
        if not _advance(r, "crops", "crop"):
            return 0
        r["index"], (r["width"], r["height"]) = r["crop"]
    elif op == "valid":
        r["valid"].append((r["width"], r["height"]))
    elif op == "prefix":
        r["prefix"].append(_value(r, args[0]))
    elif op == "size":
        r["raw_sizes"].append(r["images_input_size"][r["index"]])
    elif op == "append":
        r["chunks"].append(r["metadata"])
    elif op == "batch":
        r["metadata"] = batch_tensor_dict_list(r["chunks"])
    elif op == "defer":
        defer_expiring_pool_handles(r["seq_metadata_list"])
    elif op == "tensor":
        key, dtype = args
        source = {"images_valid_spatial_crop": "valid", "cu_seqlens_vit": "prefix", "images_input_size": "raw_sizes"}[key]
        r["metadata"][key] = torch.from_numpy(np.asarray(r[source], dtype=np.dtype(dtype)))
    elif op == "is_npu":
        return int(bool(PLATFORM.is_npu))
    elif op == "tail":
        r["metadata"]["vit_attn_cu_seqlens"] = r["prefix"][1:]
    elif op == "duplicate":
        r["metadata"]["vit_attn_cu_seqlens"] = r["metadata"]["vit_attn_cu_seqlens"] * 2
    elif op == "has_raw":
        return int(bool(r["raw_sizes"]))
    elif op == "raw_inputs":
        _prepare_raw_image_transform_inputs(r["metadata"], _value(r, args[0]))
    elif op == "device":
        r["device"] = r["metadata"]["images_spatial_crop"].device
    elif op == "move":
        key, = args
        r["metadata"][key] = r[key].to(r["device"], non_blocking=True)
    elif op == "downsample":
        r["metadata"]["image_downsample_metadata"] = prepare_downsample_metadata(
            r["all_crops"], r["aligner_downsample_ratio"], r["device"]
        )
    elif op == "positions":
        m = r["metadata"]
        m["images_global_attn_pos_id"] = prepare_image_attn_pos_id(
            m["images_valid_spatial_crop"], m["cu_seqlens_vit"], _value(r, args[0])
        )
    elif op == "target":
        r["metadata"] = r["multi_modal_dict"]
    elif op == "size_count":
        return int(r["images_input_size"].numel() != 0)
    elif op == "sizes64":
        r["sizes"] = r["images_input_size"].numpy().astype(np.int64, copy=False)
    elif op == "area":
        r["area"] = r["sizes"][:, args[0]] * r["sizes"][:, args[1]]
    elif op == "channels":
        r["bytes"] = r["area"] * args[0]
    elif op == "allocate":
        r["offsets"] = np.empty(r["images_input_size"].shape[0] + 1, dtype=np.int64)
        r["offsets"][0] = args[0]
    elif op == "cumsum":
        np.cumsum(r["bytes"], out=r["offsets"][1:])
    elif op == "sizes32":
        r["metadata"]["image_raw_sizes"] = torch.from_numpy(r["sizes"].astype(np.int32))
    elif op == "offsets64":
        r["metadata"]["cu_raw_bytes"] = torch.from_numpy(r["offsets"])
    else:
        raise RuntimeError(f"Unknown VL request: {op}")
    return 1


_dao_invoke = _bind(__file__, _request)
