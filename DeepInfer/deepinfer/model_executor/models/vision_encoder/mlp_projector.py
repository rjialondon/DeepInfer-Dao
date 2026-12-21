"""Vision-language aligner；视觉前向直接调用 aligner.layers(x)。"""

from __future__ import annotations

import torch
from torch import nn

from deepinfer import AttrDict
from deepinfer.model_executor.models.vision_encoder.vit import _linear
from deepinfer.ve.processor._segment_runtime import bind as _bind


class _ProjectorLinear(nn.Linear):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _dao_invoke("forward", self=self, x=x)


class MlpProjector(nn.Module):
    def __init__(self, cfg: AttrDict) -> None:
        super().__init__()
        return _dao_invoke("__init__", self=self, cfg=cfg)


def _request(r, op, *args):
    owner = r["self"]
    if op == "config":
        owner.cfg = r["cfg"]
        r["modules"] = []
        return int(__debug__)
    if op == "projector":
        return int(bool(r["cfg"].projector_type == args[0]))
    if op == "unsupported":
        raise AssertionError(f"仅支持 downsample_mlp_gelu aligner，got {r['cfg'].projector_type}")
    if op == "read":
        r[args[1]] = getattr(r["cfg"], args[0])
    elif op == "dimension":
        n = r[args[0]]
        return n if type(n) is int and 0 <= n <= 2147483647 else -1
    elif op == "width":
        r["left"] = args[0]
    elif op == "multiply":
        r["left"] = r["left"] * r["ratio"]
    elif op == "linear":
        r["modules"].append(_ProjectorLinear(r["left"], r["right"]))
    elif op == "gelu":
        r["modules"].append(nn.GELU())
    elif op == "range":
        r["depth"] = iter(range(args[0], r["cfg"].depth - args[1]))
    elif op == "next":
        return int(next(r["depth"], None) is not None)
    elif op == "install":
        owner.layers = nn.Sequential(*r["modules"])
    elif op == "parameter":
        r[args[0]] = getattr(owner, args[0])
    elif op == "project":
        r["output"] = _linear(r["x"], r["weight"], r["bias"])
    else:
        raise RuntimeError(f"Unknown projector request: {op}")
    return 1


_dao_invoke = _bind(__file__, _request)
