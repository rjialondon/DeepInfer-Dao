"""segments → tensor_dict 的多模态转换：每段路由到对应模态 processor，产物合并。"""

from __future__ import annotations

import torch

from deepinfer.ve.processor.common import BaseProcessor, ImageInput, SegmentInput, TextLengthInput, merge_tensor_dicts

from ._segment_runtime import bind as _bind


def _request(refs, op, *args):
    owner = refs["self"]
    if op == "assign":
        setattr(owner, args[0], refs[args[0]])
    elif op == "route":
        cls, field = args
        refs["routes"][globals()[cls]] = refs[field]
    elif op == "install":
        setattr(owner, args[0], refs["routes"])
    elif op == "seed":
        key, dtype = args
        refs["parts"] = [{key: torch.zeros(0, dtype=getattr(torch, dtype))}]
    elif op == "segments":
        refs["it"] = iter(refs["seg"].segments)
    elif op == "next":
        try:
            refs["segment"] = next(refs["it"])
        except StopIteration:
            return 0
    elif op == "select":
        refs["processor"] = getattr(owner, args[0])[type(refs["segment"])]
    elif op == "process":
        refs["part"] = refs["processor"].process(refs["segment"])
    elif op == "append":
        refs["parts"].append(refs.pop("part"))
    elif op == "merge":
        refs["result"] = merge_tensor_dicts(refs["parts"])
    else:
        raise RuntimeError(f"Unknown segment request: {op}")
    return 1


_dao_invoke = _bind(__file__, _request)


class MMProcessor:
    def __init__(
        self,
        text_token_processor: BaseProcessor = None,
        image_processor: BaseProcessor = None,
    ) -> None:
        _dao_invoke("__init__", self=self, routes={}, text_token_processor=text_token_processor,
                    image_processor=image_processor)

    def convert_segments_to_tensor_dict(self, seg: SegmentInput) -> dict:
        """每个分段调用该模态对应的 processor，同名 tensor 合并。"""
        return _dao_invoke("convert_segments_to_tensor_dict", self=self, seg=seg)
