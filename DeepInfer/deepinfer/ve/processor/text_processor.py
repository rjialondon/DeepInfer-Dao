"""文本段处理：引擎请求的文本段只携带长度（TextLengthInput），token 本体在 engine 侧。"""

from __future__ import annotations

import torch

from deepinfer.ve.processor.common import BaseProcessor, TextLengthInput

from ._segment_runtime import bind as _bind


def _request(refs, op, key, field, dtype):
    if op != "zeros":
        raise RuntimeError(f"Unknown text request: {op}")
    refs["result"] = {key: torch.zeros(getattr(refs["text_input"], field), dtype=getattr(torch, dtype))}
    return 1


_dao_invoke = _bind(__file__, _request)


class TextTokenProcessor(BaseProcessor):
    def process(self, text_input: TextLengthInput) -> dict:
        return _dao_invoke("process", text_input=text_input)
