from __future__ import annotations

from dataclasses import dataclass
from typing import Self

import torch

from ._model_output_runtime import invoke as _dao_invoke


@dataclass(frozen=True, slots=True)
class CausalLMForwardOutput:
    hidden_states: torch.Tensor
    """Input of the lm_head. Shape: [num_tokens, hidden_size]."""

    def narrow(self, num_tokens: int) -> Self:
        _arguments = {"self": self, "num_tokens": num_tokens}
        del self, num_tokens
        return _dao_invoke(globals(), "CausalLMForwardOutput.narrow", _arguments)

    def copy_(self, src: Self) -> None:
        _arguments = {"self": self, "src": src}
        del self, src
        return _dao_invoke(globals(), "CausalLMForwardOutput.copy_", _arguments)
