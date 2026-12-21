"""Structured-output mask buffers, request preparation, and host-read synchronization."""

from __future__ import annotations

import torch
import torch.nn as nn

from deepinfer import envs
from deepinfer._C.engine import prepare_so_rows  # pyright: ignore[reportMissingModuleSource]
from deepinfer.logger import init_logger
from deepinfer.model_executor.sampling_inputs import SamplerInputs
from deepinfer.sequence import SequenceMetadata
from deepinfer.timer import cpu_timer

from ._mask_runtime import invoke as _dao_invoke

logger = init_logger(__name__)


class SoMaskBuffer(nn.Module):
    """Own reusable CPU masks; apply kernels read the bitmask directly.

    Registered buffers share the model lifetime. SO bitmasks are separate
    from the fixed blacklist token IDs, which are applied with index_fill_.
    Rows are indexed by gathered sampling token. Inactive rows may retain stale
    bitmasks and must not be read by kernels.
    """

    bitmask: torch.Tensor | None  # [capacity, ceil(vocab_size / 32)], int32, pinned CPU
    row_mask: torch.Tensor | None  # [capacity], bool, pinned CPU

    def __init__(self, vocab_size: int, max_num_seqs: int, nextn: int) -> None:
        super().__init__()
        return _dao_invoke(globals(), "__init__", locals())

    def allocate(self) -> None:
        """Allocate pinned source buffers and host-read completion event once."""
        return _dao_invoke(globals(), "allocate", locals())

    def reset(self) -> None:
        """Reset row controls, including padding; inactive bitmasks need no fill."""
        return _dao_invoke(globals(), "reset", locals())

    def record_read(self) -> None:
        """Record eager completion after apply; graph replay records its own event."""
        return _dao_invoke(globals(), "record_read", locals())

    def wait_for_read(self) -> None:
        """Wait for the last device reader before CPU matchers overwrite masks."""
        return _dao_invoke(globals(), "wait_for_read", locals())

    @cpu_timer.record("prepare_so_masks")  # _get_so_mask
    def prepare_so_masks(
        self,
        sampler_inputs: SamplerInputs,
        seq_metadata_list: list[SequenceMetadata] | None,
        *,
        is_prompt: bool,
    ) -> list[int] | None:
        """Advance matchers, fill pinned masks, and return native-layout SO status.

        Reset all row controls, including padding. Inactive bitmasks need no fill.
        No GPU tensor values are read back.
        """
        return _dao_invoke(globals(), "prepare_so_masks", locals())


if "__static_attributes__" in vars(SoMaskBuffer):
    SoMaskBuffer.__static_attributes__ = (
        "bitmask", "blacklist", "capacity", "pending_read", "read_done", "row_mask", "vocab_size"
    )
