# SPDX-License-Identifier: Apache-2.0
# Derived from vLLM; modified by DeepSeek.

"""Coordinate target sampling and MTP draft generation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from deepinfer import envs
from deepinfer.model_executor.input_metadata import InputMetadata
from deepinfer.model_executor.layers.target_sampling import TargetSampling
from deepinfer.model_executor.sampling_inputs import MTPDecodeInput, MTPDriverInput, MTPSamplingInput, SamplerInputs
from deepinfer.model_executor.utils import Movable
from deepinfer.sequence import SamplerOutput, SequenceMetadata
from deepinfer.worker.cache_engine import GPUCacheInterface

from ._sampler_runtime import invoke as _dao_invoke

if TYPE_CHECKING:
    from deepinfer.model_executor.models.mtp.dflash import DFlash


class Sampler(nn.Module):
    """顺序执行 target sampling 和 MTP draft generation。

    NOTE MTP info pool 存在跨 step 的写后读依赖：本轮 verification 读取上一轮 DFlash 写入的 pool；
    二者 cuda graph replay 当前位于同一 stream，执行顺序由 stream 保证。
    """

    def __init__(self, vocab_size: int, max_num_seqs: int) -> None:
        _arguments = {
            "self": self,
            "vocab_size": vocab_size,
            "max_num_seqs": max_num_seqs,
        }
        # Keep the defining class cell for zero-argument super().
        _arguments["$super"] = lambda self=self: super()
        del self, vocab_size, max_num_seqs
        return _dao_invoke(globals(), "Sampler.__init__", _arguments)

    def forward(
        self,
        mtp_module: DFlash | None,
        embedding: torch.Tensor,
        hidden_states: Movable[torch.Tensor],
        sampler_inputs: SamplerInputs,
        main_input_metadata: InputMetadata,
        nextn_kv_caches: GPUCacheInterface | None = None,
        seq_metadata_list: list[SequenceMetadata] | None = None,
    ) -> SamplerOutput:
        _arguments = {
            "self": self,
            "mtp_module": mtp_module,
            "embedding": embedding,
            "hidden_states": hidden_states,
            "sampler_inputs": sampler_inputs,
            "main_input_metadata": main_input_metadata,
            "nextn_kv_caches": nextn_kv_caches,
            "seq_metadata_list": seq_metadata_list,
        }
        del (
            self,
            mtp_module,
            embedding,
            hidden_states,
            sampler_inputs,
            main_input_metadata,
            nextn_kv_caches,
            seq_metadata_list,
        )
        return _dao_invoke(globals(), "Sampler.forward", _arguments)
