"""Target-model sampling, including prefill and graph-backed decode verification."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Self

import torch
import torch.nn as nn

from deepinfer import envs
from deepinfer.logger import init_logger
from deepinfer.model_executor.layers.mtp_info_pool import MTPInfoPool
from deepinfer.model_executor.layers.sampler_utils import (
    compute_prompt_logprobs,
    get_logits,
    prepare_top_info,
    process_sampling,
    split_prompt_logprobs,
)
from deepinfer.model_executor.layers.tilelang_ops.gather import gather
from deepinfer.model_executor.layers.tilelang_ops.prepare_verification_input import prepare_verification_input
from deepinfer.model_executor.layers.tilelang_ops.sampler import (
    VerificationResult,
    finalize_sampling,
    get_accept_result,
    map_lookup,
)
from deepinfer.model_executor.layers.tilelang_ops.structure_output import apply_token_bitmask
from deepinfer.model_executor.layers.tilelang_ops.sum_smaller_probs import get_sum_smaller_probs
from deepinfer.model_executor.sampling_inputs import (
    DecodeSamplingInputs,
    DriverSamplingInputs,
    SamplerInputs,
    TargetSamplingInputs,
)
from deepinfer.model_executor.utils import Movable, register_dataclass_buffers
from deepinfer.sequence import DeepInferTopkInfo, MTPPredictInfo, SampledInfo, SamplerOutput, SequenceMetadata
from deepinfer.structure_output.mask import SoMaskBuffer
from deepinfer.timer import cpu_timer

from ._target_sampling_runtime import invoke as _dao_invoke

if TYPE_CHECKING:
    from deepinfer.model_executor.layers.layernorm import RMSNorm
    from deepinfer.worker.target_sampling_cuda_graph_runner import TargetSamplingCudaGraphRunner

logger = init_logger(__name__)


TargetSamplingResult = tuple[
    SampledInfo,
    SampledInfo,
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
]


def _host_tensor(*shape: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    _arguments = locals()
    del shape, dtype
    return _dao_invoke(globals(), '_host_tensor', _arguments)


@dataclass(frozen=True)
class TargetSamplingOutput:
    """eager 和 graph 共用输出存储；CPU 在下一轮 sampler 覆写前消费结果。

    sampled 为 [sampled_rows]，verified 为 [total_q]；普通采样 verified=None。
    生产路径中 token 结果、统计量、first_token_positions 和 draft logprobs
    均为 pinned CPU tensor，wrapper 在 kernel 调用处构造 mapped 别名。
    reference 使用同一结构，结果保留在输入所在设备。
    """

    sampled: SampledInfo
    verified: SampledInfo | None
    sampled_token_ids_gpu: torch.Tensor  # [sampled_rows] int32
    last_valid_offset: torch.Tensor  # [num_max_reqs] device int32
    num_generated_tokens: torch.Tensor  # [num_steps] host int32
    num_verified_tokens: torch.Tensor  # [num_steps] host int32
    predicted_accept_rates: torch.Tensor | None = None  # [num_steps] host fp32; mean per-request confidence prefix products by position
    emitted_stop_token: torch.Tensor | None = None  # [num_max_reqs] device bool
    first_token_positions: torch.Tensor | None = None  # [num_max_reqs] host int32
    accepted_token_last_logprobs: torch.Tensor | None = None  # [total_q] host fp32

    @classmethod
    def allocate(
        cls,
        num_reqs: int,
        total_q: int,
        *,
        num_steps: int,
        topk: int | None,
        has_sum_smaller_probs: bool,
        has_confidence: bool,
        has_draft_logprobs: bool,
        device: torch.device | str,
    ) -> Self:
        """分配调用方持有的固定输出；num_steps=0 表示普通采样。"""
        _arguments = locals()
        del cls, num_reqs, total_q, num_steps, topk, has_sum_smaller_probs, has_confidence, has_draft_logprobs, device
        return _dao_invoke(globals(), 'TargetSamplingOutput.allocate', _arguments)

    def narrow(self, total_q: int) -> Self:
        """按 graph bucket 切片 packed 行；验证模式下保留完整 request 容量。"""
        _arguments = locals()
        del self, total_q
        return _dao_invoke(globals(), 'TargetSamplingOutput.narrow', _arguments)

    def as_result(self, req_cnt: int, total_q: int) -> TargetSamplingResult:
        _arguments = locals()
        del self, req_cnt, total_q
        return _dao_invoke(globals(), 'TargetSamplingOutput.as_result', _arguments)


@dataclass(frozen=True)
class VerifiedContext:
    """本轮验证及采样确定的结果，供下一轮 MTP 生成使用。"""

    golden_tokens: torch.Tensor
    last_valid_offset: torch.Tensor
    emitted_stop_token: torch.Tensor | None


class TargetSampling(nn.Module):
    """Prepare target logits and sampling outputs for prefill and speculative decode.

    Prefill handles prompt logprobs and ordinary sampling; decode verifies prior drafts.
    Eager and graph execution share run_sampling; the outer Sampler generates new drafts.
    Sequences store fixed-width drafts; sampling uses each step's actual query lengths.
    """

    def __init__(self, vocab_size: int, max_num_seqs: int, output_norm: RMSNorm) -> None:
        _arguments = locals()
        _arguments["__class__"] = __class__
        del self, vocab_size, max_num_seqs, output_norm
        return _dao_invoke(globals(), 'TargetSampling.__init__', _arguments)

    def forward(
        self,
        embedding: torch.Tensor,
        hidden_states: Movable[torch.Tensor],
        sampler_inputs: SamplerInputs,
        *,
        is_prompt: bool,
        req_cnt: int,
        mtp_info_pool: MTPInfoPool | None,
        seq_metadata_list: list[SequenceMetadata] | None = None,
    ) -> tuple[SamplerOutput, VerifiedContext | None]:
        _arguments = locals()
        del self, embedding, hidden_states, sampler_inputs, is_prompt, req_cnt, mtp_info_pool, seq_metadata_list
        return _dao_invoke(globals(), 'TargetSampling.forward', _arguments)

    def _prefill(
        self,
        embedding: torch.Tensor,
        hidden_states: Movable[torch.Tensor],
        sampler_inputs: SamplerInputs,
        seq_metadata_list: list[SequenceMetadata] | None,
    ) -> SamplerOutput:
        _arguments = locals()
        del self, embedding, hidden_states, sampler_inputs, seq_metadata_list
        return _dao_invoke(globals(), 'TargetSampling._prefill', _arguments)

    def _decode(
        self,
        embedding: torch.Tensor,
        hidden_states: Movable[torch.Tensor],
        sampler_inputs: SamplerInputs,
        req_cnt: int,
        mtp_info_pool: MTPInfoPool | None,
        seq_metadata_list: list[SequenceMetadata] | None,
    ) -> tuple[SamplerOutput, VerifiedContext | None]:
        _arguments = locals()
        del self, embedding, hidden_states, sampler_inputs, req_cnt, mtp_info_pool, seq_metadata_list
        return _dao_invoke(globals(), 'TargetSampling._decode', _arguments)

    def forward_logits(
        self,
        embedding: torch.Tensor,
        hidden_states: Movable[torch.Tensor],
        so_mask_buffer: SoMaskBuffer | None,
        *,
        row_mask: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
        blacklist: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute logits, then apply the host bitmask using prepared device row controls.

        CPU matcher updates stay outside this function. Passing so_mask_buffer=None
        skips masking; prompt logprobs use a separate path.
        """
        _arguments = locals()
        del self, embedding, hidden_states, so_mask_buffer, row_mask, out, blacklist
        return _dao_invoke(globals(), 'TargetSampling.forward_logits', _arguments)

    @cpu_timer.record("verification")
    def decode_forward(
        self,
        embedding: torch.Tensor,
        hidden_states: Movable[torch.Tensor],
        selected_token_indices: torch.Tensor,
        driver_inputs: DriverSamplingInputs,
        decode_inputs: DecodeSamplingInputs,
        req_cnt: int,
        mtp_info_pool: MTPInfoPool | None,
        seq_metadata_list: list | None = None,
    ) -> TargetSamplingResult:
        """Decode driver entry: prepare inputs, dispatch computation, then package results."""
        _arguments = locals()
        del self, embedding, hidden_states, selected_token_indices, driver_inputs, decode_inputs, req_cnt, mtp_info_pool, seq_metadata_list
        return _dao_invoke(globals(), 'TargetSampling.decode_forward', _arguments)

    def run_sampling(
        self,
        embedding: torch.Tensor,
        hidden_states: Movable[torch.Tensor],
        sampling_inputs: TargetSamplingInputs,
        mtp_info_pool: MTPInfoPool | None,
    ) -> TargetSamplingOutput:
        """Compute into shared outputs; eager and graph use views of the same buffers."""
        _arguments = locals()
        del self, embedding, hidden_states, sampling_inputs, mtp_info_pool
        return _dao_invoke(globals(), 'TargetSampling.run_sampling', _arguments)

    def allocate_output(self, num_reqs: int, mtp_info_pool: MTPInfoPool | None) -> TargetSamplingOutput:
        """Create fixed GPU and pinned CPU output storage for the requested capacity."""
        _arguments = locals()
        del self, num_reqs, mtp_info_pool
        return _dao_invoke(globals(), 'TargetSampling.allocate_output', _arguments)

    def allocate_decode_buffers(self, mtp_info_pool: MTPInfoPool | None) -> None:
        """Allocate shared outputs once, before eager decode or graph capture."""
        _arguments = locals()
        del self, mtp_info_pool
        return _dao_invoke(globals(), 'TargetSampling.allocate_decode_buffers', _arguments)

    def sample(
        self,
        logits: Movable[torch.Tensor],
        inputs: DriverSamplingInputs | TargetSamplingInputs,
        mtp_info_pool: MTPInfoPool | None = None,
        *,
        out_buffer: TargetSamplingOutput | None = None,
        seq_metadata_list: list[SequenceMetadata] | None = None,
    ) -> SampledInfo | TargetSamplingOutput:
        """共用 logits 采样流程；prefill 返回 SampledInfo，decode 写入并返回 out_buffer。"""
        _arguments = locals()
        del self, logits, inputs, mtp_info_pool, out_buffer, seq_metadata_list
        return _dao_invoke(globals(), 'TargetSampling.sample', _arguments)
