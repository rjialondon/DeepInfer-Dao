"""MoE runtime: gate, dispatch/combine and the routed, shared and mega-MoE GEMM paths.

`DeepseekMoE` adapts the `moe.py` container into the runtime expert layout and implements
EPLB-aware routing. `process_moe_weight` and `_convert_mega_moe_weight` repack HF expert
weights into the packed FP8/FP4 and mega-MoE layouts; they allocate runtime parameters, not
HF-shaped ones.
"""

from __future__ import annotations

import math
from typing import Any

import deep_gemm
import tile_kernels
import torch
from deep_ep import EPBuffer, EPHandle, EventHandle, EventOverlap
from tile_kernels.quant import swiglu_forward_and_per_token_cast
from torch import nn

from deepinfer import PLATFORM, AttrDict, envs
from deepinfer.engine.engine_type import EngineType
from deepinfer.logger import init_logger
from deepinfer.model_executor import eplb
from deepinfer.model_executor.input_metadata import InputMetadata
from deepinfer.model_executor.layers.linear import (
    ReplicatedLinear,
    get_fp8_cast_params,
    get_fp8_casting_granularity,
)
from deepinfer.model_executor.models.v4_modules.moe import FusedExperts, ReplicatedSharedExpert, TopKGate
from deepinfer.model_executor.parallel_utils.parallel_state import PG
from deepinfer.model_executor.parallel_utils.userbuffer import limit_num_sms, userbuffer
from deepinfer.model_executor.utils import reconstruct_param
from deepinfer.timer import cuda_graph_timer

from ._mlp_runtime import invoke as _dao_invoke


logger = init_logger(__name__)


def _copy_column_major_sf(sf: torch.Tensor) -> torch.Tensor:
    # Packed K=1 keeps the global cast stride through contiguous()/clone();
    # allocate per-group column-major storage explicitly for DeepGEMM.
    _arguments = locals()
    del sf
    return _dao_invoke(globals(), '_copy_column_major_sf', _arguments)


def process_moe_weight(
    src_w: torch.Tensor,
    n_experts: int,
    use_fp4: bool = False,
) -> nn.Parameter:
    _arguments = locals()
    del src_w, n_experts, use_fp4
    return _dao_invoke(globals(), 'process_moe_weight', _arguments)


def _convert_mega_moe_weight(src_l1: nn.Parameter, src_l2: nn.Parameter) -> tuple[nn.Parameter, nn.Parameter]:
    _arguments = locals()
    del src_l1, src_l2
    return _dao_invoke(globals(), '_convert_mega_moe_weight', _arguments)


def _grouped_gemm(
    a: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    b: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    d: torch.Tensor,
    psum_num_recv_tokens_per_expert: torch.Tensor,
    expected_m: int | None,
    fp8_a: bool,
    fp4_b: bool,
) -> None:
    _arguments = locals()
    del a, b, d, psum_num_recv_tokens_per_expert, expected_m, fp8_a, fp4_b
    return _dao_invoke(globals(), '_grouped_gemm', _arguments)


def _get_swiglu_kwargs(output_fp8: bool) -> dict:
    _arguments = locals()
    del output_fp8
    return _dao_invoke(globals(), '_get_swiglu_kwargs', _arguments)


def _replicated_linear(weight: nn.Parameter) -> ReplicatedLinear:
    _arguments = locals()
    del weight
    return _dao_invoke(globals(), '_replicated_linear', _arguments)


class DeepseekMoE(nn.Module):
    def __init__(
        self,
        moe_module: nn.Module,
        layer_idx: int,
        cfg: AttrDict,
    ) -> None:
        _arguments = locals()
        del self, moe_module, layer_idx, cfg
        return _dao_invoke(globals(), 'DeepseekMoE.__init__', _arguments)

    def post_load_weights(self) -> None:
        _arguments = locals()
        del self
        return _dao_invoke(globals(), 'DeepseekMoE.post_load_weights', _arguments)

    def fused_norm_cast_kwargs(self, num_tokens: int) -> dict[str, Any]:
        _arguments = locals()
        del self, num_tokens
        return _dao_invoke(globals(), 'DeepseekMoE.fused_norm_cast_kwargs', _arguments)

    def allocate_userbuffer(self) -> None:
        _arguments = locals()
        del self
        return _dao_invoke(globals(), 'DeepseekMoE.allocate_userbuffer', _arguments)

    def _eplb_layer(self) -> eplb.ExpertLoadBalancerLayerState:
        _arguments = locals()
        del self
        return _dao_invoke(globals(), 'DeepseekMoE._eplb_layer', _arguments)

    def _get_selections_by_factor(
        self,
        num_tokens: int,
        factor: float,
        out: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _arguments = locals()
        del self, num_tokens, factor, out
        return _dao_invoke(globals(), 'DeepseekMoE._get_selections_by_factor', _arguments)

    def _map_unbalanced_ratio_to_factor(self, ratio: float) -> float:
        # Score scale f (local experts ~ U(0, f), remote ~ U(0, 1)) making this rank receive
        # `ratio`x the per-rank average selections of the other ranks, i.e. a fraction
        # x = ratio / (ratio + ep_size - 1) of all top-k selections. Mean-field on the top-k
        # threshold t: n_local * (f - t) / f = x * k and n_remote * (1 - t) = (1 - x) * k.
        _arguments = locals()
        del self, ratio
        return _dao_invoke(globals(), 'DeepseekMoE._map_unbalanced_ratio_to_factor', _arguments)

    def gate_forward(
        self,
        hidden_states: torch.Tensor,
        input_metadata: InputMetadata,
        out: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _arguments = locals()
        del self, hidden_states, input_metadata, out
        return _dao_invoke(globals(), 'DeepseekMoE.gate_forward', _arguments)

    def _weight_and_sf(self, w: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        _arguments = locals()
        del self, w
        return _dao_invoke(globals(), 'DeepseekMoE._weight_and_sf', _arguments)

    def routed_experts_forward(
        self,
        hidden_states: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        topk_weights: torch.Tensor,
        psum_num_recv_tokens_per_expert: torch.Tensor,
        expected_m: int | None,
    ) -> torch.Tensor:
        _arguments = locals()
        del self, hidden_states, topk_weights, psum_num_recv_tokens_per_expert, expected_m
        return _dao_invoke(globals(), 'DeepseekMoE.routed_experts_forward', _arguments)

    def dispatch(
        self,
        hidden_states: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        input_metadata: InputMetadata,
        dispatch_pre_evt: EventHandle | None,
    ) -> EventOverlap:
        _arguments = locals()
        del self, hidden_states, topk_idx, topk_weights, input_metadata, dispatch_pre_evt
        return _dao_invoke(globals(), 'DeepseekMoE.dispatch', _arguments)

    # noinspection PyMethodMayBeStatic
    def combine(
        self,
        hidden_states: torch.Tensor,
        shared_hidden_states: torch.Tensor | None,
        handle: EPHandle,
        combine_pre_evt: EventHandle | None,
    ) -> EventOverlap:
        # Launch high-throughput chunked combine.
        _arguments = locals()
        del self, hidden_states, shared_hidden_states, handle, combine_pre_evt
        return _dao_invoke(globals(), 'DeepseekMoE.combine', _arguments)

    def shared_forward(
        self,
        hidden_states: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor | None:
        _arguments = locals()
        del self, hidden_states
        return _dao_invoke(globals(), 'DeepseekMoE.shared_forward', _arguments)

    def mega_moe_forward(
        self,
        hidden_states: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        hidden_states_bf16: torch.Tensor,
        input_metadata: InputMetadata,
    ) -> torch.Tensor:
        _arguments = locals()
        del self, hidden_states, hidden_states_bf16, input_metadata
        return _dao_invoke(globals(), 'DeepseekMoE.mega_moe_forward', _arguments)

    def _finish_decode_step(self, input_metadata: InputMetadata) -> None:
        _arguments = locals()
        del self, input_metadata
        return _dao_invoke(globals(), 'DeepseekMoE._finish_decode_step', _arguments)

    def forward(
        self,
        hidden_states: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        hidden_states_bf16: torch.Tensor,
        input_metadata: InputMetadata,
    ) -> torch.Tensor:
        _arguments = locals()
        del self, hidden_states, hidden_states_bf16, input_metadata
        return _dao_invoke(globals(), 'DeepseekMoE.forward', _arguments)
