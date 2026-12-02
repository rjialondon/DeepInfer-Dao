"""MLA attention runtime: Q/KV projection, KV storage, prefill/decode and DFlash drafts.

`V4AttentionBase` adapts the `mla_attn.py` container and holds the shared projection, norm
and RoPE plumbing. `V4Attention` adds the compressed-KV, sparse-index, sliding-window, YoCo
and cross-layer-shared paths. `DFlashAttention` serves DFlash/MTP drafts through a separate
draft KV.
"""

from collections.abc import Callable
from contextlib import nullcontext
from functools import cache

import deep_gemm
import tile_kernels
import torch
from flash_mla import fused_norm_rope_attn_rope_cast
from torch import nn

from deepinfer import PLATFORM, AttrDict, envs
from deepinfer.engine.engine_type import EngineType
from deepinfer.model_executor.input_metadata import InputMetadataV4
from deepinfer.model_executor.layers.attention_backend import (
    decode_mla_mqa_sparse,
    prefill_attn_varlen_sparse,
)
from deepinfer.model_executor.layers.linear import (
    ReplicatedLinear,
    get_fp8_cast_params,
    get_fp8_casting_granularity,
)
from deepinfer.model_executor.layers.tilelang_ops.fused_transform import (
    CastArgs,
    KVCacheOutArgs,
    NormArgs,
    RopeArgs,
    fused_norm_rope_cast_store_kvcache,
)
from deepinfer.model_executor.layers.tilelang_ops.gather import gather
from deepinfer.model_executor.layers.tilelang_ops.kv_index_cat import kv_index_cat
from deepinfer.model_executor.layers.tilelang_ops.load_paged_kv_cache import load_paged_kv_cache
from deepinfer.model_executor.layers.tilelang_ops.store_kv_cache import store_kv_cache
from deepinfer.model_executor.model_metadata_utils import derive_main_kv_cache_num_per_channels
from deepinfer.model_executor.models.v4_modules.compress import Compressor
from deepinfer.model_executor.models.v4_modules.cross_layer import CrossLayerRuntime, PrefillKVIndexCache, SharedLayerTopology
from deepinfer.model_executor.models.v4_modules.index_attn import MQA
from deepinfer.model_executor.models.v4_modules.mla_attn import LoraRopeCompressFlashMHAAutoRecomp, runtime_attn_sink
from deepinfer.model_executor.models.v4_modules.utils import convert_rmsnorm, convert_rope, get_enable_timer_layer, merge_linear_weights
from deepinfer.model_executor.models.v4_modules.v41f_projections import (
    can_use_v41f_qkv_lora,
    can_use_v41f_wv_o_proj,
    init_v41f_qkv_lora,
    init_v41f_wv_o_proj,
    v41f_qkv_lora_decode,
    v41f_wv_o_proj,
)
from deepinfer.model_executor.models.v4_modules.yoco import is_yoco_consumer_layer
from deepinfer.model_executor.parallel_utils.parallel_state import PG
from deepinfer.model_executor.parallel_utils.userbuffer import userbuffer
from deepinfer.model_executor.utils import Movable
from deepinfer.timer import cuda_graph_timer, cuda_timer
from deepinfer.worker.cache_engine import KVCache

from ._attn_runtime import invoke as _dao_invoke


@cache
def _get_kv_stream(device_index: int) -> torch.cuda.Stream:
    _arguments = locals()
    del device_index
    return _dao_invoke(globals(), '_get_kv_stream', _arguments)


class V4AttentionBase(nn.Module):
    def __init__(self, attn_module: nn.Module, layer_idx: int, cfg: AttrDict) -> None:
        _arguments = locals()
        del self, attn_module, layer_idx, cfg
        return _dao_invoke(globals(), 'V4AttentionBase.__init__', _arguments)

    def get_max_ag_bytes_per_rank(self, max_num_tokens: int, max_tail_tokens: int) -> int:
        """Bound one rank's total contribution to a CP session, before alignment."""
        _arguments = locals()
        del self, max_num_tokens, max_tail_tokens
        return _dao_invoke(globals(), 'V4AttentionBase.get_max_ag_bytes_per_rank', _arguments)

    def _init_q_norms(self, attn_module: nn.Module, cfg: AttrDict) -> None:
        _arguments = locals()
        del self, attn_module, cfg
        return _dao_invoke(globals(), 'V4AttentionBase._init_q_norms', _arguments)

    def _permute_q_b_proj_for_fused(self) -> None:
        _arguments = locals()
        del self
        return _dao_invoke(globals(), 'V4AttentionBase._permute_q_b_proj_for_fused', _arguments)

    def _init_wv_o_proj(self, attn_module: nn.Module, cfg: AttrDict) -> None:
        _arguments = locals()
        del self, attn_module, cfg
        return _dao_invoke(globals(), 'V4AttentionBase._init_wv_o_proj', _arguments)

    def _q_b_norm_rope(self, q: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        _arguments = locals()
        del self, q, positions
        return _dao_invoke(globals(), 'V4AttentionBase._q_b_norm_rope', _arguments)

    def _fused_norm_rope_cast_kwargs(self, positions: torch.Tensor) -> dict | None:
        _arguments = locals()
        del self, positions
        return _dao_invoke(globals(), 'V4AttentionBase._fused_norm_rope_cast_kwargs', _arguments)

    def _wv_and_o_proj(
        self, context: torch.Tensor | tuple[torch.Tensor, torch.Tensor], positions: torch.Tensor, *, is_prompt: bool
    ) -> torch.Tensor:
        _arguments = locals()
        del self, context, positions, is_prompt
        return _dao_invoke(globals(), 'V4AttentionBase._wv_and_o_proj', _arguments)


class V4Attention(V4AttentionBase):
    def __init__(
        self,
        attn_module: nn.Module,
        layer_idx: int,
        cfg: AttrDict,
        shared_topology: SharedLayerTopology | None = None,
    ) -> None:
        _arguments = locals()
        del self, attn_module, layer_idx, cfg, shared_topology
        return _dao_invoke(globals(), 'V4Attention.__init__', _arguments)

    def _init_q_projections(self, attn_module: nn.Module, cfg: AttrDict) -> None:
        _arguments = locals()
        del self, attn_module, cfg
        return _dao_invoke(globals(), 'V4Attention._init_q_projections', _arguments)

    def _init_compressor_and_indexer(
        self,
        attn_module: nn.Module,
        layer_idx: int,
        cfg: AttrDict,
        *,
        shared_topology: SharedLayerTopology | None,
    ) -> None:
        _arguments = locals()
        del self, attn_module, layer_idx, cfg, shared_topology
        return _dao_invoke(globals(), 'V4Attention._init_compressor_and_indexer', _arguments)

    def get_max_ag_bytes_per_rank(self, max_num_tokens: int, max_tail_tokens: int) -> int:
        """Sum one rank's SWA, index and main-KV payloads in a CP session."""
        _arguments = locals()
        del self, max_num_tokens, max_tail_tokens
        return _dao_invoke(globals(), 'V4Attention.get_max_ag_bytes_per_rank', _arguments)

    def _project_q_and_swa(
        self,
        hidden_states: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        shared_hidden_bf16: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Produce q, [kv_swa].
        With yoco_swa_share_hidden the kv_swa is produced from shared_hidden_bf16
        """
        _arguments = locals()
        del self, hidden_states, shared_hidden_bf16
        return _dao_invoke(globals(), 'V4Attention._project_q_and_swa', _arguments)

    def _prepare_swa_kv(
        self,
        kv_swa: torch.Tensor | None,
        swa_cache: torch.Tensor | None,
        input_metadata: InputMetadataV4,
        use_cp: bool,
        *,
        out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, Callable[[], torch.Tensor] | None]:
        _arguments = locals()
        del self, kv_swa, swa_cache, input_metadata, use_cp, out
        return _dao_invoke(globals(), 'V4Attention._prepare_swa_kv', _arguments)

    def _project_q_b(
        self,
        q_a: torch.Tensor,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        _arguments = locals()
        del self, q_a, positions
        return _dao_invoke(globals(), 'V4Attention._project_q_b', _arguments)

    def _resolve_shared_hidden(
        self,
        hidden_states_bf16: torch.Tensor,
        shared_hidden_bf16: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """The first YOCO consumer KV source may use the current attn-norm hidden.

        Later consumers use the passed-in shared hidden; every other case returns the input
        unchanged, including None.
        """
        _arguments = locals()
        del self, hidden_states_bf16, shared_hidden_bf16
        return _dao_invoke(globals(), 'V4Attention._resolve_shared_hidden', _arguments)

    def _project_current_hidden_inputs(
        self,
        hidden_states_bf16: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Project current hidden states into (projected_kv, index_weights).

        Only non-YOCO KV source layers project main KV here; YOCO shared KV
        has a separate projection. Index-K always reuses main pre-RoPE KV.
        Missing projection components are returned as None.
        """
        _arguments = locals()
        del self, hidden_states_bf16
        return _dao_invoke(globals(), 'V4Attention._project_current_hidden_inputs', _arguments)

    def _store_main_kv(
        self,
        wait_kv_pre_norm: Callable[[], torch.Tensor] | None,
        kv_cache: KVCache,
        input_metadata: InputMetadataV4,
    ) -> torch.Tensor | None:
        _arguments = locals()
        del self, wait_kv_pre_norm, kv_cache, input_metadata
        return _dao_invoke(globals(), 'V4Attention._store_main_kv', _arguments)

    def _compute_kv_ca_index(
        self,
        wait_kv_pre_norm: Callable[[], torch.Tensor] | None,
        index_weights: torch.Tensor | None,
        index_q_b: torch.Tensor | None,
        kv_cache: KVCache,
        input_metadata: InputMetadataV4,
        cross_layer_runtime: CrossLayerRuntime,
    ) -> torch.Tensor | None:
        _arguments = locals()
        del self, wait_kv_pre_norm, index_weights, index_q_b, kv_cache, input_metadata, cross_layer_runtime
        return _dao_invoke(globals(), 'V4Attention._compute_kv_ca_index', _arguments)

    def _get_prefill_kv_index(
        self,
        swa_indices: torch.Tensor,
        main_indices: torch.Tensor,
        total_k_swa_cached: int,
        total_k_swa_cur: int,
        cross_layer_runtime: CrossLayerRuntime,
    ) -> torch.Tensor:
        _arguments = locals()
        del self, swa_indices, main_indices, total_k_swa_cached, total_k_swa_cur, cross_layer_runtime
        return _dao_invoke(globals(), 'V4Attention._get_prefill_kv_index', _arguments)

    def _prefill_attention(
        self,
        q_b: torch.Tensor,
        kv: torch.Tensor,
        kv_ca_index: torch.Tensor | None,
        kv_swa_full_index: torch.Tensor | None,
        total_k_swa_cached: int,
        total_k_swa_cur: int,
        input_metadata: InputMetadataV4,
        cross_layer_runtime: CrossLayerRuntime,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        _arguments = locals()
        del self, q_b, kv, kv_ca_index, kv_swa_full_index, total_k_swa_cached, total_k_swa_cur, input_metadata, cross_layer_runtime
        return _dao_invoke(globals(), 'V4Attention._prefill_attention', _arguments)

    def _decode_attention(
        self,
        q_b: torch.Tensor,
        kv_ca_index: torch.Tensor | None,
        kv_swa_index: torch.Tensor | None,
        kv_cache: KVCache,
        input_metadata: InputMetadataV4,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        _arguments = locals()
        del self, q_b, kv_ca_index, kv_swa_index, kv_cache, input_metadata
        return _dao_invoke(globals(), 'V4Attention._decode_attention', _arguments)

    def _store_yoco_full_kv(
        self,
        cross_layer_runtime: CrossLayerRuntime,
        kv_cache: KVCache,
    ) -> None:
        """Update main/index KV with the full-length hidden, for the compact query's forward to use.

        With CP > 1, consumer_full_hidden is in this rank's full-mirror layout.
        Topk is computed in the compact query's forward.
        """
        _arguments = locals()
        del self, cross_layer_runtime, kv_cache
        return _dao_invoke(globals(), 'V4Attention._store_yoco_full_kv', _arguments)

    def _prepare_prefill_kv(
        self,
        total_kv: int,
        main_kv_offset: int,
        device: torch.device,
        cross_layer_runtime: CrossLayerRuntime,
    ) -> torch.Tensor:
        """Allocate or reuse the gathered prefill-KV buffer.

        A KV source starts a contiguous share-KV segment. Its following
        consumers reuse the buffer until the next KV source starts a new
        segment.
        """
        _arguments = locals()
        del self, total_kv, main_kv_offset, device, cross_layer_runtime
        return _dao_invoke(globals(), 'V4Attention._prepare_prefill_kv', _arguments)

    def forward(
        self,
        hidden_states: Movable[torch.Tensor] | Movable[tuple[torch.Tensor, torch.Tensor]],  # bf16 or (fp8, sf)
        kv_cache: KVCache,
        input_metadata: InputMetadataV4,
        hidden_states_bf16: Movable[torch.Tensor],  # bf16
        cross_layer_runtime: CrossLayerRuntime,  # values held across layers (shared_hidden / pre_rope_kv / topk)
    ) -> torch.Tensor:
        _arguments = locals()
        del self, hidden_states, kv_cache, input_metadata, hidden_states_bf16, cross_layer_runtime
        return _dao_invoke(globals(), 'V4Attention.forward', _arguments)


class DFlashAttention(V4AttentionBase):
    """DFlash attention: prefill updates the main-token KV; decode writes a separate draft KV and computes the draft query."""

    def __init__(
        self,
        attn_module: nn.Module,
        layer_idx: int,
        cfg: AttrDict,
        prefill_only: bool = False,
    ) -> None:
        _arguments = locals()
        del self, attn_module, layer_idx, cfg, prefill_only
        return _dao_invoke(globals(), 'DFlashAttention.__init__', _arguments)

    def update_main_cache(
        self,
        main_k: torch.Tensor,
        kv_cache: KVCache,
        main_positions: torch.Tensor,
        slot_mapping_store_swa: torch.Tensor,
        mirror_cp_reverse_index: torch.Tensor | None,
    ) -> None:
        _arguments = locals()
        del self, main_k, kv_cache, main_positions, slot_mapping_store_swa, mirror_cp_reverse_index
        return _dao_invoke(globals(), 'DFlashAttention.update_main_cache', _arguments)

    def forward_drafts(
        self,
        draft_hiddens: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        kv_cache: KVCache,
        input_metadata: InputMetadataV4,
    ) -> torch.Tensor:
        _arguments = locals()
        del self, draft_hiddens, kv_cache, input_metadata
        return _dao_invoke(globals(), 'DFlashAttention.forward_drafts', _arguments)
