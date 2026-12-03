from collections.abc import Callable
from typing import Any

import pytest
import torch

from deepinfer.model_executor.layers.tilelang_ops import ops

from ._eplb_schedule_runtime import invoke as _dao_invoke


def eplb_replicate_ref(
    tokens_per_expert: torch.Tensor,
    num_physical_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Torch reference of greedy redundant expert replication."""
    _arguments = {
        "tokens_per_expert": tokens_per_expert,
        "num_physical_experts": num_physical_experts,
    }
    del tokens_per_expert, num_physical_experts
    return _dao_invoke(globals(), "eplb_replicate_ref", _arguments)


def eplb_replicate(
    tokens_per_expert: torch.Tensor,
    num_physical_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Greedily replicate experts by per-step peak reduction using two TileLang kernels.

    Args:
        tokens_per_expert: [num_steps, num_layers, num_experts], int32/int64/float32; historical token counts per logical expert
        num_physical_experts: Total physical slots (must be >= num_experts)

    Returns:
        physical_to_logical_map: [num_layers, num_physical_experts], int32
        logical_to_physical_map: [num_layers, num_experts, num_redundant + 1], int32; unused slots are -1
        logical_count: [num_layers, num_experts], int32

    CPU or unsupported dtypes use the Torch reference; CUDA/NPU use TileLang for int32/int64/float32.
    """
    _arguments = {
        "tokens_per_expert": tokens_per_expert,
        "num_physical_experts": num_physical_experts,
    }
    del tokens_per_expert, num_physical_experts
    return _dao_invoke(globals(), "eplb_replicate", _arguments)


def eplb_batch_greedy_ref(
    vectors: torch.Tensor,
    physical_order: torch.Tensor,
    expert_order: torch.Tensor,
    capacity: int,
) -> torch.Tensor:
    """Torch reference of batch-greedy physical expert placement."""
    _arguments = {
        "vectors": vectors,
        "physical_order": physical_order,
        "expert_order": expert_order,
        "capacity": capacity,
    }
    del vectors, physical_order, expert_order, capacity
    return _dao_invoke(globals(), "eplb_batch_greedy_ref", _arguments)


def eplb_batch_greedy(
    vectors: torch.Tensor,
    physical_order: torch.Tensor,
    expert_order: torch.Tensor,
    capacity: int,
) -> torch.Tensor:
    """Greedily place physical experts by per-step rank peaks using two TileLang kernels.

    Args:
        vectors: [num_layers, num_experts, num_steps], float32; historical loads divided by replica counts
        physical_order: [num_layers, num_physical], int64; original physical slot IDs sorted by priority
        expert_order: [num_layers, num_physical], int64; logical expert IDs corresponding to physical_order
        capacity: Physical experts per rank; must divide num_physical

    Returns:
        indices: [num_layers, num_physical], int64; original physical slot IDs grouped by rank

    CPU or non-FP32 inputs use the Torch reference; CUDA/NPU FP32 inputs use TileLang.
    """
    _arguments = {
        "vectors": vectors,
        "physical_order": physical_order,
        "expert_order": expert_order,
        "capacity": capacity,
    }
    del vectors, physical_order, expert_order, capacity
    return _dao_invoke(globals(), "eplb_batch_greedy", _arguments)


def _make_tokens(
    num_layers: int,
    num_experts: int,
    num_steps: int,
    num_physical: int,
    mode: str = "random",
    device: str = "cuda",
) -> torch.Tensor:
    _arguments = {
        "num_layers": num_layers,
        "num_experts": num_experts,
        "num_steps": num_steps,
        "num_physical": num_physical,
        "mode": mode,
        "device": device,
    }
    del num_layers, num_experts, num_steps, num_physical, mode, device
    return _dao_invoke(globals(), "_make_tokens", _arguments)


def _make_place_inputs(
    tokens: torch.Tensor,
    num_physical: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _arguments = {
        "tokens": tokens,
        "num_physical": num_physical,
    }
    del tokens, num_physical
    return _dao_invoke(globals(), "_make_place_inputs", _arguments)


def _replicate_objective(tokens: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    _arguments = {
        "tokens": tokens,
        "counts": counts,
    }
    del tokens, counts
    return _dao_invoke(globals(), "_replicate_objective", _arguments)


def _place_objective(vectors: torch.Tensor, phy2log: torch.Tensor, indices: torch.Tensor, capacity: int) -> torch.Tensor:
    _arguments = {
        "vectors": vectors,
        "phy2log": phy2log,
        "indices": indices,
        "capacity": capacity,
    }
    del vectors, phy2log, indices, capacity
    return _dao_invoke(globals(), "_place_objective", _arguments)


# Cover replication, rank counts, irregular shapes and large windows on CPU and accelerators.
@pytest.mark.parametrize("operation", ["replicate", "place"])
@pytest.mark.parametrize(
    "shape",
    [
        (1, 8, 1, 8, 8),
        (2, 16, 3, 24, 3),
        (4, 64, 17, 72, 9),
        (1, 384, 1000, 448, 7),
    ],
)
@pytest.mark.parametrize("mode", ["random", "zeros", "ties"])
def test_eplb_schedule(operation: str, shape: tuple[int, int, int, int, int], mode: str) -> None:
    _arguments = {
        "operation": operation,
        "shape": shape,
        "mode": mode,
    }
    del operation, shape, mode
    return _dao_invoke(globals(), "test_eplb_schedule", _arguments)


@pytest.mark.benchmark
@pytest.mark.parametrize("operation", ["replicate", "place"])
@pytest.mark.parametrize(
    "shape",
    [
        (1, 384, 10000, 448, 7),
        (1, 384, 10000, 512, 8),
        (1, 384, 10000, 504, 7),
    ],
)
def test_eplb_schedule_benchmark(
    operation: str,
    shape: tuple[int, int, int, int, int],
    benchmark_timer: Callable[..., Any],
    benchmark_record: Callable[..., Any],
) -> None:
    _arguments = {
        "operation": operation,
        "shape": shape,
        "benchmark_timer": benchmark_timer,
        "benchmark_record": benchmark_record,
    }
    del operation, shape, benchmark_timer, benchmark_record
    return _dao_invoke(globals(), "test_eplb_schedule_benchmark", _arguments)
