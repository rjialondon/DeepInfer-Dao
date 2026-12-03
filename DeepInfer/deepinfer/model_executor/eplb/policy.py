"""
MoE 负载均衡策略：根据 token 统计重算 physical expert 放置。

术语：
- logical expert：模型定义的 expert，简写 log
- physical expert：GPU 上实际放置的 expert 副本，简写 phy，数量 = num_logical + num_redundant
"""

import torch
import torch.distributed as dist

from deepinfer.model_executor.layers.tilelang_ops.eplb_schedule import eplb_batch_greedy, eplb_replicate

from ._policy_runtime import invoke as _dao_invoke


def _batch_greedy_indices(
    tokens_per_expert: torch.Tensor,
    physical_to_logical_map: torch.Tensor,
    logical_count: torch.Tensor,
    capacity: int,
) -> torch.Tensor:
    """
    确定 physical expert 如何复制后，根据历史 batch 的信息贪心排布到各 rank 上
    分布式调用时只处理本 rank 负责的层，分层约定见 schedule_experts_distributed。

    Parameters:
        tokens_per_expert: [num_steps, num_moe_layers, num_logical_experts]
        physical_to_logical_map: [num_moe_layers, num_physical_experts]
        logical_count : [num_moe_layers, num_logical_experts]
        capacity: 每个 rank 放置的 physical expert 数，即 num_local_physical_experts

    return:
        indices: [num_moe_layers, num_physical_experts]，每层为原 physical expert 编号的一个排列（0-based）
            每连续 capacity 个元素表示一个 rank 放置的 physical experts
    """
    _arguments = {
        "tokens_per_expert": tokens_per_expert,
        "physical_to_logical_map": physical_to_logical_map,
        "logical_count": logical_count,
        "capacity": capacity,
    }
    del tokens_per_expert, physical_to_logical_map, logical_count, capacity
    return _dao_invoke(globals(), "_batch_greedy_indices", _arguments)


def schedule_experts(
    tokens_per_expert: torch.Tensor,
    num_physical_experts: int,
    num_local_physical_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    全局负载均衡：给热点 logical expert 分配冗余副本，再把所有副本均衡到各 GPU。
    分布式调用时只处理本 rank 负责的层，分层约定见 schedule_experts_distributed。

    Parameters:
        tokens_per_expert: [num_steps, num_moe_layers, num_logical_experts]

    return:
        physical_to_logical_map: [num_moe_layers, num_physical_experts]
        logical_to_physical_map: [num_moe_layers, num_logical_experts, num_redundant_experts + 1]，无效位 -1
        logical_count: [num_moe_layers, num_logical_experts]，各 logical expert 的副本数
    """
    _arguments = {
        "tokens_per_expert": tokens_per_expert,
        "num_physical_experts": num_physical_experts,
        "num_local_physical_experts": num_local_physical_experts,
    }
    del tokens_per_expert, num_physical_experts, num_local_physical_experts
    return _dao_invoke(globals(), "schedule_experts", _arguments)


def schedule_experts_distributed(
    tokens: torch.Tensor,
    num_physical: int,
    capacity: int,
    num_layers: int,
    group: dist.ProcessGroup,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    各 rank 只计算自己负责的层，再通信合并全部层的布局。
    tokens 的第二维已经只包含本 rank 负责的 rank, rank+size, ... 层，num_layers 是全局层数。
    capacity 是每张卡的 physical expert 数。
    """
    _arguments = {
        "tokens": tokens,
        "num_physical": num_physical,
        "capacity": capacity,
        "num_layers": num_layers,
        "group": group,
    }
    del tokens, num_physical, capacity, num_layers, group
    return _dao_invoke(globals(), "schedule_experts_distributed", _arguments)
