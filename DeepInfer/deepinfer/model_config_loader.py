from __future__ import annotations

from pathlib import Path

from deepinfer import AttrDict

from ._model_config_loader_runtime import invoke as _dao_invoke


def get_max_nextn(gpt: AttrDict) -> int:
    """Maximum speculative width supported by this checkpoint."""
    _arguments = {"gpt": gpt}
    del gpt
    return _dao_invoke(globals(), "get_max_nextn", _arguments)


def validate_candidate_block_capacity(gpt: AttrDict, max_model_len: int) -> None:
    """Check each sparse index source's candidate capacity before loading weights."""
    _arguments = {"gpt": gpt, "max_model_len": max_model_len}
    del gpt, max_model_len
    return _dao_invoke(globals(), "validate_candidate_block_capacity", _arguments)


def load_model_config(model: str) -> AttrDict:
    """加载 V4.1 的 model_cfg（AttrDict）。

    `model` 必须指向 HF 目录；配置与权重来自同一目录。

    返回的 model_cfg 至少包含：
    - model_cfg.architecture：HF architectures 中声明且通过注册表校验的架构名
    - model_cfg.gpt：模型结构（num_attention_heads / hidden_size / vocab_size / kv_lora_rank ...）
    - model_cfg.vl_aligner：必需的 HF 视觉/投影结构
    """
    _arguments = {"model": model}
    del model
    return _dao_invoke(globals(), "load_model_config", _arguments)
