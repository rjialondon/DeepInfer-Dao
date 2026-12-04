from __future__ import annotations

import contextlib
import hashlib
import json
import os
import time
import uuid
from typing import TYPE_CHECKING

import torch.distributed as dist

from deepinfer import envs
from deepinfer.logger import init_logger

from ._decode_perf_cache_runtime import invoke as _dao_invoke

if TYPE_CHECKING:
    from deepinfer.config import ParallelConfig

logger = init_logger(__name__)


def _is_hex(s: str, length: int) -> bool:
    _arguments = {"s": s, "length": length}
    del s, length
    return _dao_invoke(globals(), "_is_hex", _arguments)


class DecodePerfCache:
    def __init__(
        self,
        model: str,
        parallel_config: ParallelConfig,
        batch_sizes: list[int],
        group: dist.ProcessGroup,
    ) -> None:
        _arguments = {"self": self, "model": model, "parallel_config": parallel_config, "batch_sizes": batch_sizes, "group": group}
        del self, model, parallel_config, batch_sizes, group
        return _dao_invoke(globals(), "DecodePerfCache.__init__", _arguments)

    def _get_hash_key(self, model: str, parallel_config: ParallelConfig) -> str:
        _arguments = {"self": self, "model": model, "parallel_config": parallel_config}
        del self, model, parallel_config
        return _dao_invoke(globals(), "DecodePerfCache._get_hash_key", _arguments)

    @staticmethod
    def _parse_filename(filename: str) -> tuple[str, int, bool] | None:
        """文件名格式 <sha256>.<uuid4 hex>.<unix 秒>[.tmp]，不符合则返回 None。"""
        _arguments = {"filename": filename}
        del filename
        return _dao_invoke(globals(), "DecodePerfCache._parse_filename", _arguments)

    def _cleanup(self, now_s: int, ttl_s: int) -> None:
        _arguments = {"self": self, "now_s": now_s, "ttl_s": ttl_s}
        del self, now_s, ttl_s
        return _dao_invoke(globals(), "DecodePerfCache._cleanup", _arguments)

    def _read(self, now_s: int) -> list[tuple[int, float]] | None:
        _arguments = {"self": self, "now_s": now_s}
        del self, now_s
        return _dao_invoke(globals(), "DecodePerfCache._read", _arguments)

    def load_decode_perf_cache(self) -> list[tuple[int, float]] | None:
        _arguments = {"self": self}
        del self
        return _dao_invoke(globals(), "DecodePerfCache.load_decode_perf_cache", _arguments)

    def write_decode_perf_cache(self, results: list[tuple[int, float]]) -> None:
        _arguments = {"self": self, "results": results}
        del self, results
        return _dao_invoke(globals(), "DecodePerfCache.write_decode_perf_cache", _arguments)
