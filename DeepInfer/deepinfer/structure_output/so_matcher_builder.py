from __future__ import annotations

import logging
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from typing import TYPE_CHECKING

from xgrammar import TokenizerInfo

from deep_cluster.topology import bind_memory_numa, numa_nodes_for_logical_cpus
from deepinfer.structure_output.compiler import XGrammarCompiler
from deepinfer.structure_output.matcher import XGrammarMatcher, XGrammarMatcherFuture, validate_trigger_bound

from ._so_matcher_builder_runtime import invoke as _dao_invoke

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

logger = logging.getLogger(__name__)


class SOMatcherBuilder:
    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        vocab_size: int,
        eos_id: int,
        *,
        max_workers: int = 1,
        bind_cpus: list[int] | None = None,
    ) -> None:
        return _dao_invoke(globals(), "__init__", locals())

    def build(self, so_args: dict, replay_tokens: list[int] | None = None) -> XGrammarMatcherFuture:
        return _dao_invoke(globals(), "build", locals())

    def submit(
        self,
        seq: object,
        so_args: dict,
        on_ready: Callable[[object], None],
        *,
        replay_tokens: list[int] | None = None,
    ) -> None:
        """异步构建 matcher，编完后由 pump 挂到 seq 上并调用 on_ready(seq) 入调度。"""
        return _dao_invoke(globals(), "submit", locals())

    def pump(self) -> None:
        """轮询 pending，把已编完的 seq 出队并 on_ready 入调度。"""
        return _dao_invoke(globals(), "pump", locals())

    def has_pending(self) -> bool:
        return _dao_invoke(globals(), "has_pending", locals())

    def get_num_pending(self) -> int:
        return _dao_invoke(globals(), "get_num_pending", locals())

    def shutdown(self) -> None:
        return _dao_invoke(globals(), "shutdown", locals())


if "__static_attributes__" in vars(SOMatcherBuilder):
    SOMatcherBuilder.__static_attributes__ = (
        "_compiler", "_eos_id", "_pending", "_pool", "_tokenizer_info", "_vocab_size"
    )
