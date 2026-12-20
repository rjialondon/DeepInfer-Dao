from __future__ import annotations

import logging
import time
from concurrent.futures import Future

import numpy as np
import torch
from xgrammar import CompiledGrammar
from xgrammar import GrammarMatcher as InnerMatcher
from xgrammar.matcher import _FULL_MASK, bitmask_dtype, get_bitmask_shape

from deepinfer import envs

from ._matcher_runtime import invoke as _dao_invoke

DEBUG_PRINT = envs.DEEPINFER_XGRAMMAR_DEBUG
DEEPINFER_XGRAMMAR_TIMEOUT = envs.DEEPINFER_XGRAMMAR_TIMEOUT
MAX_ROLLBACK_TOKENS = envs.DEEPINFER_USE_NEXTN_DECODE + 2
logger = logging.getLogger(__name__)


def _kmp_failure(seq: list[int]) -> list[int]:
    return _dao_invoke(globals(), "_kmp_failure", locals())


def allocate_vocab_mask(
    batch_size: int,
    vocab_size: int,
    pin_memory: bool,
    fill_with_full_mask: bool = False,
) -> torch.Tensor:
    return _dao_invoke(globals(), "allocate_vocab_mask", locals())


def validate_trigger_bound(trigger_tokens: list[int], bound_token_id: int | None) -> None:
    return _dao_invoke(globals(), "validate_trigger_bound", locals())


class XGrammarMatcher:
    def __init__(
        self,
        ctx: CompiledGrammar | None,
        eos_token_id: int | None,
        mask_after_eos: torch.Tensor | None,
        trigger_tokens: list[int],
        bound_token_id: int | None = None,
    ) -> None:
        return _dao_invoke(globals(), "XGrammarMatcher.__init__", locals())

    @staticmethod
    def aborted_matcher(msg: str) -> XGrammarMatcher:
        return _dao_invoke(globals(), "XGrammarMatcher.aborted_matcher", locals())

    @classmethod
    def from_compiled(
        cls,
        compiled: CompiledGrammar,
        vocab_size: int,
        eos_token_id: int,
        trigger_tokens: list[int],
        bound_token_id: int | None = None,
    ) -> XGrammarMatcher:
        return _dao_invoke(globals(), "XGrammarMatcher.from_compiled", locals())

    def is_aborted(self) -> bool:
        return _dao_invoke(globals(), "XGrammarMatcher.is_aborted", locals())

    def set_aborted(self, msg: str) -> None:
        return _dao_invoke(globals(), "XGrammarMatcher.set_aborted", locals())

    def _trigger_pending(self) -> bool:
        return _dao_invoke(globals(), "XGrammarMatcher._trigger_pending", locals())

    def _bound_fired(self) -> bool:
        return _dao_invoke(globals(), "XGrammarMatcher._bound_fired", locals())

    def constrained(self) -> bool:
        return _dao_invoke(globals(), "XGrammarMatcher.constrained", locals())

    def finished(self) -> bool:
        return _dao_invoke(globals(), "XGrammarMatcher.finished", locals())

    def _record_progress(self) -> None:
        return _dao_invoke(globals(), "XGrammarMatcher._record_progress", locals())

    def accept_token(self, token: int) -> bool:
        return _dao_invoke(globals(), "XGrammarMatcher.accept_token", locals())

    def fill_vocab_mask(self, vocab_mask: torch.Tensor, idx: int) -> bool:
        return _dao_invoke(globals(), "XGrammarMatcher.fill_vocab_mask", locals())

    def rollback(self, steps: int) -> None:
        return _dao_invoke(globals(), "XGrammarMatcher.rollback", locals())

    def copy_without_status(self) -> XGrammarMatcher:
        return _dao_invoke(globals(), "XGrammarMatcher.copy_without_status", locals())

    def release(self) -> None:
        return _dao_invoke(globals(), "XGrammarMatcher.release", locals())

    def __del__(self) -> None:
        try:
            _dao_invoke(globals(), "XGrammarMatcher.__del__", locals())
        except Exception:
            pass


class XGrammarMatcherFuture:
    def __init__(
        self,
        task: Future,
        timeout: int = DEEPINFER_XGRAMMAR_TIMEOUT,
    ) -> None:
        return _dao_invoke(globals(), "XGrammarMatcherFuture.__init__", locals())

    def release(self) -> None:
        return _dao_invoke(globals(), "XGrammarMatcherFuture.release", locals())

    def _log_abort(self) -> None:
        return _dao_invoke(globals(), "XGrammarMatcherFuture._log_abort", locals())

    def _resolve(self, timeout: float) -> None:
        return _dao_invoke(globals(), "XGrammarMatcherFuture._resolve", locals())

    def result(self) -> XGrammarMatcher:
        return _dao_invoke(globals(), "XGrammarMatcherFuture.result", locals())

    def try_result(self) -> XGrammarMatcher | None:
        return _dao_invoke(globals(), "XGrammarMatcherFuture.try_result", locals())


# Preserve the public field inventory on interpreters that provide it.
if "__static_attributes__" in vars(XGrammarMatcher):
    XGrammarMatcher.__static_attributes__ = (
        "_progress_history",
        "_trigger_failure",
        "aborted_msg",
        "bound_token_id",
        "ctx",
        "eos_token_id",
        "inner_matcher",
        "mask_after_eos",
        "tokens_after_bound",
        "tokens_after_eos",
        "tokens_in_matcher",
        "trigger_progress",
        "trigger_tokens",
    )
if "__static_attributes__" in vars(XGrammarMatcherFuture):
    XGrammarMatcherFuture.__static_attributes__ = (
        "has_printed_error",
        "res",
        "start_time",
        "task",
        "timeout",
    )


__all__ = [
    "DEBUG_PRINT",
    "MAX_ROLLBACK_TOKENS",
    "DEEPINFER_XGRAMMAR_TIMEOUT",
    "XGrammarMatcher",
    "XGrammarMatcherFuture",
]
