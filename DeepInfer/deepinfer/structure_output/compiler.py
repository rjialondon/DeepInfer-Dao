from __future__ import annotations

import logging

from xgrammar import CompiledGrammar, TokenizerInfo
from xgrammar import GrammarCompiler as InnerCompiler

from deepinfer import envs

from ._compiler_runtime import invoke as _dao_invoke

logger = logging.getLogger(__name__)


class XGrammarCompiler:
    def __init__(self, tokenizer_info: TokenizerInfo, num_threads: int) -> None:
        return _dao_invoke(globals(), "__init__", locals())

    def clear(self) -> None:
        return _dao_invoke(globals(), "clear", locals())

    def close(self) -> None:
        return _dao_invoke(globals(), "close", locals())

    def __del__(self) -> None:
        try:
            return _dao_invoke(globals(), "__del__", locals())
        except Exception:
            pass

    def dispatch_and_compile(self, schema_type: str, schema: str) -> CompiledGrammar:
        return _dao_invoke(globals(), "dispatch_and_compile", locals())


if "__static_attributes__" in vars(XGrammarCompiler):
    XGrammarCompiler.__static_attributes__ = ("cache_limit_bytes", "disable_cache", "inner_compiler", "vocab_size")


__all__ = ["XGrammarCompiler"]
