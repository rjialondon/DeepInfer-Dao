"""Adapt the adjacent attention host for the sparse indexer's Dao driver.

Each driver needs its own pool of interpreter processes. Loading the shared
implementation into an independent module namespace also isolates its thread
state, fork hooks and shutdown handlers when attention calls the indexer.
"""
import importlib.util
import operator
from pathlib import Path


_path = Path(__file__).resolve().with_name("_attn_runtime.py")
_spec = importlib.util.spec_from_file_location(__name__ + "._host", _path)
_host = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_host)
_host._DRIVER = _path.with_name("_index_attn_driver.dao")
_host._COMPARE.update({"Lt": operator.lt, "LtE": operator.le, "NotIn": lambda x, ys: x not in ys})


class _IndexFrame(_host._Frame):
    def call(self, dst, fn, argnames, kwnames):
        if isinstance(argnames, list):
            return super().call(dst, fn, argnames, kwnames)

        # A starred positional argument was expanded at its source evaluation
        # point. Dao has already finished forming the argument list in this register.
        reg = self.reg
        args = reg[argnames]
        kwargs = {key: reg[name] for key, name in kwnames if key is not None}
        if kwnames and kwnames[-1][0] is None:
            reg[dst] = reg[fn](*args, **kwargs, **reg[kwnames[-1][1]])
        else:
            reg[dst] = reg[fn](*args, **kwargs)


_host._Frame = _IndexFrame
invoke = _host.invoke
_close_sessions = _host._close_sessions
