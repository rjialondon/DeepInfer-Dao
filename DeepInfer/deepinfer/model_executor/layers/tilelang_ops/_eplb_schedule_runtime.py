"""Keep Torch tensors and kernel handles on the caller thread while Dao executes the schedule."""
from functools import lru_cache
import importlib.util
import keyword
import operator
from pathlib import Path
from types import CodeType, FunctionType


_directory = Path(__file__).resolve().parent
_shared = _directory.parents[1] / "eplb" / "_policy_runtime.py"
_spec = importlib.util.spec_from_file_location(__name__ + "._transport", _shared)
_transport = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_transport)
_host = _transport._host
_host._DRIVER = _directory / "_eplb_schedule_driver.dao"
_host._COMPARE.update(GtE=operator.ge, LtE=operator.le, NotIn=lambda value, seq: value not in seq)
_original_unpack = _host._unpack


def _unpack(value, count):
    if count == 4:
        a, b, c, d = value
        return a, b, c, d
    if count == 5:
        a, b, c, d, e = value
        return a, b, c, d, e
    return _original_unpack(value, count)


@lru_cache
def _callback_code(entry, names, filename):
    # The native lambda binds the same captured cells. Read a cell only when
    # its expression in the corresponding Dao entry actually asks for it.
    if not all(name.isidentifier() and not keyword.iskeyword(name) for name in names):
        raise ValueError("invalid captured name in EPLB benchmark callback")
    captured = ", ".join(names)
    cells = f"(lambda: ({captured},))"
    source = (f"def bind({captured}):\n"
              f"    return lambda: _dao_invoke(globals(), {entry!r}, {{None: {cells}}})")
    factory = next(c for c in compile(source, filename, "exec", dont_inherit=True).co_consts if isinstance(c, CodeType))
    code = next(c for c in factory.co_consts if isinstance(c, CodeType))
    owner, _, name = entry.rpartition(".")
    return code.replace(co_qualname=owner + ".<locals>.<lambda>", co_firstlineno=int(name.rsplit("_", 2)[1]))


class _ScheduleFrame(_host._Frame):
    def __init__(self, namespace, arguments):
        free = arguments.pop(None, None)
        super().__init__(namespace, arguments)
        if free is not None:
            from deepinfer.model_executor.models._decoder_layer_runtime import _CellRegisters
            self.reg = _CellRegisters(self.reg, free)

    def block(self, instructions):
        start = 0
        for index, row in enumerate(instructions):
            if row[0] != "lambda0":
                continue
            if start < index:
                super().block(instructions[start:index])
            _, destination, entry, names = row
            from deepinfer.model_executor.models._decoder_layer_runtime import _CellRegisters
            if not isinstance(self.reg, _CellRegisters):
                self.reg = _CellRegisters(self.reg)
            code = _callback_code(entry, tuple(names), self.namespace["__file__"])
            cells = tuple(self.reg.capture(name) for name in code.co_freevars)
            self.reg[destination] = FunctionType(code, self.namespace, closure=cells)
            start = index + 1
        return super().block(instructions[start:]) if start < len(instructions) else ["ok"]


_host._Frame = _ScheduleFrame
_host._unpack = _unpack
invoke = _transport.invoke
