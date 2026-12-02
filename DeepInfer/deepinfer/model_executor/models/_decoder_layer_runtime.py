"""Bind decoder entries and their one-argument callback to a private reentrant transport."""
from functools import lru_cache
import importlib.util
import keyword
from pathlib import Path
from types import CellType, CodeType, FunctionType

_directory = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(__name__ + "._transport", _directory / "_deepseek_runtime.py")
_transport = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_transport)
_host = _transport._host
_host._DRIVER = _directory / "_decoder_layer_driver.dao"


@lru_cache
def _callback_code(entry, parameter, names):
    # Let Python bind the original keyword name and expose only the actual free cells.
    identifiers = (*names, parameter)
    if not all(name.isidentifier() and not keyword.iskeyword(name) for name in identifiers):
        raise ValueError("invalid decoder lambda binding")
    # The nested function carries the existing cells into the new frame. Reading
    # all values here would run ahead of any descriptor called by the Dao body.
    captures = ", ".join(names)
    arguments = f"{{{parameter!r}: {parameter}, None: (lambda: ({captures},))}}"
    factory = (f"def bind({captures}):\n"
               f"    return lambda {parameter}: _dao_invoke(globals(), {entry!r}, {arguments})")
    module = compile(factory, "<decoder Dao callback>", "exec")
    outer = next(c for c in module.co_consts if isinstance(c, CodeType))
    inner = next(c for c in outer.co_consts if isinstance(c, CodeType))
    return inner.replace(co_qualname=entry.rpartition(".")[0] + ".<locals>.<lambda>")


class _CellRegisters(_host._Registers):
    def __init__(self, values, free=None):
        super().__init__(values)
        self.cells = {} if free is None else dict(zip(free.__code__.co_freevars, free.__closure__, strict=True))
        self.free_names = frozenset(self.cells)

    def capture(self, name):
        if name not in self.cells:
            self.cells[name] = CellType(self.pop(name)) if name in self else CellType()
        return self.cells[name]

    def __missing__(self, name):
        if name not in self.cells:
            return super().__missing__(name)
        try:
            return self.cells[name].cell_contents
        except ValueError:
            pass
        if name in self.free_names:
            raise NameError(f"cannot access free variable '{name}' where it is not associated with a value in enclosing scope", name=name)
        return super().__missing__(name)

    def __setitem__(self, name, value):
        if name in self.cells:
            self.cells[name].cell_contents = value
        else:
            super().__setitem__(name, value)

    def clear(self):
        self.cells.clear()
        super().clear()


class _DecoderFrame(_host._Frame):
    def __init__(self, namespace, arguments):
        free = arguments.pop(None, None)
        super().__init__(namespace, arguments)
        if free is not None:
            self.reg = _CellRegisters(self.reg, free)

    def block(self, instructions):
        start = 0
        for index, row in enumerate(instructions):
            if row[0] != "lambda1":
                continue
            if start < index:
                super().block(instructions[start:index])
            _, destination, entry, parameter, names = row
            if not isinstance(self.reg, _CellRegisters):
                self.reg = _CellRegisters(self.reg)
            code = _callback_code(entry, parameter, tuple(names))
            cells = tuple(self.reg.capture(name) for name in code.co_freevars)
            self.reg[destination] = FunctionType(code, self.namespace, "<lambda>", closure=cells)
            start = index + 1
        return super().block(instructions[start:]) if start < len(instructions) else ["ok"]


_host._Frame = _DecoderFrame
invoke = _transport.invoke
_close_sessions = _transport._close_sessions
