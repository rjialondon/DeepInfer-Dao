"""Extend the worker transport for compiled ModelRunner methods."""
import importlib.util
import math
import operator
from pathlib import Path
import struct
import sys


_directory = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(__name__ + "._transport", _directory / "_worker_runtime.py")
_transport = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_transport)
_host = _transport._host
_host._DRIVER = _directory / "_model_runner_driver.dao"
_host._BINARY.update(Div=operator.truediv, ISub=operator.isub)
_host._COMPARE.update(Lt=operator.lt)
_original_unpack = _host._unpack


def _unpack(value, count):
    if count == 5:
        a, b, c, d, e = value
        return a, b, c, d, e
    return _original_unpack(value, count)


class _Exit:
    def __init__(self, callback):
        self.callback = callback

    def __exit__(self, kind, error, trace):
        return self.callback(kind, error, trace)


def _enter(manager):
    # Python looks up with-protocol methods on the type, binding descriptors
    # to the instance. Keeping the bound exit also survives class mutation.
    cls = type(manager)
    mro = type.__getattribute__(cls, "__mro__")
    namespaces = [type.__getattribute__(base, "__dict__") for base in mro]
    if any(not any(name in mapping for mapping in namespaces) for name in ("__enter__", "__exit__")):
        # Run invalid managers directly to retain their native lookup order and diagnostic.
        with manager:
            pass
        raise RuntimeError("context protocol changed during lookup")

    def special(name):
        for namespace in namespaces:
            if name in namespace:
                method = namespace[name]
                bind = getattr(type(method), "__get__", None)
                return bind(method, manager, cls) if bind is not None else method
        raise TypeError(f"{cls.__name__} lost {name} during context setup")

    # LOAD_SPECIAL in 3.14 resolves exit first. BEFORE_WITH resolves enter first.
    if sys.version_info >= (3, 14):
        leave, enter = special("__exit__"), special("__enter__")
    else:
        enter, leave = special("__enter__"), special("__exit__")
    return _Exit(leave), enter()


def _generator(namespace, entry, iterator, item_name, captures):
    while True:
        try:
            item = next(iterator)
        except StopIteration:
            return
        yield invoke(namespace, entry, {**captures, item_name: item})


def _float_word(value):
    if type(value) is float and math.isfinite(value) or type(value) is int and abs(value) <= 2**53:
        return struct.pack(">d", value).hex()
    return None


class _ModelRunnerFrame(_host._Frame):
    def block(self, instructions):
        start = 0
        for i, row in enumerate(instructions):
            op = row[0]
            if not (op == "format" and len(row) == 5 or op == "generator" and len(row) == 6 or op in ("enter", "leave")):
                continue
            if start < i:
                super().block(instructions[start:i])
            if op == "enter":
                _, register, resume, *target = row
                scope, entered = _enter(self.reg[register])
                self.exits.append((resume, scope))
                if target:
                    self.reg[target[0]] = entered
                del entered, scope
            elif op == "leave":
                _, scope = self.exits.pop()
                # A normal with exit preserves the calling exception context when
                # __exit__ raises. Enclosing scopes must see that chain immediately.
                scope.__exit__(None, None, None)
                del scope
            elif op == "format":
                _, dst, source, conversion, spec = row
                value = self.reg[source]
                if conversion != -1:
                    value = {114: repr, 115: str, 97: ascii}[conversion](value)
                self.reg[dst] = format(value, self.reg[spec])
            else:
                _, dst, entry, iterator, item, variables = row
                captures = {name: self.reg[reg] for name, reg in variables}
                gen = _generator(self.namespace, entry, self.reg[iterator], item, captures)
                gen.__name__ = "<genexpr>"
                gen.__qualname__ = entry.rpartition(".")[0] + ".<locals>.<genexpr>"
                self.reg[dst] = gen
            start = i + 1
        return super().block(instructions[start:]) if start < len(instructions) else ["ok"]

    def numeric(self, op, dst, left, right):
        a, b = self.reg[left], self.reg[right]
        if op == "ISub" and type(a) is int and type(b) is int and abs(a) <= 2**30 and abs(b) <= 2**30:
            return ["ints", a, b]
        if op in ("Add", "Sub", "ISub", "Mult", "Div") and (op == "Div" or type(a) is float or type(b) is float):
            first, second = _float_word(a), _float_word(b)
            if first is not None and second is not None and (op != "Div" or b != 0):
                return ["floats", first, second]
        return super().numeric(op, dst, left, right)

    def handle(self, op, args):
        if op == "float-result":
            self.reg[args[0]] = struct.unpack(">d", bytes.fromhex(args[1]))[0]
            return ["ok"]
        return super().handle(op, args)


_host._Frame = _ModelRunnerFrame
_host._unpack = _unpack
invoke = _transport.invoke
_close_sessions = _transport._close_sessions
