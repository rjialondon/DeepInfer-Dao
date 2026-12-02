"""Bind the DFlash Dao driver to the existing tensor transport."""
from contextlib import contextmanager
import importlib.util
import operator
from pathlib import Path


_directory = Path(__file__).resolve().parent
_shared = _directory.parent / "v4_modules" / "_attn_runtime.py"
_spec = importlib.util.spec_from_file_location(__name__ + "._transport", _shared)
_host = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_host)
_host._DRIVER = _directory / "_dflash_driver.dao"
_host._COMPARE.update({"LtE": operator.le, "GtE": operator.ge})
_original_unpack = _host._unpack


def _unpack(values, count):
    if count == 4:
        a, b, c, d = values
        return a, b, c, d
    return _original_unpack(values, count)


def _generator(namespace, name, iterator, item_name):
    # The outer expression already acquired the iterator. Defer both next()
    # and the element's operations, including side effects, to the consumer.
    while True:
        try:
            item = next(iterator)
        except StopIteration:
            return
        yield invoke(namespace, name, {item_name: item})


@contextmanager
def _timer_scope(timer):
    # A with statement ignores __exit__'s result after a normal return.
    # Let Python handle both that case and the exceptional truth test.
    with timer:
        yield


class _DFlashFrame(_host._Frame):
    def unwind(self, error):
        response = super().unwind(error)
        if self.error is not None and self.error is not error:
            # The transport reports termination on its next round trip. Preserve
            # the context established by __exit__ before leaving this except.
            _host._ACTIVE.exception_chain = (self.error, self.error.__context__)
        return response

    def block(self, instructions):
        start = 0
        for i, row in enumerate(instructions):
            operation = row[0]
            if operation not in ("generator", "super", "raise", "enter"):
                continue
            if start < i:
                super().block(instructions[start:i])
            if operation == "generator":
                _, dst, name, iterator, item_name = row
                gen = _generator(self.namespace, name, self.reg[iterator], item_name)
                gen.__name__ = "<genexpr>"
                gen.__qualname__ = name.rpartition(".")[0] + ".<locals>.<genexpr>"
                self.reg[dst] = gen
            elif operation == "enter":
                _, register, resume = row
                stack = _host.ExitStack()
                stack.enter_context(_timer_scope(self.reg[register]))
                self.exits.append((resume, stack))
            elif operation == "raise":
                raise self.reg[row[1]]
            else:
                _, dst, _, receiver = row
                self.reg[dst] = super(self.reg["__class__"], self.reg[receiver])
            start = i + 1
        return super().block(instructions[start:]) if start < len(instructions) else ["ok"]


_host._Frame = _DFlashFrame
_host._unpack = _unpack


def invoke(namespace, name, arguments):
    active = _host._ACTIVE
    previous = getattr(active, "exception_chain", None)
    active.exception_chain = None
    try:
        return _host.invoke(namespace, name, arguments)
    except BaseException as error:
        chain = active.exception_chain
        if chain is not None and chain[0] is error:
            error.__context__ = chain[1]
        raise
    finally:
        active.exception_chain = previous


_close_sessions = _host._close_sessions
