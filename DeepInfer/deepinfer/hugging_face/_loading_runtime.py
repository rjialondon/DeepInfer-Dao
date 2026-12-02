"""Run HF validation with caller-owned Python objects and safetensors contexts."""
import builtins
from functools import lru_cache
import importlib.util
from pathlib import Path
from types import FunctionType


_directory = Path(__file__).resolve().parent
_shared = _directory.parent / "model_executor" / "models" / "v4_modules" / "_yoco_runtime.py"
_spec = importlib.util.spec_from_file_location(__name__ + "._transport", _shared)
_transport = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_transport)
_host = _transport._host
_host._DRIVER = _directory / "_loading_driver.dao"


@lru_cache
def _source_call_code(filename, qualname, lineno):
    # Logging inspects its immediate caller. Run the bound method at the source
    # call's position without modifying the logger, handler, or global record factory.
    def forward(callback, args, kwargs):
        return callback(*args, **kwargs)

    return forward.__code__.replace(co_filename=filename, co_name=qualname.rsplit(".", 1)[-1],
                                    co_qualname=qualname, co_firstlineno=lineno - 1)


class _ExceptClause:
    """A source except clause shares the unwind stack with enclosing with statements."""
    def __init__(self, frame, exception_type, binding):
        self.frame = frame
        self.exception_type = exception_type
        self.binding = binding

    def __exit__(self, kind, error, trace):
        if error is None:
            return False
        namespace = self.frame.namespace
        handler = namespace[self.exception_type] if self.exception_type in namespace else getattr(builtins, self.exception_type)
        context = error.__context__
        try:
            raise error
        except handler:
            if self.binding is not None:
                self.frame.reg[self.binding] = error
            self.frame.caught.append((self.binding, error))
            return True
        except BaseException:
            return False
        finally:
            error.__traceback__ = trace
            error.__context__ = context


class _LoadingFrame(_host._Frame):
    def __init__(self, namespace, arguments):
        closure = arguments.get(None)
        if closure is not None and closure.__closure__ is None:
            arguments.pop(None)
        super().__init__(namespace, arguments)
        self.caught = []

    def _in_handler(self, function, *args):
        if not self.caught:
            return function(*args)
        # One source except suite can span several round trips to the Dao driver.
        # Restore its active exception for callbacks, formatting, and raise-from.
        error = self.caught[-1][1]
        trace, context = error.__traceback__, error.__context__
        try:
            raise error
        except BaseException:
            error.__traceback__, error.__context__ = trace, context
            return function(*args)

    def _source_call(self, dst, fn, arguments, keywords, qualname, lineno):
        code = _source_call_code(self.namespace["__file__"], qualname, lineno)
        forward = FunctionType(code, self.namespace)
        args = [self.reg[name] for name in arguments]
        kwargs = {key: self.reg[value] for key, value in keywords}
        self.reg[dst] = forward(self.reg[fn], args, kwargs)

    def _raise_from(self, exc, cause):
        raise self.reg[exc] from self.reg[cause]

    def block(self, instructions):
        start = 0
        for i, row in enumerate(instructions):
            op = row[0]
            if op not in ("catch", "endtry", "raise_from", "endexcept", "source_call"):
                continue
            if start < i:
                self._in_handler(super().block, instructions[start:i])
            if op == "catch":
                _, resume, kind, binding = row
                self.exits.append((resume, _ExceptClause(self, kind, binding)))
            elif op == "endtry":
                _, guard = self.exits.pop()
                if not isinstance(guard, _ExceptClause):
                    raise RuntimeError("HF loading try scopes closed out of order")
            elif op == "endexcept":
                binding, _ = self.caught.pop()
                if binding is not None:
                    self.reg.pop(binding, None)
            elif op == "source_call":
                self._in_handler(self._source_call, *row[1:])
            else:
                self._in_handler(self._raise_from, *row[1:])
            start = i + 1
        if start < len(instructions):
            self._in_handler(super().block, instructions[start:])
        return ["ok"]

    def handle(self, op, args):
        if op == "block":
            return self.block(args[0])
        return self._in_handler(super().handle, op, args)

    def unwind(self, error):
        result = super().unwind(error)
        if result[0] == "error":
            self.caught.clear()
            _host._ACTIVE.loading_error = self.error, self.error.__context__
        return result


_host._Frame = _LoadingFrame
_close_sessions = _host._close_sessions


def invoke(namespace, name, arguments):
    active = _host._ACTIVE
    previous = getattr(active, "loading_error", None)
    active.loading_error = None
    try:
        return _transport.invoke(namespace, name, arguments)
    except BaseException as error:
        # A caller's active except may otherwise overwrite the saved inner context.
        failure = active.loading_error
        if failure is not None and error is failure[0]:
            error.__context__ = failure[1]
        raise
    finally:
        active.loading_error = previous
