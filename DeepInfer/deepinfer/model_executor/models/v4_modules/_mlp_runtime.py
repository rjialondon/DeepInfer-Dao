"""Use the adjacent Dao transport with a separate pool for V4 expert calls."""
import builtins
import importlib.util
import math
import operator
import struct
from pathlib import Path


_path = Path(__file__).resolve().with_name("_attn_runtime.py")
_spec = importlib.util.spec_from_file_location(__name__ + "._host", _path)
_host = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_host)
_host._DRIVER = _path.with_name("_mlp_driver.dao")
_host._BINARY.update(Div=operator.truediv, BitAnd=operator.and_)

_original_unpack = _host._unpack


def _unpack(value, count):
    if count == 4:
        a, b, c, d = value
        return a, b, c, d
    return _original_unpack(value, count)


def _merge_keywords(destination, func, mapping):
    """Merge at the ** expression, before evaluating subsequent arguments."""
    try:
        if isinstance(mapping, dict) and type(mapping).__iter__ is dict.__iter__:
            # CPython's dict fast path bypasses overridden keys and __getitem__.
            for key, value in dict.items(mapping):
                if key in destination:
                    break
                destination[key] = value
            else:
                return
        else:
            # PyMapping_Keys first materializes the keys and only then fetches values.
            keys = mapping.keys()
            try:
                iterator = iter(keys)
            except TypeError:
                iterator = None
            if iterator is None:
                raise TypeError(f"{type(mapping).__name__}.keys() returned a non-iterable (type {type(keys).__name__})")
            for key in list(iterator):
                if key in destination:
                    break
                destination[key] = mapping[key]
            else:
                return
    except AttributeError:
        bad_mapping = True
    except KeyError as error:
        if len(error.args) != 1:
            raise
        key, = error.args
        bad_mapping = False
    else:
        bad_mapping = False

    # Obtain the native callable name without invoking it. Repeating a plain string
    # fails before the call, including for bound methods and non-callable targets.
    marker = {"__dao_duplicate__": None}
    try:
        func(**marker, **marker)
    except TypeError as diagnostic:
        prefix = str(diagnostic).removesuffix(" got multiple values for keyword argument '__dao_duplicate__'")
    if bad_mapping:
        raise TypeError(f"{prefix} argument after ** must be a mapping, not {type(mapping).__name__}")
    raise TypeError(f"{prefix} got multiple values for keyword argument '{key!s}'")


class _Catch:
    """Participate in the same LIFO unwinding as Python context managers."""
    def __init__(self, frame):
        self.frame = frame

    def __exit__(self, kind, error, trace):
        if error is None:
            return False
        # Use Python's exception-matching rules, including lookup in the module at failure time.
        handler = self.frame.namespace.get("Exception", builtins.Exception)
        context = error.__context__
        try:
            raise error
        except handler:
            self.frame.handled = error
            return True
        except BaseException:
            return False
        finally:
            error.__traceback__ = trace
            error.__context__ = context


class _MlpFrame(_host._Frame):
    handled = None

    def block(self, instructions):
        start = 0
        for i, instruction in enumerate(instructions):
            op = instruction[0]
            if op not in {"catch", "endtry", "reraise", "kwmerge", "star_list", "tuple_from"}:
                continue
            if start < i:
                super().block(instructions[start:i])
            start = i + 1
            args = instruction[1:]
            if op == "catch":
                self.exits.append((args[0], _Catch(self)))
            elif op == "endtry":
                _, marker = self.exits.pop()
                if not isinstance(marker, _Catch):
                    raise RuntimeError("MLP try scope closed out of order")
            elif op == "reraise":
                raise
            elif op == "kwmerge":
                dst, func, mapping = args
                _merge_keywords(self.reg[dst], self.reg[func], self.reg[mapping])
            elif op in ("star_list", "tuple_from"):
                dst, value = args
                self.reg[dst] = [*self.reg[value]] if op == "star_list" else tuple(self.reg[value])
        if start < len(instructions):
            super().block(instructions[start:])
        return ["ok"]

    def numeric(self, op, dst, left, right):
        a, b = self.reg[left], self.reg[right]
        if op in ("Add", "Sub", "Mult", "Div") and (op == "Div" or type(a) is float or type(b) is float):
            # Represent native binary64 operands losslessly on a text-only channel.
            def word(value):
                if type(value) is float and math.isfinite(value) or type(value) is int and abs(value) <= 2**53:
                    return struct.pack(">d", value).hex()
                return None
            first, second = word(a), word(b)
            if first is not None and second is not None and (op != "Div" or b != 0):
                return ["floats", first, second]
        return super().numeric(op, dst, left, right)

    def handle(self, op, args):
        if op == "float-result":
            self.reg[args[0]] = struct.unpack(">d", bytes.fromhex(args[1]))[0]
            return ["ok"]
        if self.handled is None:
            return super().handle(op, args)
        # A handler spans multiple Dao exchanges. Re-enter its Python exception
        # context for callbacks such as logger.exception() and for bare raise.
        original = self.handled
        trace, context = original.__traceback__, original.__context__
        try:
            raise original
        except BaseException:
            original.__traceback__, original.__context__ = trace, context
            return super().handle(op, args)

    def unwind(self, error):
        result = super().unwind(error)
        if result[0] == "error":
            _host._ACTIVE.failure = self.error, self.error.__context__
        return result


_host._unpack = _unpack
_host._Frame = _MlpFrame
_close_sessions = _host._close_sessions


def invoke(namespace, name, arguments):
    previous = getattr(_host._ACTIVE, "failure", None)
    _host._ACTIVE.failure = None
    try:
        return _host.invoke(namespace, name, arguments)
    except BaseException as error:
        # Raising the terminal error in an already-active outer except block
        # would otherwise replace its inner handler's implicit exception context.
        failure = _host._ACTIVE.failure
        if failure is not None and error is failure[0]:
            error.__context__ = failure[1]
        raise
    finally:
        _host._ACTIVE.failure = previous
