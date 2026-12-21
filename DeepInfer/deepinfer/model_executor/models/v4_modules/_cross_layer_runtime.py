"""Run shared-layer topology decisions in Dao with caller-owned configuration objects."""
import atexit
from functools import lru_cache
import importlib.util
import math
import os
import operator
from pathlib import Path
import select
import threading
import time
from types import FunctionType


def _load(name, path):
    spec = importlib.util.spec_from_file_location(__name__ + "." + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_directory = Path(__file__).resolve().parent
_yoco = _load("_generators", _directory / "_yoco_runtime.py")
_policy = _load("_pipes", _directory.parents[1] / "eplb" / "_policy_runtime.py")
_host = _policy._host
_host._DRIVER = _directory / "_cross_layer_driver.dao"
_host._COMPARE.update(Lt=operator.lt, LtE=operator.le, GtE=operator.ge)
_CellRegisters = _yoco._transport._CellRegisters


def _setting(name, default, minimum):
    value = int(os.environ.get(name, str(default)))
    if not minimum <= value <= 2**31 - 1:
        raise ValueError(f"{name} must be in [{minimum}, 2147483647]")
    return value


class _Session(_policy._Session):
    def __init__(self, executable):
        self.closed = True
        self.timeout = _setting("DEEPINFER_DAO_CROSS_LAYER_TIMEOUT_MS", 120000, 1) / 1000
        # Use this module's timeout and driver with the existing nonblocking pipe protocol.
        _policy._Session.__base__.__init__(self, executable)
        try:
            os.set_blocking(self.proc.stdin.fileno(), False)
            os.set_blocking(self.proc.stdout.fileno(), False)
        except BaseException:
            self.close()
            raise

    def _wait(self, fd, event, deadline):
        poller = select.poll()
        poller.register(fd, event)
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not poller.poll(math.ceil(remaining * 1000)):
            raise TimeoutError("cross-layer Dao transport timed out")

    def receive(self):
        try:
            return super().receive()
        except RuntimeError as error:
            text = str(error)
            if text.startswith("EPLB Dao exited: "):
                raise RuntimeError("cross-layer Dao exited: " + text.removeprefix("EPLB Dao exited: ")) from None
            raise


@lru_cache
def _generator_code(entry, item, captures, targets, projection, filename):
    # Only the original loop targets are visible in gi_frame.f_locals. The Dao
    # entry computes a singleton, or an empty tuple when its guard rejects a row.
    names = [_yoco._ident(name) for name in targets]
    target = ", ".join(names)
    value = f"({target},)" if len(names) > 1 else target
    bindings = "{" + repr(item) + ": " + value + ", None: " + _yoco._cells(captures) + "}"
    step = f"_dao_invoke(globals(), {entry!r}, {bindings})"
    if projection == "unfiltered":
        expression = f"({step}[0] for {target} in ())"
    elif projection == "identity" and len(names) == 1:
        expression = f"({target} for {target} in () if {step})"
    else:
        raise ValueError("invalid cross-layer generator projection")
    definition = f"def bind({', '.join(captures)}):\n    return {expression}"
    factory = _yoco._code(compile(definition, filename, "exec", dont_inherit=True), "bind")
    owner, _, symbol = entry.rpartition(".")
    return _yoco._code(factory, "<genexpr>").replace(co_qualname=owner + ".<locals>.<genexpr>",
                                                     co_firstlineno=int(symbol.rsplit("_", 2)[1]))


class _CrossLayerFrame(_host._Frame):
    def __init__(self, namespace, arguments):
        free = arguments.pop(None, None)
        super().__init__(namespace, arguments)
        self.reg = _CellRegisters(self.reg, free if free is not None and free.__closure__ else None)

    def block(self, instructions):
        start = 0
        for index, row in enumerate(instructions):
            if row[0] not in ("filtered_generator", "fresh_cells"):
                continue
            if start < index:
                super().block(instructions[start:index])
            if row[0] == "fresh_cells":
                # Generators from a previous evaluation keep their own captured cells.
                for name in row[1]:
                    self.reg.cells.pop(name, None)
                    self.reg.pop(name, None)
            else:
                _, dst, entry, iterator, item, captures, targets, *aliases, projection = row
                code = _generator_code(entry, item, tuple(captures), tuple(targets), projection,
                                       self.namespace["__file__"])
                registers = dict(zip(captures, aliases[0] if aliases else captures, strict=True))
                cells = tuple(self.reg.capture(registers[name]) for name in code.co_freevars)
                self.reg[dst] = FunctionType(code, self.namespace, closure=cells)(self.reg[iterator])
            start = index + 1
        if start < len(instructions):
            return super().block(instructions[start:])
        return ["ok"]


    def unwind(self, error):
        reply = super().unwind(error)
        if reply[0] == "error":
            _host._ACTIVE.frame_failure = self.error, self.error.__context__
        return reply


def _invoke(namespace, name, arguments):
    # The transport reports termination after leaving the host callback's except.
    # Preserve any inner exception it chained while the original caller handled another.
    state = _host._ACTIVE
    previous = getattr(state, "frame_failure", None)
    state.frame_failure = None
    try:
        return _host.invoke(namespace, name, arguments)
    except BaseException as error:
        failure = state.frame_failure
        if failure is not None and failure[0] is error:
            error.__context__ = failure[1]
        raise
    finally:
        state.frame_failure = previous


_host._Frame = _CrossLayerFrame
_host._Session = _Session
_close_sessions = _host._close_sessions


def _close(pool):
    for session in pool.values():
        session.close()
    pool.clear()


class _IdleSessions:
    """Own idle pools; a borrowed pool is reachable only on its calling thread."""
    def __init__(self):
        self.changed = threading.Condition()
        self.pending = {}
        self.worker = None
        self.stopping = False

    def take(self, key, settings, reuse):
        with self.changed:
            entry = self.pending.pop(key, None)
            if entry is not None:
                deadline, previous, pool = entry
                if reuse and previous == settings and time.monotonic() < deadline:
                    return pool
                _close(pool)
            return {}

    def release(self, key, settings, pool, seconds):
        with self.changed:
            if not pool or not seconds or self.stopping:
                _close(pool)
                self.changed.notify()
                return
            self.pending[key] = (time.monotonic() + seconds, settings, pool)
            if self.worker is not None:
                self.changed.notify()
                return
            worker = threading.Thread(target=self._reap, name="cross-layer-Dao-idle", daemon=True)
            self.worker = worker

        # Thread.start waits for bootstrap. A finalizer on the new thread can
        # call take() before bootstrap signals readiness, so never hold changed here.
        try:
            worker.start()
        except RuntimeError:
            with self.changed:
                if self.worker is not worker:
                    return
                self.worker = None
                # Other callers may have returned or borrowed pools during startup.
                abandoned, self.pending = self.pending, {}
            for _, _, idle_pool in abandoned.values():
                _close(idle_pool)

    def _reap(self):
        with self.changed:
            while self.pending:
                key = min(self.pending, key=lambda k: self.pending[k][0])
                delay = self.pending[key][0] - time.monotonic()
                if delay > 0:
                    # A request can claim this pool while the condition is unlocked.
                    self.changed.wait(delay)
                else:
                    _close(self.pending.pop(key)[2])
            self.worker = None

    def shutdown(self):
        with self.changed:
            self.stopping = True
            for _, _, pool in self.pending.values():
                _close(pool)
            self.pending.clear()
            self.changed.notify_all()


_idle = _IdleSessions()
atexit.register(_idle.shutdown)
if hasattr(os, "register_at_fork"):
    # The shared host closes inherited descriptors first. Freeze idle ownership
    # across fork, then give the child its own unlocked condition and empty cache.
    os.register_at_fork(before=lambda: _idle.changed.acquire(),
                        after_in_parent=lambda: _idle.changed.release(),
                        after_in_child=_idle.__init__)


def invoke(namespace, name, arguments):
    state = _host._ACTIVE
    if getattr(state, "level", 0):
        return _invoke(namespace, name, arguments)

    milliseconds = _setting("DEEPINFER_DAO_CROSS_LAYER_IDLE_MS", 1500, 0)
    settings = (os.environ.get("DEEPINFER_DAO_FURNACE"),
                os.environ.get("DEEPINFER_DAO_CROSS_LAYER_TIMEOUT_MS", "120000"))
    if not hasattr(state, "idle_key"):
        state.idle_key = object()
    key = state.idle_key
    state.pool = _idle.take(key, settings, milliseconds)
    reuse = 0
    try:
        result = _invoke(namespace, name, arguments)
        reuse = milliseconds / 1000
        return result
    finally:
        pool = getattr(state, "pool", {})  # A fork in a host callback clears thread locals.
        state.pool = {}
        _idle.release(key, settings, pool, reuse)
