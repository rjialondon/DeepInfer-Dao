"""Keep live Python/Torch objects in the caller while Dao drives attention control flow."""
import atexit
import builtins
from contextlib import ExitStack
import json
import operator
import os
from pathlib import Path
import select
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import weakref


_DRIVER = Path(__file__).resolve().with_name("_attn_driver.dao")
# Adapters load their own copy of this module and replace _DRIVER before borrowing.
_TIMEOUT_SETTINGS = {
    "_attn_driver.dao": "DEEPINFER_DAO_ATTN_TIMEOUT_MS",
    "_hc_driver.dao": "DEEPINFER_DAO_HC_TIMEOUT_MS",
}
_BINARY = {"Add": operator.add, "IAdd": operator.iadd, "Mult": operator.mul,
           "Sub": operator.sub, "FloorDiv": operator.floordiv, "Pow": operator.pow,
           "Mod": operator.mod}
_COMPARE = {"Eq": operator.eq, "NotEq": operator.ne, "Is": operator.is_,
            "IsNot": operator.is_not, "Gt": operator.gt, "In": lambda x, ys: x in ys}
_UNARY = {"Not": operator.not_, "USub": operator.neg, "UAdd": operator.pos}


class _Registers(dict):
    def __missing__(self, name):
        raise UnboundLocalError(f"cannot access local variable '{name}' where it is not associated with a value")


def _unpack(value, count):
    # Execute the corresponding Python unpack, including the extra-item probe and diagnostics.
    if count == 2:
        a, b = value
        return a, b
    if count == 3:
        a, b, c = value
        return a, b, c
    raise RuntimeError(f"unknown attention unpack arity {count}")


class _Frame:
    def __init__(self, namespace, arguments):
        self.namespace = namespace
        self.reg = _Registers(arguments)
        self.exits = []
        self.error = None

    def block(self, instructions):
        reg = self.reg
        for op, *args in instructions:
            dst = args[0] if args else None
            if op == "const":
                reg[dst] = args[1]
            elif op == "ellipsis":
                reg[dst] = Ellipsis
            elif op == "global":
                name = args[1]
                if name in self.namespace:
                    reg[dst] = self.namespace[name]
                elif name in vars(builtins):
                    reg[dst] = vars(builtins)[name]
                else:
                    raise NameError(f"name '{name}' is not defined")
            elif op == "move":
                reg[dst] = reg[args[1]]
            elif op == "attr":
                reg[dst] = getattr(reg[args[1]], args[2])
            elif op == "setattr":
                setattr(reg[args[0]], args[1], reg[args[2]])
            elif op == "item":
                reg[dst] = reg[args[1]][reg[args[2]]]
            elif op == "setitem":
                reg[args[0]][reg[args[1]]] = reg[args[2]]
            elif op == "slice":
                reg[dst] = slice(reg[args[1]], reg[args[2]], reg[args[3]])
            elif op == "list":
                reg[dst] = [reg[name] for name in args[1]]
            elif op == "tuple":
                reg[dst] = tuple(reg[name] for name in args[1])
            elif op == "dict":
                reg[dst] = {reg[key]: reg[value] for key, value in args[1]}
            elif op == "super":
                reg[dst] = super(self.namespace[args[1]], reg[args[2]])
            elif op == "call":
                self.call(*args)
            elif op == "unpack":
                reg[dst] = _unpack(reg[args[1]], args[2])
            elif op == "unary":
                reg[dst] = _UNARY[args[1]](reg[args[2]])
            elif op == "cmp":
                reg[dst] = _COMPARE[args[1]](reg[args[2]], reg[args[3]])
            elif op == "bin":
                reg[dst] = _BINARY[args[1]](reg[args[2]], reg[args[3]])
            elif op == "format":
                value, conversion = reg[args[1]], args[2]
                if conversion != -1:
                    value = {114: repr, 115: str, 97: ascii}[conversion](value)
                reg[dst] = format(value, "")
            elif op == "join":
                reg[dst] = "".join(reg[name] for name in args[1])
            elif op == "iter":
                reg[dst] = iter(reg[args[1]])
            elif op == "next":
                try:
                    reg[dst] = next(reg[args[2]])
                except StopIteration:
                    reg[args[1]] = False
                else:
                    reg[args[1]] = True
            elif op == "enter":
                manager = ExitStack()
                manager.enter_context(reg[args[0]])
                self.exits.append((args[1], manager))
            elif op == "leave":
                _, manager = self.exits.pop()
                manager.close()
            elif op == "assertion":
                if args:
                    raise AssertionError(reg[args[0]])
                raise AssertionError()
            elif op == "delete":
                if dst not in reg:
                    reg[dst]  # Produce the same unbound-local diagnostic as a read.
                del reg[dst]
            elif op == "prune":
                live = set(args[0])
                for name in tuple(reg):
                    if name.startswith("$t") and name not in live:
                        del reg[name]
            elif op == "drop":
                for name in args:
                    reg.pop(name, None)
            else:
                raise RuntimeError(f"unknown attention object operation {op!r}")
        return ["ok"]

    def call(self, dst, fn, argnames, kwnames):
        reg = self.reg
        func = reg[fn]
        positional = [reg[name] for name in argnames]
        kwargs = {name: reg[value] for name, value in kwnames if name is not None}
        if kwnames and kwnames[-1][0] is None:
            # Let Python reject a repeated key or a non-mapping in the final ** operand.
            reg[dst] = func(*positional, **kwargs, **reg[kwnames[-1][1]])
        else:
            reg[dst] = func(*positional, **kwargs)

    def numeric(self, op, dst, left, right):
        a, b = self.reg[left], self.reg[right]
        if (type(a) is int and type(b) is int and abs(a) <= 2**30 and abs(b) <= 2**30
                and op in ("Add", "IAdd", "Sub", "Mult", "FloorDiv", "Mod")
                and (op not in ("FloorDiv", "Mod") or (a >= 0 and b > 0))):
            # Products of these operands round-trip through the runtime's signed 64-bit JSON.
            return ["ints", a, b]
        self.reg[dst] = _BINARY[op](a, b)
        return ["ok"]

    def handle(self, op, args):
        if op == "block":
            return self.block(args[0])
        if op == "truth":
            return ["ok", int(bool(self.reg[args[0]]))]
        if op == "numeric":
            return self.numeric(*args)
        if op == "integer":
            self.reg[args[0]] = args[1]
            return ["ok"]
        raise RuntimeError(f"unknown attention frame {op!r}")

    def unwind(self, error):
        # The source's context manager may suppress an exception. Its continuation is
        # a block in Dao. If __exit__ itself raises, the remaining outer contexts see it.
        while self.exits:
            resume, manager = self.exits.pop()
            try:
                if manager.__exit__(type(error), error, error.__traceback__):
                    return ["resume", resume]
            except BaseException as outer_error:
                return self.unwind(outer_error)
        self.error = error
        return ["error"]


class _Session:
    """One interpreter serves one level of synchronous calls on this host thread."""
    def __init__(self, executable):
        self.owner = os.getpid()
        self.executable = executable
        self.closed = False
        self.directory = None
        self.diagnostics = None
        self.proc = None
        self.buffer = bytearray()
        self._timeout_ns = None
        try:
            setting = _TIMEOUT_SETTINGS.get(_DRIVER.name)
            if setting:
                value = os.environ.get(setting, "120000")
                try:
                    milliseconds = int(value)
                except ValueError as error:
                    raise ValueError(f"{setting} must be an integer") from error
                if not 1 <= milliseconds <= 2**31 - 1:
                    raise ValueError(f"{setting} must be in [1, 2147483647]")
                self._timeout_ns = milliseconds * 1_000_000
            path = shutil.which(executable)
            if path is None:
                raise FileNotFoundError(f"cannot execute DEEPINFER_DAO_FURNACE: {executable}")
            self.directory = tempfile.mkdtemp(prefix="deepinfer-v4-attn-", dir="/tmp")
            self.diagnostics = tempfile.TemporaryFile(dir=self.directory, buffering=0)
            self.proc = subprocess.Popen(
                [str(Path(path).resolve()), str(_DRIVER)], cwd=self.directory, bufsize=0,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.diagnostics,
            )
            if self._timeout_ns is not None:
                os.set_blocking(self.proc.stdin.fileno(), False)
                os.set_blocking(self.proc.stdout.fileno(), False)
        except BaseException:
            self.close()
            raise

    def _io_deadline(self):
        if self._timeout_ns is not None:
            return time.monotonic_ns() + self._timeout_ns
        return None

    def _wait_io(self, fd, event, deadline):
        remaining = deadline - time.monotonic_ns()
        if remaining > 0:
            poller = select.poll()
            poller.register(fd, event)
            if poller.poll((remaining + 999_999) // 1_000_000):
                return
        operation = "read" if event == select.POLLIN else "write"
        raise self._timeout_error(operation)

    def _timeout_error(self, operation):
        return TimeoutError(f"{_DRIVER.name} transport timed out during {operation} after {self._timeout_ns // 1_000_000} ms")

    def send(self, message):
        raw = json.dumps(message, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")
        pending = memoryview(raw + b"\n")
        fd = self.proc.stdin.fileno()
        deadline = self._io_deadline()
        while pending:
            if deadline is not None and time.monotonic_ns() >= deadline:
                raise self._timeout_error("write")
            try:
                count = os.write(fd, pending)
            except BlockingIOError:
                if deadline is None:
                    raise
                self._wait_io(fd, select.POLLOUT, deadline)
                continue
            pending = pending[count:]

    def receive(self):
        # Unbuffered OS pipes keep post-fork cleanup independent of IO locks held by another thread.
        start = 0
        fd = self.proc.stdout.fileno()
        deadline = self._io_deadline()
        while True:
            end = self.buffer.find(b"\n", start)
            if end != -1:
                line = self.buffer[:end]
                del self.buffer[:end+1]
                return json.loads(line)
            start = len(self.buffer)
            if deadline is not None and time.monotonic_ns() >= deadline:
                raise self._timeout_error("read")
            try:
                chunk = os.read(fd, 65536)
            except BlockingIOError:
                if deadline is None:
                    raise
                self._wait_io(fd, select.POLLIN, deadline)
                continue
            if not chunk:
                self.diagnostics.seek(0)
                raise RuntimeError("attention Dao exited: " + self.diagnostics.read().decode("utf-8", "replace"))
            self.buffer.extend(chunk)

    def close(self):
        if self.closed:
            return
        self.closed = True
        proc = self.proc
        mine = self.owner == os.getpid()
        try:
            if proc is not None:
                try:
                    if mine and proc.poll() is None:
                        proc.kill()
                finally:
                    for pipe in (proc.stdin, proc.stdout):
                        if pipe:
                            try:
                                pipe.close()
                            except BrokenPipeError:
                                pass
                    if mine:
                        proc.wait()
        finally:
            if self.diagnostics is not None:
                self.diagnostics.close()
            if mine and self.directory is not None:
                shutil.rmtree(self.directory, ignore_errors=True)

    def __del__(self):
        if not self.closed:
            self.close()


_ACTIVE = threading.local()
_SESSIONS = weakref.WeakSet()


def _close_sessions():
    for session in list(_SESSIONS):
        session.close()


atexit.register(_close_sessions)


def _after_fork():
    # Drop inherited descriptors without signalling the parent's owning processes.
    _close_sessions()
    _ACTIVE.__dict__.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


def _borrow(level):
    """Reuse idle child interpreters even across decoder layers; each call gets fresh registers."""
    if not hasattr(_ACTIVE, "pool"):
        _ACTIVE.pool = {}
    configured = os.getenv("DEEPINFER_DAO_FURNACE")
    if not configured:
        raise RuntimeError("set DEEPINFER_DAO_FURNACE to the Dao executable")
    session = _ACTIVE.pool.get(level)
    if session is None or session.closed or session.executable != configured or session.proc.poll() is not None:
        if session is not None:
            session.close()
        session = _Session(configured)
        _ACTIVE.pool[level] = session
        _SESSIONS.add(session)
    return session


def invoke(namespace, name, arguments):
    """Run a compiled method with caller-owned objects, including reentrant nn.Module calls."""
    level = getattr(_ACTIVE, "level", 0)
    session = _borrow(level)
    _ACTIVE.level = level + 1
    frame = _Frame(namespace, arguments)
    arguments.clear()  # The facade transfers its argument references to the Dao-controlled frame.
    terminal = False
    try:
        session.send([name, int(__debug__)])
        while True:
            op, *args = session.receive()
            if op == "return":
                value = frame.reg[args[0]]
                if frame.exits:
                    raise RuntimeError("attention returned with an open context")
                terminal = True
                return value
            if op == "raise":
                if frame.error is None:
                    raise RuntimeError("attention Dao terminated without the corresponding host error")
                terminal = True
                raise frame.error
            try:
                response = frame.handle(op, args)
            except BaseException as error:
                response = frame.unwind(error)
            session.send(response)
    finally:
        _ACTIVE.level = level
        try:
            if not terminal:
                # A transport failure cannot resume execution. Native contexts must still close.
                remaining = ExitStack()
                for _, manager in frame.exits:
                    remaining.push(manager)
                frame.exits.clear()
                remaining.__exit__(*sys.exc_info())
        finally:
            frame.reg.clear()
            frame.error = None
            if not terminal:
                session.close()
