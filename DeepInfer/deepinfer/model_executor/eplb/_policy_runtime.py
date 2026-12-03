"""Run the EPLB Dao driver while tensors and collectives stay on the calling thread."""
import importlib.util
import json
import math
import operator
import os
from pathlib import Path
import select
import time


_directory = Path(__file__).resolve().parent
_shared = _directory.parent / "models" / "v4_modules" / "_attn_runtime.py"
_spec = importlib.util.spec_from_file_location(__name__ + "._transport", _shared)
_host = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_host)
_host._DRIVER = _directory / "_policy_driver.dao"
_host._BINARY["Div"] = operator.truediv


class _Session(_host._Session):
    def __init__(self, executable):
        self.closed = True  # Initialization can fail before a process is acquired.
        milliseconds = int(os.environ.get("DEEPINFER_DAO_POLICY_TIMEOUT_MS", "120000"))
        if not 0 < milliseconds <= 2**31 - 1:
            raise ValueError("DEEPINFER_DAO_POLICY_TIMEOUT_MS must be in [1, 2147483647]")
        self.timeout = milliseconds / 1000
        super().__init__(executable)
        try:
            os.set_blocking(self.proc.stdin.fileno(), False)
            os.set_blocking(self.proc.stdout.fileno(), False)
        except BaseException:
            self.close()
            raise

    def _wait(self, fd, event, deadline):
        poll = select.poll()
        poll.register(fd, event)
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not poll.poll(math.ceil(remaining * 1000)):
            raise TimeoutError("EPLB Dao transport timed out")

    def send(self, message):
        raw = json.dumps(message, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
        pending = memoryview((raw + "\n").encode("ascii"))
        fd = self.proc.stdin.fileno()
        deadline = time.monotonic() + self.timeout
        while pending:
            self._wait(fd, select.POLLOUT, deadline)
            try:
                count = os.write(fd, pending)
            except BlockingIOError:
                continue
            pending = pending[count:]

    def receive(self):
        fd = self.proc.stdout.fileno()
        deadline = time.monotonic() + self.timeout
        start = 0
        while True:
            end = self.buffer.find(b"\n", start)
            if end != -1:
                line = self.buffer[:end]
                del self.buffer[:end + 1]
                return json.loads(line)
            self._wait(fd, select.POLLIN, deadline)
            try:
                chunk = os.read(fd, 65536)
            except BlockingIOError:
                continue
            if not chunk:
                self.diagnostics.seek(0)
                raise RuntimeError("EPLB Dao exited: " + self.diagnostics.read().decode("utf-8", "replace"))
            start = len(self.buffer)
            self.buffer.extend(chunk)


_host._Session = _Session


def invoke(namespace, name, arguments):
    # A nested policy call uses its own registers and process, as in the shared host.
    # Release this thread's entire pool when its outermost scheduling call returns.
    try:
        return _host.invoke(namespace, name, arguments)
    finally:
        if getattr(_host._ACTIVE, "level", 0) == 0:
            pool = getattr(_host._ACTIVE, "pool", {})
            for session in pool.values():
                session.close()
            pool.clear()
