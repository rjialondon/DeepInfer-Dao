"""Run sampling helpers with bounded Dao pipes and caller-owned tensors."""
import importlib.util
import os
from pathlib import Path


_directory = Path(__file__).resolve().parent
_path = _directory.parent / "eplb" / "_policy_runtime.py"
# Keep the sampler's driver, subprocesses and thread-local nesting independent of EPLB.
_spec = importlib.util.spec_from_file_location(__name__ + "._transport", _path)
_transport = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_transport)
_host = _transport._host
_host._DRIVER = _directory / "_sampler_utils_driver.dao"


class _Session(_transport._Session):
    def __init__(self, executable):
        self.closed = True
        milliseconds = int(os.environ.get("DEEPINFER_DAO_SAMPLER_UTILS_TIMEOUT_MS", "120000"))
        if not 0 < milliseconds <= 2**31 - 1:
            raise ValueError("DEEPINFER_DAO_SAMPLER_UTILS_TIMEOUT_MS must be in [1, 2147483647]")
        self.timeout = milliseconds / 1000
        # Start via the shared host. The EPLB subclass sets its own timeout in __init__.
        _transport._Session.__base__.__init__(self, executable)
        try:
            os.set_blocking(self.proc.stdin.fileno(), False)
            os.set_blocking(self.proc.stdout.fileno(), False)
        except BaseException:
            self.close()
            raise

    def _wait(self, fd, event, deadline):
        try:
            super()._wait(fd, event, deadline)
        except TimeoutError:
            raise TimeoutError("sampler_utils Dao transport timed out") from None

    def receive(self):
        try:
            return super().receive()
        except RuntimeError as error:
            detail = str(error)
            prefix = "EPLB Dao exited: "
            if detail.startswith(prefix):
                raise RuntimeError("sampler_utils Dao exited: " + detail[len(prefix):]) from None
            raise


_host._Session = _Session


_unpack_base = _host._unpack


def _unpack(values, count):
    if count == 4:
        a, b, c, d = values
        return a, b, c, d
    return _unpack_base(values, count)


_host._unpack = _unpack


class _Frame(_host._Frame):
    def unwind(self, error):
        reply = super().unwind(error)
        if reply[0] == "error":
            _host._ACTIVE.sampler_failure = self.error, self.error.__context__
        return reply


_host._Frame = _Frame


def invoke(namespace, name, arguments):
    # Preserve the source exception chain across the round trip, including when
    # a host callback starts another sampler invocation inside an except block.
    state = _host._ACTIVE
    previous = getattr(state, "sampler_failure", None)
    state.sampler_failure = None
    try:
        return _transport.invoke(namespace, name, arguments)
    except BaseException as error:
        failure = state.sampler_failure
        if failure is not None and failure[0] is error:
            error.__context__ = failure[1]
        raise
    finally:
        state.sampler_failure = previous
