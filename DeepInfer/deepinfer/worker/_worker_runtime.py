"""Run worker Dao entries on a dedicated instance of the shared tensor transport."""
from contextlib import contextmanager
import importlib.util
from pathlib import Path


_directory = Path(__file__).resolve().parent
_shared = _directory.parent / "model_executor" / "models" / "mtp" / "_dflash_runtime.py"
_spec = importlib.util.spec_from_file_location(__name__ + "._transport", _shared)
_transport = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_transport)
_host = _transport._host
_host._DRIVER = _directory / "_worker_driver.dao"


@contextmanager
def _bound_scope(manager):
    with manager as entered:
        yield entered


class _WorkerFrame(_host._Frame):
    def block(self, instructions):
        start = 0
        for i, row in enumerate(instructions):
            if row[0] != "enter" or len(row) != 4:
                continue
            if start < i:
                super().block(instructions[start:i])
            _, register, resume, binding = row
            stack = _host.ExitStack()
            self.reg[binding] = stack.enter_context(_bound_scope(self.reg[register]))
            self.exits.append((resume, stack))
            start = i + 1
        return super().block(instructions[start:]) if start < len(instructions) else ["ok"]


_host._Frame = _WorkerFrame
invoke = _transport.invoke
_close_sessions = _transport._close_sessions
