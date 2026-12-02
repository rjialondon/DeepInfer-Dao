"""Run the Deepseek model entries with their own reentrant transport."""
import ast
from functools import lru_cache
import importlib.util
from pathlib import Path


_directory = Path(__file__).resolve().parent
_shared = _directory.parents[1] / "worker" / "_model_runner_runtime.py"
_spec = importlib.util.spec_from_file_location(__name__ + "._transport", _shared)
_transport = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_transport)
_host = _transport._host
_host._DRIVER = _directory / "_deepseek_driver.dao"


@lru_cache
def _import_statement(module, bindings):
    names = [ast.alias(name=name, asname=alias if alias != name else None) for name, alias in bindings]
    instruction = ast.ImportFrom(module=module, names=names, level=0)
    program = ast.fix_missing_locations(ast.Module([instruction], []))
    return compile(program, "<Deepseek Dao import>", "exec")


def _post_func(namespace, entry, captures):
    def callback():
        return invoke(namespace, entry, captures.copy())
    owner, _, name = entry.rpartition(".")
    callback.__name__ = name
    callback.__qualname__ = owner + ".<locals>." + name
    callback.__module__ = namespace.get("__name__")
    return callback


class _DeepseekFrame(_host._Frame):
    def block(self, instructions):
        start = 0
        for i, row in enumerate(instructions):
            op = row[0]
            if op not in ("set", "closure", "import_from", "star_list", "call_star"):
                continue
            if start < i:
                super().block(instructions[start:i])
            if op == "set":
                _, dst, regs = row
                self.reg[dst] = {self.reg[name] for name in regs}
            elif op == "star_list":
                _, dst, src = row
                self.reg[dst] = [*self.reg[src]]
            elif op == "call_star":
                _, dst, fn, args, keywords = row
                self.reg[dst] = self.reg[fn](*self.reg[args], **{key:self.reg[value] for key,value in keywords})
            elif op == "closure":
                _, dst, entry, names = row
                self.reg[dst] = _post_func(self.namespace, entry, {name:self.reg[name] for name in names})
            else:
                _, module, bindings = row
                code = _import_statement(module, tuple((name, alias) for name, alias in bindings))
                exec(code, self.namespace, self.reg)
            start = i + 1
        return super().block(instructions[start:]) if start < len(instructions) else ["ok"]


_host._Frame = _DeepseekFrame
invoke = _transport.invoke
_close_sessions = _transport._close_sessions
