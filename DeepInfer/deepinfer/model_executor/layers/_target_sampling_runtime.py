"""Keep tensor identity in the calling process while Dao controls target sampling."""
import importlib.util
import operator
from pathlib import Path


_layer = Path(__file__).resolve().parent
_path = _layer.parent / "models" / "v4_modules" / "_attn_runtime.py"
_spec = importlib.util.spec_from_file_location(__name__ + "._transport", _path)
_host = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_host)
_host._DRIVER = _layer / "_target_sampling_driver.dao"
_host._COMPARE.update({"LtE": operator.le, "GtE": operator.ge})


_base_unpack = _host._unpack


def _unpack(values, count):
    if count == 4:
        a, b, c, d = values
        return a, b, c, d
    if count == 5:
        a, b, c, d, e = values
        return a, b, c, d, e
    if count == 10:
        a, b, c, d, e, f, g, h, i, j = values
        return a, b, c, d, e, f, g, h, i, j
    return _base_unpack(values, count)


def _post_func(namespace, entry, captures):
    # The output may retain this callback beyond its creator's frame or thread.
    # Capture only its free variables. Each call transfers a fresh argument dict.
    def callback() -> "None":
        return invoke(namespace, entry, captures.copy())

    owner, _, name = entry.rpartition(".")
    callback.__name__ = name
    callback.__qualname__ = owner + ".<locals>." + name
    callback.__module__ = namespace.get("__name__")
    return callback


class _SamplingFrame(_host._Frame):
    def block(self, instructions):
        # Delegate consecutive ordinary instructions as one block to the shared host.
        start = 0
        for i, row in enumerate(instructions):
            op = row[0]
            if op not in ("closure", "raise", "super"):
                continue
            if start < i:
                super().block(instructions[start:i])
            if op == "closure":
                _, dst, entry, names = row
                captures = {name: self.reg[name] for name in names}
                self.reg[dst] = _post_func(self.namespace, entry, captures)
            elif op == "raise":
                raise self.reg[row[1]]
            else:
                _, dst, owner, receiver = row
                self.reg[dst] = super(self.reg["__class__"], self.reg[receiver])
            start = i + 1
        if start < len(instructions):
            return super().block(instructions[start:])
        return ["ok"]


_host._unpack = _unpack
_host._Frame = _SamplingFrame
invoke = _host.invoke
_close_sessions = _host._close_sessions
