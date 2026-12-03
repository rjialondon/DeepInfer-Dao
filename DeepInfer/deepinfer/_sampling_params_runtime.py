"""Run sampling parameter validation in Dao and retain the caller's Python objects."""
import importlib.util
import operator
from pathlib import Path


_directory = Path(__file__).resolve().parent
_path = _directory / "model_executor" / "layers" / "_sampler_utils_runtime.py"
_spec = importlib.util.spec_from_file_location(__name__ + "._transport", _path)
_transport = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_transport)
_host = _transport._host
_host._DRIVER = _directory / "_sampling_params_driver.dao"
_host._COMPARE.update(Lt=operator.lt, LtE=operator.le, GtE=operator.ge, NotIn=lambda x, ys: x not in ys)
_host._BINARY["BitAnd"] = operator.and_


class _Frame(_host._Frame):
    def numeric(self, op, dst, left, right):
        value, mask = self.reg[left], self.reg[right]
        if op == "BitAnd" and type(value) in (bool, int) and type(mask) is int and mask == 0xffffffffffffffff:
            # Bound the transport window before formatting arbitrarily large Python integers.
            # Dao selects eight bytes and computes two's complement for negative inputs.
            window = abs(value) & ((1 << 72) - 1)
            return ["mask64", int(value < 0), format(window, "018x")]
        return super().numeric(op, dst, left, right)

    def handle(self, op, args):
        if op == "uint64-words":
            dst, high, low = args
            self.reg[dst] = (high << 32) | low
            return ["ok"]
        return super().handle(op, args)

    def block(self, instructions):
        for index, row in enumerate(instructions):
            if row[0] == "raise":
                if index:
                    super().block(instructions[:index])
                raise self.reg[row[1]]
        return super().block(instructions)


_host._Frame = _Frame
invoke = _transport.invoke
