"""Keep HF paths, registry entries and shared AttrDict references in their caller."""
from functools import lru_cache
import importlib.util
import operator
from pathlib import Path


_directory = Path(__file__).resolve().parent
_path = _directory.parent / "model_executor" / "models" / "v4_modules" / "_cross_layer_runtime.py"
_spec = importlib.util.spec_from_file_location(__name__ + "._transport", _path)
_transport = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_transport)
_host = _transport._host
_host._DRIVER = _directory / "_config_driver.dao"
_host._BINARY["BitOr"] = operator.or_
_host._COMPARE["NotIn"] = lambda item, container: item not in container
_generator_code = _transport._generator_code


@lru_cache
def _config_generator(entry, item, captures, targets, projection, filename):
    if not projection.startswith("target:"):
        return _generator_code(entry, item, captures, targets, projection, filename)
    # Python's generator owns iteration, including tuple unpacking and its visible
    # loop locals. Dao evaluates the predicate before the selected local is yielded.
    names = tuple(_transport._yoco._ident(name) for name in targets)
    picked = names[int(projection.removeprefix("target:"))]
    unpack = ", ".join(names)
    cells = _transport._yoco._cells(captures)
    row = f"({unpack},)"
    bindings = f"{{{item!r}: {row}, None: {cells}}}"
    step = f"_dao_invoke(globals(), {entry!r}, {bindings})"
    source = f"def bind({', '.join(captures)}):\n    return ({picked} for {unpack} in () if {step})"
    factory = _transport._yoco._code(compile(source, filename, "exec", dont_inherit=True), "bind")
    owner, _, symbol = entry.rpartition(".")
    return _transport._yoco._code(factory, "<genexpr>").replace(
        co_qualname=owner + ".<locals>.<genexpr>", co_firstlineno=int(symbol.rsplit("_", 2)[1])
    )


class _ConfigFrame(_host._Frame):
    def block(self, instructions):
        for index, instruction in enumerate(instructions):
            if instruction[0] == "raise":
                if index:
                    super().block(instructions[:index])
                raise self.reg[instruction[1]]
        return super().block(instructions)


_transport._generator_code = _config_generator
_host._Frame = _ConfigFrame
invoke = _transport.invoke
