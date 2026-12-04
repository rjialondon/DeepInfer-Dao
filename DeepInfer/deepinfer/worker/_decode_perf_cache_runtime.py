"""Run cache decisions in Dao with the caller's files, Python objects and process group."""
import builtins
import importlib.util
from pathlib import Path


def _load(name, path):
    spec = importlib.util.spec_from_file_location(__name__ + "." + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_directory = Path(__file__).resolve().parent
_loading = _load("_exceptions", _directory.parent / "hugging_face" / "_loading_runtime.py")
_pipes = _load("_pipes", _directory.parent / "model_executor" / "eplb" / "_policy_runtime.py")
_host = _loading._host
_driver = _directory / "_decode_perf_cache_driver.dao"
_host._DRIVER = _pipes._host._DRIVER = _driver
# The cache module emits the integer arithmetic protocol. Dynamic operands
# use Python's original operation, including non-integral timestamps and TTLs.
_host._Frame.numeric = _pipes._host._Frame.numeric
_host._Session = _pipes._Session
_pipes._host = _host
_loading._transport.invoke = _pipes.invoke


class _CacheExceptClause(_loading._ExceptClause):
    def _resolve(self, specification):
        if isinstance(specification, list):
            return tuple(self._resolve(item) for item in specification)
        name, dot, attribute = specification.partition(".")
        namespace = self.frame.namespace
        if name in namespace:
            value = namespace[name]
        elif name in vars(builtins):
            value = vars(builtins)[name]
        else:
            raise NameError(f"name '{name}' is not defined")
        return getattr(value, attribute) if dot else value

    def __exit__(self, kind, error, trace):
        if error is None:
            return False
        # The handler tuple is evaluated only after the protected body raises,
        # with that exception active even during lookup of a module attribute.
        context = error.__context__
        try:
            raise error
        except self._resolve(self.exception_type):
            if self.binding is not None:
                self.frame.reg[self.binding] = error
            self.frame.caught.append((self.binding, error))
            return True
        except BaseException:
            return False
        finally:
            error.__traceback__, error.__context__ = trace, context


_loading._ExceptClause = _CacheExceptClause
invoke = _loading.invoke
