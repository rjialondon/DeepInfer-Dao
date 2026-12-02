"""Load Worker and its CPU-runnable dependencies from the selected checkout or installation."""
import ast
from contextlib import contextmanager
import importlib
import logging
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

from target_sampling_checks.loader import cpu_storage, missing


REL = Path("deepinfer/worker")
PACKAGE = "deepinfer.worker"
PRODUCT = ("worker.py", "worker.dao", "_worker_driver.dao", "_worker_runtime.py")
SHARED = (Path("deepinfer/model_executor/models/mtp/_dflash_runtime.py"),
          Path("deepinfer/model_executor/models/v4_modules/_attn_runtime.py"))
SUPPORT = ("deepinfer/attrdict.py", "deepinfer/environ.py", "deepinfer/engine/engine_type.py",
           "deepinfer/config.py", "deepinfer/sequence.py", "deepinfer/timer.py", "deepinfer/copy_streams.py",
           "deepinfer/model_executor/utils.py", "deepinfer/model_executor/layers/tilelang_ops/mapped_host_memory.py",
           "deepinfer/worker/zos_status.py", "deepinfer/worker/base.py")


def module_name(path):
    return ".".join(Path(path).with_suffix("").parts)


@contextmanager
def loaded(project, original, *, worker_project=None, sampling_project=None, native=None):
    project, original = Path(project).resolve(), Path(original).resolve()
    worker = Path(worker_project or project).resolve()
    sampling = Path(sampling_project or project).resolve()
    paths = (*SUPPORT, str(REL / "worker.py"))
    modules = {module_name(path) for path in paths}

    def belongs(name):
        return name.partition(".")[0] == "deepinfer"

    def namespace(name):
        if name not in sys.modules:
            module = ModuleType(name)
            module.__path__ = [str(worker.joinpath(*name.split(".")))]
            sys.modules[name] = module
            parent, _, short = name.rpartition(".")
            if parent:
                setattr(namespace(parent), short, module)
        return sys.modules[name]

    saved = {key: value for key, value in sys.modules.copy().items() if belongs(key)}
    for key in saved:
        del sys.modules[key]
    try:
        for name in modules:
            namespace(name.rpartition(".")[0])
        base = namespace("deepinfer")
        base.PLATFORM = SimpleNamespace(is_gpu=False, is_npu=False)
        base.AttrDict = importlib.import_module("deepinfer.attrdict").AttrDict
        base.envs = importlib.import_module("deepinfer.environ").envs
        namespace("deepinfer.logger").init_logger = logging.getLogger
        engine = namespace("deepinfer._C.engine")
        for path in paths:
            for stmt in ast.parse((worker / path).read_bytes()).body:
                if not isinstance(stmt, ast.ImportFrom) or not belongs(stmt.module or "") or stmt.module in modules:
                    continue
                imported = namespace(stmt.module)
                for item in stmt.names:
                    key = item.name
                    full = stmt.module + "." + key
                    if full in modules or hasattr(imported, key):
                        continue
                    if imported is engine and native is not None and hasattr(native, key):
                        value = getattr(native, key)
                    elif key[:1].isupper():
                        value = type(key, (), {"__module__": stmt.module})
                    else:
                        value = missing(full)
                    setattr(imported, key, value)
        api = importlib.import_module(PACKAGE + ".worker")
        api._project_root = api._worker_root = worker
        api._sampling_root, api._sealed_root, api._impl_dir = sampling, original, worker / REL
        api._base = importlib.import_module("deepinfer.worker.base")
        api._zos = importlib.import_module("deepinfer.worker.zos_status")
        api._sequence = importlib.import_module("deepinfer.sequence")
        api._native, api._cpu_storage = engine, cpu_storage
        for path in paths:
            imported = sys.modules.get(module_name(path))
            if imported is None or Path(imported.__file__).resolve() != worker / path:
                raise AssertionError(f"Expected {module_name(path)} from {worker / path}")
        if hasattr(api, "_dao_invoke"):
            host = sys.modules[PACKAGE + "._worker_runtime"]
            actual = (host.__file__, host._transport.__file__, host._host.__file__, host._host._DRIVER)
            expected = (worker / REL / "_worker_runtime.py", *(worker / p for p in SHARED),
                        worker / REL / "_worker_driver.dao")
            if tuple(Path(path).resolve() for path in actual) != expected:
                raise AssertionError(f"Expected Worker hosts and driver from the selected installation: {expected}")
        yield api
    finally:
        host = sys.modules.get(PACKAGE + "._worker_runtime")
        if host is not None:
            host._close_sessions()
        for key in tuple(sys.modules):
            if belongs(key):
                del sys.modules[key]
        sys.modules.update(saved)
