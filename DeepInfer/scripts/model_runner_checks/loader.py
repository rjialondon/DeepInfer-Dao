"""Load the selected ModelRunner, Worker and CPU test dependencies in an isolated module namespace."""
import ast
from contextlib import contextmanager
from dataclasses import make_dataclass
from enum import IntEnum
import importlib
import importlib.util
from pathlib import Path
import sys
from types import ModuleType

from attention_checks import decoder_reference
from target_sampling_checks.loader import NATIVE_FIELDS, missing
from worker_checks import loader as worker_loader


REL = Path("deepinfer/worker")
PACKAGE = "deepinfer.worker"
PRODUCT = ("model_runner.py", "model_runner.dao", "_model_runner_runtime.py", "_model_runner_driver.dao")
SHARED = (REL / "_worker_runtime.py", Path("deepinfer/model_executor/models/mtp/_dflash_runtime.py"),
          Path("deepinfer/model_executor/models/v4_modules/_attn_runtime.py"))
PARAMS = "deepinfer/sampling_params.py"
MODEL_METADATA = "deepinfer/model_executor/model_metadata_utils.py"
LAYER_UTILS = "deepinfer/model_executor/layer_utils.py"
MODEL_OUTPUT = "deepinfer/model_executor/model_output.py"
DECODE_PERF_CACHE = "deepinfer/worker/decode_perf_cache.py"
SUPPORT = (
    PARAMS, MODEL_OUTPUT, "deepinfer/model_executor/sampling_inputs.py",
    LAYER_UTILS, "deepinfer/model_executor/layers/mtp_info_pool.py",
    "deepinfer/model_executor/models/v4_modules/cross_layer.py", MODEL_METADATA,
    "deepinfer/model_executor/input_metadata/__init__.py", "deepinfer/model_executor/input_metadata/input_metadata.py",
    "deepinfer/model_executor/input_metadata/dflash.py", "deepinfer/model_executor/input_metadata/yoco.py",
    "deepinfer/model_executor/parallel_utils/communication_op.py",
    "deepinfer/worker/cache_engine.py", "deepinfer/worker/cuda_graph_runner.py", "deepinfer/worker/dflash_cuda_graph_runner.py",
    "deepinfer/worker/target_sampling_cuda_graph_runner.py", DECODE_PERF_CACHE,
)
SELECTIONS = {
    "deepinfer/utils.py": ("_SyncDebugArbiter", "_sync_debug_arbiter", "_noop_guard", "forbid_cuda_sync", "allow_cuda_sync"),
    "deepinfer/model_executor/eplb/__init__.py": ("_current_load_balancer", "current", "preserve_statistics"),
}


def module_name(path):
    path = Path(path).with_suffix("")
    return ".".join((path.parent if path.name == "__init__" else path).parts)


def selected(source, path, names, namespace):
    tree = ast.parse((source / path).read_bytes())
    body = [tree.body[0]]  # Both source modules defer annotations.
    found = []
    for n in tree.body:
        name = getattr(n, "name", "")
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name):
            name = n.targets[0].id
        if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
            name = n.target.id
        if name in names:
            found.append(name)
            body.append(n)
    assert set(found) == set(names)
    exec(compile(ast.Module(body, []), str(source / path), "exec"), namespace)


@contextmanager
def loaded(project, original, *, runner_project=None, worker_project=None, sampling_project=None, native=None, graph_subjects=False, metadata_project=None):
    import threading
    import torch

    project, original = Path(project).resolve(), Path(original).resolve()
    runner = Path(runner_project or project).resolve()
    selected_worker = Path(worker_project or project).resolve()
    sampling = Path(sampling_project or project).resolve()
    module = PACKAGE + ".model_runner"
    actual = {module_name(p) for p in SUPPORT} | {module}
    flash = {k: v for k, v in sys.modules.copy().items() if k.split(".")[0] == "flash_mla"}
    try:
        for key in flash:
            del sys.modules[key]
        with worker_loader.loaded(project, original, worker_project=selected_worker,
                                  sampling_project=sampling, native=native) as worker:
            # Worker is already imported from its own root. New modules for the runner
            # and its private transport must resolve from the separately selected root.
            for key, existing in sys.modules.copy().items():
                if (key.partition(".")[0] == "deepinfer" and hasattr(existing, "__path__")
                        and not getattr(existing, "__file__", None)):
                    existing.__path__ = [str(runner.joinpath(*key.split(".")))]
            def namespace(key):
                if key not in sys.modules:
                    m = ModuleType(key)
                    m.__path__ = [str(runner.joinpath(*key.split(".")))]
                    sys.modules[key] = m
                    parent, _, short = key.rpartition(".")
                    if parent and (parent not in actual or parent in sys.modules):
                        setattr(namespace(parent), short, m)
                return sys.modules[key]
            for key in actual:
                empty = sys.modules.get(key)
                if empty is not None and not getattr(empty, "__file__", None):
                    del sys.modules[key]
                    parent, _, short = key.rpartition(".")
                    if getattr(sys.modules.get(parent), short, None) is empty:
                        delattr(sys.modules[parent], short)
            for key in actual:
                parent = key.rpartition(".")[0]
                if parent not in actual:
                    namespace(parent)
            engine = worker._native
            for name, keys in NATIVE_FIELDS.items():
                value = getattr(native, name, None)
                if value is None:
                    value = make_dataclass(name, [(s, object, None) for s in keys.split()])
                setattr(engine, name, value)
            engine.YocoPrefillTruncationMode = getattr(native, "YocoPrefillTruncationMode",
                                                       IntEnum("YocoPrefillTruncationMode", ["OFF", "MASK", "COMPACT"], start=0))
            class SequenceData:
                def __init__(self, token_ids):
                    self.prompt_token_ids = list(token_ids)
            class SequenceMetadata:
                def __init__(self, **kw):
                    self.__dict__.update(kw)
            for name, default in (("SequenceData", SequenceData), ("SequenceMetadata", SequenceMetadata),
                                  ("PLACEHOLDER_REQUEST_ID", "placeholder")):
                value = getattr(native, name, default)
                setattr(engine, name, value)
                setattr(worker._sequence, name, value)
                if name == "SequenceMetadata":
                    worker.SequenceMetadata = value
            utils = namespace("deepinfer.utils")
            vars(utils).update(contextmanager=contextmanager, torch=torch, threading=threading, envs=worker.envs)
            selected(runner, "deepinfer/utils.py", SELECTIONS["deepinfer/utils.py"], vars(utils))
            eplb = namespace("deepinfer.model_executor.eplb")
            vars(eplb).update(contextmanager=contextmanager)
            ep = "deepinfer/model_executor/eplb/__init__.py"
            selected(runner, ep, SELECTIONS[ep], vars(eplb))
            # Historical single-piece comparisons use sealed support. The cache caller
            # integration loads both graph subjects normally from its selected package.
            # Keep the mixed worker matrix fixed. The native input suites also exercise
            # the selected metadata implementation through the real ModelRunner.
            metadata_root = Path(metadata_project or original).resolve()
            sealed_support = [PARAMS, LAYER_UTILS]
            if not graph_subjects:
                sealed_support.extend((MODEL_OUTPUT, DECODE_PERF_CACHE))
            def support_path(path):
                if path == MODEL_METADATA:
                    return metadata_root / path
                return (original if path in (*sealed_support, decoder_reference.CROSS_PATH) else runner) / path

            for path in [*SUPPORT, str(REL / "model_runner.py")]:
                for n in ast.parse(support_path(path).read_bytes()).body:
                    if not isinstance(n, ast.ImportFrom) or not n.module or n.module.split(".")[0] not in ("deepinfer", "flash_mla"):
                        continue
                    if n.module in actual:
                        continue
                    obj = namespace(n.module)
                    for alias in n.names:
                        name = alias.name
                        key = n.module + "." + name
                        if key in actual or hasattr(obj, name):
                            continue
                        if obj is engine and native is not None and hasattr(native, name):
                            value = getattr(native, name)
                        else:
                            value = type(name, (), {}) if name[:1].isupper() else missing(key)
                        setattr(obj, name, value)
            def install_support(root, path):
                name = module_name(path)
                spec = importlib.util.spec_from_file_location(name, root / path)
                support = importlib.util.module_from_spec(spec)
                sys.modules[name] = support
                spec.loader.exec_module(support)
                parent, _, short = name.rpartition(".")
                setattr(sys.modules[parent], short, support)

            for path in sealed_support:
                install_support(original, path)
            decoder_reference.load(original, module_name=decoder_reference.CROSS_MODULE)
            if metadata_root != original:
                install_support(metadata_root, "deepinfer/model_executor/_model_metadata_utils_runtime.py")
            install_support(metadata_root, MODEL_METADATA)
            api = importlib.import_module(module)
            worker._base.ModelRunner, worker._base.CacheEngine = api.ModelRunner, api.CacheEngine
            api._worker, api._bound_native = worker, native
            api._project_root = api._runner_root = runner
            api._worker_root, api._sampling_root = selected_worker, sampling
            api._impl_dir, api._sealed_root = runner / REL, original
            api._sequence, api._native, api._cpu_storage = worker._sequence, engine, worker._cpu_storage
            api._communication = importlib.import_module("deepinfer.model_executor.parallel_utils.communication_op")
            api._sampling_inputs = importlib.import_module("deepinfer.model_executor.sampling_inputs")
            for path in (*SUPPORT, str(REL / "model_runner.py")):
                imported = sys.modules.get(module_name(path))
                if imported is None or Path(imported.__file__).resolve() != support_path(path):
                    raise AssertionError(f"Expected {module_name(path)} from {support_path(path)}")
            if hasattr(api, "_dao_invoke"):
                transport = sys.modules[PACKAGE + "._model_runner_runtime"]
                actual_paths = (transport.__file__, transport._transport.__file__,
                                transport._transport._transport.__file__, transport._host.__file__,
                                transport._host._DRIVER)
                expected_paths = (runner / REL / "_model_runner_runtime.py", *(runner / p for p in SHARED),
                                  runner / REL / "_model_runner_driver.dao")
                if tuple(Path(p).resolve() for p in actual_paths) != expected_paths:
                    raise AssertionError(f"ModelRunner transport loaded outside {runner}")
            try:
                yield api
            finally:
                rt = sys.modules.get(PACKAGE + "._model_runner_runtime")
                if rt:
                    rt._close_sessions()
    finally:
        for key in tuple(sys.modules):
            if key.split(".")[0] == "flash_mla":
                del sys.modules[key]
        sys.modules.update(flash)
