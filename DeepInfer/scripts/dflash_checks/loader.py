"""Load the DFlash and target sampler selections from their checkout or relocated installation."""
import ast
from contextlib import contextmanager
import importlib
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import torch

from attention_checks import decoder_reference

from target_sampling_checks import loader as sampling_loader


REL = Path("deepinfer/model_executor/models/mtp")
PACKAGE = ".".join(REL.parts)
TARGET = Path("deepinfer/model_executor/layers")
MODEL = Path("deepinfer/model_executor/models/v4_modules")
GRAPH = "deepinfer/worker/dflash_cuda_graph_runner.py"
SHARED = MODEL/"_attn_runtime.py"
PRODUCT = ("dflash.py", "dflash.dao", "_dflash_driver.dao", "_dflash_runtime.py")
PARAMS = "deepinfer/sampling_params.py"
CONSTANTS = {"deepinfer/model_executor/layers/tilelang_ops/common.py":"DRAFT_POS_HASH_MUL",
             PARAMS:"SAMPLING_EPS"}
SUPPORT = ("deepinfer/attrdict.py", "deepinfer/engine/engine_type.py", str(TARGET/"linear.py"),
           str(TARGET/"layernorm.py"), str(TARGET/"vocab_parallel_embedding.py"),
           *(str(MODEL/f) for f in ("linear.py","norm.py","rope.py","utils.py","containers.py","hc_blocks.py",
                                      "heads.py","hc.py","hc_lazy.py","mhc_ops.py","mhc_modeling.py")),
           "deepinfer/model_executor/models/decoder_layer.py", GRAPH)


def constant_value(path, name):
    assignment = next(node for node in ast.parse(path.read_bytes()).body
                      if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                      and node.targets[0].id == name)
    return ast.literal_eval(assignment.value)


def module_name(path):
    return ".".join(Path(path).with_suffix("").parts)


@contextmanager
def loaded(project, original, *, dflash_project=None, target_project=None, native=None,
           sampler_project=None, sampler_utils_project=None):
    project, original = Path(project).resolve(), Path(original).resolve()
    dflash_project = Path(dflash_project or project).resolve()
    target_project = Path(target_project or project).resolve()
    external = {"deep_gemm","tile_kernels"}
    def is_external(name):
        return name.split(".",1)[0] in external
    saved = {key:value for key,value in sys.modules.copy().items() if is_external(key)}
    for key in saved:
        del sys.modules[key]
    try:
        overrides = {"sampler_project": sampler_project, "sampler_utils_project": sampler_utils_project}
        selected_roots = {name: root for name, root in overrides.items() if root is not None}
        with sampling_loader.loaded(target_project, original, native=native, **selected_roots) as target:
            name = PACKAGE+".dflash"
            modules = {module_name(p) for p in SUPPORT} | {name}
            def namespace(key):
                if key not in sys.modules:
                    mod = ModuleType(key)
                    mod.__path__ = [str(project.joinpath(*key.split(".")))]
                    sys.modules[key] = mod
                    parent, _, short = key.rpartition(".")
                    if parent:
                        setattr(namespace(parent),short,mod)
                return sys.modules[key]
            # The target loader may have installed package namespaces from a different
            # tree. Keep its imported sampler and select the DFlash dependencies explicitly.
            for key in sorted(modules):
                if key in sys.modules and not getattr(sys.modules[key], "__file__", None):
                    del sys.modules[key]
                parent = key.rpartition(".")[0]
                parent_root = dflash_project if parent == PACKAGE else project
                namespace(parent).__path__ = [str(parent_root.joinpath(*parent.split(".")))]
            selected = {decoder_reference.HC_PATH: original, decoder_reference.PATH: original, str(REL / "dflash.py"): dflash_project}
            for path in (*SUPPORT, str(REL / "dflash.py")):
                root = selected.get(path, project)
                for stmt in ast.parse((root/path).read_bytes()).body:
                    if isinstance(stmt,ast.Import):
                        for alias in stmt.names:
                            if is_external(alias.name):
                                namespace(alias.name)
                    if not isinstance(stmt, ast.ImportFrom) or not stmt.module or stmt.module in modules:
                        continue
                    if stmt.module.split(".",1)[0] not in {"deepinfer","deep_select",*external}:
                        continue
                    mod = namespace(stmt.module)
                    for alias in stmt.names:
                        short = alias.name
                        if not hasattr(mod,short):
                            unknown = type(short,(),{}) if short[0].isupper() else sampling_loader.missing(stmt.module+"."+short)
                            setattr(mod,short,unknown)
            for path, constant in CONSTANTS.items():
                value = constant_value(project/path, constant)
                if path == PARAMS:
                    expected = constant_value(original/path, constant)
                    assert type(value) is type(expected) and value.hex() == expected.hex()
                setattr(namespace(module_name(path)), constant, value)
            base = namespace("deepinfer")
            base.AttrDict = importlib.import_module("deepinfer.attrdict").AttrDict
            base.PLATFORM = SimpleNamespace(is_gpu=False,is_npu=False,fp8_sf_type=torch.int32)
            base.envs.DEEPINFER_DFLASH_CONFIDENCE_HEAD_TEMPERATURE = 1.0
            base.envs.DEEPINFER_DFLASH_CUDAGRAPH_BATCH_SIZE_INTERVAL = 8
            namespace("deepinfer.model_executor.eplb").preserve_statistics = sampling_loader.quiet
            decoder_reference.load(original, module_name=decoder_reference.HC_MODULE)
            decoder = decoder_reference.load(original)
            api = importlib.import_module(name)
            graph = importlib.import_module(module_name(GRAPH))
            api._target = target
            api._sampler = target._sampler
            api._cpu_storage, api._sealed_root = target._cpu_storage, original
            api._project_root, api._dflash_root = project, dflash_project
            api._sampling_inputs = target._sampling_inputs
            api._graph = api._dflash_graph = graph
            api._decoder = decoder
            assert api.DFlashDecoderLayer is decoder.DFlashDecoderLayer
            # Check every production dependency actually imported by this fixture.
            for path in SUPPORT:
                module = sys.modules.get(module_name(path))
                expected = selected.get(path, project) / path
                if module is not None and Path(module.__file__).resolve() != expected:
                    raise AssertionError(f"Loaded {module_name(path)} from {module.__file__}, expected {expected}")
            if Path(api.__file__).resolve() != dflash_project / REL / "dflash.py":
                raise AssertionError("Loaded DFlash from outside the selected installation")
            host = sys.modules.get(PACKAGE+"._dflash_runtime")
            try:
                if hasattr(api, "_dao_invoke"):
                    if (host is None or api._dao_invoke is not host.invoke or
                            Path(host.__file__).resolve() != dflash_project / REL / "_dflash_runtime.py" or
                            Path(host._host.__file__).resolve() != dflash_project / SHARED or
                            host._host._DRIVER.resolve() != dflash_project / REL / "_dflash_driver.dao"):
                        raise AssertionError("DFlash loaded a host or driver from outside its installation")
                elif host is not None:
                    raise AssertionError("The original DFlash unexpectedly loaded a Dao runtime")
                yield api
            finally:
                if host:
                    host._close_sessions()
    finally:
        for key in tuple(sys.modules):
            if is_external(key):
                del sys.modules[key]
        sys.modules.update(saved)
