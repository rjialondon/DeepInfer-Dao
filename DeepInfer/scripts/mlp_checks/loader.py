"""装入临时 Python 包，执行封存参数容器、运行时线性层、专家模块及真正的解码层。"""
import ast
from contextlib import contextmanager
import importlib
import logging
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import torch

from attention_checks import decoder_reference


REL = Path("deepinfer/model_executor/models/v4_modules")
PACKAGE = ".".join(REL.parts)
DECODER = "deepinfer.model_executor.models.decoder_layer"
PRODUCT = ("mlp.py", "mlp.dao", "_mlp_driver.dao", "_mlp_runtime.py")
SHARED = "_attn_runtime.py"
SUPPORT = ("deepinfer/attrdict.py", "deepinfer/engine/engine_type.py", "deepinfer/model_executor/utils.py",
           "deepinfer/model_executor/layers/linear.py", str(REL / "linear.py"), str(REL / "moe.py"),
           str(REL / "cross_layer.py"), DECODER.replace(".", "/") + ".py")
EXTERNAL = {"deepinfer", "deep_gemm", "tile_kernels", "deep_ep"}


def missing(name):
    def fail(*args, **kwargs):
        raise RuntimeError(f"试卷未设置外部调用 {name}")
    return fail


@contextmanager
def loaded(project, impl_dir, original):
    project, impl_dir, original = (Path(p).resolve() for p in (project, impl_dir, original))
    def belongs(name):
        return name.split(".", 1)[0] in EXTERNAL
    saved = {k: v for k, v in sys.modules.copy().items() if belongs(k)}
    for key in saved:
        del sys.modules[key]
    def namespace(name):
        if name not in sys.modules:
            mod = ModuleType(name)
            mod.__path__ = [str(project.joinpath(*name.split(".")))]
            sys.modules[name] = mod
            parent, _, short = name.rpartition(".")
            if parent:
                setattr(namespace(parent), short, mod)
        return sys.modules[name]

    try:
        modules = {name[:-3].replace("/", ".") for name in SUPPORT} | {PACKAGE + ".mlp"}
        for name in modules:
            namespace(name.rpartition(".")[0])
        fixed = (decoder_reference.PATH, decoder_reference.CROSS_PATH)
        dependencies = [(original if name in fixed else project) / name for name in SUPPORT]
        for filename in [*dependencies, impl_dir / "mlp.py"]:
            for stmt in ast.parse(filename.read_bytes()).body:
                if isinstance(stmt, ast.Import):
                    for item in stmt.names:
                        if belongs(item.name) and item.name not in modules:
                            namespace(item.name)
                if not isinstance(stmt, ast.ImportFrom) or not belongs(stmt.module or "") or stmt.module in modules:
                    continue
                mod = namespace(stmt.module)
                for item in stmt.names:
                    name = item.name
                    if not hasattr(mod, name):
                        setattr(mod, name, type(name, (), {}) if name[0].isupper() else missing(stmt.module + "." + name))
        base = namespace("deepinfer")
        base.AttrDict = importlib.import_module("deepinfer.attrdict").AttrDict
        decoder_reference.load(original, module_name=decoder_reference.CROSS_MODULE)
        base.envs = SimpleNamespace(DEEPINFER_USERBUFFER_COMM_SMS=4, DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE="compact")
        base.PLATFORM = SimpleNamespace(is_gpu=False, is_npu=False, fp8_sf_type=torch.int32)
        namespace("deepinfer.logger").init_logger = logging.getLogger
        namespace(PACKAGE + ".hc").HCLayerMixin = torch.nn.Module
        namespace("deepinfer.model_executor.eplb")
        tile = namespace("tile_kernels")
        tile.quant = namespace("tile_kernels.quant")
        # Resolve ordinary relative imports from the selected MLP directory, including the wheel.
        pkg = namespace(PACKAGE)
        pkg.__path__.insert(0, str(impl_dir))
        api = importlib.import_module(PACKAGE + ".mlp")
        if Path(api.__file__).resolve() != impl_dir / "mlp.py":
            raise AssertionError(f"Unexpected expert module: {api.__file__}")

        decoder = decoder_reference.load(original)
        if decoder.DeepseekMoE is not api.DeepseekMoE:
            raise ValueError("解码层未装入本次专家类")
        api._sealed_root = project
        api._reference_root = original
        api._fixture_decoder_layer = decoder
        yield api
    finally:
        host = sys.modules.get(PACKAGE + "._mlp_runtime")
        if host:
            host._close_sessions()
        for name in tuple(sys.modules):
            if belongs(name):
                del sys.modules[name]
        sys.modules.update(saved)
