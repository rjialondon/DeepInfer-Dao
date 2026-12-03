"""在临时包中装入原件或交付件；保留 CPU PyTorch，设备依赖须由试卷明确提供。"""
import ast
from contextlib import contextmanager
import importlib.util
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import ModuleType, SimpleNamespace

import torch

from attention_checks import decoder_reference

REL = Path("deepinfer/model_executor/models/v4_modules")
PACKAGE = ".".join(REL.parts)
BACKEND = "deepinfer.model_executor.layers.attention_backend"
VENDOR = "vendor/FlashMLA/tests/ref.py"
KINDEX = "deepinfer/model_executor/layers/tilelang_ops/kv_index_cat.py"
SUPPORT = ["deepinfer/attrdict.py", "deepinfer/engine/engine_type.py",
           str(REL/"cross_layer.py"), "deepinfer/model_executor/utils.py",
           "deepinfer/model_executor/layers/tilelang_ops/fused_transform.py",
           "deepinfer/model_executor/models/decoder_layer.py"]


def missing(symbol):
    def unavailable(*args, **kwargs):
        raise RuntimeError(f"试卷没有配置外部依赖 {symbol}")
    return unavailable


@contextmanager
def loaded(project, impl_dir, original=None):
    source, impl_dir = Path(project).resolve(), Path(impl_dir).resolve()
    original = Path(original or source).resolve()
    prefixes = ("deepinfer", "flash_mla", "tile_kernels", "deep_gemm")
    def external(name):
        return name.split(".", 1)[0] in prefixes
    saved = {k:v for k,v in sys.modules.copy().items() if external(k)}
    for k in saved:
        del sys.modules[k]
    with tempfile.TemporaryDirectory(prefix="diyong-attn-import-",dir="/tmp") as tmp:
        work = Path(tmp)

        def namespace(name):
            if name in sys.modules:
                return sys.modules[name]
            parent, dot, attr = name.rpartition(".")
            mod = ModuleType(name)
            if dot:
                setattr(namespace(parent),attr,mod)
            mod.__path__ = [str(work.joinpath(*name.split(".")))]
            sys.modules[name] = mod
            return mod

        def load(name,path):
            parent,_,short = name.rpartition(".")
            package = namespace(parent)
            spec = importlib.util.spec_from_file_location(name,path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            setattr(package,short,mod)
            spec.loader.exec_module(mod)
            return mod

        def disk(relative):
            out = work/relative
            out.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source/relative,out)
            return out

        def classes(relative, names, preamble):
            # 只提取具名的封存类。装饰器、字段、类体和方法逐字取自本版源文件。
            text = (source/relative).read_text()
            lines = text.splitlines(keepends=True)
            bodies = []
            for node in ast.parse(text).body:
                if isinstance(node,ast.ClassDef) and node.name in names:
                    start = min([node.lineno]+[d.lineno for d in node.decorator_list])
                    bodies.append("".join(lines[start-1:node.end_lineno]))
            assert len(bodies)==len(names)
            path = work/relative
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(preamble+"\n"+"\n\n".join(bodies))

        try:
            # 仅为两份正常模块的显式依赖建包，未实现的算子若被调用立即报错。
            for path in (source/REL/"attn.py",original/decoder_reference.PATH):
                for stmt in ast.parse(path.read_text()).body:
                    if isinstance(stmt,ast.Import):
                        for item in stmt.names:
                            if external(item.name):
                                namespace(item.name)
                    if isinstance(stmt,ast.ImportFrom) and external(stmt.module or ""):
                        m = namespace(stmt.module)
                        for item in stmt.names:
                            n = item.name
                            if not hasattr(m,n):
                                v = (type(n,(),{}) if n[0].isupper() else missing(stmt.module+"."+n))
                                setattr(m,n,v)
            base = namespace("deepinfer")
            base.envs = SimpleNamespace(DEEPINFER_BATCH_INVARIANT=False)
            base.PLATFORM = SimpleNamespace(is_gpu=False,fp8_sf_type=torch.int32)
            base.AttrDict = load("deepinfer.attrdict",disk(SUPPORT[0])).AttrDict
            load("deepinfer.engine.engine_type",disk(SUPPORT[1]))
            decoder_reference.load(original, module_name=decoder_reference.CROSS_MODULE)
            classes(SUPPORT[3],{"Movable"},"from __future__ import annotations")
            load("deepinfer.model_executor.utils",work/SUPPORT[3])
            classes(SUPPORT[4],{"NormArgs","RopeArgs","CastArgs","KVCacheOutArgs"},
                    "from __future__ import annotations\nfrom dataclasses import dataclass\nfrom typing import Literal, Self, cast\nimport torch")
            fused = load("deepinfer.model_executor.layers.tilelang_ops.fused_transform",work/SUPPORT[4])
            fused.fused_norm_rope_cast_store_kvcache = missing("fused_norm_rope_cast_store_kvcache")
            namespace(PACKAGE+".mla_attn").LoraRopeCompressFlashMHAAutoRecomp = type("LoraRopeCompressFlashMHAAutoRecomp",(torch.nn.Module,),{})
            namespace(PACKAGE+".hc").HCLayerMixin = torch.nn.Module
            namespace("deepinfer.logger").init_logger = lambda name: SimpleNamespace(info=lambda *a:None)
            # Load the chosen Python module and its relative imports at their actual installation path.
            namespace(PACKAGE).__path__.insert(0, str(impl_dir))
            path = impl_dir / "attn.py"
            backend_path = BACKEND.replace(".","/")+".py"
            flash = namespace("flash_mla")
            flash.flash_mla_sparse_fwd = missing("flash_mla_sparse_fwd")
            flash.flash_mla_with_kvcache = missing("flash_mla_with_kvcache")
            namespace("flash_mla.flash_mla_interface").FlashMLASchedMeta = type("FlashMLASchedMeta",(),{})
            backend = load(BACKEND,disk(backend_path))
            # 上游 FlashMLA 的这两个 PyTorch 数值参考只在类型注解里引用 lib。
            # The packaged model does not ship FlashMLA's test suite.
            reference_file = Path(os.environ.get("DEEPINFER_TEST_FLASHMLA_REFERENCE", source / VENDOR))
            reference = reference_file.read_text()
            imported = "from lib import TestParam, Testcase, TestcaseForDecode, KVScope"
            assert reference.count(imported)==1
            ref_path = work/"upstream_ref.py"
            ref_path.write_text("from __future__ import annotations\n"+reference.replace(imported,""))
            flash_ref = load(PACKAGE+"._fixture_flash_ref",ref_path)
            classes_for_ref = ast.parse((source/KINDEX).read_text()).body
            ref_text = (source/KINDEX).read_text()
            cat_fn = next(x for x in classes_for_ref if isinstance(x,ast.FunctionDef) and x.name=="kv_index_cat_ref")
            cat_path = work/"index_ref.py"
            cat_path.write_text("import torch\n"+ast.get_source_segment(ref_text,cat_fn)+"\n")
            cat = load(PACKAGE+"._fixture_kv_index",cat_path)
            api = load(PACKAGE+".attn",path)
            api._fixture_backend = backend
            api._fixture_reference = flash_ref
            api._fixture_index_cat = cat.kv_index_cat_ref
            api._fixture_decoder_layer = decoder_reference.load(original)
            yield api
        finally:
            runtime = sys.modules.get(PACKAGE+"._attn_runtime")
            if runtime is not None:
                runtime._close_sessions()
            for k in tuple(sys.modules):
                if external(k):
                    del sys.modules[k]
            sys.modules.update(saved)
