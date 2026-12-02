"""把封存 MQA 或交付件装入上轮真实 V4Attention 的包中，缺少的设备算子由各试卷显式提供。"""
import ast
from contextlib import ExitStack, contextmanager
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
from types import ModuleType
from unittest.mock import patch

import torch

from attention_checks import loader as attention_loader

REL = Path("deepinfer/model_executor/models/v4_modules")
PACKAGE = ".".join(REL.parts)
OPS = "deepinfer.model_executor.layers.tilelang_ops"
CACHE = Path(OPS.replace(".","/"))/"cache_common.py"
PRODUCT = ("index_attn.py","index_attn.dao","_index_attn_driver.dao","_index_attn_runtime.py")


def missing(name):
    def fail(*args,**kwargs):
        raise RuntimeError(f"本试卷未设置外部算子 {name}")
    return fail


def definitions(src,names):
    text=src.read_text()
    lines=text.splitlines(keepends=True)
    selected={}
    for obj in ast.parse(text).body:
        name=getattr(obj,"name",None)
        if isinstance(obj,ast.Assign) and isinstance(obj.targets[0],ast.Name):
            name=obj.targets[0].id
        if name in names:
            start=min([obj.lineno]+[x.lineno for x in getattr(obj,"decorator_list",[])])
            selected[name]="".join(lines[start-1:obj.end_lineno])
    if set(selected)!=set(names):
        raise ValueError(f"参照符号缺失 {set(names)-set(selected)}")
    return "\n\n".join(selected.values())


@contextmanager
def loaded(project, index_dir, attention_dir, reference):
    project = Path(project).resolve()
    index_dir, attention_dir = Path(index_dir).resolve(), Path(attention_dir).resolve()
    with attention_loader.loaded(project, attention_dir, reference) as attn, ExitStack() as stack:
        directory = Path(stack.enter_context(TemporaryDirectory(prefix="deepinfer-index-layout-")))
        # Allow the two source files to resolve their own adjacent runtimes even in mixed combinations.
        namespace_path = list(sys.modules[PACKAGE].__path__)
        stack.enter_context(patch.object(sys.modules[PACKAGE], "__path__", [str(index_dir), *namespace_path]))
        def namespace(name):
            if name in sys.modules:
                return sys.modules[name]
            parent,_,attr=name.rpartition(".")
            mod=ModuleType(name)
            mod.__path__=[]
            if parent:
                stack.enter_context(patch.object(namespace(parent),attr,mod,create=True))
            stack.enter_context(patch.dict(sys.modules,{name:mod}))
            return mod
        def bind(module,name,value):
            stack.enter_context(patch.object(module,name,value,create=True))
        for stmt in ast.parse((index_dir/"index_attn.py").read_bytes()).body:
            if isinstance(stmt,ast.ImportFrom) and (stmt.module or "").startswith(("deepinfer","deep_select")):
                module=namespace(stmt.module)
                for name in (a.name for a in stmt.names):
                    if not hasattr(module,name):
                        bind(module,name,type(name,(),{}) if name[0].isupper() else missing(name))
        def load(mod_name,path):
            spec=importlib.util.spec_from_file_location(mod_name,path)
            mod=importlib.util.module_from_spec(spec)
            stack.enter_context(patch.dict(sys.modules,{mod_name:mod}))
            spec.loader.exec_module(mod)
            return mod
        layout=directory/"_fixture_layout.py"
        layout.write_text("from __future__ import annotations\nfrom dataclasses import dataclass\nfrom typing import Literal\nimport torch, math\n"
                          +definitions(project/CACHE,{"QuantizedFormat","ScaleFactorFormat","KVCacheFormat","FP4_INDEX_KV_FORMAT"}))
        fmt=load(PACKAGE+"._fixture_layout",layout)
        for alias in ("QuantizedFormat","ScaleFactorFormat"):
            bind(namespace(OPS+".fused_transform"),alias,getattr(fmt,alias))
        cache_common=namespace(OPS+".cache_common")
        bind(cache_common,"FP4_INDEX_KV_FORMAT",fmt.FP4_INDEX_KV_FORMAT)
        bind(namespace(PACKAGE+".mla_attn"),"MQAIndexer",type("MQAIndexer",(torch.nn.Module,),{}))
        mod=load(PACKAGE+".index_attn",index_dir/"index_attn.py")
        bind(namespace(PACKAGE),"index_attn",mod)
        # 重走原模块与调用方的 import，让 V4Attention 构造时就获取本次的 MQA 类。
        attn.__spec__.loader.exec_module(attn)
        decoder=attn._fixture_decoder_layer
        decoder.__spec__.loader.exec_module(decoder)
        if attn.MQA is not mod.MQA or decoder.V4Attention is not attn.V4Attention:
            raise ValueError("调用方未绑定本次索引器")
        mod._attention=attn
        mod._sealed_root=project
        mod._reference_root=reference
        try:
            yield mod
        finally:
            h=sys.modules.get(PACKAGE+"._index_attn_runtime")
            if h:
                h._close_sessions()
