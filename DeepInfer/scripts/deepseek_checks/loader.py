"""Load DeepSeek, the model runner and sampling components directly from their selected installations."""
import ast
from contextlib import contextmanager
import importlib
from pathlib import Path
import sys
from types import ModuleType

from dflash_checks import cache as draft_cache, loader as draft_loader
from model_runner_checks import loader as runner_loader
from target_sampling_checks import loader as sampling_loader


REL = Path("deepinfer/model_executor/models")
PACKAGE = "deepinfer.model_executor.models"
PRODUCT = ("deepseek.py", "deepseek.dao", "_deepseek_runtime.py", "_deepseek_driver.dao")
SHARED = (Path("deepinfer/worker/_model_runner_runtime.py"), Path("deepinfer/worker/_worker_runtime.py"),
          REL/"mtp/_dflash_runtime.py", REL/"v4_modules/_attn_runtime.py")
HF_WEIGHTS = Path("deepinfer/hugging_face/weights.py")
HF_NAMES = HF_WEIGHTS.with_name("names.py")
HF_LOADING = HF_WEIGHTS.with_name("loading.py")
SUPPORT = (
    "deepinfer/model_executor/model_loader.py", str(REL/"__init__.py"), str(REL/"deepseek_vl.py"),
    "deepinfer/model_executor/parallel_utils/userbuffer.py", "deepinfer/model_executor/layers/tilelang_ops/common.py",
    *(str(REL/"v4_modules"/(item+".py")) for item in ("engram", "engram_metadata", "engram_parameters", "yoco", "mlp", "moe")),
    *(str(Path("deepinfer/model_executor/eplb")/(item+".py")) for item in ("__init__", "policy", "shuffle", "shuffle_ops")),
    *(str(Path("deepinfer/hugging_face")/(item+".py")) for item in ("__init__", "loading", "weights", "names", "parameters")),
)
EXTERNAL = {"deep_ep", "deep_gemm", "tile_kernels", "deep_select"}


@contextmanager
def loaded(project, original, *, model_project=None, execution_project=None, sampling_project=None,
           decoder_project=None, dflash_project=None, target_project=None, yoco_project=None, weights_project=None, names_project=None,
           loading_project=None, hc_project=None, native=None):
    import torch

    project, original = Path(project).resolve(), Path(original).resolve()
    model = Path(model_project or project).resolve()
    execution = Path(execution_project or project).resolve()
    sampling = Path(sampling_project or project).resolve()
    draft_root = Path(dflash_project or sampling).resolve()
    target_root = Path(target_project or sampling).resolve()
    decoder_root = Path(decoder_project or original).resolve()
    hc = Path(draft_loader.decoder_reference.HC_PATH)
    variants = {**{Path(path): original for path in sampling_loader.VARIANTS},
                Path(runner_loader.PARAMS): original, hc: Path(hc_project or original).resolve(), REL / "deepseek.py": model, draft_loader.REL / "dflash.py": draft_root,
                sampling_loader.REL / "target_sampling.py": target_root,
                REL / "decoder_layer.py": decoder_root, Path(draft_cache.YOCO): Path(yoco_project or original).resolve(),
                HF_WEIGHTS: Path(weights_project or original).resolve(), HF_NAMES: Path(names_project or original).resolve(),
                HF_LOADING: Path(loading_project or original).resolve()}
    paths = sorted({*SUPPORT, *draft_loader.SUPPORT, *sampling_loader.SUPPORT})
    module_name = runner_loader.module_name
    names = {module_name(p) for p in [*paths, *variants]}
    package_roots = {PACKAGE: model, draft_loader.PACKAGE: draft_root, sampling_loader.PACKAGE: target_root}
    saved = {k:v for k,v in sys.modules.copy().items() if k.partition(".")[0] in EXTERNAL}
    with runner_loader.loaded(project, original, runner_project=execution, worker_project=execution,
                              sampling_project=target_root, native=native) as runner:
        def package_path(name):
            return str(package_roots.get(name, project).joinpath(*name.split(".")))

        def namespace(key):
            if key not in sys.modules:
                mod = ModuleType(key)
                mod.__path__ = [package_path(key)]
                sys.modules[key] = mod
                parent, _, short = key.rpartition(".")
                if parent and (parent not in names or parent in sys.modules):
                    setattr(namespace(parent),short,mod)
            return sys.modules[key]
        try:
            for key in saved:
                del sys.modules[key]
            for key, module in sys.modules.copy().items():
                if (key.partition(".")[0] == "deepinfer" and hasattr(module, "__path__")
                        and not getattr(module, "__file__", None)):
                    module.__path__ = [package_path(key)]
            registry, eplb_name = PACKAGE, "deepinfer.model_executor.eplb"
            # Existing users of both namespaces keep their identity when their full bodies load.
            keep = {registry, eplb_name}
            for key in names - keep:
                mod = sys.modules.get(key)
                if mod is not None and not getattr(mod,"__file__",None):
                    del sys.modules[key]
                    parent, _, short = key.rpartition(".")
                    if getattr(sys.modules.get(parent),short,None) is mod:
                        delattr(sys.modules[parent],short)
            for key in names:
                parent = key.rpartition(".")[0]
                if parent not in names:
                    namespace(parent)
            namespace(registry)
            for key in EXTERNAL:
                namespace(key)
            # The VL facade binds this transport at import time, before the fixture injects device stubs.
            if (model / REL / "deepseek_vl.dao").is_file():
                namespace("deepinfer.ve.processor")
                importlib.import_module("deepinfer.ve.processor._segment_runtime")
            paths_with_variants = [*map(Path, paths), *variants]
            for path in paths_with_variants:
                for stmt in ast.parse((variants.get(path, project)/path).read_bytes()).body:
                    if not isinstance(stmt,ast.ImportFrom) or not stmt.module or stmt.level:
                        continue
                    prefix = stmt.module.split(".")[0]
                    if prefix not in {"deepinfer", *EXTERNAL} or stmt.module in names:
                        continue
                    obj = namespace(stmt.module)
                    for alias in stmt.names:
                        name = alias.name
                        if stmt.module+"."+name in names or hasattr(obj,name):
                            continue
                        val = getattr(native,name,None) if obj is runner._native else None
                        if val is None:
                            val = type(name,(),{}) if name[:1].isupper() else sampling_loader.missing(stmt.module+"."+name)
                        setattr(obj,name,val)
            # The non-text VL loader imports the processor helpers without calling them here.
            proc = namespace("deepinfer.hugging_face.processor")
            for n in ("build_mm_processor","load_processor_config"):
                setattr(proc,n,sampling_loader.missing("deepinfer.hugging_face.processor."+n))
            for name in (registry,eplb_name):
                mod = namespace(name)
                path = Path(package_path(name)) / "__init__.py"
                mod.__file__, mod.__package__ = str(path), name
                exec(compile(path.read_bytes(),str(path),"exec"),vars(mod))
            namespace("deepinfer").PLATFORM.fp8_sf_type = torch.int32
            ver = namespace("deepinfer.model_executor.layers.tilelang_ops.sampler")
            ver_src = sampling_loader.definition(original/sampling_loader.VERIFICATION,"VerificationResult")
            exec("from __future__ import annotations\nfrom dataclasses import dataclass\nimport torch\n"+ver_src, vars(ver))
            # Import the selected decoder and its relative runtime before either caller binds its classes.
            # Bind each controlled dependency before its callers import functions or classes from it.
            def load_dependency(relative):
                name = module_name(relative)
                package_name, _, member = name.rpartition(".")
                package = importlib.import_module(package_name)
                spec = importlib.util.spec_from_file_location(name, variants[relative] / relative)
                mod = importlib.util.module_from_spec(spec)
                sys.modules[name] = mod
                setattr(package, member, mod)
                # Resolve adjacent Python runtime files from the same selected installation.
                original_paths = package.__path__
                try:
                    package.__path__ = [str(variants[relative] / relative.parent), *original_paths]
                    spec.loader.exec_module(mod)
                finally:
                    package.__path__ = original_paths

            load_dependency(Path(sampling_loader.UTILS))
            load_dependency(Path(sampling_loader.MASK))
            load_dependency(sampling_loader.REL / "target_sampling.py")
            load_dependency(Path(sampling_loader.SAMPLER))
            load_dependency(hc)
            load_dependency(Path(draft_cache.YOCO))
            load_dependency(HF_NAMES)
            load_dependency(HF_WEIGHTS)
            load_dependency(HF_LOADING)
            registry_module = namespace(registry)
            model_paths = registry_module.__path__
            try:
                registry_module.__path__ = [str(decoder_root / REL)]
                importlib.import_module(PACKAGE + ".decoder_layer")
            finally:
                registry_module.__path__ = model_paths
            api = importlib.import_module(PACKAGE+".deepseek")
            draft = importlib.import_module(PACKAGE+".mtp.dflash")
            target = importlib.import_module("deepinfer.model_executor.layers.target_sampling")
            sampler = importlib.import_module("deepinfer.model_executor.layers.sampler")
            target._sampler, target._sampler_utils = sampler, importlib.import_module("deepinfer.model_executor.layers.sampler_utils")
            target._graph = importlib.import_module("deepinfer.worker.target_sampling_cuda_graph_runner")
            draft._target, draft._sampler, draft._decoder = target, sampler, importlib.import_module(PACKAGE+".decoder_layer")
            draft._graph = draft._dflash_graph = importlib.import_module("deepinfer.worker.dflash_cuda_graph_runner")
            for mod in (api,draft,target):
                mod._sealed_root,mod._cpu_storage,mod._sampling_inputs = original,runner._cpu_storage,runner._sampling_inputs
            api._project_root, api._impl_dir, api._bound_native = project, model / REL, native
            api._model_root, api._execution_root, api._sampling_root = model, execution, sampling
            draft._project_root, draft._dflash_root, target._project_root = draft_root, draft_root, target_root
            masks = sys.modules[module_name(Path(sampling_loader.MASK))]
            if target.SoMaskBuffer is not masks.SoMaskBuffer:
                raise AssertionError("TargetSampling did not bind the selected mask")
            for rel, selected_root in variants.items():
                actual = sys.modules[module_name(rel)]
                if Path(actual.__file__).resolve() != selected_root / rel:
                    raise AssertionError(f"Loaded {actual.__name__} outside its selected tree")
            if hasattr(api, "_dao_invoke"):
                runtime = sys.modules[PACKAGE + "._deepseek_runtime"]
                actual = [runtime.__file__, runtime._host._DRIVER, runtime._transport.__file__,
                          runtime._transport._transport.__file__, runtime._transport._transport._transport.__file__,
                          runtime._host.__file__]
                expected = [REL / "_deepseek_runtime.py", REL / "_deepseek_driver.dao", *SHARED]
                if [Path(path).resolve() for path in actual] != [model / path for path in expected]:
                    raise AssertionError(f"Unexpected DeepSeek transport paths: {actual}")
            api._runner,api._worker,api._dflash,api._target,api._sampler = runner,runner._worker,draft,target,sampler
            api._sequence, api._native = runner._sequence, runner._native
            api._loader = importlib.import_module("deepinfer.model_executor.model_loader")
            # The runner imports these modules before its CPU model dependencies are loaded. Rebind their from-imports to the actual package objects.
            metadata = importlib.import_module("deepinfer.model_executor.model_metadata_utils")
            for consumer in (runner, runner._worker._base, metadata):
                for node in ast.parse(Path(consumer.__file__).read_bytes()).body:
                    if isinstance(node, ast.ImportFrom) and not node.level and node.module in names:
                        dependency = importlib.import_module(node.module)
                        for alias in node.names:
                            setattr(consumer, alias.asname or alias.name, getattr(dependency,alias.name))
            api._vl = importlib.import_module(PACKAGE+".deepseek_vl")
            assert api._vl.DeepseekVLForCausalLM.__bases__ == (api.DeepseekForCausalLM,)
            assert api.DFlash is draft.DFlash and api.Sampler is sampler.Sampler and sampler.TargetSampling is target.TargetSampling
            yield api
        finally:
            for name in (PACKAGE+".v4_modules._hc_runtime", "deepinfer.hugging_face._loading_runtime", PACKAGE+".v4_modules._yoco_runtime", PACKAGE+"._deepseek_runtime", PACKAGE+"._decoder_layer_runtime", PACKAGE+".mtp._dflash_runtime",
                         PACKAGE+".v4_modules._mlp_runtime", "deepinfer.model_executor.layers._target_sampling_runtime"):
                rt = sys.modules.get(name)
                if rt is not None:
                    rt._close_sessions()
            for key in tuple(sys.modules):
                if key.partition(".")[0] in EXTERNAL:
                    del sys.modules[key]
            sys.modules.update(saved)
