"""Load the tested sampler from its checkout or installation with CPU test backends."""
import ast
from contextlib import ExitStack, contextmanager
from dataclasses import make_dataclass
import importlib
import logging
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch

REL = Path("deepinfer/model_executor/layers")
PACKAGE = ".".join(REL.parts)
PRODUCT = ("target_sampling.py", "target_sampling.dao", "_target_sampling_driver.dao", "_target_sampling_runtime.py")
SHARED = Path("deepinfer/model_executor/models/v4_modules/_attn_runtime.py")
MASK = "deepinfer/structure_output/mask.py"
MASK_DRIVER = Path(MASK).with_suffix(".dao")
MASK_PRODUCT = (Path(MASK), MASK_DRIVER, Path(MASK).with_name("_mask_runtime.py"))
SUPPORT = ("deepinfer/model_executor/utils.py", "deepinfer/sequence.py", "deepinfer/model_executor/sampling_inputs.py",
           str(REL / "sampler_utils.py"), str(REL / "mtp_info_pool.py"), str(REL / "sampler.py"),
           MASK, "deepinfer/worker/target_sampling_cuda_graph_runner.py")
SAMPLER = str(REL / "sampler.py")
UTILS = str(REL / "sampler_utils.py")
VARIANTS = (SAMPLER, UTILS, MASK)
BUCKET = "deepinfer/worker/cuda_graph_runner.py"
VERIFICATION = str(REL / "tilelang_ops/sampler.py")
NATIVE_FIELDS = {
    "LogitsTransformInputs": "temperatures top_ps top_ks",
    "SamplingKernelInputs": "logits seq_seeds sample_positions",
    "PromptLogprobInputs": "prompt_tokens prompt_logprobs_lens enabled logits",
    "PrefillSamplingInputs": "prompt_logprobs eos_suppression_rows eos_token_ids",
    "SpeculativeSamplingInputs": "nextn_tokens mtp_info_read_rows mtp_info_write_slots stop_token_ids",
    "DecodeSamplingInputs": "mtp_first_token_positions mtp_seqlens_q",
    "DriverSamplingInputs": "kernel golden_output prefill speculative",
    "SamplerInputs": "selected_token_indices selected_prompt_indices decode driver",
}


@contextmanager
def quiet(*args, **kwargs):
    yield


def missing(name):
    def fail(*args, **kwargs):
        raise RuntimeError(f"试卷未提供外部操作 {name}")
    return fail


def definition(path, name):
    source = path.read_text()
    n = next(n for n in ast.parse(source).body if getattr(n, "name", None) == name)
    start = min([n.lineno] + [d.lineno for d in n.decorator_list])
    return "".join(source.splitlines(keepends=True)[start-1:n.end_lineno])


@contextmanager
def cpu_storage():
    """把指定 CUDA/pinned 分配替换为普通 CPU 存储，保留 dtype、尺寸与视图。"""
    def device(arg):
        return "cpu" if isinstance(arg, (str, torch.device)) and torch.device(arg).type == "cuda" else arg
    def allocation(fn):
        def call(*args, **kwargs):
            if "device" in kwargs:
                kwargs["device"] = device(kwargs["device"])
            if kwargs.get("pin_memory"):
                kwargs["pin_memory"] = False
            return fn(*args, **kwargs)
        return call
    original_to = torch.Tensor.to
    def to(t, *args, **kwargs):
        if args:
            args = (device(args[0]), *args[1:])
        if "device" in kwargs:
            kwargs["device"] = device(kwargs["device"])
        return original_to(t, *args, **kwargs)
    with ExitStack() as stack:
        for name in ("empty", "zeros", "full", "ones", "arange", "tensor", "empty_like", "zeros_like", "full_like"):
            stack.enter_context(patch.object(torch, name, allocation(getattr(torch, name))))
        stack.enter_context(patch.object(torch.Tensor, "to", to))
        stack.enter_context(patch.object(torch.Tensor, "cuda", lambda t, *a, **kw: original_to(t, "cpu")))
        yield


@contextmanager
def loaded(project, original, native=None, *, sampler_project=None, sampler_utils_project=None, mask_project=None):
    """Use the project's sampler and Dao host. Take test references from the pinned original."""
    project, original = Path(project).resolve(), Path(original).resolve()
    sampler_root = Path(sampler_project or original).resolve()
    utils_root = Path(sampler_utils_project or original).resolve()
    # Caller matrices isolate the sampler under test. Target sampling also exercises its live mask.
    mask_root = Path(mask_project or original).resolve()
    variants = {SAMPLER: sampler_root, UTILS: utils_root, MASK: mask_root}

    def source_path(relative):
        return variants.get(relative, project) / relative

    def belongs(name):
        return name.partition(".")[0] in {"deepinfer", "deep_select"}

    saved = {name: mod for name, mod in sys.modules.copy().items() if belongs(name)}
    for name in saved:
        del sys.modules[name]

    def namespace(name):
        if name not in sys.modules:
            mod = ModuleType(name)
            mod.__path__ = [str(project.joinpath(*name.split(".")))]
            sys.modules[name] = mod
            parent, _, short = name.rpartition(".")
            if parent:
                setattr(namespace(parent), short, mod)
        return sys.modules[name]

    def selected(module, relative, name, preamble=""):
        # Only this CPU reference can run without importing the surrounding accelerator backend.
        path = project / relative
        code = preamble + "\n" + definition(path, name)
        exec(compile(code, str(path), "exec", dont_inherit=True), module.__dict__)

    try:
        paths = (*SUPPORT, str(REL / "target_sampling.py"))
        modules = {path[:-3].replace("/", ".") for path in paths}
        for name in modules:
            namespace(name.rpartition(".")[0])
        for relative in paths:
            for stmt in ast.parse(source_path(relative).read_bytes()).body:
                if (not isinstance(stmt, ast.ImportFrom) or not belongs(stmt.module or "")
                        or stmt.module in modules):
                    continue
                mod = namespace(stmt.module)
                for item in stmt.names:
                    name = item.name
                    if not hasattr(mod, name):
                        stub = type(name, (), {}) if name[0].isupper() else missing(stmt.module + "." + name)
                        setattr(mod, name, stub)
        engine = namespace("deepinfer._C.engine")
        for name, fields in NATIVE_FIELDS.items():
            cls = (getattr(native, name) if native is not None else
                   make_dataclass(name, [(field, object, None) for field in fields.split()]))
            setattr(engine, name, cls)
        namespace("deepinfer").envs = SimpleNamespace(
            DEEPINFER_SAMPLER_FORCE_TOPK=0, DEEPINFER_MAX_TOP_LOGPROBS=0, DEEPINFER_USE_NEXTN_DECODE=0,
            DEEPINFER_COMPUTE_SUM_SMALLER_PROBS=False, DEEPINFER_DECODE_TOKEN_BLACKLIST="",
            DEEPINFER_CUDAGRAPH_BATCH_SIZE_INTERVAL=4,
        )
        namespace("deepinfer.logger").init_logger = logging.getLogger
        namespace("deepinfer.timer").cpu_timer = SimpleNamespace(record=quiet)
        namespace("deepinfer.utils").allow_cuda_sync = quiet
        selected(namespace("deepinfer.worker.cuda_graph_runner"), BUCKET, "build_graph_batch_sizes")
        selected(namespace(PACKAGE + ".tilelang_ops.sampler"), VERIFICATION, "VerificationResult",
                 "from __future__ import annotations\nfrom dataclasses import dataclass\nimport torch")

        with patch.object(namespace("deepinfer.structure_output"), "__path__", [str(mask_root / Path(MASK).parent)]):
            masks = importlib.import_module("deepinfer.structure_output.mask")
        if mask_root != original:
            host = sys.modules["deepinfer.structure_output._mask_runtime"]
            if (masks._dao_invoke is not host.invoke or host._host._DRIVER.resolve() != mask_root / MASK_DRIVER
                    or Path(host.__file__).resolve() != mask_root / Path(MASK).with_name("_mask_runtime.py")):
                raise AssertionError("Incorrect structured-output mask runtime")
        elif hasattr(masks, "_dao_invoke"):
            raise AssertionError("Baseline mask dispatched to Dao")
        package = sys.modules[PACKAGE]
        with patch.object(package, "__path__", [str(utils_root / REL), *package.__path__]):
            importlib.import_module(PACKAGE + ".sampler_utils")
        api = importlib.import_module(PACKAGE + ".target_sampling")
        with patch.object(package, "__path__", [str(sampler_root / REL), *package.__path__]):
            api._sampler = importlib.import_module(PACKAGE + ".sampler")
        api._graph = importlib.import_module("deepinfer.worker.target_sampling_cuda_graph_runner")
        api._sampler_utils = importlib.import_module(PACKAGE + ".sampler_utils")
        api._sampling_inputs = importlib.import_module("deepinfer.model_executor.sampling_inputs")
        api._cpu_storage, api._sealed_root, api._project_root = cpu_storage, original, project
        if api.SoMaskBuffer is not masks.SoMaskBuffer:
            raise AssertionError("TargetSampling did not bind the selected mask")
        if api._sampler.TargetSampling is not api.TargetSampling:
            raise AssertionError("Sampler did not import the tested TargetSampling")
        for name in modules:
            path = source_path(name.replace(".", "/") + ".py")
            module = sys.modules.get(name)
            if module is None or Path(module.__file__).resolve() != path:
                raise AssertionError(f"Expected {name} from {path}")
        if hasattr(api, "_dao_invoke"):
            host = sys.modules[PACKAGE + "._target_sampling_runtime"]
            expected = project / REL
            if (Path(host.__file__).resolve() != expected / "_target_sampling_runtime.py" or
                    Path(host._host.__file__).resolve() != project / SHARED or
                    host._host._DRIVER.resolve() != expected / "_target_sampling_driver.dao"):
                raise AssertionError("Sampler loaded a Dao host or driver from outside its installation")
        yield api
    finally:
        mask = sys.modules.get("deepinfer.structure_output._mask_runtime")
        if mask:
            mask._cache._idle.shutdown()
        host = sys.modules.get(PACKAGE + "._target_sampling_runtime")
        if host:
            host._close_sessions()
        for name in tuple(sys.modules):
            if belongs(name):
                del sys.modules[name]
        sys.modules.update(saved)
