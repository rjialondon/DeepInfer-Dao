"""Python object and tensor interfaces for the Dao HF weight loader."""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
import time

import torch

from deepinfer.hugging_face.parameters import model_params, set_ue8m0_sf
from deepinfer.logger import init_logger
from .names import hf_layer_module_prefix, hf_to_model, resolve_hf_name, scale_name
from ._weights_runtime import call
from ._weights_reader import reader_op
from ._weights_experts import expert_op
from ._weights_engram import engram_op

logger = init_logger(__name__)
INDEX_FILE = "model.safetensors.index.json"
_MODULE = Path(__file__).with_suffix(".dao")
_ERRORS = {cls.__name__: cls for cls in (AssertionError, ValueError, KeyError, EOFError,
                                         RuntimeError, ZeroDivisionError, IndexError, TypeError)}


class _Host(ExitStack):
    """One request owns the native references created by that request."""
    def __init__(self):
        super().__init__()
        self.stack = self
        self._objects = {}
        self._next = 1

    def put(self, obj):
        handle = self._next
        self._next += 1
        self._objects[handle] = obj
        return handle

    def get(self, handle):
        return self._objects[handle]

    def drop(self, handle):
        del self._objects[handle]

    def release_since(self, mark):
        for handle in range(mark, self._next):
            self._objects.pop(handle, None)

    def params(self, mapping):
        return {key: self.put(value) for key, value in mapping.items()}

    def run(self, symbol, *args):
        return call(_MODULE, symbol, list(args), self)

    def dispatch(self, op, args):
        if op.startswith("reader."):
            return reader_op(self, op, args)
        if op.startswith("expert."):
            return expert_op(self, op, args)
        if op.startswith("engram."):
            return engram_op(self, op, args)
        if op == "missing_name":
            raise KeyError(f"HF tensor {args[0]!r} is missing (with or without model. prefix)")
        if op == "isdecimal":
            return int(args[0].isdecimal())
        if op == "expert_id":
            return str(int(args[0]))
        if op == "hf_to_model":
            name = hf_to_model(args[0], n_layer=self.get(args[1]))
            return [] if name is None else name
        if op == "hf_layer_module_prefix":
            return hf_layer_module_prefix(args[0], n_layer=self.get(args[1]))
        if op == "fail":
            raise _ERRORS[args[0]](args[1])
        if op == "mark":
            return self._next
        if op == "release_since":
            self.release_since(args[0])
        elif op == "log.info":
            logger.info(args[0])
        elif op == "log.warning":
            logger.warning(args[0])
        elif op == "clock":
            return self.put(time.perf_counter())
        elif op == "elapsed":
            return f"{self.get(args[0]) - self.get(args[1]):.3f}"
        elif op == "cuda.initialized":
            return int(torch.cuda.is_initialized())
        elif op == "cuda.synchronize":
            torch.cuda.synchronize()
        elif op == "cuda.gib":
            counter = {"allocated": torch.cuda.memory_allocated, "peak": torch.cuda.max_memory_allocated,
                       "reserved": torch.cuda.memory_reserved}[args[0]]
            return f"{counter() / 2**30:.2f}"
        elif op == "config.layers":
            return self.put(self.get(args[0]).num_hidden_layers)
        elif op == "config.experts":
            return self.put(self.get(args[0]).moe.n_routed_experts)
        elif op == "config.mtp_experts":
            override = self.get(args[0]).get("dflash_cfg", {}).get("moe") or {}
            return self.put(override.get("n_routed_experts", self.get(args[1])))
        elif op == "count_matches":
            return int(args[0] == self.get(args[1]))
        elif op == "model.params":
            return self.params(model_params(self.get(args[0])))
        elif op == "data":
            return self.put(self.get(args[0]).data)
        elif op == "dtype":
            return str(self.get(args[0]).dtype)
        elif op == "device":
            return self.put(self.get(args[0]).device)
        elif op == "flag":
            return int(bool(getattr(self.get(args[0]), args[1], False)))
        elif op == "element_size":
            return self.get(args[0]).element_size()
        elif op == "shape_text":
            return str(tuple(self.get(args[0]).shape))
        elif op == "copy":
            self.get(args[0]).copy_(self.get(args[1]))
        elif op == "set_contiguous_sf":
            self.get(args[0]).sf = self.get(args[1]).contiguous()
        elif op == "native.pack_scales":
            set_ue8m0_sf([self.get(i) for i in args[0]])
        elif op == "dict_repr":
            return repr(args[0])
        else:
            raise ValueError(f"Unknown weights host operation {op!r}")
        return 0


@dataclass(frozen=True)
class HFCoverage:
    weight_map: dict[str, str] = field(default_factory=dict)
    tensors: dict[str, tuple[str, ...]] = field(default_factory=dict)
    expert_tensors: dict[str, tuple[tuple[str, ...], ...]] = field(default_factory=dict)
    engram_tables: dict[str, str] = field(default_factory=dict)
    aliases: dict[str, str] = field(default_factory=dict)

    def model_names(self) -> frozenset[str]:
        with _Host() as host:
            return frozenset(host.run("model_names", vars(self)))


def _expert_tuples(mapping):
    return {key: tuple(tuple(group) for group in groups) for key, groups in mapping.items()}


def build_coverage(weight_map: dict[str, str], *, gpt_cfg: Any) -> HFCoverage:
    with _Host() as host:
        data = host.run("build_coverage", weight_map, host.put(gpt_cfg))
    return HFCoverage(weight_map, {k: tuple(v) for k, v in data["tensors"].items()},
                      _expert_tuples(data["expert_tensors"]), data["engram_tables"], data["aliases"])


def _scan_expert_coverage(available: set[str], *, gpt_cfg: Any) -> dict[str, tuple[tuple[str, ...], ...]]:
    with _Host() as host:
        return _expert_tuples(host.run("_scan_expert_coverage", list(available), host.put(gpt_cfg)))


def _scan_engram_tables(available: set[str], *, n_layer: int) -> dict[str, str]:
    with _Host() as host:
        return host.run("_scan_engram_tables", list(available), host.put(n_layer))


def _is_expert(name: str) -> bool:
    return bool(call(_MODULE, "_is_expert", [name], None))


def _is_engram_table(name: str) -> bool:
    return bool(call(_MODULE, "_is_engram_table", [name], None))


def _shard_of(index: dict[str, str], name: str) -> str:
    with _Host() as host:
        return host.run("_api_shard_of", index, name)


def _group_by_shard(index: dict[str, str], names: list[str]) -> dict[str, list[str]]:
    with _Host() as host:
        return host.run("_api_group_by_shard", index, names)


class _TensorReader(ExitStack):
    _DTYPES = {code: getattr(torch, name) for code, name in {
        "F32": "float32", "BF16": "bfloat16", "F16": "float16", "F8_E4M3": "float8_e4m3fn",
        "F8_E8M0": "float8_e8m0fnu", "I8": "int8", "U8": "uint8", "I16": "int16",
        "I32": "int32", "I64": "int64", "BOOL": "bool"}.items()}

    def __init__(self, hf_dir: Path, index: dict[str, str]) -> None:
        super().__init__()
        self.hf_dir, self.index = hf_dir, index
        self._host = _Host()
        self._state = self._host.run("_reader_open", str(hf_dir), index)
        self._files = self._host.get(self._state["cache"])
        self._files.stack = self
        self.handles = self._files.handles

    def _read(self, symbol, value, device):
        self._state["index"] = self.index
        self._files.root = self.hf_dir
        self._files.handles = self.handles
        mark = self._host._next
        try:
            handle = self._host.run(symbol, self._state, value, self._host.put(device))
            return self._host.get(handle)
        finally:
            self._host.release_since(mark)

    def read(self, name: str, device: torch.device) -> torch.Tensor:
        return self._read("_reader_read", name, device)

    def read_concat(self, names: Iterable[str], device: torch.device) -> torch.Tensor:
        if not isinstance(names, (tuple, list)):
            parts = [self.read(name, device) for name in names]
            with _Host() as host:
                ids = [host.put(part) for part in parts]
                return host.get(host.run("_concat_parts", ids))
        return self._read("_reader_concat", names, device)


def _ue8m0_to_fp32(scale: torch.Tensor) -> torch.Tensor:
    with _Host() as host:
        return host.get(host.run("_ue8m0_to_fp32", host.put(scale)))


def _local_expert_ids(model: Any, params: dict[str, torch.nn.Parameter]) -> dict[str, tuple[int, ...]]:
    with _Host() as host:
        groups = host.run("_local_expert_ids", host.put(model), host.params(params))
        return {key: tuple(ids) for key, ids in groups.items()}


def _load_expert_params(
    model: Any,
    params: dict[str, torch.nn.Parameter],
    coverage: HFCoverage,
    hf_dir: Path,
) -> dict[str, int]:
    with _Host() as host:
        return host.run("_load_expert_params", host.put(model), host.params(params), vars(coverage), str(hf_dir))


def _load_engram_tables(
    params: dict[str, torch.nn.Parameter],
    coverage: HFCoverage,
    hf_dir: Path,
) -> dict[str, int]:
    with _Host() as host:
        return host.run("_load_engram_tables", host.params(params), vars(coverage), str(hf_dir))


def log_load_phase(phase: str, started: float) -> float:
    with _Host() as host:
        return host.get(host.run("log_load_phase", phase, host.put(started)))


def load_covered_params(
    model: Any,
    coverage: HFCoverage,
    *,
    hf_dir: Path,
) -> dict[str, int]:
    with _Host() as host:
        return host.run("load_covered_params", host.put(model), vars(coverage), str(hf_dir))
