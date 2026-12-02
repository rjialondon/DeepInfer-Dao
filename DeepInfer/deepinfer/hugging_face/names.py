"""Hugging Face tensor-name mappings implemented by the adjacent names.dao."""
from __future__ import annotations

from collections.abc import Collection
from decimal import Decimal
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from ._weights_runtime import _decode_text, _encode_text, _furnace, _literal


_MODULE = Path(__file__).with_suffix(".dao")
_INDEX = re.compile(r"(layers|mtp)\.(\d+)\.(.+)$")
_PREFIX = re.compile(r"(layers|mtp)\.(\d+)")


class _DaoWidthError(Exception):
    """The signed Dao module rejected the formatted output width."""


def _invoke(symbol, text, extra=None):
    def quote(value):
        return _literal(_encode_text(value))

    program = ['震 卷首 展', f'家人 "names" {_literal(str(_MODULE))}', f'离 "entry" names "{symbol}"']
    args = quote(text)
    if isinstance(extra, list):
        program.append('小畜 "keys" ' + ' '.join(quote(key) for key in extra))
        args += ' keys'
    elif extra is not None:
        args += ' ' + quote(extra) if isinstance(extra, str) else ' ' + str(extra)
    program += [
        '蹇 {', f'    召 entry {args} = "result"', '    召 "kind" 【风地观卦】 型 result',
        '} 化 "error" {', '    乾 "kind" "error"', '    乾 "result" error', '}',
        '艮 kind != "列" { 召 "result" 【水雷屯卦】 串转字节 result }',
        '兑 kind', '召 "wire" 【山火贲卦】 序列化 result', '兑 wire', '艮 卷终',
    ]
    furnace = _furnace(_MODULE, None)
    with tempfile.TemporaryDirectory(prefix="deepinfer-names-", dir="/tmp") as folder:
        driver = Path(folder) / "entry.dao"
        driver.write_text("\n".join(program) + "\n", encoding="utf-8")
        proc = subprocess.run([furnace, driver.name], cwd=folder, capture_output=True, check=True)
    kind, wire = proc.stdout.splitlines()
    data = json.loads(wire)
    if kind == "列".encode() and data == []:
        return None
    value = _decode_text(bytes(data).decode())
    if kind == b"error":
        if symbol == "resolve_hf_name" and value.startswith("巽为风卦·名取：取不到"):
            raise KeyError(f"HF tensor {text!r} is missing (with or without model. prefix)")
        if symbol == "hf_layer_module_prefix" and value == "讼败：「index」当不等于 ":
            raise ValueError(f"Not an HF layer prefix: {text!r}")
        if value == "讼败：「width」当不大于 4300":
            raise _DaoWidthError(value)
        raise RuntimeError(f"{symbol}: {value}")
    if kind != "串".encode():
        raise RuntimeError(f"Unexpected return type for {symbol}: {kind!r}")
    return value


def resolve_hf_name(name: str, available: Collection[str]) -> str:
    # Collect only the membership answers the source would request. A shard
    # index may be large or implement __contains__ without supporting iteration.
    exact = name in available
    if exact:
        present = [name]
    else:
        plain = name.removeprefix("model.")
        alternate = plain if name != plain else f"model.{plain}"
        present = [alternate] if alternate in available else []
    result = _invoke("resolve_hf_name", name, present)
    return name if exact else result


def _vision_to_model(hf_name: str) -> str | None:
    return _invoke("_vision_to_model", hf_name)


def _mapped(symbol, name, n_layer):
    is_prefix = symbol == "hf_layer_module_prefix"
    body = name if is_prefix else name.removeprefix("model.")
    match = _PREFIX.fullmatch(body) if is_prefix else _INDEX.match(body)
    index = 0
    if match:
        # CPython supplies Unicode decimal classification and the active
        # interpreter's int conversion limit, including its native ValueError.
        index = int(match[2])
    elif is_prefix or body.startswith(("layers.", "mtp.")):
        # A code point can be a decimal digit in one Unicode release and
        # unassigned in another. Use a guaranteed non-match for this runtime.
        if is_prefix:
            try:
                return _invoke(symbol, "!", 0)
            except ValueError:
                raise ValueError(f"Not an HF layer prefix: {name!r}") from None
        return _invoke(symbol, "!", 0)

    # The Dao module accepts signed decimal text outside its integer range.
    # Decimal preserves even an operand that Python disallows formatting with
    # str(int): the offset might be unused, or cancellation can shorten it.
    offset = str(Decimal(n_layer)) if type(n_layer) is int else None
    index_text = str(index)
    digits_start = len(name) - len(body) + match.start(2) if match else 0
    digits_end = len(name) - len(body) + match.end(2) if match else 0
    if offset is not None and len(index_text) <= 4300:
        normalized = name[:digits_start] + index_text + name[digits_end:] if match else name
        try:
            result = _invoke(symbol, normalized, offset)
        except _DaoWidthError:
            pass
        else:
            if result is not None and result.startswith("module.module."):
                max_digits = sys.get_int_max_str_digits()
                digits = result.split(".", 3)[2].lstrip("-")
                if max_digits and len(digits) > max_digits:
                    str(10 ** max_digits)  # Raise this interpreter's formatting exception.
            return result

    # The module has a fixed 4300-digit ceiling. For a wider accepted index
    # or result, retain Dao's chosen mapping and format only its module number
    # with Python's integer arithmetic and current conversion limit.
    template = name[:digits_start] + "0" + name[digits_end:] if match else name
    result = _invoke(symbol, template, 0)
    if result is None or not result.startswith("module.module."):
        if match and match[1] == "mtp":
            # Python evaluates the offset even for a tied tensor.
            _ = n_layer + 2 + index
        return result
    _, _, base, suffix = result.split(".", 3)
    if base == "0":
        return result
    if match and match[1] == "layers":
        module_id = index + int(base)
    else:
        module_id = n_layer + int(base)
        if match:
            module_id = module_id + index
    return f"module.module.{module_id}.{suffix}"


def hf_layer_module_prefix(hf_prefix: str, *, n_layer: int) -> str:
    return _mapped("hf_layer_module_prefix", hf_prefix, n_layer)


def hf_to_model(hf_name: str, *, n_layer: int) -> str | None:
    return _mapped("hf_to_model", hf_name, n_layer)


def scale_name(hf_name: str) -> str:
    return _invoke("scale_name", hf_name)
