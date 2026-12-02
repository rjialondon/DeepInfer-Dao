"""同步调用同目录的道码权重模块，Python 负责宿主对象与原语。"""
from __future__ import annotations

from contextlib import suppress
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile


# Python strings may include surrogate code points that UTF-8 cannot encode.
# An ordered, prefix-free pair of scalars represents each surrogate and the
# marker itself, so Dao string-key sorting agrees with Python.
_TEXT_MARKER = ord("\ue000")
_SURROGATE_START = 0xd800
_TEXT_ESCAPE = {value: chr(_TEXT_MARKER) + chr(_TEXT_MARKER + value - _SURROGATE_START)
                for value in range(_SURROGATE_START, _TEXT_MARKER + 1)}
_TEXT_PAIR = re.compile("\ue000([\ue000-\ue800])")


def _encode_text(text):
    return text.translate(_TEXT_ESCAPE)


def _decode_text(text):
    return _TEXT_PAIR.sub(lambda match: chr(ord(match[1]) - _TEXT_MARKER + _SURROGATE_START), text)


def _validate(value):
    if type(value) is int and not -(1 << 63) <= value < (1 << 63):
        raise OverflowError("公开香炉的 JSON 整数须在有符号 64 位范围内")
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError("道码籍的键须为字符串")
            _validate(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            _validate(item)


def _wire(value):
    if value is None:
        raise TypeError("道码无法单独接收 null，虚位仅可置于列或籍内")
    _validate(value)
    # 固定公开炉以 UTF-8 原字节接收这些控制字，JSON 的换行与引号等仍用转义。
    encoded = _encode_text(json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")))

    def restore(match):
        escape = match.group()
        if escape.startswith("\\u"):
            return chr(int(escape[2:], 16))
        if escape == "\\b":
            return "\b"
        if escape == "\\f":
            return "\f"
        return escape

    return (re.sub(r'\\(?:u[0-9a-fA-F]{4}|.)', restore, encoded) + "\n").encode("utf-8")


def _unpack(value):
    if isinstance(value, str):
        return _decode_text(value)
    if not isinstance(value, list):
        return value
    tag = value[0]
    if tag == "null" and len(value) == 1:
        return None
    if tag == "array":
        return [_unpack(item) for item in value[1:]]
    if tag == "map" and len(value) % 2:
        return {_decode_text(value[i]): _unpack(value[i + 1]) for i in range(1, len(value), 2)}
    raise ValueError("道码返回了未知的容器编码")


def _literal(value):
    return '"' + "".join(f"\\u{{{ord(ch):x}}}" for ch in value) + '"'


def _driver(module, symbol, count):
    args = [f"arg_{i}" for i in range(count)]
    lines = ["震 卷首 展", f'家人 "weights" {_literal(str(module))}',
             f'离 "entry" weights {_literal(symbol)}', '离 "pack" weights "_weights_pack"', '召 "line" 【水风井卦】 汲水',
             '召 "inputs" 【山火贲卦】 反序列化 line']
    lines.extend(f'召 "{name}" 【巽为风卦】 项 inputs {i}' for i, name in enumerate(args))
    lines += ["召 entry " + " ".join(args) + ' = "value"', '召 pack value = "packed"', '小畜 "reply" "return" packed',
              '召 "wire" 【山火贲卦】 序列化 reply', '召 【水风井卦】 倾诉 wire "\\n"', "艮 卷终"]
    return "\n".join(lines) + "\n"


def _furnace(module, explicit):
    configured = explicit or os.environ.get("DEEPINFER_DAO_FURNACE")
    if configured:
        return Path(configured).expanduser().resolve(strict=True)
    for parent in module.parents:
        candidate = parent / "工具/香炉-macos-arm64/香炉"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("请将 DEEPINFER_DAO_FURNACE 指向与本模块相配的公开香炉")


def call(module, symbol, args, host, *, furnace=None):
    """运行一个道码入口。host.dispatch 接收 op 和参数列。资源生命周期由调用方管理。"""
    module = Path(module).resolve(strict=True)
    program = _furnace(module, furnace)
    if any(arg is None for arg in args):
        raise TypeError("道码形参无法直接接收 null")
    request = _wire(args)
    with tempfile.TemporaryDirectory(prefix="deepinfer-dao-", dir="/tmp") as folder, tempfile.TemporaryFile(dir=folder) as errors:
        driver = Path(folder) / "invoke.dao"
        driver.write_text(_driver(module, symbol, len(args)), encoding="utf-8")
        child = subprocess.Popen([str(program), driver.name], cwd=folder, stdin=subprocess.PIPE,
                                 stdout=subprocess.PIPE, stderr=errors)
        try:
            def send(data):
                child.stdin.write(data)
                child.stdin.flush()

            try:
                send(request)
            except BrokenPipeError:
                pass
            done = False
            while True:
                line = child.stdout.readline()
                if not line:
                    break
                frame = json.loads(line.decode("utf-8"), strict=False)
                if not isinstance(frame, list) or not frame or done:
                    raise RuntimeError("香炉返回了意外的通信帧")
                if frame[0] == "host" and len(frame) == 3 and isinstance(frame[1], str) and isinstance(frame[2], list):
                    if host is None:
                        raise RuntimeError(f"{symbol} 请求了宿主原语 {frame[1]}")
                    send(_wire(host.dispatch(frame[1], _unpack(frame[2]))))
                elif frame[0] == "return" and len(frame) == 2:
                    result = _unpack(frame[1])
                    done = True
                    child.stdin.close()
                else:
                    raise RuntimeError("香炉返回了未知的通信帧")
            code = child.wait()
            if code or not done:
                errors.seek(0)
                detail = errors.read().decode("utf-8", "replace").strip()
                raise RuntimeError(f"道码入口 {symbol} 退出 ({code})。{detail}")
            return result
        finally:
            if child.poll() is None:
                child.kill()
            child.wait()
            with suppress(BrokenPipeError):
                child.stdin.close()
            child.stdout.close()
