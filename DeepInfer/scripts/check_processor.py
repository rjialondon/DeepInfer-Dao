"""Offline V4.1 config, image factory, model constants and worker RGB packing parity."""
import __future__
import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from hashlib import sha256
import inspect
import io
import json
import logging
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS

HF = Path("deepinfer/hugging_face")
VE = Path("deepinfer/ve")
VL = Path("deepinfer/model_executor/models/deepseek_vl.py")
SOURCE = "02b94d05958d324ce7514e8aaea4deca9aac9d903530ed2028147a082f824572"
PRODUCT = ("processor.py", "processor.dao", "_processor_runtime.py")
ENTRIES = ("validate_vision_config", "load_processor_config", "build_mm_processor")
MODEL = Path("model")
CONFIG = MODEL/"config.json"
GEOMETRY = dict(patch_size=2, downsample_ratio=2, max_image_tokens=64, min_pixels=16, max_wh_ratio=2.0)
BASE = dict(model_type="deepseek_v41", vision_config=GEOMETRY, image_token_id=60)


def require(condition, detail):
    if not condition:
        raise AssertionError(detail)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def capture(fn):
    try:
        return ["ok", repr(fn())]
    except Exception as e:
        return [type(e).__name__, str(e)]


class Trace(dict):
    def __init__(self, config):
        super().__init__(config)
        self.keys_read = []

    def get(self, key):
        self.keys_read.append(key)
        return super().get(key)

    def __getitem__(self, key):
        self.keys_read.append(key)
        return super().__getitem__(key)


def configs(m):
    rows = {}
    for key in ("window_size", "global_attn_layer_index"):
        for value in (None, False, 0, 0.0, 1, [], "0"):
            cfg = Trace({key: value})
            rows[f"{key}.{value!r}"] = capture(lambda: m.validate_vision_config(cfg)), cfg.keys_read
    rows["invalid-build"] = capture(lambda: m.build_mm_processor({"window_size": 1}))
    MODEL.mkdir()
    rows["absent"] = capture(lambda: m.load_processor_config(MODEL))
    CONFIG.write_text("{")
    rows["malformed"] = capture(lambda: m.load_processor_config(MODEL))

    def check(name, data):
        CONFIG.write_text(json.dumps(data))
        rows[name] = capture(lambda: m.load_processor_config(str(MODEL)))

    check("wrong-model", {})
    check("no-vision", {"model_type": "deepseek_v41"})
    check("bad-vision", dict(BASE, vision_config=None))
    check("unsupported", dict(BASE, vision_config={"global_attn_layer_index": []}))
    check("order", dict(model_type="deepseek_v41", vision_config=dict(GEOMETRY, patch_size=0)))
    check("base", BASE)
    for key in (*GEOMETRY, "image_token_id"):
        cases = [None, False, True, 0, -1, 1, 2.0, "1", [], 2**80]
        if key == "max_wh_ratio":
            cases += [math.nextafter(1., 0.), 1., math.nextafter(1., 2.), math.inf, math.nan]
        for index, value in enumerate([*cases, ...]):
            data = dict(BASE, vision_config=GEOMETRY.copy())
            source = data if key == "image_token_id" else data["vision_config"]
            if value is ...:
                del source[key]
            else:
                source[key] = value
            check(f"{key}.{index}", data)
    require(rows["base"][0] == "ok" and rows["order"] == ["KeyError", "'image_token_id'"], rows)
    require("torch" not in sys.modules and "PIL" not in sys.modules, "eager tensor/image imports")
    CONFIG.write_text(json.dumps(BASE))
    return rows


def methods(path, name, names, scope):
    # Compile unchanged caller bodies with no GPU/IPC imports or worker startup.
    tree = ast.parse(path.read_bytes(), filename=str(path))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    require({n.name for n in cls.body} == set(names), name)
    exec(compile(ast.Module([cls], []), str(path), "exec", flags=__future__.annotations.compiler_flag), scope)
    return scope[name]


def pipelines(root, m):
    import numpy as np
    import torch
    from PIL import Image
    from deepinfer import AttrDict
    from deepinfer.hugging_face import load_processor_config, build_mm_processor
    from deepinfer.multimodal_tokens import CANDIDATE_IMAGE_PLACEHOLDER_TOKENS, ImageTokenOffset, TokenType
    from deepinfer.ve.processor.common import ImageInput, SegmentInput, TextLengthInput
    from deepinfer.ve.processor.image_processor import ImageTensorLoader, pack_resized_images

    class DeepseekForCausalLM:
        @classmethod
        def load_model(cls, model_path, model_cfg, skip_load):
            return [model_path, dict(model_cfg.gpt), skip_load]

    scope = dict(globals(), **locals(), logger=logging.getLogger("processor"))
    schema = root/VE/"schema.py"
    keys = [n for n in ast.parse(schema.read_bytes()).body if isinstance(n, ast.Assign) and isinstance(n.value, ast.Tuple)]
    exec(compile(ast.Module(keys, []), str(schema), "exec"), scope)
    model = methods(root/VL, "DeepseekVLForCausalLM",
                    ("load_model", "derive_image_transform_cfg", "multi_modal_mapper",
                     "_split_cached_prefix", "_load_image_raw_bytes"), scope)
    scope["_get_model_architecture"] = lambda _: model
    worker = methods(root/VE/"multimodal_processor.py", "MultimodalProcessor",
                     ("_resolve_processor", "overwrite_prompt"), scope)
    rows = {"model": model.load_model(str(MODEL), NS(gpt=AttrDict()), skip_load=True)}
    require(rows["model"][1] == dict(image_pixel_mean=.5, image_pixel_std=.5, image_pad_color=127.), rows)
    owner = worker()

    def resolve(tid):
        tok = NS(vocab={"<image>": tid}, convert_ids_to_tokens=lambda _: "<image>")
        owner._resolve_processor(NS(model=str(MODEL)), tok, 129280, 0, None)

    rows["mismatch"] = capture(lambda: resolve(61))
    resolve(60)
    image = owner.mm_processor.image_processor
    rows["factory"] = [type(owner.mm_processor).__name__, type(image).__name__, str(image.dtype),
                       image.patch_size, image.downsample_ratio, image.max_n_token, image.min_pixels, image.max_wh_ratio]
    require(rows["factory"][2:] == ["torch.bfloat16", 2, 2, 64, 16, 2.0], rows)
    direct = dict(owner.mm_config)
    del direct["image_token_id"]
    for key in (None, *direct):
        cfg = Trace({k: v for k, v in direct.items() if k != key})
        rows[f"build.{key}"] = capture(lambda: type(m.build_mm_processor(cfg)).__name__), cfg.keys_read

    def png(w, h, channels):
        stream = io.BytesIO()
        pixels = np.arange(w*h*channels, dtype=np.uint8).reshape(h, w, channels)
        Image.fromarray(pixels if channels > 1 else pixels[:, :, 0]).save(stream, format="PNG")
        return stream.getvalue()

    def run(name, shapes, cached=0):
        prompt = [1] + [t for i in range(len(shapes)) for t in (60, i+2)]
        data = dict(image_sizes=[(w, h) for w, h, _ in shapes], image_bytes=[png(*s) for s in shapes])
        ids = owner.overwrite_prompt(np.array(prompt, dtype=np.int32), data)
        spans = data["segment_input"].meta["image_spans"]
        require(len(spans) == len(shapes) and list(data) == ["segment_input"], name)
        for start, length in spans:
            require(ids[start:start+length].tolist() == [129282] + [129281]*(length-1), name)
        if cached:
            data.update(_num_cached_images=cached, _num_cached_tokens=sum(spans[cached-1]))
        out = owner.multi_modal_mapper(data)
        require(set(out) == set(scope["MM_METADATA_KEYS"]) and len(out["mm_token_type"]) == len(ids), name)
        if cached:
            require(out["images_spatial_crop"][:cached].sum().item() == 0, name)
        if len(shapes) > cached:
            require(out["images_raw"].numel() == out["cu_raw_bytes"][-1].item() > 0, name)
            require(out["cu_raw_bytes"][:cached+1].sum().item() == 0, name)
        tensors = {k: None if v is None else [str(v.dtype), list(v.shape), v.numpy().tobytes().hex()]
                   for k, v in out.items()}
        rows[name] = [ids.tolist(), spans, tensors]

    pair = [(29, 7, 4), (6, 23, 1)]
    run("text", [])
    run("square", [(8, 8, 3)])
    run("pair", pair)
    run("prefix", pair, 1)
    run("cached", pair, 2)
    return rows


def worker(root, original, furnace):
    if not hasattr(os, "sched_getaffinity"):
        os.sched_getaffinity = lambda pid: {0, 1}
    sys.path.insert(0, str(root))
    starts, calls = [], Counter()

    def audit(event, args):
        if event == "subprocess.Popen" and Path(args[0]).resolve() == furnace:
            starts.append(Path(args[1][1]).resolve())
    sys.addaudithook(audit)
    from deepinfer.hugging_face import load_processor_config
    from deepinfer.hugging_face import processor as m
    require(load_processor_config is m.load_processor_config and Path(m.__file__).resolve() == root/HF/"processor.py", m.__file__)
    if root != original:
        from deepinfer.hugging_face import _processor_runtime as rt
        invoke = m._dao_invoke
        require(rt.invoke is invoke and Path(rt.__file__).resolve() == root/HF/"_processor_runtime.py", rt.__file__)
        require(Path(rt._host.__file__).resolve() == root/"deepinfer/model_executor/models/v4_modules/_attn_runtime.py",
                rt._host.__file__)

        def trace(namespace, name, args):
            calls[name] += 1
            return invoke(namespace, name, args)
        m._dao_invoke = trace

    rows = dict(config=configs(m), real=pipelines(root, m),
                api={name: str(inspect.signature(getattr(m, name))) for name in ENTRIES})
    image = root/VE/"processor/image_processor.dao"
    require(starts.count(root/HF/"processor.dao") == sum(calls.values()), (starts, calls))
    if root != original:
        require(set(calls) == set(ENTRIES) and set(starts) == {root/HF/"processor.dao", image}, (starts, calls))
    return dict(rows=rows, calls=dict(calls))


def compare(project, original, furnace):
    require(digest(original/HF/"processor.py") == SOURCE, "baseline changed")
    callers = (VL, VE/"multimodal_processor.py", VE/"schema.py", Path("deepinfer/multimodal_tokens.py"),
               HF/"__init__.py", *(VE/"processor"/f"{n}.py" for n in ("common", "text_processor", "mm_processor")))
    require(digest(original/VE/"processor/image_processor.py") ==
            "0145a693f28af945821635e09b05f5279c2978e6d123be57e760ad02bbd22c09", "baseline image processor")
    for path in callers:
        require(digest(project/path) == digest(original/path), path)
    env = dict(os.environ, HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", DEEPINFER_ACCELERATOR="nvidia",
               DEEPINFER_DAO_FURNACE=str(furnace))
    observed = []
    for root in (original, project):
        with tempfile.TemporaryDirectory(prefix="processor-") as folder:
            output = Path(folder)/"results.json"
            subprocess.run([sys.executable, "-I", "-B", *([] if __debug__ else ["-O"]), str(Path(__file__).resolve()),
                            "--worker", "--project", root, "--original", original, "--furnace", furnace,
                            "--report", output], check=True, cwd=folder, env=env, timeout=180)
            observed.append(json.loads(output.read_bytes()))
    source, candidate = observed
    rows = source["rows"]
    for group, expected in rows.items():
        actual = candidate["rows"][group]
        for key, value in expected.items():
            require(value == actual.get(key), (group, key, value, actual.get(key)))
        require(actual == expected, group)
    return dict(verification_ok=True, direct_project_import=True, project_root=str(project), optimized=not __debug__,
                source_sha256=SOURCE, caller_sha256={str(k): digest(original/k) for k in callers}, furnace_sha256=digest(furnace),
                product_sha256={str(path): digest(project/path) for path in (
                    *(HF/name for name in PRODUCT), *(VE/"processor"/name for name in
                    ("image_processor.py", "image_processor.dao", "_image_processor_runtime.py")))},
                cases={key: len(rows[key]) for key in ("config", "real")}, factory=rows["real"]["factory"], model=rows["real"]["model"],
                spans=rows["real"]["pair"][1], calls=candidate["calls"],
                observations_sha256=sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--furnace", type=Path, default=os.getenv("DEEPINFER_DAO_FURNACE"))
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    result = (worker if args.worker else compare)(args.project.resolve(), args.original.resolve(), args.furnace.resolve())
    args.report.write_text(json.dumps(result, indent=2) + "\n")
