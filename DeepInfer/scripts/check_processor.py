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
from unittest.mock import patch

SEGMENTS = {
    "common": "2a9de67c82c624ebe8f87247d4d49cd1a86196cc878ea212d023048906c19da1",
    "text_processor": "b7eb5b27f6bf5d5c438bdc7a55d3f9fbd6374579888324ef5065c6ba26cb8930",
    "mm_processor": "f4cf3c1136fad6c49398b8a108f70aca2321f5777c03646be1261d2aac4a790d",
}
SEGMENT_FILES = ["_segment_runtime.py", *(name + ext for name in SEGMENTS for ext in (".py", ".dao"))]
HF = Path("deepinfer/hugging_face")
VE = Path("deepinfer/ve")
MM = VE/"multimodal_processor.py"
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
    # Compile the selected methods with no GPU/IPC imports or worker startup.
    tree = ast.parse(path.read_bytes(), filename=str(path))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    require({n.name for n in cls.body} == set(names), name)
    body = [cls]
    if path.name in (VL.name, MM.name) and path.with_suffix(".dao").is_file():
        from deepinfer.ve.processor._segment_runtime import bind
        scope = dict(scope, __file__=str(path), _bind=bind)
        body.extend(n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.Assign))
                    and n.lineno > cls.end_lineno)
    exec(compile(ast.Module(body, []), str(path), "exec", flags=__future__.annotations.compiler_flag), scope)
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


def routing():
    import torch
    from deepinfer.ve.processor import mm_processor as mm
    from deepinfer.ve.processor.common import ImageInput, SegmentInput, TextLengthInput
    from deepinfer.ve.processor.text_processor import TextTokenProcessor

    rows, events = {}, []
    text = TextTokenProcessor()
    def convert(owner, segments):
        out = owner.convert_segments_to_tensor_dict(SegmentInput({"unused": True}, segments))
        return {key: [str(val.dtype), list(val.shape), val.tolist()] if torch.is_tensor(val) else val
                for key, val in out.items()}

    empty = mm.MMProcessor()
    rows["empty"] = convert(empty, [])
    require(rows["empty"] == {"images": [], "mm_token_type": ["torch.int32", [0], []]}, rows)
    rows["no_text"] = capture(lambda: convert(empty, [TextLengthInput(0)]))
    rows["no_image"] = capture(lambda: convert(empty, [ImageInput(2, 2)]))
    rows["no_iter"] = capture(lambda: convert(empty, None))

    class Child(TextLengthInput):
        pass

    def record(segment):
        events.append(["image", segment.width])
        return {"mm_token_type": torch.tensor([3, 2, 4], dtype=torch.int32),
                "images": [segment.width], "images_spatial_crop": torch.tensor([[segment.width, segment.height]])}

    image = NS(process=record)
    proc = mm.MMProcessor(text, image)
    require(proc.processors_map == {TextLengthInput: text, ImageInput: image}
            and proc.text_token_processor is text and proc.image_processor is image, vars(proc))
    rows["init"] = [k.__name__ for k in proc.processors_map]
    rows["exact_type"] = capture(lambda: convert(proc, [Child(3)]))
    require(rows["exact_type"][0] == "KeyError", rows)
    a, b = ImageInput(5, 4), ImageInput(3, 2)
    rows["mixed"] = convert(proc, iter([TextLengthInput(0), a, TextLengthInput(2), b, a]))
    require(rows["mixed"]["images"] == [5, 3, 5], rows["mixed"])
    rows["image_calls"] = events.copy()
    events.clear()

    def replace(segment):
        events.append(["replace", segment.length])
        proc.processors_map = {ImageInput: image, Child: text}
        return {"mm_token_type": torch.tensor([9], dtype=torch.int32)}

    def sequence():
        events.append("start")
        yield TextLengthInput(1)
        events.append("resume")
        yield b
        yield Child(2)
        events.append("end")

    proc.processors_map[TextLengthInput] = NS(process=replace)
    rows["live_mapping"] = convert(proc, sequence())
    require(events == ["start", ["replace", 1], "resume", ["image", 3], "end"], events)
    rows["trace"] = events.copy()
    events.clear()
    proc.processors_map[TextLengthInput] = text
    def fail(_):
        events.append("fail")
        raise ValueError("segment interrupted")
    proc.processors_map[Child] = NS(process=fail)
    with patch.object(mm, "merge_tensor_dicts", side_effect=AssertionError("premature merge")):
        rows["interrupt"] = capture(lambda: convert(proc, [a, Child(1), b]))
    require(events == [["image", 5], "fail"] and rows["interrupt"][0] == "ValueError", events)
    rows["retry"] = convert(proc, [b])
    def broken():
        yield TextLengthInput(1)
        raise OSError("iterator interrupted")
    rows["iterator_error"] = capture(lambda: convert(proc, broken()))
    proc.processors_map[Child] = NS(process=lambda _: proc.convert_segments_to_tensor_dict(
        SegmentInput({}, [TextLengthInput(2), a])))
    rows["nested"] = convert(proc, [Child(1), b])
    with patch.object(mm, "merge_tensor_dicts", side_effect=LookupError("no result")):
        rows["merge_error"] = capture(lambda: convert(proc, [a]))
    rows["long"] = convert(proc, [TextLengthInput(i % 2) for i in range(64)])
    require(rows["long"]["mm_token_type"][1] == [32], rows["long"])
    return rows


def text_cases():
    import numpy as np
    import torch
    from deepinfer.ve.processor.common import SegmentInput, TextLengthInput
    from deepinfer.ve.processor.text_processor import TextTokenProcessor
    from deepinfer.ve.processor.mm_processor import MMProcessor

    text = TextTokenProcessor()
    owner = MMProcessor(text)
    rows = {"signature": str(inspect.signature(text.process))}
    def describe(out):
        value = out["mm_token_type"]
        return (sorted(out), str(value.dtype), str(value.device), tuple(value.shape),
                value.is_contiguous(), int(torch.count_nonzero(value)))
    for label, value in (("empty", 0), ("one", 1), ("long", 16389), ("numpy", np.int64(3)),
                         ("scalar", torch.tensor(4)), ("shape", (2, 3)), ("negative", -1),
                         ("none", None), ("float", 1.0), ("bool", True)):
        item = TextLengthInput(value)
        rows[label] = capture(lambda: describe(text.process(item)))
    rows["missing"] = capture(lambda: text.process(object()))
    first = text.process(TextLengthInput(3))["mm_token_type"]
    second = text.process(TextLengthInput(3))["mm_token_type"]
    first[0] = 77
    rows["independent"] = first.tolist(), second.tolist()
    require(rows["independent"] == ([77, 0, 0], [0, 0, 0]), rows)
    reads = []
    class ReadOnce:
        @property
        def length(self):
            reads.append(len(reads)+1)
            return 7
    rows["once"] = describe(text.process(ReadOnce())), reads
    require(reads == [1], reads)
    items = [TextLengthInput(n) for n in (0, 2, 0, 3, 0)]
    rows["through_router"] = describe(owner.convert_segments_to_tensor_dict(SegmentInput(None, items)))
    require(rows["through_router"] == (["images", "mm_token_type"], "torch.int32", "cpu", (5,), True, 0), rows)
    return rows


def merge_cases():
    import pickle
    import torch
    from deepinfer.ve.processor.common import (
        BaseInput, BaseProcessor, ImageInput, SegmentInput, TextLengthInput, merge_tensor_dicts as merge,
    )
    rows = {}
    sample = SegmentInput({"ref": 1}, [BaseInput(), TextLengthInput(2), ImageInput(3, 2), ImageInput(1, 1, b"abc")])
    require(sample == pickle.loads(pickle.dumps(sample)), "lost segment state")
    rows["contracts"] = [str(inspect.signature(x)) for x in
                         (BaseInput, TextLengthInput, ImageInput, SegmentInput, BaseProcessor.process, merge)]
    rows["objects"] = repr(sample)
    rows["base"] = capture(lambda: BaseProcessor().process(sample))
    require(rows["base"] == ["NotImplementedError", ""], rows)
    def encode(out):
        return {str(k): [str(v.dtype), list(v.shape), v.tolist()] if torch.is_tensor(v) else v
                for k, v in out.items()}

    rows["empty"] = merge([])
    rows["no_keys"] = merge([{}, {}, {}])
    rows["images_only"] = merge([{"images": [1]}, {}, {"images": (2, 3)}])
    token = object()
    shared = {"images": [token], "x": torch.tensor([7])}
    out = merge([shared, shared])
    rows["alias"] = [len(out["images"]), out["images"][0] is token, out["x"].tolist(), sorted(shared)]
    require(rows["alias"] == [1, True, [7, 7], ["x"]], rows["alias"])
    values = torch.arange(12).view(3, 4).t()
    inputs = [{"x": values, "images": ["a"]}, {"y": torch.tensor([[4.]])},
              {"x": torch.tensor([[1., 2., 3.]]), "images": ["b", "c"]}]
    expected = set()
    for item in inputs:
        expected.update(k for k in item if k != "images")
    out = merge(inputs)
    require(list(out) == [*expected, "images"], list(out))
    rows["sparse"] = encode(out)
    rows["remaining"] = [sorted(item) for item in inputs]
    values[0, 0] = -9
    require(out["x"][0, 0].item() == 0, "unexpected view")
    rows["non_string"] = encode(merge([{17: torch.tensor([1])}, {17: torch.tensor([2])}]))
    rows["generator"] = encode(merge(iter([{"images": ["a"], "x": torch.tensor([5])}])))
    rows["empty_axes"] = encode(merge([{"v": torch.zeros(0, 3)}, {"v": torch.ones(2, 3)}]))
    left, right = torch.tensor([1., 2.], requires_grad=True), torch.tensor([3.], requires_grad=True)
    merge([{"v": left}, {"v": right}])["v"].square().sum().backward()
    rows["gradients"] = left.grad.tolist(), right.grad.tolist()
    require(rows["gradients"] == ([2., 4.], [6.]), rows["gradients"])
    for name, first, second in (("shape", torch.ones(1, 2), torch.ones(1, 3)),
                                ("scalar", torch.tensor(1), torch.tensor(2)),
                                ("invalid", torch.ones(1), None)):
        entries = [{"images": [i], "v": item} for i, item in enumerate((first, second))]
        rows[name] = capture(lambda: merge(entries)), [list(item) for item in entries]
        require(rows[name][0][0] != "ok" and rows[name][1] == [["v"], ["v"]], rows[name])
    broken = [{"images": None}, {"images": ["late"]}]
    rows["bad_images"] = capture(lambda: merge(broken)), broken
    require(broken == [{}, {}], broken)
    events = []
    class Observable(dict):
        def pop(self, key, default):
            events.append(["pop", key])
            return super().pop(key, default)

        def keys(self):
            events.append("keys")
            return super().keys()

        def __contains__(self, key):
            events.append(["contains", key])
            return super().__contains__(key)

        def __getitem__(self, key):
            events.append(["get", key])
            return super().__getitem__(key)

    def defer():
        events.append("images")
        yield "lazy"
    result = merge([Observable(images=defer(), v=torch.tensor([4])), Observable()])
    rows["order"] = events, encode(result)
    require(events[:3] == [["pop", "images"], ["pop", "images"], "images"], events)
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

    rows = dict(config=configs(m), real=pipelines(root, m), routing=routing(),
                text=text_cases(), merge=merge_cases(),
                api={name: str(inspect.signature(getattr(m, name))) for name in ENTRIES})
    image = root/VE/"processor/image_processor.dao"
    drivers = {root/VE/"processor"/(name + ".dao") for name in SEGMENTS}
    require(starts.count(root/HF/"processor.dao") == sum(calls.values()), (starts, calls))
    if root != original:
        require(set(calls) == set(ENTRIES) and set(starts) == {root/HF/"processor.dao", image, *drivers, root/MM.with_suffix(".dao"), root/VL.with_suffix(".dao")}, (starts, calls))
    return dict(rows=rows, calls=dict(calls))


def compare(project, original, furnace):
    require(digest(original/HF/"processor.py") == SOURCE, "baseline changed")
    require(digest(original/VL) == "857a3141d614422753c208fea6797092561d928d399efeadfeb78330f99893c3", VL)
    require(digest(original/MM) == "da58ac1d1ee2ce8787da9fbfc86ab518fbb926fc5cce3690495bb751b06d08e6", MM)
    callers = (VE/"schema.py", Path("deepinfer/multimodal_tokens.py"),
               HF/"__init__.py")
    require(digest(original/VE/"processor/image_processor.py") ==
            "0145a693f28af945821635e09b05f5279c2978e6d123be57e760ad02bbd22c09", "baseline image processor")
    for name, expected in SEGMENTS.items():
        require(digest(original/VE/"processor"/(name + ".py")) == expected, name)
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
                    MM, MM.with_suffix(".dao"), VL, VL.with_suffix(".dao"), *(HF/name for name in PRODUCT), *(VE/"processor"/name for name in
                    ("image_processor.py", "image_processor.dao", "_image_processor_runtime.py", *SEGMENT_FILES)))},
                segment_cases={key: len(value) for key, value in rows.items() if key not in ("config", "real", "api")},
                segment_sources=SEGMENTS,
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
