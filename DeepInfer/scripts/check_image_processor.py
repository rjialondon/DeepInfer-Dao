"""Compare every V4 image entry with the original CPU implementation, including lazy pixel reads."""
import argparse
import ast
from collections import Counter, OrderedDict
from contextlib import redirect_stdout
from hashlib import sha256
import inspect
import io
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_processor import capture, digest, require

PACKAGE = Path("deepinfer/ve/processor")
SOURCE = "0145a693f28af945821635e09b05f5279c2978e6d123be57e760ad02bbd22c09"
PRODUCT = ("image_processor.py", "_image_processor_runtime.py", "image_processor.dao")
ENTRIES = (
    "decode_image", "BasicImageTransform.__init__", "ImageTensorLoader.__init__", "ImageTensorLoader.load",
    "pack_resized_images", "expanded_image_token_len", "downsampled_seqlens", "_layout_from_pixels",
    "solve_resize_ratio", "safe_resize", "compute_image_layout", "load_image_anyres", "ImageProcessorAnyRes.__init__",
    "ImageProcessorAnyRes._is_stretched", "ImageProcessorAnyRes._prepare_image", "ImageProcessorAnyRes.process",
    "ImageProcessorAnyRes.estimate_num_tokens",
)


def geometry(m):
    rows = {}
    def record(name, *args):
        key = f"{name}{args!r}"
        rows[key] = capture(lambda: getattr(m, name)(*args))

    for h, w in ((0, 1), (3, 2), (4, -2), (2**31-1, 2**31-2), (2**70, 2**75)):
        record("expanded_image_token_len", h, w)
    for w, h in ((0, 10), (-3, 7), (15, 22), (2**53+1, 12), (2**82, 2**80)):
        record("_layout_from_pixels", w, h, 3, 2)
    for h, w in ((100000, 1), (1, 100000), (120, 120), (257, 199), (32, 33)):
        for cap in (4, 5, 16, 63, 128, 1024):
            record("solve_resize_ratio", h, w, 14, 2, cap)
            record("safe_resize", h, w, 1400, 1400, 14, 2, cap)
    for w, h in ((19, 10), (20, 10), (21, 10), (1, 1), (1, 100000), (100000, 1)):
        for ratio in (None, 1, math.nextafter(2., 0.), 2., math.nextafter(2., 3.), 2.375):
            for bound in (0, 17*17):
                record("compute_image_layout", w, h, 2, 2, 64, bound, ratio)
    for p in (2, 14, 16):
        for d in (1, 2, 3):
            for delta in (-1, 0, 1):
                record("compute_image_layout", 5*p+delta, 3*p-delta, p, d, 22, 0, None)
    for args in ((0, 1, 2, 2, 20), (1, 0, 2, 2, 20), (19, 27, 0, 2, 40), (10, 10, 4, 0, 24),
                 (11, 19, 3, 2, 1), (1, 3, 1, 1, 2), (33, 66, 1, 1, 3), (2**64, 9, 16, 2, 128),
                 (255, 1, 3, 3, 4, 3, math.nan), (2**52+1, 1, 2, 1, 2**54)):
        record("compute_image_layout", *args)
    rng = random.Random(700814)
    for _ in range(256):
        record("compute_image_layout", rng.randrange(1, 4096), rng.randrange(1, 4096),
               rng.choice((1, 2, 8, 14, 16, 28)), rng.choice((1, 2, 3, 4)), rng.choice((4, 16, 127, 256, 1024)),
               rng.choice((0, 16384, 2**20)), rng.choice((None, 1, 1.25, 2, 7.5)))
    return rows


def tensor(t):
    return str(t.dtype), tuple(t.shape), t.numpy().tobytes().hex()


def metadata(m):
    import torch
    rows = {}
    for dtype in (torch.int16, torch.int32, torch.int64):
        w = torch.tensor([[0], [1], [17], [-3], [32767]], dtype=dtype)
        h = torch.tensor([1, 2, 3, 7], dtype=dtype)
        for r in (1, 2, 3):
            rows[f"{dtype}.{r}"] = tensor(m.downsampled_seqlens(w, h, r))
    rows["empty"] = tensor(m.downsampled_seqlens(torch.arange(0), torch.arange(0), 2))
    rows["div0"] = capture(lambda: m.downsampled_seqlens(torch.tensor([1]), torch.tensor([1]), 0))
    cache = OrderedDict()
    with patch.object(m, "_load_image_anyres_cache", cache), patch.object(m, "_LOAD_IMAGE_ANYRES_CACHE_SIZE", 2):
        previous = []
        for index, size in enumerate(((7, 7), (16, 9), (8, 8), (9, 34), (7, 7), (16, 9))):
            item = m.load_image_anyres(size, 4, 2, 64)
            n, w, h, crop, tokens = item
            require(len(tokens) == n and len(cache) <= 2, size)
            rows[f"cache{index}"] = (n, w, h, tensor(crop), tensor(tokens), list(cache),
                                      [i for i, earlier in enumerate(previous) if item is earlier])
            previous.append(item)
        require(previous[0] is previous[2] is previous[4] and previous[1] is not previous[5], "LRU")
        with patch.object(m, "_LOAD_IMAGE_ANYRES_CACHE_SIZE", 0):
            cache.clear()
            m.load_image_anyres((9, 9), 2, 2, 20)
            require(not cache, "zero capacity")
    return rows


def pixels(m):
    import numpy as np
    import torch
    from PIL import Image
    rows = {}
    mean, std = (.1, .2, .3), (.3, .4, .5)
    transform = m.BasicImageTransform(mean, std)
    require(transform.mean is mean and transform.std is std, "replaced transform state")
    make = lambda cap: m.ImageProcessorAnyRes(transform, 2, 2, torch.bfloat16, cap, 16, 2.)
    rows["missing_limit"] = capture(lambda: make(None).max_n_token)
    proc = make(64)
    rows["stretch"] = [proc._is_stretched(w, 4) for w in (7, 8, 9)]
    require(rows["stretch"] == [False, True, True], rows["stretch"])
    rows["numpy_stretch"] = repr(proc._is_stretched(np.int64(8), 4))
    image = m.ImageInput(8, 4, b"invalid PNG")
    deferred, = proc.process(image)["images"]
    error, message = capture(deferred.load)
    require(error == "UnidentifiedImageError" and callable(deferred.image_tensor_loader), (error, message))
    rows["corrupt"] = error, re.sub(r"(<_io.BytesIO object at )0x[0-9a-f]+>", r"\1ADDR>", message)
    raw = Image.fromarray(np.arange(8*4*3, dtype=np.uint8).reshape(4, 8, 3))
    for stretch in (False, True):
        rows[f"resize{stretch}"] = tensor(proc._prepare_image(raw, (9, 7), stretch=stretch).pixels)
    extreme = Image.new("RGB", (1, 100000), (12, 123, 210))
    rows["fallback"] = tensor(proc._prepare_image(extreme, (4, 8)).pixels)
    with patch.object(m.ImageOps, "contain", side_effect=RuntimeError("do not catch")):
        rows["propagate"] = capture(lambda: proc._prepare_image(raw, (4, 8)))
    stream = io.BytesIO()
    raw.save(stream, format="PNG")
    data = stream.getvalue()
    image.binary = data
    rows["recovered"] = tensor(deferred.load().pixels)
    image = m.ImageInput(7, 5, None)
    require(proc.estimate_num_tokens(image) == 8, "estimate without binary")
    segment = proc.process(image)
    loader, = segment["images"]
    require(callable(loader.image_tensor_loader), "eager decode")
    image.binary = data
    with redirect_stdout(io.StringIO()) as warnings:
        first = loader.load()
    rows["deferred"] = [warnings.getvalue(), tensor(first.pixels), capture(loader.load)]
    require(loader.image_tensor_loader is None and "8x4" in warnings.getvalue(), rows["deferred"])
    attempts = []
    def retry():
        attempts.append(1)
        if len(attempts) == 1:
            raise ValueError("decode failed")
        return first
    test = m.ImageTensorLoader(retry)
    rows["retry"] = [capture(test.load), test.image_tensor_loader is retry, test.load() is first,
                     test.image_tensor_loader is None]
    require(rows["retry"][1:] == [True, True, True], rows["retry"])
    second = m.ResizedImage(first.pixels.transpose(0, 1))
    rows["packed"] = {k: tensor(v) for k, v in m.pack_resized_images([first, second]).items()}
    rows["empty"] = capture(lambda: m.pack_resized_images([]))
    rows["bad_type"] = capture(lambda: m.pack_resized_images([NS(pixels=second.pixels)])["images_input_size"].tolist())
    return rows


def examples(m, original):
    import numpy as np
    import torch
    from PIL import Image
    path = original/"examples/_prompts.py"
    scope = dict(io=io, np=np, torch=torch, random=random, Image=Image, OFFLINE_INPUT_LEN=128,
                 compute_image_layout=m.compute_image_layout, expanded_image_token_len=m.expanded_image_token_len)
    functions = ("random_bmp_bytes", "generate_random_image_prompt", "lengthen_offline_prompts")
    nodes = [n for n in ast.parse(path.read_bytes()).body if isinstance(n, ast.FunctionDef) and n.name in functions]
    import __future__
    exec(compile(ast.Module(nodes, []), str(path), "exec", flags=__future__.annotations.compiler_flag), scope)
    params = NS(patch_size=2, downsample_ratio=2, max_n_token=64, min_pixels=16, max_wh_ratio=None,
                image_token_id=60, text_token_pool=torch.arange(1, 59))
    ids, data = scope["generate_random_image_prompt"](params, 65, (8, 8), 42, [33])
    require(len(ids) + 7*ids.count(60) == 65 and ids.count(60) == 8, ids)
    tok = NS(bos_token_id=0, encode=lambda text, add_special_tokens=True: ids if add_special_tokens else [3, 4, 5])
    llm = NS(get_tokenizer=lambda: tok, llm_engine=NS(multi_modal_processor=NS(mm_processor=NS(image_processor=params))))
    padded, = scope["lengthen_offline_prompts"](["sample"], [data], llm)
    require(len(padded) + 7*padded.count(60) == 128, len(padded))
    return dict(ids=ids, sizes=data["image_sizes"], padded=padded,
                bmp=[sha256(blob).hexdigest() for blob in data["image_bytes"]])


def worker(root, original, furnace):
    if not hasattr(os, "sched_getaffinity"):
        os.sched_getaffinity = lambda pid: {0, 1}
    sys.path.insert(0, str(root))
    starts, calls = [], Counter()

    def audit(event, args):
        if event == "subprocess.Popen" and Path(args[0]).resolve() == furnace:
            starts.append(Path(args[1][1]).resolve())
    sys.addaudithook(audit)
    from deepinfer.ve.processor import image_processor as m
    require(Path(m.__file__).resolve() == root/PACKAGE/"image_processor.py", m.__file__)
    if root != original:
        from deepinfer.ve.processor import _image_processor_runtime as rt
        invoke = m._dao_invoke
        require(invoke is rt.invoke and Path(rt.__file__).resolve() == root/PACKAGE/"_image_processor_runtime.py", rt)
        def trace(namespace, name, args):
            calls[name] += 1
            return invoke(namespace, name, args)
        m._dao_invoke = trace
    api = {}
    for name in ENTRIES:
        obj = m
        for key in name.split("."):
            obj = getattr(obj, key)
        api[name] = str(inspect.signature(obj))
    rows = dict(api=api, geometry=geometry(m), metadata=metadata(m), pixels=pixels(m), examples=examples(m, original))
    if root != original:
        require(set(calls) == {*ENTRIES, "image_tensor_loader"} and set(starts) == {root/PACKAGE/"image_processor.dao"},
                (calls, starts))
    else:
        require(not starts, starts)
    return dict(rows=rows, calls=dict(calls))


def compare(project, original, furnace):
    require(digest(original/PACKAGE/"image_processor.py") == SOURCE, "baseline changed")
    require(digest(original/PACKAGE/"common.py") ==
            "2a9de67c82c624ebe8f87247d4d49cd1a86196cc878ea212d023048906c19da1", "baseline segment contract")
    callers = [Path("deepinfer/multimodal_tokens.py")]
    for path in callers:
        require(digest(project/path) == digest(original/path), path)
    env = dict(os.environ, HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", DEEPINFER_ACCELERATOR="nvidia",
               DEEPINFER_DAO_FURNACE=str(furnace))
    observed = []
    for root in (original, project):
        with tempfile.TemporaryDirectory(prefix="image-processor-") as folder:
            output = Path(folder)/"results.json"
            subprocess.run([sys.executable, "-I", "-B", *([] if __debug__ else ["-O"]), str(Path(__file__).resolve()),
                            "--worker", "--project", root, "--original", original, "--furnace", furnace,
                            "--report", output], check=True, cwd=folder, env=env, timeout=240)
            observed.append(json.loads(output.read_bytes()))
    source, candidate = observed
    rows = source["rows"]
    for group, expected in rows.items():
        actual = candidate["rows"][group]
        for key, value in expected.items():
            require(value == actual.get(key), (group, key, value, actual.get(key)))
        require(actual == expected, group)
    return dict(verification_ok=True, direct_project_import=True, project_root=str(project), optimized=not __debug__,
                source_sha256=SOURCE, caller_sha256={str(k): digest(original/k) for k in (*callers, Path("examples/_prompts.py"))}, furnace_sha256=digest(furnace),
                product_sha256={str(PACKAGE/name): digest(project/PACKAGE/name) for name in
                                (*PRODUCT, "common.py", "common.dao", "_segment_runtime.py")},
                cases={key: len(values) for key, values in rows.items()}, calls=candidate["calls"],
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
