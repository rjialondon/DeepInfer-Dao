"""CPU parity at the registered V4.1 model boundary, including mutation before failure."""
import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_layer_utils import digest, require, stub

MODEL = Path("deepinfer/model_executor/models/deepseek_vl.py")
SOURCE = "857a3141d614422753c208fea6797092561d928d399efeadfeb78330f99893c3"
PKG = "deepinfer.model_executor.models"
DRIVER = MODEL.with_suffix(".dao")


def signature(path):
    cls = next(n for n in ast.parse(path.read_bytes()).body if isinstance(n, ast.ClassDef))
    return {n.name: [ast.dump(n.args), ast.dump(n.returns), ast.get_docstring(n),
                     [ast.dump(d) for d in n.decorator_list]] for n in cls.body if isinstance(n, ast.FunctionDef)}


def result(fn):
    try:
        return ["ok", fn()]
    except Exception as exc:
        return [type(exc).__name__, str(exc)]


def tensor(t):
    return None if t is None else [str(t.dtype), list(t.shape), t.tolist()]


def load(root, events):
    os.environ["DEEPINFER_ACCELERATOR"] = "nvidia"
    sys.path.insert(0, str(root))
    if not hasattr(os, "sched_getaffinity"):
        os.sched_getaffinity = lambda pid: {0}
    from deepinfer.model_executor.models import ModelRegistry

    class Base(nn.Module):
        def __init__(self, model, cfg):
            super().__init__()
            events.append("init")
            self.model, self.cfg = model, cfg

        @classmethod
        def load_model(cls, path, cfg, skip):
            events.append(["load", cls.__name__, path, skip, list(vars(cfg.gpt))])
            return cfg.gpt

        def forward(self, caches, meta, hidden):
            events.append(["base", hidden is None])
            return hidden

    def tuner(cfg, first, *, vision_source):
        events.append(["tuner", first, vision_source])
        return NS()

    stub("deepinfer.shared_memory", SharedTorchMemoryPool=object, get_multi_modal_pool=None)
    stub("deepinfer.worker.cache_engine", GPUCacheInterface=object)
    stub("deepinfer.model_executor.input_metadata", InputMetadataV4VL=object)
    stub("deepinfer.model_executor.model_output", CausalLMForwardOutput=object)
    stub("deepinfer.model_executor.parallel_utils.parallel_state", PG=NS())
    stub(PKG+".deepseek", DeepseekForCausalLM=Base)
    stub(PKG+".v4_modules.containers", HFModelParameters=object)
    stub(PKG+".vision_encoder.vl_aligner", VisionLanguageInstructTuner=tuner)
    with patch.object(torch.cuda, "Event", return_value=NS()):
        cls = ModelRegistry.load_model_cls("DeepseekV41ForCausalLM")
    module = importlib.import_module(PKG+".deepseek_vl")
    require(cls is module.DeepseekVLForCausalLM and Path(module.__file__).resolve() == root/MODEL, module)
    return module, cls


def prefixes(m, cls, rows):
    text, image = m.TextLengthInput, m.ImageInput
    for name, segments, spans, budgets in (
        ("mixed", [text(2), image(1, 1), text(0), text(3), image(2, 3), text(1)], [(2, 5), (10, 6)], range(-1, 20)),
        ("stop", [text(0), object(), image(1, 1)], [], [-1, 0, 30]),
        ("unknown", [object()], [], [1]),
        ("absent", [image(2, 2)], [], [0]),
        ("empty", [], [], [0]),
        ("wide", [text(2**65), text(4)], [], [2**65-1, 2**65, 2**65+4]),
        ("signed", [text(-1), text(2), text(0)], [], [-1, 0, 1]),
        ("fraction", [text(1), text(1.5), text(2)], [], [1.0, 2.5, 5]),
    ):
        segment = m.SegmentInput(dict(image_spans=spans), segments)
        for budget in budgets:
            def cut():
                split = cls._split_cached_prefix(segment, budget)
                if split is None:
                    return None
                out, n, count = split
                tail = out.segments[1:]
                require(out.meta is segment.meta and type(out.segments[0]) is text, "prefix ownership")
                require(all(a is b for a, b in zip(tail, segments[len(segments)-len(tail):])), "copied tail")
                return [n, type(n).__name__, count, out.segments[0].length, len(tail)]
            rows[f"prefix.{name}.{budget}"] = result(cut)
    require(rows["prefix.mixed.6"][1][2] == 0 and rows["prefix.mixed.7"][1][2] == 1, "partial image")


def loaders(m, cls, rows):
    from deepinfer.ve.processor.image_processor import ResizedImage
    def pixels(i):
        return ResizedImage(torch.full((1, i+1, 3), i+1, dtype=torch.uint8))
    for cores, threads, count, failure in ((1, 1, 0, -1), (1, 1, 1, -1), (2, 1, 1, 0),
                                          (8, 2, 3, -1), (5, 2, 4, -1), (1, 8, 2, -1),
                                          (0, 0, 2, -1), (4, 1, 3, 1)):
        workers = []
        def pool(*, max_workers):
            workers.append(max_workers)
            return ThreadPoolExecutor(max_workers=max_workers)
        def decode(i):
            if i == failure:
                raise ValueError("broken RGB")
            return pixels(i)
        items = [m.ImageTensorLoader(lambda i=i: decode(i)) for i in range(count)]
        items.insert(1, pixels(0))
        with patch.object(m, "ThreadPoolExecutor", pool), patch.object(os, "sched_getaffinity", return_value=set(range(cores))), \
                patch.object(torch, "get_num_threads", return_value=threads):
            out = result(lambda: {k: tensor(v) for k, v in cls._load_image_raw_bytes(items).items()})
        state = [type(x).__name__ for x in items]
        rows[f"raw.{cores}.{threads}.{count}.{failure}"] = [out, workers, state]
        require(out[0] == ("ok" if failure == -1 else "ValueError"), out)
    rows["raw.empty"] = cls._load_image_raw_bytes([])


def mapping(m, cls, rows):
    passthrough = {"_num_cached_images": 1}
    rows["map.pass"] = [cls.multi_modal_mapper(None, passthrough) is passthrough, list(passthrough)]
    for name, cached, budget in (("full", 0, 0), ("first", 1, 3), ("all", 2, 7),
                                 ("partial", 1, 2), ("mismatch", 1, 7), ("empty", 0, 0),
                                 ("convert", 1, 3), ("broken", 1, 3), ("wrong", 0, 0)):
        trace = []
        class Input(dict):
            def pop(self, key, default):
                trace.append(key)
                return super().pop(key, default)

        class Child(cls):
            @staticmethod
            def _load_image_raw_bytes(items):
                trace.append(["raw", len(items)])
                if name == "broken":
                    raise ValueError("bad loader")
                sizes = torch.tensor([[70000, 80000]]*len(items), dtype=torch.int32).reshape(-1, 2)
                raw = dict(images_input_size=sizes, images_raw=None)
                if name == "wrong":
                    raw["extra"] = None
                return raw

        def convert(x):
            if name == "convert":
                raise ValueError("bad conversion")
            n = sum(isinstance(s, m.ImageInput) for s in x.segments) if name != "empty" else 0
            trace.append(["convert", n, x is orig])
            kw = {"images_spatial_crop": torch.ones(n, 2, dtype=torch.int32)} if n else {}
            return dict(images=list(range(n)), mm_token_type=torch.arange(7), **kw)

        orig = m.SegmentInput({"image_spans": [(0, 3), (3, 4)]}, [m.ImageInput(2, 2), m.ImageInput(1, 3)])
        data = Input(segment_input=orig, _num_cached_images=cached, _num_cached_tokens=budget)
        def call():
            out = Child.multi_modal_mapper(NS(convert_segments_to_tensor_dict=convert), data)
            return [[k, tensor(v)] for k, v in out.items()]
        out = result(call)
        rows["map."+name] = [out, trace, list(data)]
        require(list(data) == ["segment_input"], data)
        if name == "first":
            offsets = dict(out[1])["cu_raw_bytes"]
            require(offsets == ["torch.int64", [3], [0, 0, 16800000000]], offsets)


def config(m, cls, rows, events):
    class Child(cls):
        pass

    for name, mean, std, dtype in (
        ("std_zero", [.5]*3, [0]*3, torch.bfloat16), ("std_mixed", [.5]*3, [1, 2, 1], torch.bfloat16),
        ("mean_mixed", [0, .5, .5], [1]*3, torch.bfloat16), ("short", [.5], [1], torch.bfloat16),
        ("wrong_dtype", [.5]*3, [1]*3, torch.float16), ("bad_std", [.5]*3, ["?"]*3, torch.bfloat16),
        *((str(x), [x]*3, [.59]*3, torch.bfloat16) for x in (-1., 0., .47, .5, 1., 2., 1e40, float("inf"))),
    ):
        proc = NS(image_transform=NS(mean=mean, std=std), dtype=dtype)
        cfg = NS(gpt=NS())
        events.clear()
        with patch.object(m, "load_processor_config", lambda path: {"path": path}), \
                patch.object(m, "build_mm_processor", lambda conf: NS(image_processor=proc)):
            out = result(lambda: Child.load_model("local", cfg, name == "0.5") is cfg.gpt)
        rows["cfg."+name] = [out, repr(vars(cfg.gpt)), list(events)]
    require("127.0" in rows["cfg.0.5"][1], "rounding")
    gpt = NS(module=NS(module=["embedding"]), vision_pipeline=NS(aligner="source"))
    for part in ("missing", "both"):
        events.clear()
        vision = NS(vision=NS(params=object()))
        if part == "both":
            vision.aligner = NS(params=object())
        cfg = NS(gpt=NS(), vl_aligner=vision)
        out = result(lambda: type(Child.from_model_cfg(gpt, cfg)).__name__)
        rows["cfg.factory."+part] = [out, list(vars(cfg.gpt)), cfg.gpt.vision is vision.vision.params, list(events)]


def execution(m, cls, rows, events):
    obj = cls(NS(module=NS(module=["embed"]), vision_pipeline=NS(aligner="encoder")), NS(vocab_size=13))
    ids = torch.arange(11, 20)
    rows["embed.bounds"] = tensor(obj._special_image_token_mask(ids))
    for width in (None, 1, len(ids)):
        md = NS(input_ids=ids, mm_token_type=None if width is None else torch.zeros(width), images_seq_mask=None)
        out = result(lambda: obj._prepare_vl_metadata(md) is ids)
        rows[f"embed.shape.{width}"] = [out, tensor(md.images_seq_mask)]

    for prompt in (False, True):
        for cp in (1, 2):
            for raw in (False, True):
                for preset in (False, True):
                    for supplied in (False, True):
                        events.clear()
                        mask = torch.zeros_like(ids, dtype=torch.bool) if preset else None
                        md = NS(input_ids=ids, mm_token_type=None, images_seq_mask=mask, is_prompt=prompt,
                                images_raw="raw" if raw else None, mirror_cp_index="before")
                        for key in ("cu_raw_bytes", "image_raw_sizes", "images_valid_spatial_crop", "images_spatial_crop",
                                    "images_global_attn_pos_id", "cu_seqlens_vit", "max_seqlen_vit", "num_downsampled_patch",
                                    "total_image_patches", "vit_attn_cu_seqlens", "image_downsample_metadata"):
                            setattr(md, key, key)
                        def embed(kv, meta):
                            events.append(["embed", kv, tensor(meta.images_seq_mask), meta.images_seq_mask is mask])
                            meta.mirror_cp_index = "after"
                            meta.input_ids = ids + 20
                            meta.images_seq_mask = None
                            return "embedded"
                        def tune(**kwargs):
                            events.append(["vision", list(kwargs.items())])
                            return "fused"
                        def group():
                            events.append("group")
                            return NS(size=lambda: cp)
                        obj.model.embed_input_ids = embed
                        obj.vision_language_tuner = tune
                        m.PG.context_parallel_group = group
                        out = obj(5, md, "provided" if supplied else None)
                        key = f"forward.{prompt}.{cp}.{raw}.{preset}.{supplied}"
                        rows[key] = [out, list(events), tensor(md.images_seq_mask)]
                        if prompt and not supplied:
                            require(out == ("fused" if raw else "embedded"), key)
                            require(torch.equal(md.images_seq_mask, (ids >= 13) & (ids < 18)), key)
                            if raw:
                                require(dict(events[2][1])["mirror_cp_index"] == ("after" if cp > 1 else None), key)
                        else:
                            require(events == [["base", not supplied]], key)


def collect(root, furnace):
    starts, calls, rows, events = set(), Counter(), {}, []
    def audit(event, args):
        if event == "subprocess.Popen" and Path(args[0]).resolve() == furnace:
            starts.add(Path(args[1][1]).resolve().relative_to(root).as_posix())
    sys.addaudithook(audit)
    m, cls = load(root, events)
    if hasattr(m, "_dao_invoke"):
        invoke = m._dao_invoke
        def trace(name, **refs):
            calls[name] += 1
            return invoke(name, **refs)
        m._dao_invoke = trace
    prefixes(m, cls, rows)
    loaders(m, cls, rows)
    mapping(m, cls, rows)
    config(m, cls, rows, events)
    execution(m, cls, rows, events)
    return dict(rows=rows, starts=sorted(starts), calls=dict(calls))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--original", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--furnace", type=Path, default=os.environ.get("DEEPINFER_DAO_FURNACE"))
    args = parser.parse_args()
    root, furnace = args.project.resolve(), args.furnace.resolve()
    if not args.original:
        args.report.write_text(json.dumps(collect(root, furnace)))
        return
    original = args.original.resolve()
    require(digest(original / MODEL) == SOURCE, "VL reference changed")
    methods = signature(original / MODEL)
    require(len(methods) == 11 and signature(root / MODEL) == methods, "VL API changed")
    with tempfile.TemporaryDirectory() as work:
        def observe(project, name):
            path = Path(work)/name
            subprocess.run([sys.executable, "-I", "-B", *([] if __debug__ else ["-O"]), str(Path(__file__).resolve()),
                            "--project", project, "--furnace", furnace, "--report", path], cwd=work, check=True,
                           env=dict(os.environ, DEEPINFER_DAO_FURNACE=str(furnace)), timeout=180)
            return json.loads(path.read_bytes())
        ref, actual = observe(original, "reference"), observe(root, "candidate")
    require(not ref["starts"] and not ref["calls"], ref["starts"])
    require(DRIVER.as_posix() in actual["starts"] and methods.keys() == actual["calls"].keys(), actual["calls"])
    require(ref["rows"].keys() == actual["rows"].keys(), "lost case")
    for k, v in ref["rows"].items():
        require(v == actual["rows"][k], (k, v, actual["rows"][k]))
    report = dict(verification_ok=True, direct_project_import=True, optimized=not __debug__, project_root=str(root),
                  source_sha256=SOURCE, product_sha256={str(p): digest(root / p) for p in (MODEL, DRIVER)},
                  furnace_sha256=digest(furnace), drivers=actual["starts"], calls=actual["calls"],
                  cases=Counter(k.partition(".")[0] for k in ref["rows"]),
                  observations_sha256=sha256(json.dumps(ref["rows"], sort_keys=True).encode()).hexdigest())
    print(report)
    args.report.write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
