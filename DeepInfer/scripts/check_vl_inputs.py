"""Compare the VL prefill host path with the sealed implementation, in separate processes."""
import argparse
import ast
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
from typing import Any
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_layer_utils import digest, require, stub

STEM = "deepinfer/ve/prepare_tensor_input_vl"
MODEL = "deepinfer/model_executor/model_metadata_utils"
REFERENCE = {
    STEM + ".py": "882a826fb8031d381718d25d11d41e5f97106629796fd066f67e56557c4c457c",
    MODEL + ".py": "63c501d251cce7843a386dcfd5543add82ee60cf112ab95782a4a63d278afa8c",
    "deepinfer/ve/schema.py": "59670362048fc58cf358593d588bd6290bcb83a15637bf816c74461975e7fb1d",
    "deepinfer/utils.py": "1c05bad0b3ad933fceff19dae8e0aaef2d484a39901be73e1bb0ff0d008fb04a",
}


def load_cpu(root, trace):
    if not hasattr(os, "sched_getaffinity"):
        os.sched_getaffinity = lambda pid: {0}
    os.environ["DEEPINFER_ACCELERATOR"] = "nvidia"
    sys.path.insert(0, str(root))
    import torch
    import deepinfer
    deepinfer.PLATFORM = NS(is_npu=False)

    # Keep the real schema and ownership rules. Record CUDA events on the CPU.
    event = NS(record=lambda: trace.append("record"), synchronize=lambda: trace.append("sync"))
    pool = NS(free=lambda handle: trace.append(["free", handle]))
    stub("deepinfer.shared_memory", SharedTorchMemoryPool=object, get_multi_modal_pool=lambda: pool)
    with patch.object(torch.cuda, "Event", return_value=event):
        from deepinfer.ve import schema

    # Only replace pinned-memory DMA. Execute the actual grouping and key checks.
    path = root / "deepinfer/utils.py"
    tree = ast.parse(path.read_bytes())
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "batch_tensor_dict_list"]

    def concat(items):
        value = torch.cat(items, dim=0)
        return value if value.numel() else None

    namespace = dict(Any=Any, torch=torch, defaultdict=defaultdict, try_concat=concat)
    exec(compile(tree, str(path), "exec"), namespace)

    def batch(items):
        trace.append(["batch", [list(x) for x in items]])
        return namespace["batch_tensor_dict_list"](items)

    def downsample(crops, ratio, device):
        trace.append(["downsample", crops, ratio, str(device)])
        return crops

    def positions(crops, offsets, n):
        trace.append(["positions", None if crops is None else crops.tolist(), offsets.tolist(), n])
        return n

    stub("deepinfer.timer", cpu_timer=NS(record=lambda name: lambda fn: fn))
    stub("deepinfer.utils", batch_tensor_dict_list=batch)
    stub("deepinfer.model_executor.layers.tilelang_ops.image_embed_ops", prepare_image_attn_pos_id=positions)
    stub("deepinfer.model_executor.models.vision_encoder.downsample", prepare_downsample_metadata=downsample)
    from deepinfer.ve import prepare_tensor_input_vl as vl
    require(Path(vl.__file__).resolve() == root / (STEM + ".py"), vl.__file__)

    stub("deepinfer._C.engine", YocoPrefillTruncationMode=NS(OFF=1, MASK=2, COMPACT=3), PrepareArgs=NS,
         prepare_decode_v4=None, prepare_prompt_v4=None)
    stub("deepinfer.model_executor.input_metadata", InputMetadata=object, InputMetadataV4=object, InputMetadataV4VL=object)
    stub("deepinfer.model_executor.input_metadata.prepare_tensor_input_zos", prepare_decode_v4_zos=None)
    stub("deepinfer.model_executor.models.v4_modules.engram", CompressedTokenizer=NS(compressed_pad_token=-7, IMAGE_SENTINEL=-8))
    stub("deepinfer.model_executor.parallel_utils.parallel_state", PG=NS(context_parallel_group=lambda: NS(size=lambda: 1)))
    stub("deepinfer.worker.zos_status", MetadataZOS=object)
    from deepinfer.model_executor import model_metadata_utils as caller
    require(Path(caller.__file__).resolve() == root / (MODEL + ".py"), caller.__file__)
    require(caller.prepare_input_metadata_vl is vl.prepare_input_metadata_vl, "VL caller was replaced")
    caller.envs = NS(DEEPINFER_FORCE_LOAD_BALANCE=False, DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE="off",
                     DEEPINFER_YOCO_PREFILL_KEEP_TOKENS=3, DEEPINFER_MAX_BACKTRACKING_TOKENS=2)
    model = object.__new__(caller.ModelMetadata)
    model.engram_cfg = None
    model.dense_compress_ratios, model.sparse_compress_ratios = [], []
    model.aligner_downsample_ratio = 2
    model.is_vl = True
    model.prepare_prompt = lambda args: dict(source="prompt")
    model.prepare_decode = lambda args: dict(source="decode")
    return vl, model, schema


def observe(root, furnace):
    import torch

    starts, trace, rows = set(), [], {}
    def audit(event, args):
        if event == "subprocess.Popen" and Path(args[0]).resolve() == furnace:
            starts.add(Path(args[1][1]).resolve().relative_to(root).as_posix())
    sys.addaudithook(audit)
    vl, model, schema = load_cpu(root, trace)
    calls = Counter()
    if hasattr(vl, "_dao_invoke"):
        invoke = vl._dao_invoke
        def count(name, **state):
            calls[name] += 1
            return invoke(name, **state)
        vl._dao_invoke = count

    def freeze(x):
        if isinstance(x, torch.Tensor):
            return [str(x.dtype), list(x.shape), x.tolist()]
        if isinstance(x, dict):
            return {k: freeze(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [freeze(v) for v in x]
        return x

    def check(label, action, state=None, error=None):
        trace.clear()
        try:
            value = action()
        except Exception as exc:
            require(isinstance(exc, error or ()), (label, exc))
            value = [type(exc).__name__, str(exc)]
        else:
            require(error is None, label)
        rows[label] = freeze([value, state, trace])
        return value

    class Changing:
        k = 7
        seqlen_q = 4
        @property
        def seqlen_k(self):
            self.k += 1
            return self.k

    require(check("bounds.read_twice", lambda: vl._chunk_bounds(Changing())) == (4, 9), "seqlen_k")
    check("bounds.large", lambda: vl._chunk_bounds(NS(seqlen_k=2**72, seqlen_q=123)))
    check("bounds.negative", lambda: vl._chunk_bounds(NS(seqlen_k=2, seqlen_q=7)))
    for i, x in enumerate((None, [0, 1, 2, 3], torch.arange(5))):
        check(f"slice.{i}", lambda: vl._slice_or_none(x, -3, torch.tensor(4)))
    original = dict(keep=1, images_raw=42)
    require(check("drop.same", lambda: vl._drop_image_metadata(original)) is original, "drop identity")

    def data(cached=False):
        return dict(mm_token_type=torch.arange(12, dtype=torch.int32), images_seq_mask=torch.arange(12) > 1,
                    image_starts=torch.tensor([1, 6, 9]), image_lens=torch.tensor([3, 3, 2]),
                    images_input_size=torch.tensor([[0, 0] if cached else [1, 2], [2, 2], [1, 1]]),
                    images_spatial_crop=torch.tensor([[0, 0] if cached else [3, 2], [2, 5], [1, 1]], dtype=torch.int32),
                    cu_raw_bytes=torch.tensor([0, 0, 12, 15] if cached else [0, 6, 18, 21]),
                    images_raw=torch.arange(15 if cached else 21, dtype=torch.uint8))

    for a in range(13):
        for b in range(a, 13):
            item = data()
            result = check(f"chunk.{a}.{b}", lambda: vl._chunk_mm_metadata(item, a, b))
            require(result is not item and (result["cu_raw_bytes"] is None or
                    result["cu_raw_bytes"] is item["cu_raw_bytes"]), (a, b))
            hit = [i for i, (x, y) in enumerate(((1, 4), (6, 9), (9, 11))) if max(x, a) < min(y, b)]
            if hit:
                lo, hi = (0, 6, 18)[hit[0]], (6, 18, 21)[hit[-1]]
                require(result["images_raw"].tolist() == list(range(lo, hi)), (a, b))
                item["images_raw"][lo] = 87
                require(result["images_raw"][0].item() == 87, "lost view")
            else:
                require(all(result[k] is None for k in schema.MM_IMAGE_KEYS), (a, b))
            require(item["images_raw"] is not None, "mutated input")
    for key in ("image_starts", "images_input_size", "cu_raw_bytes", "images_raw", "images_spatial_crop"):
        item = data()
        item[key] = None
        check("absent." + key, lambda: vl._chunk_mm_metadata(item, 1, 10), item)
    item = data()
    check("reverse.span", lambda: vl._chunk_mm_metadata(item, 9, 4))
    for key in ("image_lens", "images_raw", "mm_token_type", "cu_raw_bytes"):
        item = data()
        item.pop(key)
        check("missing." + key, lambda: vl._chunk_mm_metadata(item, 0, 12), item, KeyError)

    for i, size in enumerate((None, torch.empty(0, 2), torch.tensor([[65536, 65536], [1, 9]]),
                              torch.tensor([[2**32+7, 1]]), torch.tensor([4, 5]), torch.tensor([[1]]))):
        m = dict(images_raw=torch.tensor([1]), images_input_size=size, extra="keep")
        check(f"raw.{i}", lambda: vl._prepare_raw_image_transform_inputs(m, 41), m, IndexError if i >= 4 else None)
        if i == 2:
            require(m["cu_raw_bytes"].tolist() == [0, 12884901888, 12884901915], "RGB overflow")
    m = dict(images_raw=None, images_input_size=object())
    check("raw.short", lambda: vl._prepare_raw_image_transform_inputs(m, 17), m)

    def row(item, a=0, b=12, prompt=True):
        return NS(multi_modal_data=item, seqlen_k=b, seqlen_q=b-a, is_prompt=prompt)

    for npu in (False, True):
        vl.PLATFORM.is_npu = npu
        for label, batch in {
            "empty": [], "profile": [row(None)], "text": [row(data(), 4, 6)], "cached": [row(data(True), 0, 4)],
            "one": [row(data(), 6, 9)], "all": [row(data(True))], "mixed": [row(None), row(data(True)), row(data(), 2, 7)]
        }.items():
            value = check(f"batch.{npu}.{label}", lambda: vl.prepare_input_metadata_vl(batch, 2))
            if label == "mixed":
                require(value["cu_seqlens_vit"].tolist() == [0, 10, 11, 17, 27], label)
                require(value["cu_raw_bytes"].tolist() == [0, 12, 15, 21, 33], label)
                require(value["num_downsampled_patch"] == 9, label)
            if label == "one" and npu:
                require(value["vit_attn_cu_seqlens"] == [10, 10], label)
    for ratio in (-1, 0, 1, 3, 2**65, 1.5):
        check(f"ratio.{ratio}", lambda: vl.prepare_input_metadata_vl([row(data())], ratio),
              error=ZeroDivisionError if ratio == 0 else None)

    for i, crop in enumerate(([[0, 2], [0, 0], [3, 1]], [[-1, 2], [2, 3], [1, 1]],
                              [[65536, 65536], [1, 2], [3, 1]], [[2, 3, 4]], [[2]], [[1, 2], [2, 1]])):
        item = data()
        item["images_spatial_crop"] = torch.tensor(crop)
        if i == 5:
            item["images_input_size"] = torch.tensor([[1, 1]])
        expected = [None, None, OverflowError, ValueError, ValueError, IndexError][i]
        check(f"crop.{i}", lambda: vl.prepare_input_metadata_vl([row(item)], 2), item, expected)
    item = data()
    item["images_raw"] = torch.arange(42, dtype=torch.uint8)[::2]
    view = check("stride.rgb", lambda: vl._chunk_mm_metadata(item, 6, 11))
    view["images_raw"][1] = 41
    require(item["images_raw"][7].item() == 41, "non-contiguous slice copied")
    for i, sizes in enumerate((torch.tensor([[2.3, 3.1]]), torch.tensor([[2, 3], [4, 5]]).T)):
        item = dict(images_raw=torch.tensor([3]), images_input_size=sizes)
        check(f"cast.{i}", lambda: vl._prepare_raw_image_transform_inputs(item, 99), item)

    def held():
        return dict(data(), handle={"image": (19, (21,), "uint8")})

    for label, prompt, end in (("partial", True, 9), ("final", True, 12), ("decode", False, 12)):
        item = held()
        batch = [row(item, 1, end, prompt)]
        def run():
            result = model.prepare_inputmetadata_dict(16, batch, {}, 4, 32, 8)
            schema.free_deferred_pool_handles()
            return result
        result = check("caller." + label, run, item)
        require(("handle" not in item) == (label == "final"), label)
        require(("cu_seqlens_vit" in result) == prompt, label)
        if label == "final":
            require(trace[0][0] == "batch" and trace[1] == "record" and trace[-2:] == ["sync", ["free", 19]], trace)

    def fail(*args):
        raise RuntimeError("injected")

    for name in ("batch_tensor_dict_list", "prepare_downsample_metadata", "prepare_image_attn_pos_id"):
        item = held()
        with patch.object(vl, name, fail):
            check("failure." + name, lambda: vl.prepare_input_metadata_vl([row(item)], 2), item, RuntimeError)
        require(("handle" in item) == (name == "batch_tensor_dict_list"), name)
        schema.free_deferred_pool_handles()
    return dict(rows=rows, starts=sorted(starts), calls=calls)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project", type=Path, required=True)
    p.add_argument("--original", type=Path)
    p.add_argument("--furnace", type=Path, default=os.environ.get("DEEPINFER_DAO_FURNACE"))
    p.add_argument("--report", type=Path, required=True)
    opts = p.parse_args()
    root, furnace = opts.project.resolve(), opts.furnace.resolve()
    if opts.original is None:
        opts.report.write_text(json.dumps(observe(root, furnace)))
        return
    source = opts.original.resolve()
    for rel, expected in REFERENCE.items():
        require(digest(source / rel) == expected, rel)
        if rel not in (STEM + ".py", MODEL + ".py"):
            require(digest(root / rel) == expected, rel)
    with tempfile.TemporaryDirectory() as tmp:
        def collect(path, name):
            report = Path(tmp) / name
            subprocess.run([sys.executable, "-I", "-B", *([] if __debug__ else ["-O"]), str(Path(__file__).resolve()),
                            "--project", str(path), "--furnace", str(furnace), "--report", str(report)],
                           check=True, timeout=240, cwd=tmp, env=dict(os.environ, DEEPINFER_DAO_FURNACE=str(furnace)))
            return json.loads(report.read_bytes())
        expected = collect(source, "baseline")
        actual = collect(root, "candidate")
    require(not expected["starts"] and actual["starts"] == [MODEL + ".dao", STEM + ".dao"], actual["starts"])
    require(len(actual["calls"]) == 6, actual["calls"])
    require(expected["rows"].keys() == actual["rows"].keys(), "unmatched cases")
    for label, row in expected["rows"].items():
        require(row == actual["rows"][label], (label, row, actual["rows"][label]))
    result = dict(verification_ok=True, direct_project_import=True, project_root=str(root), optimized=not __debug__,
                  source_sha256=REFERENCE, furnace_sha256=digest(furnace), drivers=actual["starts"], calls=actual["calls"],
                  cases=Counter(name.split(".")[0] for name in actual["rows"]),
                  observations_sha256=sha256(json.dumps(actual["rows"], sort_keys=True).encode()).hexdigest(),
                  product_sha256={STEM + ext: digest(root / (STEM + ext)) for ext in (".py", ".dao")})
    opts.report.write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
