"""Frozen Python vs Dao at the CPU vision boundary. No device kernel is loaded."""
import argparse
import ast
from collections import Counter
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
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_layer_utils import digest, require, stub
from check_vl_inputs import load_cpu

BASE = "deepinfer/model_executor/models/vision_encoder/"
PKG = BASE.rstrip("/").replace("/", ".")
OPS = "deepinfer/model_executor/layers/tilelang_ops/image_embed_ops.py"
SOURCE = {
    BASE + "downsample.py": "cf5b07f46f879d6157176c65fbcda7d2319587c588a563472a2924944ae24793",
    BASE + "mlp_projector.py": "64c82ef3890bd160560a50ff5a9cfa7edb1f385e4f815d519bd5c19b3192b722",
    BASE + "vl_aligner.py": "778c9185f69290e12a4a7f4b5d740fa9c90aca1495d31f6a8653b2fae3782c28",
    BASE + "vit.py": "d84b135d8bfebed2df0168c460432bfefff7024512f0851c6c236b17ad84fdb9",
    OPS: "ad17a811199f057bf6d630593427cf7db15d4ae831b42387038e450b2e669a5d",
    "deepinfer/model_executor/utils.py": "c6b358a125f33c690173da89d09a8220ad2651c56ee25a0a66a88713418a053c",
}
PARTS = ("downsample", "mlp_projector")
MODES = ("downsample_mlp_gelu", "identity", "pooling_mlp_gelu", "pooling_swiglu", "mlp_gelu_pooling")


def functions(path, names, **scope):
    tree = ast.parse(path.read_bytes())
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    require(len(tree.body) == len(names), names)
    exec(compile(tree, str(path), "exec"), dict(scope, torch=torch, F=F), result := {})
    return NS(**result)


def snap(tensor):
    data = tensor.detach().contiguous().view(torch.uint8).numpy().tobytes()
    return [str(tensor.dtype), list(tensor.shape), list(tensor.stride()), sha256(data).hexdigest()]


class CPU:
    """Emulate only the kernel boundary using the supplied views, including their offsets."""
    def __init__(self):
        self.events = []

    def batch_downsample_tl(self, ratio, dim, pool, dtype):
        self.events.append(["build", ratio, dim, pool, str(dtype)])

        def run(x, ids, crops, down, up, concat, mean):
            self.events.append(["launch", ids.tolist(), crops.tolist(), down.tolist(), up.tolist()])
            require((concat is None) == pool and (mean is None) != pool, "output slot")
            target = mean if pool else concat
            require(len(ids) == len(target) and x.dtype == dtype, "kernel shape")
            for i, image in enumerate(ids.tolist()):
                w, h = crops[image].tolist()
                row, col = divmod(i-int(down[image]), (w+ratio-1)//ratio)
                grid = x[int(up[image]):int(up[image+1])].view(h, w, dim)
                block = grid[row*ratio:(row+1)*ratio, col*ratio:(col+1)*ratio]
                a, b = block.shape[:2]
                if pool:
                    mean[i].copy_(block.float().sum((0, 1)) * (1.0/(a*b)))
                else:
                    concat[i].zero_()
                    concat[i, :, :a, :b].copy_(block.permute(2, 0, 1))
        return run


def load(root, cpu):
    vl, model, _ = load_cpu(root, cpu.events)
    del sys.modules[PKG + ".downsample"]
    down = importlib.import_module(PKG + ".downsample")
    vl.prepare_downsample_metadata = down.prepare_downsample_metadata
    ref = functions(root / OPS, ["batch_downsample", "batch_downsample_ref", "rgb_pad_to_patches_ref",
                                 "replace_input_embeds_ref", "prepare_image_attn_pos_id_ref"], ops=cpu)
    stub("deepinfer.model_executor.layers.tilelang_ops", ops=cpu)
    stub("deepinfer.model_executor.layers.tilelang_ops.image_embed_ops", batch_downsample=ref.batch_downsample,
         replace_input_embeds=ref.replace_input_embeds_ref, rgb_pad_to_patches=ref.rgb_pad_to_patches_ref)
    vl.prepare_image_attn_pos_id = ref.prepare_image_attn_pos_id_ref
    linear = functions(root / BASE / "vit.py", ["_linear"], is_sm_major_10=lambda: False, accelerator_kind=lambda: "cpu")
    stub(PKG + ".vit", _linear=linear._linear)
    align = importlib.import_module(PKG + ".vl_aligner")
    proj = importlib.import_module(PKG + ".mlp_projector")
    require(align.downsample_with_metadata is down.downsample_with_metadata, "wrong consumer")
    for m in (down, proj, align):
        require(Path(m.__file__).resolve() == root / BASE / (m.__name__.split(".")[-1]+".py"), m.__file__)
    return NS(vl=vl, model=model, cpu=cpu, down=down, ref=ref, align=align, proj=proj)


def caught(action, errors):
    try:
        action()
    except errors as exc:
        return [type(exc).__name__, str(exc)]
    raise AssertionError("expected error")


def check_down(api, rows):
    fn = api.down.prepare_downsample_metadata
    run = api.down.downsample_with_metadata
    events = api.cpu.events
    layouts = [[], [(0, 0)], [(1, 1)], [(3, 5), (0, 0), (2, 4)], [(0, 0), (7, 2), (5, 3), (1, 1)],
               [(4, 4), (3, 0), (0, 2), (2, 1)]]
    for index, layout in enumerate(layouts):
        for r in (1, 2, 3, 8):
            label = f"{index}.{r}"
            packed = fn(layout, r, torch.device("cpu"))
            inp, out, ids = [0], [0], []
            for i, (w, h) in enumerate(layout):
                inp.append(inp[-1]+w*h)
                ids.extend(i for y in range(0, h, r) for x in range(0, w, r))
                out.append(len(ids))
            require(packed.dtype == torch.int64 and packed.tolist() == inp+out+ids, label)
            rows["metadata."+label] = packed.tolist()
            crops = torch.tensor(layout, dtype=torch.int64).reshape(1, -1, 2)
            for mode in MODES:
                for dtype in (torch.float32, torch.bfloat16):
                    x = (torch.arange(inp[-1]*6).reshape(-1, 6)[:, ::2] % 23 - 11).to(dtype)
                    events.clear()
                    value = run(x, crops, r, len(ids), packed, mode)
                    if ids:
                        expected = api.ref.batch_downsample_ref(x, crops, r, mode)
                        require(torch.equal(value, expected) and len(events) == 2, (label, mode, dtype))
                    else:
                        require(not events and value.shape == (0, 3*r*r if mode in MODES[:2] else 3), mode)
                    rows[f"kernel.{label}.{mode}.{dtype}"] = [snap(value), list(events)]
    for k, (layout, r, error) in enumerate([
        ([(1, 1)], 0, ZeroDivisionError), ([(2,)], 1, ValueError), ([(2, 3, 4)], 1, ValueError),
        ([(-1, 2)], 1, IndexError), ([(-1, 1)], 1, ValueError), ([(2, 3)], 1.5, TypeError), ([(2, 3)], None, TypeError),
    ]):
        rows[f"error.meta{k}"] = caught(lambda: fn(layout, r, "cpu"), error)
    rows["metadata.wide"] = fn([(65536, 65536)], 65536, "cpu").tolist()
    rows["metadata.negative"] = fn([(2, 2)], -1, "cpu").tolist()
    class Twice:
        def __init__(self):
            self.calls = []
        def __len__(self):
            self.calls.append("length")
            return 1
        def __iter__(self):
            self.calls.append("iterate")
            return iter([(4, 3)] if len(self.calls) == 1 else [(1, 1)])
    layout = Twice()
    val = fn(layout, 2, "cpu").tolist()
    require(val == [0, 12, 0, 1, 0], val)
    rows["metadata.twice"] = [val, layout.calls]
    x = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    crops = torch.tensor([[2, 2]])
    packed = fn([(2, 2)], 2, "cpu")
    for i, (args, error) in enumerate([
        ((None, None, None, None, None, "bad"), ValueError),
        ((x, None, 2, -1, None, "identity"), RuntimeError),
        ((x, torch.tensor([1]), 2, 1, packed, "identity"), RuntimeError),
        ((x, crops, 2, 1, None, "pooling_swiglu"), TypeError),
        ((x, crops, 2, 1, packed, []), ValueError),
    ]):
        rows[f"error.run{i}"] = caught(lambda: run(*args), error)
    rows["empty.no_inputs"] = snap(run(x, None, 2, 0, None, "pooling_swiglu"))

    # Exercise both sides through their actual callers. The empty row must retain its image index.
    item = dict(mm_token_type=torch.arange(9, dtype=torch.int32), images_seq_mask=torch.ones(9, dtype=torch.bool),
                image_starts=torch.tensor([0, 3, 5]), image_lens=torch.tensor([3, 2, 4]),
                images_input_size=torch.tensor([[0, 0], [1, 2], [2, 3]]), cu_raw_bytes=torch.tensor([0, 0, 6, 24]),
                images_spatial_crop=torch.tensor([[0, 0], [1, 2], [2, 3]]), images_raw=torch.arange(24, dtype=torch.uint8))
    meta = api.model.prepare_inputmetadata_dict(16, [NS(is_prompt=True, seqlen_q=9, seqlen_k=9, multi_modal_data=item)], {}, 4, 32, 8)
    packed = meta["image_downsample_metadata"]
    require(packed.tolist() == [0, 0, 2, 8, 0, 0, 1, 3, 1, 2, 2], packed)
    x = torch.arange(24, dtype=torch.float32).reshape(-1, 3)
    for mode in MODES:
        owner = NS(visual_encoder=lambda images, *a, **kw: images,
                   aligner=NS(cfg=NS(downsample_ratio=2, projector_type=mode), layers=lambda value: value+1))
        args = (owner, x, meta["images_spatial_crop"], meta["images_global_attn_pos_id"], meta["cu_seqlens_vit"],
                meta["max_seqlen_vit"], meta["num_downsampled_patch"])
        encode = api.align.VisionLanguageInstructTuner._encode_images
        value = encode(*args, downsample_metadata=packed)
        fallback = encode(*args)
        require(torch.equal(value, fallback), mode)
        rows["caller."+mode] = snap(value)


def check_projector(api, rows):
    def config(**kw):
        return NS(**(dict(projector_type=MODES[0], input_dim=3, downsample_ratio=2, hidden_size=4, depth=3) | kw))

    def run(cfg, dtype, count):
        torch.manual_seed(314)
        owner = api.proj.MlpProjector(cfg).to(dtype)
        require(owner.cfg is cfg, "copied config")
        layers = owner.layers
        names = [type(m).__name__ for m in layers]
        require(names == ["_ProjectorLinear"] + ["GELU", "_ProjectorLinear"]*max(1, cfg.depth-1), names)
        width = cfg.input_dim * cfg.downsample_ratio**2
        x = torch.arange(count*width, dtype=dtype).reshape(count, width).div(16).requires_grad_()
        seen = []
        hook = layers[0].register_forward_hook(lambda m, inputs, out: seen.append(list(out.shape)))
        out = layers(x)
        hook.remove()
        manual = x.detach()
        for layer in layers:
            manual = F.linear(manual, layer.weight, layer.bias) if isinstance(layer, torch.nn.Linear) else F.gelu(manual)
        require(torch.equal(out, manual), "forward")
        out.float().square().sum().backward()
        require(seen == [[count, cfg.hidden_size]], seen)
        return [names, snap(out), snap(x.grad), [[k, snap(p), snap(p.grad)] for k,p in owner.named_parameters()]]

    for depth in (-2, 0, 1, 2, 3, 5):
        for ratio in (1, 2, 3):
            for count in (0, 3):
                rows[f"project.{depth}.{ratio}.{count}"] = run(config(depth=depth, downsample_ratio=ratio), torch.float32, count)
    rows["project.double"] = run(config(), torch.float64, 4)
    rows["project.bf16"] = run(config(), torch.bfloat16, 4)
    rows["project.missing"] = caught(lambda: api.proj.MlpProjector(NS()), AttributeError)
    rows["project.range"] = caught(lambda: api.proj.MlpProjector(config(depth=2.5)), TypeError)
    if __debug__:
        rows["project.unsupported"] = caught(lambda: api.proj.MlpProjector(config(projector_type="identity")), AssertionError)
    else:
        rows["project.unsupported"] = run(config(projector_type="identity"), torch.float32, 2)
    cfg = config()
    cfg.depth = 2
    audit = []
    class Live:
        def __getattr__(self, name):
            audit.append(name)
            if name == "downsample_ratio":
                return audit.count(name)+1
            return getattr(cfg, name)
    p = api.proj.MlpProjector(Live())
    require(p.layers[0].in_features == 18, audit)
    rows["project.live"] = [audit, list(p.state_dict())]
    x = torch.arange(12).reshape(4, 3).float()
    owner = NS(visual_encoder=lambda images, *a, **kw: images, aligner=api.proj.MlpProjector(config()))
    meta = api.down.prepare_downsample_metadata([(2, 2)], 2, "cpu")
    out = api.align.VisionLanguageInstructTuner._encode_images(owner, x, torch.tensor([[2, 2]]), None, None,
                                                              4, 1, downsample_metadata=meta)
    expected = owner.aligner.layers(x.T.reshape(1, 12))
    require(torch.equal(out, expected), "input order")
    rows["project.encode"] = snap(out)


def observe(root, furnace):
    starts, rows = set(), {}
    def audit(event, args):
        if event == "subprocess.Popen" and Path(args[0]).resolve() == furnace:
            starts.add(Path(args[1][1]).resolve().relative_to(root).as_posix())
    sys.addaudithook(audit)
    torch.manual_seed(418)
    api = load(root, CPU())
    check_down(api, rows)
    check_projector(api, rows)
    return dict(rows=rows, starts=sorted(starts))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--original", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--furnace", type=Path, default=os.environ.get("DEEPINFER_DAO_FURNACE"))
    args = parser.parse_args()
    root, furnace = args.project.resolve(), args.furnace.resolve()
    if not args.original:
        args.report.write_text(json.dumps(observe(root, furnace)))
        return
    for path, expected in SOURCE.items():
        require(digest(args.original / path) == expected, path)
        if path not in [BASE+n+".py" for n in PARTS]:
            require(digest(root / path) == expected, path)
    with tempfile.TemporaryDirectory() as work:
        def collect(project, name):
            result = Path(work) / name
            subprocess.run([sys.executable, "-I", "-B", *([] if __debug__ else ["-O"]), str(Path(__file__).resolve()),
                            "--project", str(project.resolve()), "--furnace", str(furnace), "--report", str(result)],
                           env=dict(os.environ, DEEPINFER_DAO_FURNACE=str(furnace)), check=True, cwd=work, timeout=240)
            return json.loads(result.read_bytes())
        original = collect(args.original, "baseline")
        actual = collect(root, "candidate")
    expected = sorted([BASE+n+".dao" for n in PARTS]+["deepinfer/ve/prepare_tensor_input_vl.dao",
                                                      "deepinfer/model_executor/model_metadata_utils.dao"])
    require(not original["starts"] and actual["starts"] == expected, actual["starts"])
    require(original["rows"].keys() == actual["rows"].keys(), "lost case")
    for key, value in original["rows"].items():
        require(value == actual["rows"][key], (key, value, actual["rows"][key]))
    report = dict(verification_ok=True, direct_project_import=True, project_root=str(root), optimized=not __debug__,
                  source_sha256=SOURCE, furnace_sha256=digest(furnace), drivers=actual["starts"],
                  cases=Counter(name.split(".")[0] for name in actual["rows"]),
                  observations_sha256=sha256(json.dumps(actual["rows"], sort_keys=True).encode()).hexdigest(),
                  product_sha256={BASE+n+ext: digest(root / (BASE+n+ext)) for n in PARTS for ext in (".py", ".dao")})
    args.report.write_text(json.dumps(report, indent=2)+"\n")
    print(report)


if __name__ == "__main__":
    main()
