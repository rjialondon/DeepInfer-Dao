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

VL_MODEL = "deepinfer/model_executor/models/deepseek_vl"
BASE = "deepinfer/model_executor/models/vision_encoder/"
PKG = BASE.rstrip("/").replace("/", ".")
OPS = "deepinfer/model_executor/layers/tilelang_ops/image_embed_ops.py"
SOURCE = {
    "deepinfer/model_executor/models/deepseek_vl.py": "857a3141d614422753c208fea6797092561d928d399efeadfeb78330f99893c3",
    BASE + "downsample.py": "cf5b07f46f879d6157176c65fbcda7d2319587c588a563472a2924944ae24793",
    BASE + "mlp_projector.py": "64c82ef3890bd160560a50ff5a9cfa7edb1f385e4f815d519bd5c19b3192b722",
    BASE + "vl_aligner.py": "778c9185f69290e12a4a7f4b5d740fa9c90aca1495d31f6a8653b2fae3782c28",
    BASE + "vit.py": "d84b135d8bfebed2df0168c460432bfefff7024512f0851c6c236b17ad84fdb9",
    OPS: "ad17a811199f057bf6d630593427cf7db15d4ae831b42387038e450b2e669a5d",
    "deepinfer/model_executor/utils.py": "c6b358a125f33c690173da89d09a8220ad2651c56ee25a0a66a88713418a053c",
}
PARTS = ("downsample", "mlp_projector", "vl_aligner")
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

    def replace_input_embeds_tl(self, width):
        def run(out, ids, features, image, offset, special, values):
            require(out.shape[1] == width, width)
            for i, t in enumerate(ids.tolist()):
                if t == image:
                    out[i].copy_(features[int(offset[i])-1])
                for j, code in enumerate(special.tolist()):
                    if t == code:
                        out[i].copy_(values[j])
        return run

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
                                 "replace_input_embeds_ref", "prepare_image_attn_pos_id_ref", "replace_input_embeds"],
                    ops=cpu, gather=lambda x, index: x[index.clamp(min=0).long()])
    stub("deepinfer.model_executor.layers.tilelang_ops", ops=cpu)
    stub("deepinfer.model_executor.layers.tilelang_ops.image_embed_ops", batch_downsample=ref.batch_downsample,
         replace_input_embeds=ref.replace_input_embeds, rgb_pad_to_patches=ref.rgb_pad_to_patches_ref)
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


def make_tuner(api, events):
    class Encoder(torch.nn.Module):
        patch_size = 2
        def initialize_runtime(self):
            events.append("initialize")

        def forward(self, images, positions, offsets, maximum, *, vit_attn_cu_seqlens):
            events.append([snap(images), snap(positions), offsets.tolist(), maximum, vit_attn_cu_seqlens])
            # The transformer is a fixture. Keep one RGB feature row per patch.
            return images.float().mean((2, 3))

    torch.manual_seed(7)
    aligner = api.proj.MlpProjector(NS(projector_type=MODES[0], downsample_ratio=2, depth=3, input_dim=3, hidden_size=4))
    src = NS(visual_encoder=Encoder(), aligner=aligner)
    params = torch.nn.Module()
    for name, tag in (("image_start", 3), ("image_end", 4), ("image_newline", 5)):
        param = torch.nn.Parameter(torch.full((4,), float(tag)))
        param.sf = object()
        setattr(params, name, param)
    cfg = dict(image_pixel_mean=0.47, image_pixel_std=0.59, image_pad_color=128)
    embedding = NS(params=params)
    tuner = api.align.VisionLanguageInstructTuner(cfg, embedding, src)
    require(tuner.visual_encoder is src.visual_encoder and tuner.aligner is aligner, "module ownership")
    for name, param in params.named_parameters():
        own = getattr(tuner.params, name)
        require(param is not own and own.data_ptr() == param.data_ptr() and not own.requires_grad and own.sf is param.sf, name)
    require(tuner.special_token_type_ids.tolist() == [5, 3, 4], "special order")
    return tuner, cfg, embedding, src


def check_aligner(api, root, rows):
    from check_processor import VL, methods
    from deepinfer.multimodal_tokens import ImageTokenOffset

    events = []
    tuner, cfg, embedding, src = make_tuner(api, events)
    require(events == ["initialize"], events)
    rows["align.init"] = [list(tuner.state_dict()), snap(tuner.special_embeds), snap(tuner.special_token_type_ids)]
    for key in cfg:
        incomplete = cfg.copy()
        del incomplete[key]
        obj = object.__new__(type(tuner))
        message = caught(lambda: obj.__init__(incomplete, embedding, src), KeyError)
        rows["align.missing."+key] = [message, list(obj._modules), [getattr(obj, k, None) for k in
                                                                 ("pixel_mean", "pixel_std", "pad_color", "patch_size")]]
    # Partial mutation must remain visible, and callbacks may replace the returned tensor.
    target = torch.zeros(3, 4)
    def fail(buf, *a, **kw):
        buf[1, 0] = -99
        raise RuntimeError("partial write")
    with patch.object(api.align, "replace_input_embeds", fail):
        message = caught(lambda: tuner._merge_image_embeds(target, None, None), RuntimeError)
        require(target[1, 0].item() == -99, "rolled back")
        rows["align.partial"] = [message, snap(target)]

    # Real unchanged top-level embedding caller, with a CPU embedding table and CP layout.
    cp = NS(size=lambda: 1)
    cls = methods(root / VL, "DeepseekVLForCausalLM",
                  ["_special_image_token_mask", "_prepare_vl_metadata", "get_input_embeddings"],
                  dict(torch=torch, DeepseekForCausalLM=object, PG=NS(context_parallel_group=lambda: cp),
                       ImageTokenOffset=ImageTokenOffset))
    model = cls()
    model.vision_language_tuner = tuner
    model.cfg = NS(vocab_size=100)
    ids = torch.tensor([1, 3, 2, 5, 4, 1, 3, 2, 5, 4, 1], dtype=torch.int32)
    raw = torch.arange(45, dtype=torch.uint8)
    def inputs():
        return dict(mm_token_type=ids, images_seq_mask=ids >= 2, image_starts=torch.tensor([1, 6]),
                    image_lens=torch.tensor([4, 4]), images_input_size=torch.tensor([[3, 3], [2, 3]]),
                    cu_raw_bytes=torch.tensor([0, 27, 45]), images_spatial_crop=torch.tensor([[2, 2], [1, 2]]),
                    images_raw=raw.clone())
    full = None
    for packed in (True, False):
        for npu in (False, True):
            for name, mapping in (("full", None), ("mirror", [10, 7, 2, -1, 9, 1]), ("repeat", [7, 7, 8, 5, -1])):
                item = inputs()
                api.vl.PLATFORM.is_npu = npu
                batch = [NS(is_prompt=True, seqlen_q=len(ids), seqlen_k=len(ids), multi_modal_data=item)]
                values = api.model.prepare_inputmetadata_dict(16, batch, {}, 4, 32, 8)
                if not packed:
                    values["image_downsample_metadata"] = None
                mirror = None if mapping is None else torch.tensor(mapping, dtype=torch.int32)
                cp.size = lambda: 1 if mapping is None else 2
                metadata = NS(**values, is_prompt=True, mirror_cp_index=mirror, input_ids=ids.long())
                out = torch.full((len(ids) if mapping is None else len(mapping), 4), -1.0)
                model.model = NS(embed_input_ids=lambda cache, meta: out)
                events.clear()
                result = model.get_input_embeddings(None, metadata)
                require(result is out and len(events) == 1, name)
                require(events[0][-1] == ([4, 6] if npu else None), events)
                if full is None:
                    full = out.clone()
                    require(not torch.equal(full[2], full[7]), "two images collapsed")
                    for k in (1, 3, 4, 5):
                        require(torch.all(full[ids == k] == (-1 if k == 1 else k)), k)
                expected = full if mapping is None else torch.stack([full[i] if i >= 0 else torch.full((4,), -1.) for i in mapping])
                require(torch.equal(out, expected), name)
                rows[f"align.{packed}.{npu}.{name}"] = [snap(out), events.copy()]

    # A Python override returning a distinct object must be respected by forward.
    chosen = object()
    with patch.object(tuner, "_merge_image_embeds", return_value=chosen) as merge:
        require(model.get_input_embeddings(None, metadata) is chosen, "ignored callback result")
        require(merge.call_args.args[3] is mirror, "copied row map")
        rows["align.override"] = merge.call_count
    with patch.object(tuner, "_encode_images", side_effect=ValueError("encode")):
        rows["align.encode_error"] = caught(lambda: model.get_input_embeddings(None, metadata), ValueError)
    with patch.object(tuner, "_merge_image_embeds", side_effect=ValueError("merge")):
        rows["align.merge_error"] = caught(lambda: model.get_input_embeddings(None, metadata), ValueError)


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
    check_aligner(api, root, rows)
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
        if path != VL_MODEL+".py" and path not in [BASE+n+".py" for n in PARTS]:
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
    expected = sorted([BASE+n+".dao" for n in PARTS]+[VL_MODEL+".dao", "deepinfer/ve/prepare_tensor_input_vl.dao",
                                                      "deepinfer/model_executor/model_metadata_utils.dao"])
    require(not original["starts"] and actual["starts"] == expected, actual["starts"])
    require(original["rows"].keys() == actual["rows"].keys(), "lost case")
    for key, value in original["rows"].items():
        require(value == actual["rows"][key], (key, value, actual["rows"][key]))
    # Keep exact comparisons. Per-group baseline hashes help compare independent CPU builds.
    groups = {}
    for group in sorted({k.partition(".")[0] for k in original["rows"]}):
        values = {k: v for k, v in original["rows"].items() if k.startswith(group + ".")}
        groups[group] = sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()
    for group in ("project", "align"):
        hashes = {k: sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()
                  for k, v in original["rows"].items() if k.startswith(group + ".")}
        print("Vision cases", json.dumps({"optimized": not __debug__, "hashes": hashes}, sort_keys=True))
    print("Vision baseline", json.dumps({"optimized": not __debug__, "groups": groups,
          "errors": {k: v for k, v in original["rows"].items() if k.startswith("error.")}}, sort_keys=True))
    report = dict(verification_ok=True, baseline_groups=groups, direct_project_import=True, project_root=str(root), optimized=not __debug__,
                  source_sha256=SOURCE, furnace_sha256=digest(furnace), drivers=actual["starts"],
                  cases=Counter(name.split(".")[0] for name in actual["rows"]),
                  observations_sha256=sha256(json.dumps(actual["rows"], sort_keys=True).encode()).hexdigest(),
                  product_sha256={n+ext: digest(root / (n+ext))
                                  for n in [VL_MODEL, *(BASE+p for p in PARTS)] for ext in (".py", ".dao")})
    args.report.write_text(json.dumps(report, indent=2)+"\n")
    print(report)


if __name__ == "__main__":
    main()
