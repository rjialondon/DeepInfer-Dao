"""Compare model metadata and PrepareArgs with the sealed Python module, in separate interpreters."""
import argparse
from collections import Counter
from dataclasses import asdict, is_dataclass
import importlib
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_layer_utils import SOURCES, digest, require, stub

BASE = "deepinfer/model_executor/"
METADATA = BASE + "model_metadata_utils.py"
PROGRAM = BASE + "model_metadata_utils.dao"
RUNTIME = BASE + "_model_metadata_utils_runtime.py"
SEALED = "63c501d251cce7843a386dcfd5543add82ee60cf112ab95782a4a63d278afa8c"
DELIVERY = {
    METADATA: "d0d280e45df79e18c018dd8adbb0ea81bd8f42d83622418f6ce334208af23a6f",
    PROGRAM: "b8904d8060eb9818d8805047c6e662dafb4717cef430ce5bf9f684e47f6f14c9",
    RUNTIME: "f8e827e5fd07836ab267de96c75296c6c162f7a4c7707421d29e9c782ea86c83",
}


def verify_delivery(root):
    for rel, expected in DELIVERY.items():
        require(digest(root / rel) == expected, f"Unexpected model metadata file: {rel}")


def observe(root, candidate, furnace):
    if sys.platform == "darwin" and not hasattr(os, "sched_getaffinity"):
        os.sched_getaffinity = lambda pid: {0}
    os.environ["DEEPINFER_ACCELERATOR"] = "nvidia"
    sys.path.insert(0, str(root))
    from deepinfer import AttrDict as A
    from check_cross_layer_callers import make_config

    starts, dispatch = Counter(), Counter()
    def audit(event, args):
        if event == "subprocess.Popen" and Path(args[0]).resolve() == furnace:
            starts[str(Path(args[1][1]).resolve().relative_to(root))] += 1
    sys.addaudithook(audit)
    calls = []
    options = NS(DEEPINFER_ZERO_OVERHEAD_SCHEDULING=False, DEEPINFER_FORCE_LOAD_BALANCE=True,
                 DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE="off", DEEPINFER_YOCO_PREFILL_KEEP_TOKENS=3,
                 DEEPINFER_MAX_BACKTRACKING_TOKENS=2)

    def kernel(name):
        def prepare(args, *extra):
            require(args.seq_metadata_list is seq and args.dense_compress_ratios is model.dense_compress_ratios
                    and args.sparse_compress_ratios is model.sparse_compress_ratios, "lost list identity")
            if hasattr(args, "out"):
                require(args.out is out, "lost output buffer")
            require(not extra or (len(extra) == 1 and extra[0] is zos_meta), "lost ZOS identity")
            calls.append([name, len(extra), list(vars(args)), vars(args)])
            result.update(source=name)
            return result
        prepare.__name__ = name
        return prepare

    def visual(rows, ratio):
        require(rows is seq, "lost multimodal rows")
        calls.append(["vision", ratio])
        return {"source": "merged", "ratio": ratio}

    def group():
        calls.append(["context_group"])
        return NS(size=lambda: 4)

    stub("deepinfer._C.engine", YocoPrefillTruncationMode=NS(OFF=11, MASK=12, COMPACT=13),
         PrepareArgs=NS, prepare_decode_v4=kernel("decode"), prepare_prompt_v4=kernel("prompt"))
    stub("deepinfer.model_executor.input_metadata", InputMetadata=object,
         InputMetadataV4=type("V4", (), {}), InputMetadataV4VL=type("V4VL", (), {}))
    stub("deepinfer.model_executor.input_metadata.prepare_tensor_input_zos", prepare_decode_v4_zos=kernel("zos"))
    stub("deepinfer.model_executor.models.v4_modules.engram", CompressedTokenizer=NS(compressed_pad_token=-7, IMAGE_SENTINEL=-8))
    stub("deepinfer.model_executor.parallel_utils.parallel_state", PG=NS(context_parallel_group=group))
    stub("deepinfer.ve.prepare_tensor_input_vl", prepare_input_metadata_vl=visual)
    stub("deepinfer.worker.zos_status", MetadataZOS=object)
    api = importlib.import_module("deepinfer.model_executor.model_metadata_utils")
    require(Path(api.__file__).resolve() == root / METADATA, api.__file__)
    api.envs = options
    if candidate:
        original = api._dao_invoke
        def count(scope, name, args):
            dispatch[name] += 1
            return original(scope, name, args)
        api._dao_invoke = count

    def clean(value):
        if callable(value):
            return value.__name__
        if is_dataclass(value):
            return asdict(value)
        if isinstance(value, NS):
            return vars(value)
        raise TypeError(type(value))

    def snapshot(value):
        return json.loads(json.dumps(value, default=clean, allow_nan=False))

    def caught(fn):
        try:
            value = fn()
        except Exception as exc:
            return ["error", type(exc).__name__, str(exc)]
        return ["ok", snapshot(value)]

    rows = {}
    def layer(ratio, top=0, heads=0):
        return A(cfg=A(kv_compress_ratio=ratio, index_topk=top, n_packed_heads=top,
                       attn_index=A(index_n_heads=heads, index_head_dim=128, use_kproj=top)))

    def config(**kw):
        return A(dict(num_hidden_layers=2, n_prefill_layer=1, attn_module_list=[layer(2), layer(1, 3), None],
                      use_fp4_sparse_kv=True, use_ape=False, moe=dict(moe_intermediate_size=256)) | kw)

    for flag, swa in product((True, False, None), (True, False)):
        cfg = A() if flag is None else A(use_fp4_sparse_kv=flag)
        rows[f"channels.{flag}.{swa}"] = caught(lambda: api.derive_main_kv_cache_num_per_channels(cfg, swa))
    for label, layers in {
        "none": None, "empty": [], "skipped_head": [layer(1), layer(2), layer(128), layer(2), layer(0, 9)],
        "negative": [layer(-2), layer(-3, 2)], "sparse_missing": [A(cfg=A(index_topk=2))],
        "bad_ratio": [layer(None)], "bad_index": [layer(2, None)], "null_layer": [None],
        "duplicate": [layer(2, 1), layer(2, 2), None, layer(1), layer(1, 3)],
        "unsorted": [layer(128), layer(2), None, layer(1), layer(4, 3), layer(1, 3)],
    }.items():
        rows["ratios."+label] = caught(lambda: api.derive_compress_ratios(config(attn_module_list=layers)))
    require(rows["ratios.skipped_head"] == ["ok", [[1, 2], [0]]], rows)
    require(rows["ratios.unsorted"] == ["ok", [[1, 2, 128], [1, 4]]], rows)
    require(rows["channels.None.True"] == ["ok", 32], rows)

    def construct(label, cfg, mode="off", keep=3):
        options.DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE = mode
        options.DEEPINFER_YOCO_PREFILL_KEEP_TOKENS = keep
        before = snapshot(cfg)
        item = object.__new__(api.ModelMetadata)
        status = caught(lambda: item.__init__(cfg))
        require(snapshot(cfg) == before, label)
        rows["init."+label] = [status, list(vars(item)), snapshot(vars(item))]
        return item

    invalid = layer(1)
    invalid.cfg.compress_overlap = True
    basic = construct("defaults", config())
    require(basic.dense_compress_ratios == [2] and basic.sparse_compress_ratios == [1], "ratio split")
    construct("all", config(hc_enabled=True, hc_mult=2, hc_shifted=True, head_dim=61, o_lora_rank=3, o_groups=2,
                            hidden_size=64, num_attention_heads=3, q_lora_rank=15, kv_lora_rank=11, fp8_attn=1,
                            fp8_mlp=True, vocab_size=17, window_size=(8, 2), vision={}, aligner=dict(downsample_ratio=4),
                            moe=dict(n_routed_experts=64, num_experts_per_tok=8, n_shared_experts=2, moe_intermediate_size=7),
                            engram=dict(enable_tokenizer_compression=True, engram_max_ngram_size=3, fp8_proj=1)))
    for label, changes in {
        "no_layers": dict(attn_module_list=None), "no_moe": dict(moe=None), "no_width": dict(moe={}),
        "overlap": dict(attn_module_list=[invalid], use_ape=True), "priority": dict(attn_module_list=[invalid, layer(4)]),
        "ape": dict(use_ape=True), "no_compression": dict(attn_module_list=[layer(0)], use_ape=True),
        "index_heads": dict(attn_module_list=[layer(1, 2, 4), layer(2, 0, 2)]),
        "same_heads": dict(attn_module_list=[layer(1, 2, 4), layer(2, 0, 4)]),
        "bad_window": dict(window_size=[]), "engram_missing": dict(engram=dict(fp8_proj=True)),
        "engram_false": dict(engram=dict(enable_tokenizer_compression=False)),
        "vision_only": dict(vision={}), "aligner_only": dict(aligner={}), "no_scale": dict(vision={}, aligner={}),
        "sparse_no_ratio": dict(attn_module_list=[A(cfg=A(index_topk=4))]),
    }.items():
        construct(label, config(**changes))
    construct("missing_fp4", A(num_hidden_layers=2))
    construct("missing_layers", A())
    construct("independent", make_config(A, False))
    shared = construct("shared", make_config(A, True))
    require(shared.shared_layer_metadata.index_candidate_blocks == [0, 0, 8, 0, 0, 0], "shared candidates")
    for n, keep in ((0, 2), (1, 0), (2, 1), (1, 3)):
        construct(f"yoco.{n}.{keep}", config(n_prefill_layer=n), "mask", keep)
    rows["properties"] = [basic.engram_enabled, basic.ngram_pad_id, basic.resolved_tokens_per_block, basic.kvcache_align_to]
    api.CompressedTokenizer.compressed_pad_token = 101
    basic.engram_cfg.extra = True
    rows["properties.changed"] = [basic.engram_enabled, basic.ngram_pad_id]
    require(rows["properties.changed"] == [True, 101], "live properties")
    rows["attributes"] = list(getattr(api.ModelMetadata, "__static_attributes__", ()))
    rows["modes"] = api.YOCO_PREFILL_TRUNCATION_MODES

    for vl, zos, enabled in product((False, True), repeat=3):
        options.DEEPINFER_ZERO_OVERHEAD_SCHEDULING = zos
        opts = dict(vision={}, aligner=dict(downsample_ratio=2)) if vl else {}
        if enabled:
            opts["engram"] = dict(engram_max_ngram_size=5, enable_tokenizer_compression=True)
        label = f"{vl}.{zos}.{enabled}"
        model = construct("route."+label, config(**opts))
        require(model.input_metadata_class is (api.InputMetadataV4VL if vl else api.InputMetadataV4), label)
        require(model.prepare_decode is (api.prepare_decode_v4_zos if zos else api.prepare_decode_v4), label)
        require(model.prepare_prompt is api.prepare_prompt_v4, label)
        for prompt, mode, extra in product((False, True), ("mask", "off", "compact"), (False, True)):
            calls.clear()
            seq, out, result = [NS(is_prompt=prompt), NS(is_prompt=not prompt)], {"cache": 17}, {}
            zos_meta = {} if extra else None
            options.DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE = mode
            returned = model.prepare_inputmetadata_dict(16, seq, out, 11, 3, 8, zos_meta)
            require(returned is result, "returned a copy")
            require(result["source"] == ("merged" if vl and prompt else "prompt" if prompt else "zos" if zos else "decode"), label)
            rows[f"prepare.{label}.{prompt}.{mode}.{extra}"] = snapshot([calls, result])
    rows["empty"] = caught(lambda: model.prepare_inputmetadata_dict(1, [], {}, 0, 0, 0))
    options.DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE = "unknown"
    rows["unknown_mode"] = caught(lambda: model.prepare_inputmetadata_dict(1, seq, {}, 0, 0, 0))
    options.DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE = "off"
    def failing(args):
        raise LookupError("prepare failed")
    model.prepare_prompt = failing
    rows["callback_error"] = caught(lambda: model.prepare_inputmetadata_dict(1, seq, {}, 0, 0, 0))
    rows["recovery"] = model.kvcache_align_to
    require(rows["callback_error"] == ["error", "LookupError", "prepare failed"], rows["callback_error"])
    if candidate:
        require(len(dispatch) == 9 and starts[PROGRAM] > 0, [dispatch, starts])
    else:
        require(not starts, starts)
    return dict(rows=rows, dispatch=dict(dispatch), furnace_starts=dict(starts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("original", "project", "worker", "furnace", "report"):
        parser.add_argument("--"+key, type=Path)
    parser.add_argument("--candidate", action="store_true")
    parser.add_argument("--list-sources", action="store_true")
    args = parser.parse_args()
    if args.list_sources:
        print("\n".join(SOURCES))
        return
    furnace = Path(args.furnace or os.environ["DEEPINFER_DAO_FURNACE"]).resolve()
    if args.worker:
        data = observe(args.worker.resolve(), args.candidate, furnace)
        args.report.write_text(json.dumps(data))
        return
    project, original = args.project.resolve(), args.original.resolve()
    require(digest(original/METADATA) == SEALED, "changed metadata reference")
    verify_delivery(project)
    def run(root, output, flags):
        command = [sys.executable, "-I", "-B", *([] if __debug__ else ["-O"]), str(Path(__file__).resolve()),
                   "--worker", str(root), "--report", str(output), "--furnace", str(furnace), *flags]
        subprocess.run(command, cwd=output.parent, env=dict(os.environ, DEEPINFER_DAO_FURNACE=str(furnace)),
                       check=True, timeout=240)
        return json.loads(output.read_text())
    with tempfile.TemporaryDirectory(prefix="deepinfer-metadata-") as folder:
        expected = run(original, Path(folder)/"source.json", [])["rows"]
        actual = run(project, Path(folder)/"dao.json", ["--candidate"])
    require(actual["rows"].keys() == expected.keys(), "scenario names")
    for name, value in expected.items():
        require(json.dumps(value, sort_keys=True) == json.dumps(actual["rows"][name], sort_keys=True),
                (name, value, actual["rows"][name]))
    actual.update(verification_ok=True, cases=len(expected), optimized=not __debug__, direct_project_import=True,
                  project_root=str(project), product_sha256=DELIVERY, sealed_sha256=SEALED,
                  script_sha256=digest(Path(__file__)), furnace_sha256=digest(furnace))
    args.report.write_text(json.dumps(actual, ensure_ascii=False, indent=2)+"\n")
    print({k:actual[k] for k in ("cases","optimized","dispatch","furnace_starts")})


if __name__ == "__main__":
    main()
