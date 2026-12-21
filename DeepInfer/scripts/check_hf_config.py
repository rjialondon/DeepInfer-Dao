"""Compare the HF configuration parser and its production callers on an offline checkpoint."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_model_config_loader import CALLERS, checkpoint, require, signature

PACKAGE = "deepinfer/hugging_face"
MODULE = f"{PACKAGE}/config.py"
DRIVER = f"{PACKAGE}/_config_driver.dao"
PRODUCT = (MODULE, DRIVER, f"{PACKAGE}/config.dao", f"{PACKAGE}/_config_runtime.py")
SHARED = (
    f"{PACKAGE}/processor.py", f"{PACKAGE}/processor.dao", f"{PACKAGE}/_processor_runtime.py",
    "deepinfer/model_executor/models/v4_modules/_cross_layer_runtime.py",
    "deepinfer/model_executor/models/v4_modules/_yoco_runtime.py",
    "deepinfer/model_executor/models/v4_modules/_attn_runtime.py",
    "deepinfer/model_executor/models/_decoder_layer_runtime.py",
    "deepinfer/model_executor/models/_deepseek_runtime.py",
    "deepinfer/model_executor/models/mtp/_dflash_runtime.py",
    "deepinfer/worker/_model_runner_runtime.py",
    "deepinfer/worker/_worker_runtime.py",
    "deepinfer/model_executor/eplb/_policy_runtime.py",
)
SOURCES = tuple(dict.fromkeys((*CALLERS, "deepinfer/model_config_loader.py",
                              "deepinfer/model_executor/models/v4_modules/__init__.py",
                              "deepinfer/model_executor/models/v4_modules/cross_layer.py")))
FUNCTIONS = {
    "_assert_supported", "_source_map", "_shared_layer_cfg", "_rope_yarn_params", "_win_spec",
    "_compress_spec", "_dflash_spec", "_build_attn_module_list", "_n_prefill_layer", "_build_moe",
    "_build_dflash_cfg", "_build_engram", "_build_vision", "load_hf_model_config",
}


def graph(value):
    """Encode container types, ordered keys, shared mutable objects, and float bits."""
    seen = {}
    def visit(node):
        if isinstance(node, (dict, list, tuple)):
            identity = id(node)
            if identity in seen:
                return ["ref", seen[identity]]
            number = len(seen)
            seen[identity] = number
            if isinstance(node, dict):
                members = [[visit(k), visit(v)] for k, v in node.items()]
            else:
                members = [visit(v) for v in node]
            return [type(node).__name__, number, members]
        if isinstance(node, float):
            return ["float64", struct.pack(">d", node).hex()]
        if node is None or type(node) in (str, int, bool):
            return node
        import torch
        if isinstance(node, torch.dtype):
            return ["torch.dtype", str(node)]
        raise TypeError(f"unhandled observation type {type(node)}")
    return visit(value)


def digest(data):
    return sha256(json.dumps(data, ensure_ascii=True, separators=(",", ":")).encode()).hexdigest()


def rich_checkpoint():
    doc = checkpoint()
    doc["text_config"].update(
        num_hidden_layers=5, num_nextn_predict_layers=2, compress_ratios=[0, 2, 1, 3, 0, 4, 5],
        index_source_layer_ids=[3, 0, 3], kv_source_layer_ids=[2, 0],
        index_k_source_layer_ids=[1, 4], candidate_source_layer_id=2,
        engram_layer_ids=[0, 3], engram_max_ngram_size=4, engram_n_heads=5, engram_head_dim=7,
        engram_pad_token_id=-29, engram_vocab_size=127, engram_compressed_vocab_size=10,
        rope_scaling={"original_max_position_embeddings": 16384, "factor": 0.1 + 0.2,
                      "beta_fast": 32.0, "beta_slow": -0.0},
    )
    return doc


def brief(model):
    gpt = model.gpt
    return {
        "architecture": model.architecture, "dtype": str(model.dtype),
        "prefill": gpt.n_prefill_layer, "kv_rank": gpt.kv_lora_rank, "group_size": gpt.hc_norm_group_size,
        "layer_sources": gpt.share_attn.get("layers"),
        "layouts": ["head" if entry is None else
                    [entry.cfg.get("kv_compress_ratio"), entry.cfg.get("rope_variant"), entry.cfg.get("sparse_stage")]
                    for entry in gpt.attn_module_list],
        "vision_shared": model.vision is model.vl_aligner.vision,
        "projector_shared": model.mlp_projector is model.vl_aligner.aligner,
        "engram_embedding": gpt.engram.n_embed_per_ngram if gpt.engram else None,
    }


class Observations:
    def __init__(self):
        self.rows = {}

    def add(self, key, call, *, expect=None, full=False):
        require(key not in self.rows, key)
        try:
            value = call()
        except Exception as exc:
            chain = []
            while exc is not None:
                chain.append([type(exc).__name__, str(exc)])
                exc = exc.__context__
            require(expect == chain[0][0], (key, expect, chain))
            self.rows[key] = {"error": chain}
            return
        require(expect is None, (key, "expected exception", expect))
        snapshot = graph(value)
        self.rows[key] = ({"graph_sha256": digest(snapshot), "fields": brief(value)}
                          if full else {"value": snapshot})


def direct_cases(module, observe):
    add = observe.add
    doc = rich_checkpoint()
    text = doc["text_config"]
    add("defaults", lambda: module._GPT_DEFAULTS)
    for label, ids, count in (
        ("duplicates", [3, 1, 3, -1], 6), ("empty", [], 0), ("past-end", [3, 7], 2),
        ("large-ids", [2**100+2, 2**100], 2**100+4), ("bad-id", [0, "1"], 2),
    ):
        error = {"empty": "IndexError", "bad-id": "TypeError"}.get(label)
        add("sources." + label, lambda: module._source_map(ids, count), expect=error)

    def escaped_generators():
        held = []
        def save(gen):
            held.append(gen)
            return -1
        with patch.object(module, "max", save, create=True):
            mapping = module._source_map([0, 1, 2, 4], 3)
        return [mapping, [list(iterator) for iterator in held]]
    add("sources.escaped-generators", escaped_generators)

    add("support.accept", lambda: module._assert_supported(doc))
    for key, value in (("hidden_act", "tanh"), ("attention_bias", 1), ("attention_dropout", .125),
                       ("num_key_value_heads", 2)):
        invalid = checkpoint()
        invalid["text_config"][key] = value
        add("support." + key, lambda: module._assert_supported(invalid), expect="ValueError")
    invalid = checkpoint()
    invalid["dtype"] = "float32"
    add("support.dtype", lambda: module._assert_supported(invalid), expect="ValueError")
    invalid["vision_config"]["window_size"] = 1
    del invalid["text_config"]["hidden_act"]
    add("support.vision-first", lambda: module._assert_supported(invalid), expect="ValueError")

    add("shared.source-lists", lambda: module._shared_layer_cfg(text))
    add("shared.fallback-k", lambda: module._shared_layer_cfg(checkpoint()["text_config"]))
    add("shared.no-candidate", lambda: module._shared_layer_cfg(dict(text, candidate_source_layer_id=None)))
    for label, explicit in (("empty", {}), ("false", False), ("nonnull", {"layers": []})):
        add("shared.explicit-" + label, lambda: module._shared_layer_cfg({"share_attn": explicit}))
    add("shared.missing-kv", lambda: module._shared_layer_cfg({
        "num_hidden_layers": 3, "candidate_source_layer_id": None, "index_source_layer_ids": [0],
        "index_k_source_layer_ids": [0],
    }), expect="KeyError")

    add("rope.yarn", lambda: module._rope_yarn_params(text))
    add("rope.missing-field", lambda: module._rope_yarn_params({"rope_scaling": {}}), expect="KeyError")
    add("layers.window", lambda: module._win_spec(text))
    add("layers.dflash", lambda: module._dflash_spec(text))
    add("layers.compressed", lambda: module._compress_spec(text, 3, module._shared_layer_cfg(text)))
    add("layers.empty-scaling", lambda: module._compress_spec(dict(text, rope_scaling={}), -2, None))

    class TracedText(dict):
        def get(self, key, default=None):
            self.reads.append(key)
            if key == "rope_scaling" and self.reads.count(key) == 1:
                return None
            return super().get(key, default)

    def twice():
        changing = TracedText(text)
        changing.reads = []
        result = module._compress_spec(changing, 3, None)
        return [changing.reads, result.cfg.rope_variant, result.cfg.rope_yarn_params]
    add("layers.scaling-rechecked", twice)

    add("layers.mixed", lambda: module._build_attn_module_list(text, module._shared_layer_cfg(text)))
    add("layers.empty", lambda: module._build_attn_module_list({"compress_ratios": [], "num_hidden_layers": 0}, None))
    mismatched = dict(text, num_nextn_predict_layers=0)
    add("layers.length-assert", lambda: module._build_attn_module_list(mismatched, None),
        expect="AssertionError" if __debug__ else None)
    for label, ratios in (("first", [1, 1, 3]), ("middle", [0, 2, 1, 1]), ("bool", [0, True]), ("missing", [])):
        add("prefill." + label, lambda: module._n_prefill_layer({"compress_ratios": ratios}),
            expect="StopIteration" if not ratios else None)
    add("moe.fields", lambda: module._build_moe(text))
    add("vision.fields", lambda: module._build_vision(doc))

    def copied_ids():
        cfg = module._build_dflash_cfg(doc)
        copy = cfg.dspark_target_layer_ids
        copy.append(73)
        return [copy, text["dspark_target_layer_ids"], copy is text["dspark_target_layer_ids"], cfg]
    add("dflash.copied-ids", copied_ids)
    add("dflash.explicit-false", lambda: module._build_dflash_cfg(dict(doc, text_config=dict(text, dspark_target_attn_input=False))))
    add("engram.disabled-missing", lambda: module._build_engram({"text_config": {}}, Path("模型")))
    add("engram.disabled-empty", lambda: module._build_engram({"text_config": {"engram_layer_ids": []}}, Path("模型")))
    for label, width, compression, quant in (
        ("enabled", 4, 10, "fp8"), ("single", 1, None, "none"), ("negative", -2, 0, "none"),
    ):
        engram = dict(doc, text_config=dict(text, engram_max_ngram_size=width, engram_compressed_vocab_size=compression),
                      quantization_config={"quant_method": quant})
        add("engram." + label, lambda: module._build_engram(engram, Path("模型 子目录")))
    def repeated_values():
        nested = dict(doc, text_config=dict(text, engram_vocab_size=["a"], engram_max_ngram_size=4))
        cfg = module._build_engram(nested, Path("."))
        cfg.vocab_size[0].append("b")
        return [cfg.vocab_size, nested["text_config"]["engram_vocab_size"]]
    add("engram.repeated-alias", repeated_values)


def file_cases(module, path, observe):
    add = observe.add
    def write(doc):
        path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    def load():
        return module.load_hf_model_config(path)

    add("file.absent", load, expect="FileNotFoundError")
    path.write_text('{"invalid":', encoding="utf-8")
    add("file.invalid-json", load, expect="JSONDecodeError")
    for label, arch in (("missing", None), ("count-zero", []), ("count-two", ["A","B"]),
                        ("number", [29]), ("unknown", ["未登记模型"]), ("not-list", "string")):
        doc = checkpoint()
        if arch is None:
            del doc["architectures"]
        else:
            doc["architectures"] = arch
        write(doc)
        add("file.arch-" + label, load, expect="ValueError")
    doc = checkpoint()
    doc["model_type"] = "unsupported"
    doc.pop("text_config")
    write(doc)
    add("file.arch-before-text", load, expect="ValueError")
    for key, value in (("quant_method", "none"), ("expert_dtype", "fp8"), ("activation_scheme", None),
                       ("weight_block_size", [32]), ("scale_fmt", False)):
        doc = checkpoint()
        doc["quantization_config"][key] = value
        write(doc)
        add("file.quant-" + key, load, expect="ValueError")
    doc = checkpoint()
    del doc["quantization_config"]["expert_dtype"]
    doc["quantization_config"]["quant_method"] = "earlier-error"
    write(doc)
    add("file.quant-first-error", load, expect="ValueError")
    doc = checkpoint()
    del doc["text_config"]["compress_ratios"]
    doc["quantization_config"]["scale_fmt"] = "broken"
    write(doc)
    add("file.quant-before-layer-fields", load, expect="ValueError")
    write(checkpoint())
    add("file.defaults", load, full=True)
    write(rich_checkpoint())
    add("file.all-features", load, full=True)

    doc = rich_checkpoint()
    text = doc["text_config"]
    text["share_attn"] = {"layers": [3], "layer_kv_map": {"3": 2}}
    for field in ("index_source_layer_ids", "kv_source_layer_ids", "index_k_source_layer_ids", "candidate_source_layer_id"):
        del text[field]
    text.update(hc_shifted=False, use_fp4_sparse_kv=None)
    write(doc)
    add("file.explicit-share", lambda: module.load_hf_model_config(str(path)), full=True)
    doc = rich_checkpoint()
    doc["text_config"].update(engram_n_heads=2**29+1, engram_head_dim=2**29+1, hidden_size=2**130+9, hc_mult=2**75+7, head_dim=10, qk_rope_head_dim=2**135-1,
                              rms_norm_eps=-0., routed_scaling_factor=0.1+0.2, rope_theta=5e-324)
    write(doc)
    add("file.large-int-binary64", load, full=True)

    def shared_after_mutation():
        config = load()
        source = config.gpt.attn_module_list[0].cfg.layer_info_shared_cfg
        config.gpt.share_attn.layer_kv_map[99] = 52
        config.vl_aligner.vision.params.recomputing_every_layer = 16
        config.vl_aligner.aligner.params.depth = 5
        return [source.layer_kv_map[99], config.vision.params.recomputing_every_layer, config.mlp_projector.params.depth]
    write(checkpoint())
    add("file.mutations-visible", shared_after_mutation)


def topology_after_reload(checkpoint):
    """Read two successive checkpoints through the loader and the actual cache topology."""
    import json
    from pathlib import Path

    from deepinfer.model_config_loader import load_model_config
    from deepinfer.model_executor.models.v4_modules.cross_layer import SharedLayerTopology

    folder = Path("topology-checkpoint")
    folder.mkdir(exist_ok=True)
    document = checkpoint()
    text = document["text_config"]
    text.update(num_hidden_layers=4, compress_ratios=[1, 1, 1, 1, 0], candidate_source_layer_id=None,
                index_source_layer_ids=[0, 2], index_k_source_layer_ids=[0, 2], kv_source_layer_ids=[0])
    def load():
        (folder / "config.json").write_text(json.dumps(document))
        cfg = load_model_config(str(folder)).gpt
        return SharedLayerTopology(cfg, cfg.num_hidden_layers + cfg.num_nextn_predict_layers)

    def inspect(topology):
        return {
            "kv_owners": topology.layer_kv_map,
            "index_k_owners": topology.layer_index_k_map,
            "index_owners": topology.layer_index_module_map,
            "kv_source_layers": [i for i in range(5) if topology.is_kv_source_layer(i)],
        }

    first = load()
    text["kv_source_layer_ids"].append(2)
    second = load()
    original, updated = inspect(first), inspect(second)
    if original["kv_owners"] != [0, 0, 0, 0, 4] or updated["kv_owners"] != [0, 0, 2, 2, 4]:
        raise AssertionError((original, updated))
    return {"original": original, "updated": updated}


def caller_cases(path, observe):
    from deepinfer import model_config_loader
    def read():
        model = model_config_loader.load_model_config(str(path.parent))
        return [model.gpt.n_prefill_layer, model_config_loader.get_max_nextn(model.gpt),
                model.gpt.share_attn.layer_kv_map[3], model.gpt.kv_lora_rank, model.gpt.hc_norm_group_size]
    doc = rich_checkpoint()
    path.write_text(json.dumps(doc), encoding="utf-8")
    before = read()
    doc["text_config"]["kv_source_layer_ids"] = [0, 3]
    path.write_text(json.dumps(doc), encoding="utf-8")
    after = read()
    require(before[:2] == after[:2] and before[2] == 2 and after[2] == 3, (before, after))
    observe.add("caller.reload-source-map", lambda: [before, after])
    observe.add("caller.cache-topology-after-reload", lambda: topology_after_reload(checkpoint))


def measure(root, candidate):
    root = root.resolve()
    sys.path.insert(0, str(root))
    if not hasattr(os, "sched_getaffinity"):
        os.sched_getaffinity = lambda rank: {0}
    import torch
    from deepinfer.hugging_face import config
    from deepinfer import model_config_loader
    require(Path(config.__file__).resolve() == root / MODULE, config.__file__)
    require(Path(model_config_loader.__file__).resolve() == root / "deepinfer/model_config_loader.py", model_config_loader.__file__)
    starts, calls = Counter(), Counter()
    furnace = Path(os.environ["DEEPINFER_DAO_FURNACE"]).resolve() if candidate else None
    def audit(event, args):
        if event == "subprocess.Popen" and furnace and Path(args[0]).resolve() == furnace:
            driver = Path(args[1][1]).resolve().relative_to(root)
            starts[str(driver)] += 1
    sys.addaudithook(audit)
    def profile(frame, event, arg):
        if event == "call" and frame.f_code.co_filename == config.__file__ and frame.f_code.co_name in FUNCTIONS:
            calls[frame.f_code.co_name] += 1

    if candidate:
        from deepinfer.hugging_face import _config_runtime
        invoke = config._dao_invoke
        require(invoke is _config_runtime.invoke, "unexpected HF parser runtime")
        require(Path(_config_runtime._host._DRIVER).resolve() == root / DRIVER, _config_runtime._host._DRIVER)
        def counted_invoke(namespace, method, arguments):
            require(namespace is config.__dict__, ("wrong Dao namespace", method))
            calls[method] += 1
            return invoke(namespace, method, arguments)
        config._dao_invoke = counted_invoke

    observe = Observations()
    path = Path("本地模型/config.json")
    path.parent.mkdir()
    if not candidate:
        sys.setprofile(profile)
    try:
        direct_cases(config, observe)
        file_cases(config, path, observe)
        before_calls = calls.copy()
        caller_cases(path, observe)
    finally:
        if candidate:
            config._dao_invoke = invoke
        else:
            sys.setprofile(None)
    require(FUNCTIONS <= calls.keys(), sorted(FUNCTIONS - calls.keys()))
    require(calls["load_hf_model_config"] > before_calls["load_hf_model_config"], "caller skipped parser")
    if candidate:
        require(starts[f"{PACKAGE}/processor.dao"] > 0, ("processor", starts))
        require(starts[DRIVER] > 0, ("driver", starts))
    return dict(rows=observe.rows, dispatch=dict(calls), caller_dispatch=dict(calls-before_calls),
                furnace_starts=dict(starts), torch=torch.__version__, optimized=not __debug__)


def run_worker(root, cwd, furnace, candidate):
    env = os.environ.copy()
    if furnace:
        env["DEEPINFER_DAO_FURNACE"] = str(furnace)
    flags = ["-I", "-B"] if __debug__ else ["-I", "-B", "-O"]
    cmd = [sys.executable, *flags, str(Path(__file__).resolve()), "--worker", str(root), "--report", "result.json"]
    if candidate:
        cmd.append("--candidate")
    cwd.mkdir()
    subprocess.run(cmd, env=env, cwd=cwd, check=True, timeout=480)
    return json.loads((cwd/"result.json").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", "--original", type=Path)
    parser.add_argument("--project", type=Path)
    parser.add_argument("--canon", type=Path)
    parser.add_argument("--furnace", type=Path, default=os.environ.get("DEEPINFER_DAO_FURNACE"))
    parser.add_argument("--list-sources", action="store_true")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--candidate", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.list_sources:
        print("\n".join(SOURCES))
        return
    if args.report is None:
        parser.error("supply --report")
    if args.worker:
        args.report.write_text(json.dumps(measure(args.worker, args.candidate), ensure_ascii=False))
        return
    if not args.source or (args.project and not args.furnace):
        parser.error("supply --source and, with --project, --furnace")
    source = args.source.resolve()
    furnace = args.furnace.resolve() if args.furnace else None
    with tempfile.TemporaryDirectory(prefix="deepinfer-hf-config-") as tmp:
        work = Path(tmp)
        sealed = work/"sealed"
        for name in SOURCES:
            dest = sealed/name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source/name, dest)
        reference = run_worker(sealed, work/"reference", None, False)
        report = dict(reference, cases=len(reference["rows"]), source_sha256={n: signature(source/n) for n in SOURCES},
                      script_sha256=signature(Path(__file__)), fixture_sha256=signature(Path(__file__).with_name("check_model_config_loader.py")))
        if args.project:
            project = args.project.resolve()
            actual = run_worker(project, work/"candidate", furnace, True)
            for key in reference["rows"]:
                require(actual["rows"].get(key) == reference["rows"][key],
                        (key, reference["rows"][key], actual["rows"].get(key)))
            require(reference["rows"].keys() == actual["rows"].keys(), "unexpected observation names")
            report.update(verification_ok=True, project_root=str(project), direct_project_import=True,
                          dispatch=actual["dispatch"], caller_dispatch=actual["caller_dispatch"],
                          furnace_starts=actual["furnace_starts"], furnace_sha256=signature(furnace),
                          product_sha256={name: signature(project/name) for name in (*PRODUCT, *SHARED)})
        if args.canon:
            report["canon_sha256"] = signature(args.canon)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps({k:report[k] for k in ("cases", "optimized", "verification_ok", "furnace_starts") if k in report}))


if __name__ == "__main__":
    main()
