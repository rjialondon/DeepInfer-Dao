"""Compare the checkpoint loader through its original API and ModelConfig's construction and restore paths."""
from __future__ import annotations

import argparse
from collections import Counter
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from unittest.mock import patch


MODULE = "deepinfer/model_config_loader"
PRODUCT = (MODULE + ".py", MODULE + ".dao", "deepinfer/_model_config_loader_driver.dao",
           "deepinfer/_model_config_loader_runtime.py")
SHARED = ("deepinfer/model_executor/layers/_sampler_utils_runtime.py",
          "deepinfer/model_executor/eplb/_policy_runtime.py",
          "deepinfer/model_executor/models/v4_modules/_attn_runtime.py")
CALLERS = ("deepinfer/__init__.py", "deepinfer/attrdict.py", "deepinfer/environ.py", "deepinfer/logger.py",
           "deepinfer/config.py", "deepinfer/engine/__init__.py", "deepinfer/engine/engine_type.py",
           "deepinfer/hugging_face/__init__.py", "deepinfer/hugging_face/config.py",
           "deepinfer/hugging_face/processor.py", "deepinfer/model_executor/__init__.py",
           "deepinfer/model_executor/models/__init__.py")


def require(condition, detail):
    if not condition:
        raise AssertionError(detail)


def checkpoint():
    # Deliberately small offline fixture. All required fields are read by the real HF parser.
    return {
        "architectures": ["DeepseekV41ForCausalLM"], "model_type": "deepseek_v41", "dtype": "bfloat16",
        "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 0, "image_token_id": 31,
        "vision_config": {"hidden_size": 8, "downsample_ratio": 2, "patch_size": 2,
                          "max_image_tokens": 16, "min_pixels": 4, "max_wh_ratio": 2},
        "quantization_config": {"quant_method": "fp8", "expert_dtype": "fp4", "activation_scheme": "dynamic",
                                "weight_block_size": [32, 32], "scale_fmt": "ue8m0"},
        "text_config": {
            "num_hidden_layers": 2, "num_nextn_predict_layers": 1, "compress_ratios": [1, 2, 0],
            "candidate_source_layer_id": 1, "candidate_topk_blocks": 3, "candidate_block_size": 4,
            "index_source_layer_ids": [0], "kv_source_layer_ids": [0], "hidden_size": 8,
            "num_attention_heads": 2, "num_key_value_heads": 1, "hidden_act": "silu", "attention_bias": False,
            "attention_dropout": 0., "vocab_size": 32, "max_position_embeddings": 128, "rms_norm_eps": 1e-6,
            "swiglu_limit": 6., "tie_word_embeddings": False, "sliding_window": 8, "rope_theta": 10000.,
            "q_lora_rank": 4, "head_dim": 4, "qk_rope_head_dim": 2, "o_lora_rank": 2, "o_groups": 1,
            "hc_mult": 2, "hc_eps": 1e-6, "hc_sinkhorn_iters": 2, "compress_rope_theta": 10000.,
            "index_topk": 3, "index_n_heads": 1, "index_head_dim": 4, "moe_intermediate_size": 8,
            "n_routed_experts": 2, "n_shared_experts": 1, "num_experts_per_tok": 1, "routed_scaling_factor": 1.,
            "scoring_func": "sigmoid", "norm_topk_prob": True, "topk_method": "noaux_tc", "dspark_block_size": 3,
            "dspark_target_layer_ids": [0], "dspark_markov_rank": 1, "dspark_noise_token_id": 3,
            "dspark_n_routed_experts": 2, "dspark_num_experts_per_tok": 1,
        },
    }


def result_of(call):
    try:
        return {"value": call()}
    except Exception as exc:
        chain = []
        while exc is not None:
            chain.append([type(exc).__name__, str(exc)])
            exc = exc.__context__
        return {"error": chain}


def measure(root):
    root = root.resolve()
    sys.path.insert(0, str(root))
    # The sealed package captures Linux CPU affinity on import. No tested config path consumes it.
    if not hasattr(os, "sched_getaffinity"):
        os.sched_getaffinity = lambda rank: {0}
    import torch
    from deepinfer import AttrDict, envs
    from deepinfer import model_config_loader as api
    from deepinfer import hugging_face
    from deepinfer.config import ModelConfig
    from deepinfer.engine.engine_type import EngineType

    envs.DEEPINFER_USE_NEXTN_DECODE = 0
    envs.DEEPINFER_ZERO_OVERHEAD_SCHEDULING = False
    import deepinfer.config as caller
    require(Path(api.__file__).resolve() == root / (MODULE + ".py"), api.__file__)
    require(Path(caller.__file__).resolve() == root / "deepinfer/config.py", caller.__file__)
    counts = Counter()
    furnace_starts = Counter()
    origins = {"loader": MODULE + ".py", "caller": "deepinfer/config.py"}
    if hasattr(api, "_dao_invoke"):
        from deepinfer import _model_config_loader_runtime as runtime
        original_invoke = api._dao_invoke
        driver = root / "deepinfer/_model_config_loader_driver.dao"
        furnace = Path(os.environ["DEEPINFER_DAO_FURNACE"]).resolve()
        require(original_invoke is runtime.invoke, "wrapper is using another runtime")
        require(Path(runtime.__file__).resolve() == root / PRODUCT[3], runtime.__file__)
        require(runtime._host._DRIVER.resolve() == driver, runtime._host._DRIVER)

        def watch_start(event, args):
            if event == "subprocess.Popen" and Path(args[0]).resolve() == furnace:
                actual_driver = Path(args[1][1]).resolve()
                furnace_starts[str(actual_driver.relative_to(root))] += 1

        sys.addaudithook(watch_start)
        origins.update(runtime=PRODUCT[3], driver=PRODUCT[2], module=PRODUCT[1])

        def count(scope, method, arguments):
            counts[method] += 1
            return original_invoke(scope, method, arguments)
        api._dao_invoke = count

    observed = {}
    def measure_one(key, call):
        require(key not in observed, key)
        observed[key] = result_of(call)

    class DerivedInt(int):
        pass

    for key, cfg in {
        "missing": {}, "null": {"dflash_cfg": None}, "empty": {"dflash_cfg": {}},
        "nonmapping": {"dflash_cfg": False}, "block-null": {"dflash_cfg": {"dspark_block_size": None}},
        **{k: {"dflash_cfg": {"dspark_block_size": value}} for k, value in (
            ("one", 1), ("large", 2**128 + 19), ("zero", 0), ("negative", -2**98),
            ("true", True), ("false", False), ("int-subclass", DerivedInt(4)), ("str", "3"),
            ("float", 3.), ("decimal", Decimal("3.0")))}
    }.items():
        measure_one("width." + key, lambda: api.get_max_nextn(cfg))

    seen = []
    class ConfigAccess:
        def get(self, name):
            seen.append(name)
            if name == "dflash_cfg":
                return self
            try:
                raise LookupError("before width")
            except LookupError as e:
                raise RuntimeError("width callback") from e

    measure_one("width.callback", lambda: api.get_max_nextn(ConfigAccess()))
    observed["width.callback_reads"] = seen

    def capacity(runtime, ratio=2, size=4, topk=3, source="0"):
        return AttrDict(
            runtime_max_model_len=runtime, engine_type=EngineType.PROMPT,
            # AttrDict intentionally leaves list elements untouched.
            attn_module_list=[AttrDict(cfg=AttrDict(kv_compress_ratio=ratio))],
            share_attn=AttrDict(candidate_source_cfg={source: AttrDict(candidate_block_size=size,
                                                                        candidate_topk_blocks=topk)}),
        )

    for key, gpt in {
        "missing-share": AttrDict(), "empty-map": AttrDict(share_attn={}),
        "none-map": AttrDict(share_attn={"candidate_source_cfg": None}),
        "exact": capacity(24), "just-enough": capacity(18), "one-short": capacity(17),
        "odd-length": capacity(19), "neg-runtime": capacity(-3, topk=1),
        "neg-division": capacity(-13, topk=0), "zero-runtime-allowed": capacity(0, topk=0),
        "zero-ratio": capacity(99, ratio=0), "negative-size": capacity(99, size=-3),
        "huge-accept": capacity(2**145, ratio=2**52, size=2**30, topk=2**63),
        "huge-reject": capacity(2**145, ratio=2**52, size=2**30, topk=2**63+1),
        "huge-negative": capacity(-(2**145)-7, ratio=17),
        "index-negative": capacity(18, source="-1"), "index-oob": capacity(18, source="1"),
        "index-invalid": capacity(18, source="0.0"), "float": capacity(18.5),
        "fraction": capacity(Fraction(37, 2)), "decimal": capacity(Decimal("19")),
        "missing-engine-on-success": capacity(99),
    }.items():
        if key == "missing-engine-on-success":
            del gpt.engine_type
        measure_one("capacity." + key, lambda: api.validate_candidate_block_capacity(gpt, 211))

    both_bad = capacity(1)
    both_bad.share_attn.candidate_source_cfg["not-an-int"] = {}
    measure_one("capacity.first-error", lambda: api.validate_candidate_block_capacity(both_bad, 211))

    class LateCandidate:
        @property
        def candidate_block_size(self):
            access.append("size")
            return 0

        @property
        def candidate_topk_blocks(self):
            access.append("topk")
            raise ArithmeticError("topk accessor before positivity test")

    access = []
    ordering = capacity(1, ratio=0)
    ordering.share_attn.candidate_source_cfg["0"] = LateCandidate()
    measure_one("capacity.field-order", lambda: api.validate_candidate_block_capacity(ordering, 211))
    observed["capacity.field-reads"] = access

    folder = Path("checkpoint")
    folder.mkdir(exist_ok=True)
    path = folder / "config.json"
    path.unlink(missing_ok=True)

    def write(document):
        path.write_text(json.dumps(document), encoding="utf-8")

    def load():
        model = api.load_model_config(str(folder))
        return [model.architecture, model.gpt.vocab_size, model.dtype is torch.bfloat16,
                model.vl_aligner.vision is model.vision, model.vl_aligner.aligner is model.mlp_projector]

    measure_one("load.missing-file", load)
    path.write_text('{"bad":', encoding="utf-8")
    measure_one("load.invalid-json", load)
    for key, mutate in (
        ("layout", lambda doc: doc["vision_config"].update(window_size=2)),
        ("arch-count", lambda doc: doc.update(architectures=[])),
        ("unknown-architecture", lambda doc: doc.update(architectures=["Unknown"])),
        ("quant", lambda doc: doc["quantization_config"].update(expert_dtype="fp8")),
    ):
        document = checkpoint()
        mutate(document)
        write(document)
        measure_one("load." + key, load)
    write(checkpoint())
    measure_one("load.real-HF", load)
    lazy_calls = []
    for key, payload in (("identity", {"vl_aligner": None}), ("missing-vision", {})):
        def hf_arg(file, result=payload):
            lazy_calls.append([type(file).__name__, file.as_posix()])
            return result
        with patch.object(hugging_face, "load_hf_model_config", hf_arg):
            measure_one("load." + key, lambda: api.load_model_config(folder) is payload)
    observed["load.lazy-paths"] = lazy_calls

    def config():
        return ModelConfig(str(folder), "offline", False, "DUMMY", 9, 2,
                           max_model_len=16, engine_type=EngineType.PROMPT)

    def snapshot(model):
        gpt = model.model_cfg.gpt
        return dict(architecture=model.architecture, vocab=model.get_vocab_size(),
                    model_len=model.max_model_len, runtime_len=gpt.runtime_max_model_len,
                    engine=gpt.engine_type.name, draft=gpt.dflash_cfg.dspark_block_size,
                    topk=gpt.share_attn.candidate_source_cfg[1].candidate_topk_blocks,
                    dtype=model.dtype is torch.bfloat16, load_format=model.load_format)

    envs.DEEPINFER_USE_NEXTN_DECODE = 1
    before = counts.copy()
    model = config()
    observed["caller.init"] = snapshot(model)
    require(model.model_cfg.gpt.runtime_max_model_len == 18 and model.get_vocab_size() == 32, "constructor fields")
    state = model.__getstate__()
    require("model_cfg" not in state and "_gpt_runtime_overrides" in state, "serialized model state")
    document = checkpoint()
    document["text_config"]["vocab_size"] = 47
    write(document)
    restored = ModelConfig.__new__(ModelConfig)
    restored.__setstate__(state.copy())
    observed["caller.restore-after-edit"] = snapshot(restored)
    require(restored.get_vocab_size() == 47 and model.get_vocab_size() == 32, "restore must reload config.json")

    document["text_config"]["candidate_topk_blocks"] = 4
    write(document)
    measure_one("caller.restore-too-few-blocks", lambda: restored.__setstate__(state.copy()))
    observed["caller.partial-state"] = snapshot(restored)
    envs.DEEPINFER_USE_NEXTN_DECODE = 4
    measure_one("caller.invalid-width-before-capacity", config)
    envs.DEEPINFER_USE_NEXTN_DECODE = 0
    write(checkpoint())
    measure_one("caller.width-zero-too-few-blocks", config)
    caller_counts = counts - before
    if counts:
        require(furnace_starts[PRODUCT[2]] > 0, ("target driver did not start", furnace_starts))
    return dict(rows=observed, dispatch=dict(counts), caller_dispatch=dict(caller_counts),
                furnace_starts=dict(furnace_starts), origins=origins,
                torch=torch.__version__, optimized=not __debug__)


def stage(root, source, project, shared):
    for name in (*CALLERS, *(PRODUCT if project else (MODULE + ".py",)), *(SHARED if project else ())):
        if project and name not in CALLERS:
            origin = project / name
            if not origin.exists() and name in SHARED and shared:
                origin = shared / name
        else:
            origin = source / name
        dest = root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(origin, dest)


def signature(path):
    return sha256(path.read_bytes()).hexdigest()


def run(staged, work, output, furnace):
    env = dict(os.environ)
    if furnace:
        env["DEEPINFER_DAO_FURNACE"] = str(furnace)
    command = [sys.executable, "-I", "-B"]
    if not __debug__:
        command.append("-O")
    subprocess.run([*command, str(Path(__file__).resolve()), "--worker", str(staged), "--report", str(output)],
                   cwd=work, env=env, check=True, timeout=240)
    return json.loads(output.read_text())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", "--original", type=Path, help="sealed DeepInfer root")
    p.add_argument("--project", type=Path, help="candidate DeepInfer root, omit for a sealed-only run")
    p.add_argument("--shared", type=Path, help="optional location of already delivered Dao shared runtime files")
    p.add_argument("--furnace", type=Path)
    p.add_argument("--canon", type=Path, help="pinned language manual for receipt signing")
    p.add_argument("--report", type=Path)
    p.add_argument("--list-sources", action="store_true", help="list required sealed source paths")
    p.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.list_sources:
        print("\n".join((*CALLERS, MODULE + ".py")))
        return
    if args.report is None:
        p.error("supply --report")
    if args.worker:
        args.report.write_text(json.dumps(measure(args.worker), ensure_ascii=False, indent=2) + "\n")
        return
    if args.furnace is None and os.environ.get("DEEPINFER_DAO_FURNACE"):
        args.furnace = Path(os.environ["DEEPINFER_DAO_FURNACE"])
    if not args.source or (args.project and not args.furnace):
        p.error("supply --source, and --furnace when using --project")
    source = args.source.resolve()
    furnace = args.furnace.resolve() if args.furnace else None
    with tempfile.TemporaryDirectory(prefix="diyong-model-config-") as tmp:
        work = Path(tmp).resolve()
        expected_dir, candidate_dir = work/"sealed", work/"dao"
        stage(expected_dir, source, None, None)
        sealed_cwd, candidate_cwd = work / "sealed-input", work / "candidate-input"
        sealed_cwd.mkdir()
        candidate_cwd.mkdir()
        expected = run(expected_dir, sealed_cwd, work/"sealed.json", None)
        report = dict(sealed_sha256=signature(source/(MODULE+".py")), torch=expected["torch"],
                      optimized=expected["optimized"], cases=len(expected["rows"]), rows=expected["rows"],
                      callers_sha256={name: signature(source/name) for name in CALLERS})
        if args.project:
            project = args.project.resolve()
            if args.shared:
                stage(candidate_dir, source, project, args.shared.resolve())
            else:
                candidate_dir = project
            actual = run(candidate_dir, candidate_cwd, work/"dao.json", furnace)
            for key, value in expected["rows"].items():
                require(actual["rows"].get(key) == value, (key, value, actual["rows"].get(key)))
            require(expected["rows"].keys() == actual["rows"].keys(), "observation names")
            require(set(actual["caller_dispatch"]) == {"get_max_nextn", "load_model_config", "validate_candidate_block_capacity"},
                    ("real caller did not enter every Dao function", actual["caller_dispatch"]))
            report.update(verification_ok=True, dispatch=actual["dispatch"], caller_dispatch=actual["caller_dispatch"],
                          direct_project_import=not bool(args.shared), loaded_from=actual["origins"],
                          furnace_starts=actual["furnace_starts"], project_root=str(project),
                          furnace_sha256=signature(furnace), product_sha256={name: signature(candidate_dir/name)
                          for name in (*PRODUCT, *SHARED)})
        if args.canon:
            report["canon_sha256"] = signature(args.canon)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps({k:v for k,v in report.items()
                          if k in {"cases", "torch", "optimized", "dispatch", "caller_dispatch", "verification_ok"}}))


if __name__ == "__main__":
    main()
