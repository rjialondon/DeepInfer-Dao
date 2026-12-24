"""Load real two-shard BF16 weights through text and vision-language CPU fixtures."""
from contextlib import ExitStack, contextmanager
import gc
import hashlib
import importlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import patch

import torch
from torch import nn

PROCESSOR = "deepinfer/hugging_face/processor.py"
FILES = (
    "deepinfer/model_executor/models/v4_modules/builder.py",
    "deepinfer/model_executor/models/vision_encoder/mlp_projector.py",
    "deepinfer/model_executor/models/vision_encoder/vl_aligner.py",
    PROCESSOR, "deepinfer/multimodal_tokens.py",
)
# The two-shard fixture exercises both constructors. Pin the delivered files separately
# while the original manifest continues to cover their frozen Python versions.
VISION_MODULES = (*FILES[1:3], "deepinfer/model_executor/models/deepseek_vl.py")
VISION_FILES = {
    "deepinfer/model_executor/models/deepseek_vl.py":
        "380516646615683b87c96a3eb44b8e5a8deae4a185e6fa2bc1b944b307252a7f",
    "deepinfer/model_executor/models/deepseek_vl.dao":
        "d372f43f2ed376f8bb78f2f63d731aeb74e6e84f5694eddcafeceec83a72a464",
    "deepinfer/model_executor/models/vision_encoder/mlp_projector.py":
        "ea24cba4834edbcb2b84ea79f6e4edabb73c4fb4f97321e72bce8f0c391e7571",
    "deepinfer/model_executor/models/vision_encoder/mlp_projector.dao":
        "f2b999e4d25e289c53408e97f7aec398216961b78b32addd5103725b63f3e6e4",
    "deepinfer/model_executor/models/vision_encoder/vl_aligner.py":
        "aa6220c0a89aeb84be257846631f31a41d382ea4b037f41d070f5a22d05ef99a",
    "deepinfer/model_executor/models/vision_encoder/vl_aligner.dao":
        "2633f3570dc7be5dc9351929ba187d2124678bc655466f5f1898f469b7aa12e9",
    "deepinfer/ve/processor/_segment_runtime.py":
        "6ac595a3b68ff6de943c2c14a77ac70812e1e891325508af0b6338bba2c30dfe",
}


def verify_vision(project):
    for name, digest in VISION_FILES.items():
        if hashlib.sha256((project / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected vision component: {name}")


INDEX = "model.safetensors.index.json"
SHARDS = ["part-one.safetensors", "part-two.safetensors"]
SIZES = {"embed.weight": (6,4), "image_start": (4,), "image_end": (4,), "image_newline": (4,),
         "head.weight": (6,4), "norm.weight": (4,), "vision.norm.weight": (4,),
         "aligner.w1.weight": (4,4), "aligner.w1.bias": (4,), "aligner.w2.weight": (4,4), "aligner.w2.bias": (4,)}


def config(api):
    gpt = dict(num_hidden_layers=0, hidden_size=4, vocab_size=6, max_num_seqs=2, max_num_batched_tokens=5,
               use_fp4_sparse_kv=False, mxfp4=False, engram=None, use_rope=True, attention_dropout=0.,
               hc_shifted=True, hc_enabled=True, hc_dynamic=True, hc_mult=2, hc_eps=1e-6, hc_rms_after_fn=False,
               hc_norm_group_size=1, max_position_embeddings=32, rms_norm_eps=0.01, is_exp_norm=False,
               moe=dict(n_routed_experts=2,moe_intermediate_size=4), num_nextn_predict_layers=0)
    project = dict(projector_type="downsample_mlp_gelu", input_dim=4, hidden_size=4, depth=2, downsample_ratio=1)
    return api.AttrDict(gpt=gpt, dtype=torch.bfloat16, vision={"params":{}}, mlp_projector={"params":project},
                        vl_aligner={"vision":{"params":{"patch_size":2}}, "aligner":{"params":project}})


def write_checkpoint(folder, *, row_delta=0, wrong_shape=False, wrong_dtype=False, omit=None):
    from safetensors.torch import save_file
    shards = [{}, {}]
    index, expected = {}, {}
    for i, (name, shape) in enumerate(SIZES.items()):
        value = torch.arange(torch.Size(shape).numel(),dtype=torch.float32).reshape(shape).add(2*i).to(torch.bfloat16)
        if name == "embed.weight":
            value[2].add_(row_delta)
        expected[name] = value
        if name == omit:
            continue
        actual = value
        if name == "head.weight" and wrong_shape:
            actual = value[:5]
        if name == "norm.weight" and wrong_dtype:
            actual = value.float()
        # Alternate the optional model. prefix between the index and tensor header.
        shards[i % 2][("model." if i % 2 else "") + name] = actual
        index[("" if i % 2 else "model.") + name] = SHARDS[i % 2]
    for shard, filename in zip(shards, SHARDS):
        save_file(shard, folder/filename)
    (folder/INDEX).write_text(json.dumps({"weight_map":index}))
    (folder/"config.json").write_text(json.dumps({"model_type":"deepseek_v41","image_token_id":60,"vision_config":
        {"patch_size":2,"downsample_ratio":1,"max_image_tokens":16,"min_pixels":4,"max_wh_ratio":2}}))
    return expected


def module_for(name, **symbols):
    result = ModuleType(name)
    result.__dict__.update(symbols)
    return result


@contextmanager
def scoped_modules(entries):
    absent = object()
    saved = {name:sys.modules.get(name,absent) for name in entries}
    sys.modules.update(entries)
    try:
        yield
    finally:
        for name,old in saved.items():
            if old is absent:
                sys.modules.pop(name,None)
            else:
                sys.modules[name]=old


def install(api, stack, rel):
    name = ".".join(Path(rel).with_suffix("").parts)
    # Keep this two-shard fixture on the reference image policy. check_processor exercises the live factory.
    path = (api._sealed_root if rel == PROCESSOR else api._project_root) / rel
    mod = module_for(name, __file__=str(path), __package__=name.rpartition(".")[0])
    stack.enter_context(scoped_modules({name:mod}))
    exec(compile(path.read_bytes(),str(path),"exec"),vars(mod))
    return mod


class MiniVision(nn.Module):
    """Reduced encoder with one learned RMS weight and the runtime's two required attributes."""
    def __init__(self):
        super().__init__()
        self.fc_norm = nn.Module()
        self.fc_norm.weight = nn.Parameter(torch.ones(4))
        self.patch_size = 2

    def initialize_runtime(self):
        self.initialized = True


class CPUDevices:
    def __getattr__(self, name):
        return getattr(torch, name)

    def zeros(self,*args,**kw):
        if "device" in kw:
            kw["device"]=self.device(kw["device"])
        return torch.zeros(*args,**kw)

    def device(self, *args):
        device = torch.device(*args)
        return torch.device("cpu") if device.type == "cuda" else device


@contextmanager
def patches(api, audit):
    vmod = "deepinfer.model_executor.models.vision_encoder."
    with ExitStack() as s:
        def set_(obj, attr, val):
            s.enter_context(patch.object(obj, attr, val, create=True))
        s.enter_context(scoped_modules({
            vmod+"vit":module_for(vmod+"vit",VisionTransformer=MiniVision,_linear=torch.nn.functional.linear),
            vmod+"downsample":module_for(vmod+"downsample",downsample_with_metadata=None),
            "deepinfer.model_executor.layers.tilelang_ops.image_embed_ops":module_for("image_embed_ops",batch_downsample=None,replace_input_embeds=None),
        }))
        install(api,s,FILES[4])
        install(api,s,FILES[1])
        tuner = install(api,s,FILES[2])
        set_(api._vl,"VisionLanguageInstructTuner",tuner.VisionLanguageInstructTuner)
        processor = install(api,s,FILES[3])
        set_(api._vl,"load_processor_config",processor.load_processor_config)
        # Real processor reads HF config and sets transform parameters. Image decoding is outside this case.
        set_(api._vl,"build_mm_processor",lambda conf:NS(image_processor=NS(image_transform=NS(**conf["image_transform"]),dtype=torch.bfloat16)))
        install(api,s,FILES[0])
        real_build = api.build_model_on_meta
        real_load = api.load_hf_checkpoint
        def build(cfg):
            gpt = real_build(cfg)
            state = {n: p.is_meta for n,p in gpt.named_parameters()}
            assert all(meta == n.startswith("module.module.") for n, meta in state.items()), state
            assert len(state) == len(SIZES)
            audit["build"] = {"meta":sum(state.values()),"vision_cpu":sum(not m for m in state.values())}
            if audit.get("add_ties"):
                owner, head = gpt.module.module
                extra = nn.Module()
                extra.emb, extra.shared_head = nn.Module(), nn.Module()
                extra.emb.tok_emb, extra.shared_head.head = nn.Module(), nn.Module()
                for layer, original in [(extra.emb.tok_emb,owner.emb.tok_emb),(extra.shared_head.head,head.shared_head.head)]:
                    layer.weight = nn.Parameter(original.weight.detach().clone())
                    layer.weight.layer_id = 9
                gpt.module.module.append(extra)
            return gpt
        def load(gpt, *, hf_dir, hf_coverage):
            real_load(gpt,hf_dir=hf_dir,hf_coverage=hf_coverage)
            audit["read"] = {n:p for n,p in gpt.named_parameters()}
            audit["aliases"] = dict(hf_coverage.aliases)
            assert all(not p.is_meta and p.device.type=="cpu" and not p.requires_grad for p in audit["read"].values())
            for n,owner in hf_coverage.aliases.items():
                a,b = audit["read"][n],audit["read"][owner]
                assert a is not b and a.data_ptr()==b.data_ptr() and a.layer_id==9 and b.layer_id in (-1,0)
        set_(api,"build_model_on_meta",build)
        set_(api,"load_hf_checkpoint",load)
        set_(api._loader,"torch",CPUDevices())
        set_(sys.modules[api.HFModelParameters.__module__],"torch",CPUDevices())
        group=NS(rank=lambda:0,size=lambda:1)
        for attr in ("context_parallel_group","expert_parallel_group"):
            set_(api.PG,attr,lambda:group)
        for key,val in {"USE_NEXTN_DECODE":0,"SAMPLER_FORCE_TOPK":0,"MAX_TOP_LOGPROBS":0,
                        "YOCO_PREFILL_TRUNCATION_MODE":"off","PREFILL_STORE_EXTRA_STATE":False,
                        "OVERRIDE_NUM_EXTRA_EXPERTS":0}.items():
            set_(api.envs,"DEEPINFER_"+key,val)
        for name in ("synchronize","reset_peak_memory_stats","empty_cache"):
            set_(torch.cuda,name,lambda:None)
        set_(torch.cuda,"memory_allocated",lambda:0)
        set_(torch.cuda,"current_device",lambda:0)
        # The sealed outer loader checks every learned parameter. Only this one guard maps CPU to the
        # expected device; extraction separately checks actual device, dtype and alias relationships.
        actual_cuda = torch.Tensor.is_cuda
        def check_device(t):
            if sys._getframe(1).f_code is api._loader.get_model.__code__:
                audit["guard"] = audit.get("guard",0)+1
                return t.device.type=="cpu"
            return actual_cuda.__get__(t)
        set_(torch.Tensor,"is_cuda",property(check_device))
        def gather(w, idx):
            rows = w[idx.clamp(0,w.size(0)-1).long()]
            return rows.masked_fill(((idx<0)|(idx>=w.size(0))).unsqueeze(-1),0)
        set_(sys.modules[api.VocabParallelEmbedding.__module__],"gather",gather)
        set_(api,"torch",CPUDevices())
        s.enter_context(torch.random.fork_rng(devices=[]))
        torch.manual_seed(261202)
        yield


def caller(api, folder, cfg, skip=False, arch="DeepseekV41ForCausalLM"):
    runner = object.__new__(api._runner.ModelRunner)
    runner.model_config = NS(dtype=cfg.dtype,model=str(folder),model_cfg=cfg,architecture=arch,runtime_max_model_len=32)
    runner.is_driver_worker, runner.block_size = True, 128
    runner.parallel_config = NS(engine_type=api.EngineType.NORMAL)
    runner.load_model(skip_load=skip)
    assert runner.max_num_blocks==64 and runner.yoco_prefill_truncation_mode=="off"
    return runner.model


def observe(api, model, expected, audit, vl):
    assert model.cfg.max_num_decoding_tokens==2 and model.cfg.max_num_prefilling_tokens==5
    assert model.hc_enabled and model.hc_shifted and model.MTP_module is None
    assert model.model.num_layers==0 and isinstance(model.sampler,api.Sampler)
    assert model.model_metadata.is_vl==vl
    read = audit["read"]
    mapping = sys.modules["deepinfer.hugging_face.names"].hf_to_model
    for n, value in expected.items():
        cm = mapping(n,n_layer=0)
        assert torch.equal(read[cm],value) and read[cm].dtype==torch.bfloat16, n
    runtime = {"embed.weight":model.model.embed_tokens.weight, "head.weight":model.lm_head.weight, "norm.weight":model.model.output_norm.weight}
    if vl:
        assert not model.training and all(not p.requires_grad for p in model.parameters())
        assert audit["guard"]==len(list(model.named_parameters()))
        tuner=model.vision_language_tuner
        assert tuner.visual_encoder.initialized and tuner.patch_size==2
        assert (tuner.pixel_mean,tuner.pixel_std,tuner.pad_color)==(0.5,0.5,127.)
        assert torch.equal(tuner.special_embeds, torch.stack([expected[n] for n in ("image_newline","image_start","image_end")]))
        runtime.update({"vision.norm.weight":tuner.visual_encoder.fc_norm.weight,"aligner.w1.weight":tuner.aligner.layers[0].weight,
                        "image_end":tuner.params.image_end})
    for name, p in runtime.items():
        assert p.untyped_storage().data_ptr()==read[mapping(name,n_layer=0)].untyped_storage().data_ptr(),name
    ids=[2,-1,5,6,0]
    rows=model.model.embed_input_ids(None,NS(is_prompt=False,input_ids=torch.tensor(ids,dtype=torch.int32)))
    expected_rows = [expected["embed.weight"][i].tolist() if 0<=i<6 else [0.]*4 for i in ids]
    actual_rows = rows.tolist()
    assert actual_rows == expected_rows
    choices = (rows.float() @ model.lm_head.weight.float().T).tolist()
    reference = [[sum(a*b for a,b in zip(row,h)) for h in expected["head.weight"].tolist()] for row in expected_rows]
    assert choices==reference
    return {"rows":actual_rows,"dot_loaded_head":choices[0], "meta_build":audit["build"],"tied_storage":audit["aliases"],
            "runtime_same_storage":sorted(runtime),"parameters":len(read),"cpu_device_guards":audit.get("guard",0),
            "class":type(model).__name__}


def run(api):
    from safetensors import __version__ as safe_version
    out={"safetensors":safe_version}
    with TemporaryDirectory(prefix="deepinfer-deepseek-shards-") as tmp:
        folder=Path(tmp)
        audit={}
        with patches(api,audit):
            for key,vl,delta,ties in (("text",False,0,True),("vl_runner",True,0,False),("changed_one_row",True,16,False)):
                audit.clear()
                audit["add_ties"]=ties
                expected=write_checkpoint(folder,row_delta=delta)
                if vl:
                    hashes=[hashlib.sha256((folder/f).read_bytes()).hexdigest() for f in SHARDS]
                    if delta:
                        assert hashes[0]!=baseline[0] and hashes[1]==baseline[1]
                        out["checkpoint_digests"]={"before":baseline,"after":hashes}
                    else:
                        baseline=hashes
                cfg=config(api)
                model=caller(api,folder,cfg) if vl else api.DeepseekForCausalLM.load_model(str(folder),cfg)
                out[key]=observe(api,model,expected,audit,vl)
                assert api.eplb.current() is not None
                del model
                gc.collect()
                assert api.eplb.current() is None
            assert out["changed_one_row"]["rows"][0]!=out["vl_runner"]["rows"][0]
            assert out["changed_one_row"]["rows"][1:]==out["vl_runner"]["rows"][1:]
            assert out["changed_one_row"]["dot_loaded_head"]!=out["vl_runner"]["dot_loaded_head"]
            out["failures"]={}
            for mode,exc,part in (("bad_arch",ValueError,"not supported"),("broken",ValueError,"unreadable"),
                                  ("missing_shard",FileNotFoundError,"missing shards"),("ambiguous",ValueError,"ambiguous"),
                                  ("no_head",RuntimeError,"未覆盖"),("shape",ValueError,"HF shape"),("dtype",ValueError,"HF dtypes"),
                                  ("bad_processor",ValueError,"model_type=deepseek_v41")):
                audit.clear()
                write_checkpoint(folder,wrong_shape=mode=="shape",wrong_dtype=mode=="dtype",omit="head.weight" if mode=="no_head" else None)
                if mode=="broken":
                    (folder/SHARDS[1]).write_bytes(b"invalid")
                if mode=="missing_shard":
                    (folder/SHARDS[1]).unlink()
                if mode=="ambiguous":
                    index=json.loads((folder/INDEX).read_text())
                    index["weight_map"]["embed.weight"]=SHARDS[0]
                    (folder/INDEX).write_text(json.dumps(index))
                if mode=="bad_processor":
                    (folder/"config.json").write_text('{"model_type":"other"}')
                prior=torch.get_default_dtype()
                try:
                    caller(api,folder,config(api),arch="OtherArchitecture" if mode=="bad_arch" else "DeepseekV41ForCausalLM")
                except exc as e:
                    assert part in str(e),str(e)
                    message=str(e).replace(str(folder),"<checkpoint>")
                else:
                    raise AssertionError(mode)
                assert torch.get_default_dtype()==prior and api.eplb.current() is None
                assert ("build" in audit)==(mode in {"shape","dtype","no_head"})
                out["failures"][mode]=[exc.__name__,message,"build" in audit]
            audit.clear()
            expected=write_checkpoint(folder)
            model=caller(api,folder,config(api))
            out["retry"]=observe(api,model,expected,audit,True)
            del model
            gc.collect()
            assert api.eplb.current() is None
            # Keep an actual loaded instance live while the second constructor is rejected.
            # Older and partially constructed instances share the process-global EPLB registration.
            audit.clear()
            owner=caller(api,folder,config(api))
            original_manager=api.eplb.current()
            assert original_manager is not None
            try:
                caller(api,folder,config(api))
            except AssertionError as exc:
                assert str(exc)=="EPLB is already initialized",str(exc)
            else:
                raise AssertionError("duplicate runtime accepted")
            gc.collect()
            assert api.eplb.current() is None
            assert torch.equal(owner.lm_head.weight,expected["head.weight"])
            successor=caller(api,folder,config(api))
            assert api.eplb.current() is not None and api.eplb.current() is not original_manager
            del owner
            gc.collect()
            assert api.eplb.current() is None
            assert torch.equal(successor.lm_head.weight,expected["head.weight"])
            out["overlapping_lifetimes"]={"second_constructor":"EPLB is already initialized",
                 "after_failed_destructor":"no_manager_with_first_model_alive",
                 "after_retry":"new_manager","after_first_model_destructor":"no_manager_with_retry_model_alive"}
            del successor
            gc.collect()
            (folder/INDEX).unlink()
            for p in SHARDS:
                (folder/p).unlink()
            audit.clear()
            model=caller(api,folder,config(api),skip=True)
            assert "build" in audit and "read" not in audit and not model.training
            assert torch.isfinite(model.lm_head.weight).all() and model.lm_head.weight.count_nonzero() > 0
            out["skip_without_checkpoint"]={"parameters":len(list(model.parameters())),"eval":not model.training,
                                            "frozen":all(not p.requires_grad for p in model.parameters()),"build":audit["build"]}
            del model
            gc.collect()
            assert api.eplb.current() is None
    return out


def tied_write_order(module):
    """Two names target the same storage. Sorted loading must write z last."""
    from safetensors.torch import save_file

    model = nn.Module()
    model.a = nn.Module()
    model.z = nn.Module()
    model.a.weight = nn.Parameter(torch.zeros(1))
    model.z.weight = model.a.weight
    data = {"z.weight": torch.tensor([9.0]), "a.weight": torch.tensor([1.0])}
    coverage = module.HFCoverage(weight_map={key: "shared.safetensors" for key in data},
                                 tensors={key: (key,) for key in data})
    with TemporaryDirectory(prefix="deepinfer-tied-order-") as tmp:
        save_file(data, Path(tmp) / "shared.safetensors")
        stats = module.load_covered_params(model, coverage, hf_dir=Path(tmp))
    assert stats["params"] == 2 and model.a.weight is model.z.weight
    assert model.a.weight.item() == 9.0
    return model.a.weight.item()


def text_coverage(module):
    suffixes = ["\ue001", "\udfff", "\ud800\ue000", "\ue000\ud800", "\ud7ff", "\ud800", "\ue000", "\U0010ffff"]
    keys = ["layers.0." + suffix for suffix in suffixes]
    index = dict(zip(keys, reversed(suffixes)))
    cov = module.build_coverage(index, gpt_cfg=NS(num_hidden_layers=2))
    assert cov.weight_map is index
    groups = module._group_by_shard(index, [keys[2], keys[4], keys[2], keys[0]])
    try:
        module._shard_of(index, "model.missing\ud800\ue000")
    except KeyError as exc:
        missing = exc.args
    else:
        raise AssertionError("Missing shard name resolved")
    # JSON escapes preserve even unpaired surrogates in the cross-platform report.
    return json.dumps({"ordered": list(cov.tensors.items()), "model_names": sorted(cov.model_names()),
                       "shards": list(groups.items()), "missing": missing}, ensure_ascii=True)


def decimal_coverage(module):
    """Match CPython's current Unicode digits, integer limit and exception arguments."""
    from check_attention import digest

    def expert(prefix, index, *, paired=True):
        names = [f"{prefix}.ffn.experts.{index}.{which}.weight" for which in ("w1", "w2", "w3")]
        return names + [name.removesuffix(".weight") + ".scale" for name in names] if paired else names

    cases = [
        ("lowered", 640, ["layers." + "0"*641 + ".q"], 2),
        ("default", sys.int_info.default_max_str_digits, ["layers." + "0"*4301 + ".q"], 2),
        ("raised", 5000, ["layers." + "0"*4301 + ".q"], 2),
        ("disabled", 0, ["layers." + "0"*4301 + ".q"], 2),
        ("wide-layer-count", 640, ["head.weight"], 10**650),
        ("unused-wide-layer-count", 640, ["embed.weight"], 10**650),
        ("expert", 640, expert("layers.0", "0"*641), 2),
        ("unpaired-expert", 640, expert("layers.0", "0"*641, paired=False), 2),
        ("engram", 640, ["layers." + "0"*641 + ".engram.embed." + suffix for suffix in ("weight", "scale")], 2),
        ("unicode", 4300, ["layers.𐵀.q", "layers.٣.q"] + expert("layers.𐵀", "𐵀"), 2),
    ]
    observations = {}
    old_limit = sys.get_int_max_str_digits()
    try:
        for label, limit, names, n_layer in cases:
            sys.set_int_max_str_digits(limit)
            cfg = NS(num_hidden_layers=n_layer, moe=NS(n_routed_experts=1))
            index = dict.fromkeys(names, "part.safetensors")
            try:
                cov = module.build_coverage(index, gpt_cfg=cfg)
            except ValueError as exc:
                observations[label] = {"type": type(exc).__name__, "arguments": list(exc.args)}
            else:
                assert cov.weight_map is index
                observations[label] = {kind: digest(getattr(cov, kind))
                                       for kind in ("tensors", "expert_tensors", "engram_tables")}
    finally:
        sys.set_int_max_str_digits(old_limit)
    return observations


def compare_weight_loaders(project, original, names_project=None):
    """Keep the same model, runner and checkpoint fixtures while selecting the weight loader."""
    from collections import Counter
    import os

    from check_attention import digest, sha
    from deepseek_checks import loader

    relative = Path("deepinfer/hugging_face")
    files = ("weights.py", "weights.dao", "names.dao", "_weights_runtime.py", "_weights_reader.py",
             "_weights_experts.py", "_weights_engram.py")
    expected_source = "7d2cbad153411ee5876278bf90c970944f5ccc05700fbe67f1d0a246d7ae321d"
    if sha(original / relative / "weights.py") != expected_source:
        raise ValueError("Select the original weights.py from the e52cbdd baseline")
    observations, calls, tied = {}, Counter(), {}
    hf = "deepinfer.hugging_face"
    for label, root in (("reference", original), ("installed", project)):
        options = {"weights_project": root}
        if names_project is not None:
            options["names_project"] = original if label == "reference" else names_project
        with loader.loaded(project, original, **options) as api:
            module = importlib.import_module(hf + ".weights")
            loading = importlib.import_module(hf + ".loading")
            names = importlib.import_module(hf + ".names")
            for symbol in ("hf_layer_module_prefix", "hf_to_model", "resolve_hf_name", "scale_name"):
                assert getattr(module, symbol) is getattr(names, symbol)
            assert Path(module.__file__).resolve() == root / relative / "weights.py"
            assert loading.build_coverage is module.build_coverage and loading._TensorReader is module._TensorReader
            tied[label] = tied_write_order(module)
            if label == "reference":
                observations[label] = run(api)
                observations[label]["hf_decimal_coverage"] = decimal_coverage(module)
                observations[label]["hf_text_transport"] = text_coverage(module)
                continue
            for filename in files:
                path = project / relative / filename
                if filename.endswith(".py"):
                    loaded = importlib.import_module(hf + "." + path.stem)
                    assert Path(loaded.__file__).resolve() == path
                assert path.is_file()
            assert module._MODULE == project / relative / "weights.dao"
            real_call = module.call

            def observe_call(path, symbol, args, host):
                assert path == module._MODULE
                calls[symbol] += 1
                return real_call(path, symbol, args, host)

            with patch.object(module, "call", observe_call):
                observations[label] = run(api)
                observations[label]["hf_decimal_coverage"] = decimal_coverage(module)
                observations[label]["hf_text_transport"] = text_coverage(module)
    assert observations["reference"] == observations["installed"]
    required = {"build_coverage", "load_covered_params", "_api_group_by_shard", "model_names", "log_load_phase"}
    assert required <= calls.keys(), calls
    results = observations["installed"]
    return {
        "verification_ok": True,
        "tied_write_order": tied,
        "source_sha256": {str(relative / "weights.py"): expected_source},
        "runtime_sha256": {str(relative / name): sha(project / relative / name) for name in files},
        "furnace_sha256": sha(Path(os.environ["DEEPINFER_DAO_FURNACE"]).resolve()),
        "called_module": str(relative / "weights.py"),
        "dao_calls": dict(sorted(calls.items())),
        "groups": {name: digest(result) for name, result in sorted(results.items())},
        "source_observations": results,
    }


def compare_loading(project, original, weight_reference=None):
    """Switch only loading.py in the public model and compare checkpoint results and errors."""
    from collections import Counter
    import os
    import shutil

    from check_attention import digest, sha
    from deepseek_checks import loader

    relative = loader.HF_LOADING
    baseline_hash = "d65964296fcf69e6b80e958e45bf5d99ac6b8e6f0c667ffef1ed5788757cf414"
    if sha(original / relative) != baseline_hash:
        raise ValueError("The reference loading.py differs from the sealed checkpoint loader")

    components = {"weights_project": project, "names_project": project}
    if weight_reference is None:
        with loader.loaded(project, original, **components) as api:
            reference = run(api)
    else:
        # These two standalone weight-library groups are outside the model fixture.
        reference = {k: v for k, v in weight_reference.items() if k not in {"hf_decimal_coverage", "hf_text_transport"}}

    entries = ("prepare_hf_coverage", "cover_tied_parameters", "validate_hf_shapes")
    calls = Counter()
    with loader.loaded(project, original, loading_project=project, **components) as api:
        hf = importlib.import_module("deepinfer.hugging_face")
        validation = hf.loading
        runtime = importlib.import_module("deepinfer.hugging_face._loading_runtime")
        assert Path(validation.__file__).resolve() == project / relative
        assert Path(runtime.__file__).resolve() == project / relative.with_name("_loading_runtime.py")
        assert all(getattr(hf, name) is getattr(validation, name) for name in entries)
        assert validation.build_coverage is hf.weights.build_coverage and validation.resolve_hf_name is hf.names.resolve_hf_name
        assert validation._dao_invoke is runtime.invoke
        invoke = runtime.invoke

        def observe(namespace, name, arguments):
            assert namespace is vars(validation)
            if name in entries:
                calls[name] += 1
            return invoke(namespace, name, arguments)

        with patch.object(validation, "_dao_invoke", observe):
            observed = run(api)
        assert calls.keys() == set(entries), calls
        driver = project / relative.with_name("_loading_driver.dao")
        furnace = Path(shutil.which(os.environ["DEEPINFER_DAO_FURNACE"])).resolve()
        processes = [session.proc for session in runtime._host._SESSIONS if not session.closed]
        assert processes and all(p.args == [str(furnace), str(driver)] for p in processes)

    assert observed == reference
    files = ("loading.py", "loading.dao", "_loading_runtime.py", "_loading_driver.dao")
    return {
        "matched": True,
        "reference_sha256": baseline_hash,
        "runtime_sha256": {str(relative.with_name(name)): sha(project / relative.with_name(name)) for name in files},
        "driver": str(driver.relative_to(project)),
        "furnace_sha256": sha(furnace),
        "dao_calls": dict(sorted(calls.items())),
        "group_digests": {name: digest(value) for name, value in sorted(observed.items())},
        "loaded_dot": [observed[case]["dot_loaded_head"][0] for case in ("vl_runner", "changed_one_row", "retry")],
        "tied_storage": observed["text"]["tied_storage"],
        "failures": observed["failures"],
    }


def compare_names(project, original):
    """Exercise the installed name mapper and a real shard with an alternate HF header key."""
    from contextlib import nullcontext
    from safetensors.torch import save_file
    from . import loader

    relative = Path("deepinfer/hugging_face/names.py")
    results = []
    with TemporaryDirectory(prefix="hf-names-") as tmp:
        folder = Path(tmp)
        tensor = torch.tensor([[2., 7.], [13., 19.]], dtype=torch.bfloat16)
        save_file({"embed.weight": tensor}, folder / SHARDS[0])
        index = {"model.embed.weight": SHARDS[0]}
        (folder / INDEX).write_text(json.dumps({"weight_map": index}))
        for selected in (original, project):
            with loader.loaded(project, original, weights_project=project, names_project=selected) as api:
                names = importlib.import_module("deepinfer.hugging_face.names")
                loading = importlib.import_module("deepinfer.hugging_face.loading")
                assert Path(names.__file__).resolve() == selected / relative
                assert loading.resolve_hf_name is names.resolve_hf_name
                tracing = patch.object(names, "_invoke", wraps=names._invoke) if selected == project else nullcontext()
                with tracing as dispatch:
                    values = {
                        "vision": names._vision_to_model("vision.blocks.0.attn.wqkv.weight"),
                        "mtp": names.hf_to_model("model.mtp.０.main_proj.weight", n_layer=4),
                        "tied": names.hf_to_model("mtp.0.head.weight", n_layer=4),
                        "layer": names.hf_layer_module_prefix("layers.١٢", n_layer=4),
                        "wide_mtp": names.hf_layer_module_prefix("mtp.3", n_layer=1 << 100),
                        "scale": names.scale_name("x\0.weight"),
                        "encoded_text": names.scale_name("\ud800\ue000\ue800.weight") == "\ud800\ue000\ue800.scale",
                        "unicode_version": names.hf_to_model("mtp.\U00010d40.q", n_layer=3),
                        "resolved": names.resolve_hf_name("model.head.weight", {"head.weight"}),
                    }
                    for key, fn, args, kwargs in (
                        ("bad_prefix", names.hf_layer_module_prefix, ("layers.2\n",), {"n_layer": 1}),
                        ("missing", names.resolve_hf_name, ("a\0b", ()), {}),
                    ):
                        try:
                            fn(*args, **kwargs)
                        except (KeyError, ValueError) as exc:
                            values[key] = [type(exc).__name__, list(exc.args)]
                        else:
                            raise AssertionError(f"Expected rejection for {key}")
                    if dispatch is not None:
                        direct = sorted({call.args[0] for call in dispatch.call_args_list})
                        dispatch.reset_mock()
                    coverage = loading.prepare_hf_coverage(config(api).gpt, hf_dir=folder)
                    param_name = "module.module.0.emb.tok_emb.weight"
                    loading.validate_hf_shapes({param_name: nn.Parameter(tensor.clone())}, coverage, hf_dir=folder)
                    with loading._TensorReader(folder, index) as reader:
                        actual = reader.read("model.embed.weight", torch.device("cpu"))
                    assert torch.equal(tensor, actual)
                    values["loaded"] = [coverage.tensors[param_name], actual.tolist()]
                    if dispatch is not None:
                        calls = [call.args[0] for call in dispatch.call_args_list]
                        assert direct == ["_vision_to_model", "hf_layer_module_prefix", "hf_to_model", "resolve_hf_name", "scale_name"]
                        assert calls == ["resolve_hf_name", "hf_to_model", "resolve_hf_name"], calls
                assert values["encoded_text"]
                results.append(values)
    assert results[0] == results[1]
    return {"matched": True, "observations": results[1], "direct_dao_entries": direct, "shard_dao_calls": calls,
            "source_sha256": hashlib.sha256((original / relative).read_bytes()).hexdigest(),
            "module_sha256": hashlib.sha256((project / relative.with_suffix(".dao")).read_bytes()).hexdigest(),
            "facade_sha256": hashlib.sha256((project / relative).read_bytes()).hexdigest(),
            "runtime_sha256": hashlib.sha256((project / relative.with_name("_weights_runtime.py")).read_bytes()).hexdigest()}


if __name__ == "__main__":
    import argparse

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--names-project", type=Path)
    parser.add_argument("--loading", action="store_true", help="compare the checkpoint validation entry points")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.loading:
        report = compare_loading(args.project.resolve(), args.original.resolve())
    else:
        report = compare_weight_loaders(args.project.resolve(), args.original.resolve(),
                                        args.names_project.resolve() if args.names_project else None)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
