"""Compare cross-layer topology through the V4 cache, model metadata and parameter builder."""
import argparse
import ast
from collections import Counter
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
import hashlib
import importlib.util
import json
import logging
import os
from pathlib import Path
import shutil
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch


V4 = Path("deepinfer/model_executor/models/v4_modules")
PKG = ".".join(V4.parts)
LAYER_UTILS = "deepinfer/model_executor/layer_utils.py"
CONFIG_LOADER = "deepinfer/model_config_loader.py"
CACHE_COMMON = "deepinfer/model_executor/layers/tilelang_ops/cache_common.py"
SOURCE_SHA = {
    str(V4 / "cross_layer.py"): "250c1815a4ccb286d040c5c2773f337d7fee03b645f13004c7cdf70704ee9536",
    str(V4 / "builder.py"): "2aa85c2d03b1caebf1def294f1a066ab57e5190a9954983e1f79edee22450ce0",
    "deepinfer/worker/cache_engine.py": "479e19368b88360d6680f75de02eb01c474b9555d0669e10b1824ae359d47410",
    "deepinfer/model_executor/model_metadata_utils.py": "63c501d251cce7843a386dcfd5543add82ee60cf112ab95782a4a63d278afa8c",
    LAYER_UTILS: "0aa862777dd5932bc367f19deb89c070d9598a80e383df955e2f5982c8c96c2b",
    "deepinfer/attrdict.py": "3fa75e9374e76468539e42927a1157f75faa6afb458c2e280ab2f8aaa183694a",
    CONFIG_LOADER: "5afd73a464420a85cbdfaaf52b2a40f8c95e7e496b0ac9768da66e21122b72dd",
    "deepinfer/environ.py": "eac5345abee8bf52db44ebf0a239ec29343218ac7cfc434c3ee56d3a30780feb",
    "deepinfer/model_executor/models/v4_modules/yoco.py": "84f271da8c02c0050d9a4a7f6652c5bdcf8f3918fa1024af1bb2f7dc8584965b",
    "deepinfer/model_executor/models/v4_modules/hc_lazy.py": "30910dd16cb3ba9cb017ac9c2913e0abf34a8ace5fa7cbad40344baf1c95923d",
    CACHE_COMMON: "6e49b8b1af12d178b32131c476ddb1060333c59ccfd8d48cdab984c09aca7f75",
}


# YOCO and its original dependencies, with the shared host from f88ffc8.
PREVIOUS_YOCO_SHA = {
    "deepinfer/model_executor/models/v4_modules/yoco.py": "0c839d26641d48e1d74dac651cfc4f86186a1c8325757819821505d6939ce69b",
    "deepinfer/model_executor/models/v4_modules/yoco.dao": "a162d3a6a1385037185d87b5d2a6480d71a030e3fa46a625f23256a13040abdc",
    "deepinfer/model_executor/models/v4_modules/_yoco_driver.dao": "cbd87c636c32572b25a28b1662934d18a6abf75caa67466ff014aea0161a6fcd",
    "deepinfer/model_executor/models/v4_modules/_yoco_runtime.py": "8cdc5931a2a65e135157e12b16d5ab81f16525f7077760d52a5d01c09b0f2fa7",
    "deepinfer/model_executor/models/_decoder_layer_runtime.py": "2449300e87c21335623384ef5f138edbe61fb5177fd8d89f76a80de6c1145d96",
    "deepinfer/model_executor/models/_deepseek_runtime.py": "10cb4d5ae7012a6b122dac0e68f90abc5c32a46fe43734053f189892aba32581",
    "deepinfer/worker/_model_runner_runtime.py": "5c2cf13af0851d4bcee2693db46464176e180d582ee9b284fe8e4c99577bb457",
    "deepinfer/worker/_worker_runtime.py": "10abea02cc2a9193ecc73609af37f086b97ab015ffbd48baed3f470564a6b377",
    "deepinfer/model_executor/models/mtp/_dflash_runtime.py": "f106ef543698804709a0e56267d8a82a09bffd55e82327d8018ed486e19804da",
    "deepinfer/model_executor/models/v4_modules/_attn_runtime.py": "01e5dc748535071481754c2c9c34941e9124278a07f3c5b0a81947dbfc3c808c",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def fixture_module(name, **attributes):
    module = ModuleType(name)
    module.__path__ = []
    vars(module).update(attributes)
    sys.modules[name] = module
    return module


def not_used(*args, **kwargs):
    raise AssertionError("unavailable device operation called")


def load_caller(root, path):
    return load(".".join(Path(path).with_suffix("").parts), root / path)


def install_cache_formats(path, torch):
    # Only the persisted layout declarations are needed. Quantization kernels are never called.
    names = {"KVCacheFormat", "V41_FORMAT", "V41_FP4_FORMAT"}
    nodes = []
    for node in ast.parse(path.read_bytes()).body:
        if isinstance(node, ast.ClassDef) and node.name in names:
            nodes.append(node)
        elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in node.targets):
            nodes.append(node)
    assert len(nodes) == 3
    from dataclasses import dataclass
    import math
    module = fixture_module("deepinfer.model_executor.layers.tilelang_ops.cache_common",
                            dataclass=dataclass, torch=torch, math=math)
    program = ast.Module(ast.parse("from __future__ import annotations").body + nodes, type_ignores=[])
    exec(compile(program, str(path), "exec"), vars(module))


def install_builder_leaves(torch):
    nn = torch.nn

    class Block(nn.Module):
        def __init__(self, cfg, layer_id, layer_cfg, *, is_kv_source_layer,
                     is_index_module_source_layer, engram_embedding):
            super().__init__()
            self.layer_id = layer_id
            self.kv_owner = is_kv_source_layer
            self.self_attn = nn.Module()
            if is_index_module_source_layer:
                index = self.self_attn.index_attn = nn.Module()
                index.k_proj = nn.Linear(1, 1, bias=False)
                index.k_norm = nn.LayerNorm(1)

    class Draft(nn.Module):
        def __init__(self, cfg, layer_id, block, **kwargs):
            super().__init__()
            self.block = block

    fixture_module(PKG + ".containers", HFModelParameters=lambda stages, cfg: nn.ModuleList(stages),
                   MultimodalEmbedding=lambda cfg: nn.Identity(), prepare_meta_fp8=lambda model: None)
    fixture_module(PKG + ".engram_parameters", EngramEmbedding=not_used)
    fixture_module(PKG + ".hc_blocks", MoeDecoderBlockHC=Block)
    fixture_module(PKG + ".heads", DFlashNextPredictHeadHC=Draft, MainPredictHeadHC=lambda *args: nn.Identity())


@contextmanager
def callers(root, topology, published_yoco, torch, support_root):
    with patch.dict(sys.modules):
        for name in ("deepinfer", "deepinfer.worker", "deepinfer.model_executor", "deepinfer.model_executor.layers",
                     "deepinfer.model_executor.layers.tilelang_ops", "deepinfer.model_executor.models", PKG):
            fixture_module(name)
        sys.modules[PKG].__path__ = [str(topology.parent)]
        attr = load_caller(root, "deepinfer/attrdict.py").AttrDict
        envs = load_caller(root, "deepinfer/environ.py").envs
        sys.modules["deepinfer"].AttrDict = attr
        sys.modules["deepinfer"].envs = envs
        envs.DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE = "off"
        envs.DEEPINFER_ZERO_OVERHEAD_SCHEDULING = False
        envs.DEEPINFER_PREFILL_STORE_EXTRA_STATE = False
        envs.DEEPINFER_MAX_BACKTRACKING_TOKENS = 1
        envs.DEEPINFER_USE_NEXTN_DECODE = 0
        envs.DEEPINFER_NUM_STATE_SLOTS_RATIO = 1.0
        fixture_module("deepinfer._C", cuda_utils=SimpleNamespace())
        fixture_module("deepinfer.config", CacheConfig=SimpleNamespace)
        fixture_module("deepinfer.logger", init_logger=logging.getLogger)
        fixture_module("deepinfer.utils", show_gpu_memory_stats=lambda *args: None)
        fixture_module("deepinfer._C.engine", PrepareArgs=not_used, prepare_decode_v4=not_used,
                       prepare_prompt_v4=not_used, YocoPrefillTruncationMode=SimpleNamespace(OFF=0, MASK=1, COMPACT=2))
        fixture_module("deepinfer.model_executor.input_metadata", InputMetadata=object,
                       InputMetadataV4=object, InputMetadataV4VL=object)
        fixture_module("deepinfer.model_executor.input_metadata.prepare_tensor_input_zos", prepare_decode_v4_zos=not_used)
        fixture_module("deepinfer.model_executor.parallel_utils.parallel_state", PG=not_used)
        fixture_module("deepinfer.ve.prepare_tensor_input_vl", prepare_input_metadata_vl=not_used)
        fixture_module("deepinfer.worker.zos_status", MetadataZOS=object)
        fixture_module(PKG + ".engram", CompressedTokenizer=not_used)
        fixture_module("deepinfer.model_executor.layers.tilelang_ops.state_cache", load_state_to_cache=not_used,
                       select_state_slice=not_used)
        install_cache_formats(root / CACHE_COMMON, torch)
        load_caller(support_root, CONFIG_LOADER)
        load_caller(support_root, LAYER_UTILS)
        cross = load(PKG + ".cross_layer", topology)
        try:
            metadata = load_caller(support_root, "deepinfer/model_executor/model_metadata_utils.py")
            cache = load_caller(root, "deepinfer/worker/cache_engine.py")
            install_builder_leaves(torch)
            builder = load_caller(root, str(V4 / "builder.py"))
            assert cache.build_shared_layer_topology is builder.build_shared_layer_topology is cross.build_shared_layer_topology
            assert metadata.build_shared_layer_metadata is cross.build_shared_layer_metadata
            load_caller(root, str(V4 / "hc_lazy.py"))
            fixture_module("deepinfer.model_executor.input_metadata.yoco", YocoMetadataMixin=object)
            fixture_module("deepinfer.model_executor.layers.tilelang_ops.gather",
                           gather=lambda x, rows: x.index_select(0, rows))
            fixture_module("deepinfer.model_executor.parallel_utils.userbuffer", userbuffer=SimpleNamespace(cp=None))
            if published_yoco:
                # A sparse previous checkout contains the frozen YOCO facade only. Reuse the
                # published driver and pinned shared transport, including in a relocated installation.
                for rel, expected in PREVIOUS_YOCO_SHA.items():
                    assert sha(published_yoco / rel) == expected, rel
                load(PKG + "._yoco_runtime", published_yoco / V4 / "_yoco_runtime.py")
            yoco = load_caller(root, str(V4 / "yoco.py"))
            assert yoco.CrossLayerRuntime is cross.CrossLayerRuntime
            yield SimpleNamespace(attr=attr, cross=cross, envs=envs, metadata=metadata, cache=cache,
                                  builder=builder, yoco=yoco)
        finally:
            yoco_runtime = sys.modules.get(PKG + "._yoco_runtime")
            if yoco_runtime:
                yoco_runtime._host._close_sessions()
            runtime = sys.modules.get(PKG + "._cross_layer_runtime")
            if runtime is not None:
                runtime._close_sessions()


def make_config(attr, share):
    def attention():
        return attr(cfg=attr(kv_compress_ratio=2, index_topk=16, sink_mode="swa",
                             attn_index=attr(index_head_dim=64, index_n_heads=2)))
    cfg = attr(num_hidden_layers=4, num_nextn_predict_layers=2, num_key_value_heads=1, qk_rope_head_dim=64,
               kv_lora_rank=448, use_ape=False, use_fp4_sparse_kv=False, window_size=(4, 0),
               engram=None, moe={"moe_intermediate_size": 4},
               dflash_cfg={"dspark_block_size": 2, "dspark_markov_rank": 0, "dspark_target_layer_ids": [0, 2]},
               attn_module_list=[attention(), attention(), attention(), attention(), None, attention(), attention()])
    if share:
        cfg.share_attn = dict(layers=[0, 1, 2, 3], kv_sources=[0], index_k_sources=[0, 2], index_sources=[0, 2, 3],
                              layer_candidate_source_map={0: 0, 2: 0},
                              candidate_source_cfg={0: dict(candidate_topk_blocks=8, candidate_block_size=2,
                                                            topk_block_score_reduce="max")})
    return cfg


def cache_observations(api, cfg, torch):
    cache = api.cache
    allocations = []
    def allocate(shape, what, is_kvcache=False):
        allocations.append([list(shape), what, is_kvcache])
        return torch.zeros(shape, dtype=torch.uint8)
    options = SimpleNamespace(num_gpu_blocks=2, block_size=8)
    with patch.object(cache.CacheEngine, "_alloc_gpu_uint8", staticmethod(allocate)), \
         patch.object(cache.dist, "get_rank", return_value=0), patch.object(torch.cuda, "empty_cache"):
        engine = cache.CacheEngine(options, cfg, 1)
    layers = engine.gpu_cache.cache_list
    assert len(layers) == engine.num_layers == 6
    assert [item[1] for item in allocations] == ["kvcache", "state"]
    def tensor_row(tensor):
        return [list(tensor.shape), list(tensor.stride()), tensor.storage_offset()]
    def owners(field):
        tensors = [getattr(layer, field) for layer in layers]
        return [next(i for i, other in enumerate(tensors) if other is view) for view in tensors]
    view_owners = {key: owners(key) for key in ("ca_cache", "ica_cache", "swa_cache")}
    marks = {}
    for number, name in enumerate(("ca_cache", "ica_cache", "swa_cache"), 1):
        groups = view_owners[name]
        views = [getattr(layer, name) for layer in layers]
        for i, owner in enumerate(groups):
            if i == owner:
                views[i][0, 0, 0, 0] = 10 * number + i
        marks[name] = [[int(view[0, 0, 0, 0]), int(view[1, 0, 0, 0])] for view in views]
    shared = cfg.get("share_attn") is not None
    assert view_owners["ca_cache"] == ([0, 0, 0, 0, 4, 5] if shared else list(range(6)))
    assert view_owners["ica_cache"] == ([0, 0, 2, 2, 4, 5] if shared else list(range(6)))
    assert view_owners["swa_cache"] == list(range(6))
    for number, name in enumerate(("ca_cache", "ica_cache", "swa_cache"), 1):
        assert marks[name] == [[10 * number + i, 0] for i in view_owners[name]]
    return {"layout": engine.kvcache_layout, "state_size_to_disk": engine.state_size_to_disk,
            "allocations": allocations, "owners": view_owners, "first_byte_and_control_block": marks,
            "cache_views": {key: [tensor_row(getattr(layer, key)) for layer in layers] for key in view_owners},
            "state_owners": {key: [i for i, layer in enumerate(layers) if getattr(layer, key) is not None]
                             for key in ("ca_state", "ica_state")}}


def builder_observations(api, cfg, torch):
    stages = api.builder.V41Builder(api.attr(gpt=cfg)).build_model()
    blocks = [*stages[1:5], stages[6].block, stages[7].block]
    assert [b.layer_id for b in blocks] == [0, 1, 2, 3, 5, 6]
    projections = [getattr(b.self_attn, "index_attn", None) for b in blocks]
    def owners(field):
        return [None if index is None else next(i for i, other in enumerate(projections)
                if other is not None and getattr(other, field) is getattr(index, field)) for index in projections]
    groups = owners("k_proj")
    assert groups == owners("k_norm")
    shared = cfg.get("share_attn") is not None
    assert groups == ([0, None, 2, 2, 4, 5] if shared else list(range(6)))
    with torch.no_grad():
        for index, view in enumerate(projections):
            if view is not None:
                view.k_proj.weight.fill_(index + 1)
    observed = [None if view is None else int(view.k_proj.weight.item()) for view in projections]
    assert observed == ([1, None, 4, 4, 5, 6] if shared else list(range(1, 7)))
    return {"stage_layer_ids": [b.layer_id for b in blocks], "kv_owner": [b.kv_owner for b in blocks],
            "index_weight_owners": groups, "projection_after_layer_writes": observed}


def invalid(call):
    try:
        call()
    except AssertionError as error:
        assert error.args == ("shared index-k map must refine kv map: layer 2 -> index-k source 0, but kv sources differ: 2 != 0",), error
        return [type(error).__name__, list(error.args)]
    raise AssertionError("invalid shared config reached a consumer")


def yoco_boundary(api, torch):
    cfg = make_config(api.attr, True)
    cfg.n_prefill_layer = 2
    cfg.yoco_swa_share_hidden = False
    cfg.attn_module_list[3].cfg.n_packed_heads = 1
    sharing = cfg.share_attn
    decisions = []
    for sources in ([0, 2], [0, 2, 3]):
        sharing.kv_sources = sharing.index_k_sources = sources
        topology = api.cross.build_shared_layer_topology(cfg, 6)
        decisions.append(api.yoco.yoco_shared_hidden_required(cfg, topology))
    assert decisions == [False, True]

    # Context-parallel exchange is off. Only the leaf gather uses a Torch CPU row selection.
    hidden = torch.arange(12, dtype=torch.bfloat16).reshape(4, 3)
    residual = hidden + 20
    topk = torch.arange(8, dtype=torch.int32).reshape(4, 2)
    candidates = topk + 40
    runtime = api.cross.CrossLayerRuntime(
        topk_indices=topk, block_candidate_idxs=candidates, candidate_mqa_lens=torch.tensor([2, 2, 2, 2]),
        prefill_kv_index=api.cross.PrefillKVIndexCache(topk, candidates, 20, candidates),
    )
    schedule = runtime.candidate_mqa_schedule_metadata
    schedule[("cpu",)] = candidates
    metadata = SimpleNamespace(yoco_cp_contrib_index=None, yoco_consumer_query_indices=torch.tensor([1, 3]))
    (short, short_res), (full, full_res) = api.yoco.compact_yoco_boundary(
        hidden, residual, metadata, runtime, hc_enabled=False)
    assert full is hidden and full_res is residual and runtime.prefill_kv_index is None
    assert runtime.candidate_mqa_lens is None and schedule is runtime.candidate_mqa_schedule_metadata and not schedule
    assert torch.equal(short, hidden[[1, 3]]) and torch.equal(short_res, residual[[1, 3]])
    assert torch.equal(runtime.topk_indices, topk[[1, 3]])
    assert torch.equal(runtime.block_candidate_idxs, candidates[[1, 3]])
    return {"later_packed_layer_requires_hidden": decisions, "hidden": short.tolist(), "residual": short_res.tolist(),
            "topk": runtime.topk_indices.tolist(), "candidate_blocks": runtime.block_candidate_idxs.tolist(),
            "full_hidden_and_residual_preserved": True, "merged_index_dropped": True, "candidate_schedule_cleared": True}


def scenarios(api, torch):
    data = {}
    for shared in (False, True):
        cfg = make_config(api.attr, shared)
        snapshot = json.dumps(cfg, sort_keys=True)
        metadata = api.metadata.ModelMetadata(cfg)
        data["shared" if shared else "independent"] = {
            "metadata": asdict(metadata.shared_layer_metadata), "builder": builder_observations(api, cfg, torch),
            "cache_engine": cache_observations(api, cfg, torch),
        }
        assert json.dumps(cfg, sort_keys=True) == snapshot
        sources = metadata.shared_layer_metadata
        assert sources.index_candidate_blocks == ([0, 0, 8, 0, 0, 0] if shared else [0] * 6)
        assert sources.index_candidate_block_size == ([0, 0, 2, 0, 0, 0] if shared else [0] * 6)
    cfg = make_config(api.attr, True)
    cfg.share_attn.kv_sources = [0, 2]
    cfg.share_attn.index_k_sources = [0]
    data["invalid"] = {
        "cache": invalid(lambda: api.cache.CacheEngine.get_block_shape(cfg, 8)),
        "builder": invalid(lambda: api.builder.V41Builder(api.attr(gpt=cfg)).build_model()),
        "metadata": invalid(lambda: api.metadata.ModelMetadata(cfg)),
    }
    data["yoco"] = yoco_boundary(api, torch)
    return data


def observe(root, topology, delivered, support_root, published_yoco=None):
    import torch
    torch.set_num_threads(1)
    for rel, expected in SOURCE_SHA.items():
        if published_yoco and rel == str(V4 / "yoco.py"):
            expected = PREVIOUS_YOCO_SHA[rel]
        if rel != str(V4 / "cross_layer.py"):
            # Keep the config and layer iterators fixed while comparing topology implementations.
            dependency_root = support_root if rel in (CONFIG_LOADER, LAYER_UTILS, "deepinfer/model_executor/model_metadata_utils.py") else root
            assert sha(dependency_root / rel) == expected, rel
    if not delivered:
        assert sha(topology) == SOURCE_SHA[str(V4 / "cross_layer.py")]
    with callers(root, topology, published_yoco, torch, support_root) as api:
        members = [getattr(api.cross.SharedLayerTopology, name) for name in vars(api.cross.SharedLayerTopology)
                   if name == "__init__" or not name.startswith("__")]
        functions = [api.cross.build_shared_layer_topology, api.cross.build_shared_layer_metadata, *members]
        code_names = {fn.__code__: fn.__qualname__ for fn in functions}
        symbols = set(code_names.values())
        assert len(symbols) == 17
        source_counts, origins, trace = Counter(), Counter(), Counter()
        consumers = {api.cache.KVCacheManager.__init__.__code__, api.metadata.ModelMetadata.__init__.__code__,
                     api.builder.V41Builder.build_model.__code__}

        def profile(frame, event, result):
            if event == "call":
                name = code_names.get(frame.f_code)
                if name:
                    source_counts[name] += 1
                    parent = frame.f_back.f_code
                    if parent in consumers:
                        origins[f"{parent.co_qualname} -> {name}"] += 1

        yoco_wire = Counter()

        def watch_wire(stack, runtime, wanted, driver, counts):
            send = runtime._host._Session.send

            def tracked(session, message):
                symbol = message[0]
                if symbol in wanted:
                    assert Path(session.proc.args[-1]).resolve() == driver.resolve()
                    counts[symbol] += 1
                return send(session, message)
            stack.enter_context(patch.object(runtime._host._Session, "send", tracked))

        with ExitStack() as stack:
            if delivered:
                watch_wire(stack, sys.modules[PKG + "._cross_layer_runtime"], symbols,
                           topology.with_name("_cross_layer_driver.dao"), trace)
            if published_yoco:
                watch_wire(stack, sys.modules[PKG + "._yoco_runtime"],
                           {"yoco_enabled", "is_yoco_consumer_layer", "yoco_shared_hidden_required",
                            "yoco_boundary_compact", "compact_yoco_boundary"},
                           published_yoco / V4 / "_yoco_driver.dao", yoco_wire)
            previous_profiler = sys.getprofile()
            sys.setprofile(profile)
            try:
                data = scenarios(api, torch)
            finally:
                sys.setprofile(previous_profiler)
        if published_yoco:
            assert yoco_wire["yoco_shared_hidden_required"] == 2 and yoco_wire["compact_yoco_boundary"] == 1
    assert len(origins) == 3 and origins["V41Builder.build_model -> build_shared_layer_topology"] == 3
    if delivered:
        assert source_counts == trace, (source_counts, trace)
    return data, dict(sorted(source_counts.items())), dict(sorted(origins.items())), dict(sorted(trace.items())), dict(sorted(yoco_wire.items()))


def compare(original, previous, project):
    direct, entry, origins, _, _ = observe(original, original / V4 / "cross_layer.py", False, original)
    old, old_entry, old_origins, _, old_yoco = observe(
        previous or project, (previous or original) / V4 / "cross_layer.py", False, previous or original, project)
    current, current_entry, current_origins, wire, yoco_wire = observe(project, project / V4 / "cross_layer.py", True, original, project)
    assert direct == old == current
    assert entry == old_entry == current_entry and origins == old_origins == current_origins
    assert old_yoco == yoco_wire
    return {"verification_ok": True, "source_sha256": SOURCE_SHA,
            "furnace_sha256": sha(Path(shutil.which(os.environ["DEEPINFER_DAO_FURNACE"]))),
            "case_groups": ["independent", "shared", "invalid", "yoco"], "entry_counts": entry,
            "caller_counts": origins, "dao_dispatches": wire, "yoco_dispatches": yoco_wire, "previous_yoco_sha256": PREVIOUS_YOCO_SHA,
            "observations": current}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--project", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--list-sources", action="store_true")
    args = parser.parse_args()
    if args.list_sources:
        print("\n".join(sorted(SOURCE_SHA)))
        return
    if not __debug__ or not all((args.original, args.project, args.report)):
        parser.error("enable assertions and supply --original, --project and --report")
    compare_result = compare(args.original, args.previous, args.project)
    args.report.write_text(json.dumps(compare_result, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
