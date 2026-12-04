"""用封存主模型、YOCO 视图和固定步长元数据连接 DFlash，检查草稿覆写发生在读缓存前。"""
import ast
import copy
from collections import defaultdict
from dataclasses import dataclass, field
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from torch import nn

from attention_checks import decoder_reference


MODELS = "deepinfer/model_executor/models/"
META = "deepinfer/model_executor/input_metadata/"
OPS = "deepinfer/model_executor/layers/tilelang_ops/"
RUNNER = "deepinfer/worker/model_runner.py"
MODEL_OUTPUT = "deepinfer/model_executor/model_output.py"
MODEL = MODELS + "deepseek.py"
YOCO = MODELS + "v4_modules/yoco.py"
FILES = [MODEL, MODELS+"decoder_layer.py", YOCO,
         decoder_reference.CROSS_PATH, META+"yoco.py", META+"dflash.py",
         OPS+"dflash.py", OPS+"get_kv_index.py", MODEL_OUTPUT, RUNNER]


def sealed_def(root, path, name, env, owner=None):
    body = ast.parse((root/path).read_bytes()).body
    if owner is not None:
        body = next(n.body for n in body if isinstance(n, ast.ClassDef) and n.name == owner)
    node = next(n for n in body if getattr(n, "name", None) == name)
    unit = ast.Module(body=[node], type_ignores=[])
    import __future__
    exec(compile(unit, path, "exec", flags=__future__.annotations.compiler_flag), env)
    return env[name]


def references(api):
    env = dict(torch=torch, dataclass=dataclass, field=field, copy=copy, defaultdict=defaultdict,
               PG=NS(context_parallel_group=lambda: NS(size=lambda: 1)), FlashMLASchedMeta=object,
               envs=NS(DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE="off"), Movable=api._target.Movable,
               gather=lambda tensor, rows: tensor.index_select(0, rows.long()))
    root = api._project_root
    for path, name in ((FILES[3], "CrossLayerRuntime"), (MODEL_OUTPUT, "CausalLMForwardOutput"),
                       (FILES[2], "yoco_enabled"), (FILES[2], "yoco_boundary_compact"),
                       (FILES[4], "YocoMetadataMixin"), (FILES[5], "DFlashMetadataMixin")):
        sealed_def(api._sealed_root if path in (YOCO, MODEL_OUTPUT, decoder_reference.CROSS_PATH) else root, path, name, env)
    env["dflash_input_store"] = sealed_def(root, FILES[6], "dflash_input_store_ref", env)
    env["get_fused_dflash_get_input"] = sealed_def(root, FILES[7], "get_fused_dflash_get_input_ref", env)
    store = sealed_def(api._sealed_root, FILES[1], "_store_dflash_input", env, "DeepseekDecoderLayer")
    env["init_yoco"] = sealed_def(api._sealed_root, MODEL, "_init_yoco", env, "DeepseekModel")
    env["main_forward"] = sealed_def(api._sealed_root, MODEL, "forward", env, "DeepseekModel")
    return NS(**env), store


def ids(xs):
    return torch.tensor(xs, dtype=torch.int32)


class Config(dict):
    __getattr__ = dict.__getitem__


class MainLayer(nn.Module):
    """Provide identifiable HC channels; the sealed method chooses and fills the feature slice."""
    def __init__(self, index, target, store, refs):
        super().__init__()
        self.index, self.dflash_input_index = index, target
        self.store, self.refs = store, refs

    def forward(self, hidden, cache, meta, residual, *, embed_hook, cross_layer_runtime, dflash_input):
        x = hidden.move()
        if x.shape[0] != meta.total_q:
            x = self.refs.yoco_boundary_compact(meta, x)
        step = self.index + 1
        if self.dflash_input_index is not None:
            hc = torch.stack([x + step, x + 3*step], dim=1)
            self.store(self, hc, dflash_input)
        return x + step, torch.zeros_like(x)


class CacheLayer(nn.Module):
    """Use an addressable BF16 cache; each draft kernel writes all valid rows before reading keys."""
    def __init__(self, index):
        super().__init__()
        self.layer_idx = 4 + index
        self.witness = {}

    def update_main_cache(self, main_k, kv_cache, main_positions, slot_mapping_store_swa, mirror_cp_reverse_index):
        assert mirror_cp_reverse_index is None
        slots = slot_mapping_store_swa.long()
        ok = slots >= 0
        kv_cache.index_copy_(0, slots[ok], main_k[ok])
        self.witness["main"] = [slots.tolist(), main_positions.tolist(), main_k.tolist()]

    def forward_drafts(self, *, draft_hiddens, kv_cache, input_metadata, residual):
        meta = input_metadata
        slots = meta.dflash_newx_slot_mapping_store.long()
        ok = slots >= 0
        keys = draft_hiddens + self.layer_idx
        kv_cache.index_copy_(0, slots[ok], keys[ok])
        rows = meta.dflash_kv_index[:, :6].long()
        visible = torch.where((rows >= 0)[:,:,None], kv_cache[rows.clamp_min(0)], 0.)
        self.witness["draft"] = dict(slots=slots.tolist(), positions=meta.positions.tolist(),
                                    visible=visible[:,:,0].tolist(), index=rows.tolist(),
                                    mask=meta.valid_token_mask.tolist(), force=meta.gate_force_random.tolist())
        assert torch.all(meta.dflash_kv_index[:,6:] == -1)
        return draft_hiddens + 1, torch.zeros_like(draft_hiddens)


def project(matrix):
    out_features, in_features = matrix.shape
    layer = nn.Linear(in_features, out_features, bias=False, dtype=torch.bfloat16)
    layer.weight = nn.Parameter(matrix, requires_grad=False)
    return layer


def scenario(api, refs, store, mode, targets, *, decode=False):
    refs.envs.DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE = mode
    model = NS(cfg=Config(n_prefill_layer=2, num_hidden_layers=4), engram_runtime=None,
               num_layers=4, hc_enabled=False, output_norm=nn.Identity(), dflash_input_size=8)
    refs.init_yoco(model, targets, ())
    model.layers = [MainLayer(i, targets.index(i) if i in targets else None, store, refs) for i in range(4)]
    pos, slots = [6,7,8,1,2], [14,15,8,17,18]
    chosen = [1,2,4]
    meta = refs.YocoMetadataMixin()
    meta.is_prompt, meta.mirror_cp_reverse_index = not decode, None
    meta.total_q, meta.positions, meta.slot_mapping_store_swa = 5, ids(pos), ids(slots)
    meta.yoco_consumer_query_indices, meta.yoco_consumer_total_q = ids(chosen), 3
    meta.yoco_consumer_positions = meta.positions[chosen]
    meta.yoco_consumer_slot_mapping_store_swa = meta.slot_mapping_store_swa[chosen]
    meta.yoco_mask_swa_index_pivots = torch.ones(5,4,dtype=torch.int32)
    meta.ngram_token_ids = meta.valid_token_mask = meta.gate_force_random = None
    main_rows = chosen if mode == "compact" and model.dflash_targets_in_consumer else list(range(5))
    compact_output = mode == "compact" and not decode
    x = torch.arange(20,dtype=torch.bfloat16).view(5,4)
    d = api.DFlash.__new__(api.DFlash)
    nn.Module.__init__(d)
    eye = torch.eye(4,dtype=torch.bfloat16)
    d.projection = project(torch.cat([eye,2*eye],dim=1))
    d.projection_norm = nn.Identity()
    d.main_kv_proj = project(torch.cat([eye,2*eye]))
    d.qk_head_dim, d.MTP_num_layers = 4, 2
    d.layers = nn.ModuleList([CacheLayer(0),CacheLayer(1)])
    caches = {i:torch.full((24,4),-100.,dtype=torch.bfloat16) for i in range(6)}
    if decode:
        # Requests started before this chunk. Preserve distinct keys for their older visible tokens.
        for layer in d.layers:
            for slot in (12, 13, 16):
                caches[layer.layer_idx][slot].fill_(slot + layer.layer_idx)
    initial = {i: cache.clone() for i, cache in caches.items()}
    out = refs.main_forward(model,caches,meta,hidden_states=x.clone(),dflash=d)
    torch.testing.assert_close(out.hidden_states,x[chosen if compact_output else range(5)] + 10)
    # Input is saved at the entry to each selected layer. Each prior main layer adds its 1-based index.
    expected = [x[main_rows] + i*(i+1)//2 + 2*(i+1) for i in targets]
    key = expected[0] + 2*expected[1]
    expected_slots = [slots[i] for i in main_rows]
    for index, layer in enumerate(d.layers):
        expect = initial[layer.layer_idx].clone()
        expect[expected_slots] = (index+1)*key
        assert torch.equal(caches[layer.layer_idx],expect)
        assert layer.witness["main"][:2] == [expected_slots, [pos[i] for i in main_rows]]
    main_slots = d.layers[0].witness["main"][0]
    record = dict(main_slots=main_slots, rows=main_rows, feature_order=list(targets),
                  layer4_key=caches[4][main_slots,0].tolist(), output=out.hidden_states[:,0].tolist())
    if not decode:
        return record

    # Hand the main cache and its original backing storage directly to DFlash.run_drafts.
    # Token positions 8 in request A and 2 in B were rejected. Their next draft reuses these slots.
    m = refs.DFlashMetadataMixin()
    m.positions, m.slot_mapping_store_swa = meta.positions, meta.slot_mapping_store_swa
    m.is_prompt, m.block_tables, m.input_ids = False, ids([2,3]), ids([1,2,3,4,5])
    m.valid_token_mask = torch.tensor([True,True,True,False,False])
    m.gate_force_random = torch.tensor([False,False,False,True,True])
    m.flash_mla_sched_meta_dict = {"original":1}
    before = {k:v.clone() for k,v in caches.items()}
    d.dflash_block_size, d.window_size, d.hc_enabled, d.noise_token_id = 2,4,False,2
    d.embed_tokens = nn.Embedding.from_pretrained(torch.arange(32,dtype=torch.bfloat16).view(8,4))
    # A follower consumes the broadcast values and reaches cache writes without a sampling head.
    def receive(pair):
        pair[0].copy_(ids([1,0,0]))
        pair[1].copy_(ids([5,7,0]))
    class Caches(dict):
        swa_block_size_kvstore = 8
    with patch.object(api,"PG",NS(context_parallel_group=lambda:NS(size=lambda:2))), patch.object(api,"cp_broadcast_multi_tensor",receive):
        output = d.run_drafts(m,NS(driver=None,first_token_positions=ids([0,3,-1])),Caches(caches))
    assert output is None and m.positions.tolist()==pos and m.slot_mapping_store_swa.tolist()==slots
    assert m.flash_mla_sched_meta_dict=={"original":1} and m.dflash_kv_index is None
    rows = [[12,13,14,15,8,9],[-1,-1,16,17,18,19],[-1]*6]
    writes = [8,9,18,19]
    for i,layer in enumerate(d.layers):
        base = before[layer.layer_idx]
        expected_cache = base.clone()
        expected_cache[writes] = d.embed_tokens.weight[[5,2,7,2]] + i + layer.layer_idx
        assert torch.equal(caches[layer.layer_idx],expected_cache)
        witness = layer.witness["draft"]
        assert witness["index"] == [row for row in rows for _ in range(2)]
        assert witness["slots"] == [*writes,-1,-1] and witness["positions"] == [8,9,2,3,0,0]
        assert witness["mask"] == [True,True,False,False,False,False]
        assert witness["force"] == [False,False,True,True,False,False]
        expected_values = [[0. if k<0 else float(expected_cache[k,0]) for k in row] for row in rows]
        assert witness["visible"] == [row for row in expected_values for _ in range(2)]
    record["handoff"] = dict(reused_slots=[8,18], original=before[4][[8,18],0].tolist(),
                             next_keys=caches[4][[8,18],0].tolist(), first_layer=d.layers[0].witness["draft"])
    return record


def runner_pool(api):
    """Use the original ModelRunner.load_model decision after a fixture supplies a loaded model."""
    flags = NS(DEEPINFER_USE_NEXTN_DECODE=2, DEEPINFER_ENFORCE_EAGER=True,
               DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE="off")
    env = dict(torch=torch, envs=flags, EngineType=api.EngineType, get_kvstore_swa_block_size=lambda cfg: 8)
    init = sealed_def(api._sealed_root, RUNNER, "__init__", env, "ModelRunner")
    load = sealed_def(api._sealed_root, RUNNER, "load_model", env, "ModelRunner")
    model_cfg = NS(get_vocab_size=lambda:16, runtime_max_model_len=513)
    cases = {}
    with api._cpu_storage(), patch.object(api.envs, "DEEPINFER_USE_NEXTN_DECODE", 2):
        for engine, driver, has_head in ((api.EngineType.NORMAL,True,True),
                 (api.EngineType.COMPLETION,True,True),(api.EngineType.COMPLETION,False,True),
                 (api.EngineType.PROMPT,True,True),(api.EngineType.NORMAL,True,False)):
            module = api.DFlash.__new__(api.DFlash)
            nn.Module.__init__(module)
            module.max_MTP_value, module.vocab_size, module.force_topk = 2,16,0
            module.enable_confidence, module.mtp_info_pool = True,None
            model = NS(cfg=NS(window_size=(4,0)),MTP_module=module if has_head else None)
            supplied = []
            def get_model(cfg, skip):
                assert cfg is model_cfg
                supplied.append(skip)
                return model
            env["get_model"] = get_model
            runner = NS()
            init(runner,model_cfg,NS(engine_type=engine),NS(max_num_seqs=3),driver,block_size=8)
            load(runner,skip_load=True)
            assert supplied==[True] and runner.model is model and runner.max_num_blocks==128
            created = has_head and driver and engine != api.EngineType.PROMPT
            pool = module.mtp_info_pool
            assert (pool is not None) == created
            shape = list(pool.logprobs.shape) if created else None
            assert shape == ([8,16] if created else None)
            cases[f"{engine.name}/driver={driver}/head={has_head}"] = shape
    return cases


def run(api):
    refs,store = references(api)
    result = {"runner-pool": runner_pool(api)}
    with torch.inference_mode():
        for name,mode,targets,decode in (("prefill-reversed","off",(3,0),False),
                    ("mask","mask",(1,2),False),("compact-producer","compact",(1,0),False),
                    ("compact-consumer","compact",(3,2),False),("decode-ring","off",(1,0),True)):
            result[name] = scenario(api,refs,store,mode,targets,decode=decode)
        refs.envs.DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE = "compact"
        try:
            refs.init_yoco(NS(cfg=Config(n_prefill_layer=2,num_hidden_layers=4)),(1,2),())
        except AssertionError as exc:
            assert "on the same side" in str(exc)
            result["compact-mixed"] = str(exc)
        else:
            raise AssertionError("mixed target layers crossed the compaction boundary")
    return result
