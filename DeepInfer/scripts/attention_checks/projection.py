"""对两端的三个原类构造、投影布局与失败现场做相同观察；张量位于 CPU。"""
from contextlib import ExitStack
from hashlib import sha256
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from torch import nn


def tensor_record(t):
    data = t.detach().contiguous().reshape(-1).view(torch.uint8)
    return {"shape": list(t.shape), "stride": list(t.stride()), "dtype": str(t.dtype),
            "sha256": sha256(bytes(data.tolist())).hexdigest()}


def weight(rows, cols, offset):
    values = ((torch.arange(rows * cols) % 31).float() - 15 + offset).reshape(rows, cols)
    param = nn.Parameter(values, requires_grad=False)
    param.sf = (torch.arange(rows).float() + offset).reshape(-1, 1)
    return param


class Norm(nn.Module):
    def __init__(self, tag):
        super().__init__()
        self.tag = tag
        self.weight = nn.Parameter(torch.ones(1), requires_grad=False)
        self.variance_epsilon = 0.125

    def forward(self, data):
        return data


class Rope(nn.Module):
    def __init__(self, events):
        super().__init__()
        self.events = events
        self.is_neox_style = True
        self.cos_sin_cache = torch.tensor([1., 0.])

    def forward(self, positions, tail, *, conjugate):
        self.events.append(["rope-apply", positions.tolist(), list(tail.shape), conjugate])
        tail.add_(positions.to(tail.dtype).view(-1, 1, 1))


class Linear(nn.Module):
    def __init__(self, size_in, size_out, *, weight, use_fp32_output=False):
        super().__init__()
        self.input_size = size_in
        self.output_size = size_out
        self.use_fp32_output = use_fp32_output
        self.weight = weight

    def forward(self, x):
        x = x[0] if isinstance(x, tuple) else x
        return x.float() @ self.weight.float().T


class Boundary:
    def __init__(self, opt):
        self.opt = opt
        self.events = []
        self.gran = opt.get("gran", 32)
        self.sf_type = torch.int32 if opt.get("wide_sf") else torch.uint8

    def merge(self, weights):
        self.events.append(["merge", [list(w.shape) for w in weights]])
        data = nn.Parameter(torch.cat([w.detach() for w in weights]), requires_grad=False)
        data.sf = torch.cat([w.sf for w in weights])
        return data

    def permute_q(self, parts, heads, width):
        self.events.append(["permute-q", heads, width, [list(x.shape) for x in parts]])
        return tuple(t.flip((0,)) for t in parts)

    def rearrange_sf(self, sf, head_dim, group_dim, **kw):
        self.events.append(["layout", head_dim, group_dim, kw, tensor_record(sf)])
        return sf + 8

    def permute_wv(self, parts, **kw):
        self.events.append(["permute-wv", kw, [list(t.shape) for t in parts]])
        return tuple(t.flip((1,)) for t in parts)

    def cast(self, mat, **kw):
        self.events.append(["cast", list(mat.shape), kw])
        output = mat.to(torch.float8_e4m3fn)
        scale = torch.ones((mat.shape[0], mat.shape[1] // (self.gran * self.sf_type.itemsize)), dtype=self.sf_type)
        return output, scale

    def einsum(self, equation, lhs, rhs, out, *, recipe):
        self.events.append(["einsum", equation, list(recipe), [tensor_record(t) for t in lhs],
                            [tensor_record(t) for t in rhs], isinstance(out, tuple)])
        target = out[0] if isinstance(out, tuple) else out
        # A deterministic CPU contraction feeds the source's own clamp, flatten and output projection.
        # External FP8 scale encoding/layout has its own backend and is observed at the call boundary.
        values = torch.einsum(equation, lhs[0].float(), rhs[0].float()) / 32
        target.copy_(values)
        if isinstance(out, tuple):
            out[1].fill_(3)
            self.events.append(["out-scale", tensor_record(out[1])])

    def pack(self, raw, cfg, emb):
        self.events.append(["compressor", raw.kv_compress_ratio])
        return NS(kv_compress_ratio=raw.kv_compress_ratio)

    def mqa(self, raw, layer_idx, cfg, emb, **kw):
        self.events.append(["indexer", layer_idx, kw["store_index_k"], kw["shared_topology"] is not None])
        return NS(kv_compress_ratio=raw.kv_compress_ratio)

    def convert(self, n, *, use_fp8=False):
        self.events.append(["convert-norm", n.tag, use_fp8])
        return Norm(n.tag)

    def convert_rope(self, r, width, length):
        self.events.append(["convert-rope", r, width, length])
        return Rope(self.events)

    def new_stream(self, *, device):
        self.events.append(["stream", device])
        return NS(device=device)

    def install(self, stack, api):
        external = {
            "envs": NS(DEEPINFER_BATCH_INVARIANT=self.opt.get("invariant", False)),
            "PLATFORM": NS(fp8_sf_type=self.sf_type, is_gpu=self.opt.get("aligned", False)),
            "derive_main_kv_cache_num_per_channels": lambda cfg, *, is_swa: 37 if is_swa else 3,
            "convert_rope": self.convert_rope, "convert_rmsnorm": self.convert,
            "merge_linear_weights": self.merge, "ReplicatedLinear": Linear,
            "Compressor": self.pack, "MQA": self.mqa,
            "get_fp8_casting_granularity": lambda: self.gran, "get_fp8_cast_params": lambda: {"per_token": True},
            "tile_kernels": NS(quant=NS(per_token_cast=self.cast)),
            "deep_gemm": NS(transform_sf_into_required_layout=self.rearrange_sf, fp8_einsum=self.einsum,
                            get_tma_aligned_size=lambda n, itemsize: (n + 3) // 4 * 4),
            "fused_norm_rope_attn_rope_cast": NS(permute_q_b_proj=self.permute_q, permute_wv_proj=self.permute_wv),
            "runtime_attn_sink": lambda raw: torch.tensor([3., 5.]),
            "is_yoco_consumer_layer": lambda cfg, layer_idx: self.opt.get("yoco", False),
            "init_v41f_qkv_lora": lambda obj, proj, norm: self.events.append(["init-qkv", proj is not None, norm is not None]),
            "init_v41f_wv_o_proj": lambda obj: self.events.append(["init-wv", obj.out_proj.output_size]),
            "can_use_v41f_wv_o_proj": lambda obj, x, *, is_prompt: self.opt.get("v41f", False) and not is_prompt,
            "v41f_wv_o_proj": lambda obj, x, sf: x.float().reshape(x.shape[0], -1)[:, :obj.out_proj.output_size] + 9,
        }
        for name, value in external.items():
            stack.enter_context(patch.object(api, name, value))
        stack.enter_context(patch.object(torch.cuda, "current_device", return_value=2))
        stack.enter_context(patch.object(torch.cuda, "Stream", self.new_stream))


def fixture(api, opt):
    cfg = api.AttrDict()
    for k, v in dict(qk_rope_head_dim=8, head_dim=32, q_lora_rank=4, num_attention_heads=opt.get("heads", 8),
                     o_groups=2, o_lora_rank=64, runtime_max_model_len=90, kv_lora_norm_out_scale=opt.get("scale", 1),
                     v_scaling_factor=opt.get("vscale", 1), engine_type=api.EngineType.PROMPT if opt.get("prompt") else "decode",
                     window_size=(opt.get("cfg_window", 5), 0), n_prefill_layer=2, fp8_attn=True, hidden_size=8,
                     yoco_swa_share_hidden=opt.get("share_hidden", True)).items():
        setattr(cfg, k, v)
    raw = object.__new__(api.LoraRopeCompressFlashMHAAutoRecomp)
    nn.Module.__init__(raw)
    if not opt.get("default_cfg"):
        raw.cfg = {"index_topk": 6 if opt.get("sparse") else 0, "use_swa": opt.get("swa", True)}
    raw.n_packed_heads = int(opt.get("packed", False))
    raw.rotary_emb = "rope-data"
    raw.kv_compress_ratio = opt.get("ratio", 4)
    raw.window_size = (5, 0)
    raw.sink_mode = opt.get("sink", "swa")
    raw.use_qnorm = opt.get("qnorm", True)
    raw.q_norm = NS(tag="qb", use_weight=opt.get("norm_weight", False))
    rows = cfg.num_attention_heads * cfg.head_dim
    gran = opt.get("gran", 32)
    raw.Wq = NS(A=NS(weight=weight(4, 8, 1)), B=NS(weight=weight(rows, 4, 2)), norm=NS(tag="qa"))
    raw.Wkv = NS(A=NS(weight=weight(32, 8, 3)), norm=NS(tag="kv"))
    group_dim = (cfg.num_attention_heads // cfg.o_groups) * cfg.head_dim
    wv = weight(cfg.o_groups * cfg.o_lora_rank, group_dim, 4)
    n_sf = cfg.o_groups * (cfg.o_lora_rank // gran) * (group_dim // gran)
    wv.sf = torch.arange(n_sf, dtype=torch.float)
    raw.Wv = NS(weight=wv)
    raw.out_proj = NS(weight=weight(8, cfg.o_groups * cfg.o_lora_rank, 5))
    raw.PackedWkv = NS(kv_compress_ratio=opt.get("compressor_ratio", raw.kv_compress_ratio),
                       Gate=NS(weight=weight(8, 8, 6)), A=NS(weight=weight(8, 8, 7)))
    raw.index_attn = NS(kv_compress_ratio=opt.get("index_ratio", raw.kv_compress_ratio), n_head=2, head_dim=3,
                        q_B=NS(weight=weight(6, 4, 8)), weights_proj=NS(weight=weight(3, 8, 9)))
    if "clamp" in opt:
        raw.einsum_out_clamp_value = opt["clamp"]
    topology = None
    if "topo" in opt:
        kv, index, index_k = opt["topo"]
        topology = NS(is_kv_source_layer=lambda i: kv, is_index_source_layer=lambda i: index,
                      is_index_k_source_layer=lambda i: index_k)
    return raw, cfg, topology


def snapshot(obj):
    simple = ("layer_idx", "qk_rope_head_dim", "qk_head_dim", "q_lora_rank", "num_heads", "wv_group_dim",
              "max_model_len", "softmax_scale", "swa_cache_num_per_channels", "is_sparse", "use_swa", "has_packed_kv",
              "use_fused_norm_rope_attn_rope_cast", "is_first_yoco_consumer_layer", "yoco_swa_share_hidden",
              "use_shared_kv", "is_kv_source", "is_index_source", "is_index_k_source", "sched_meta_key", "ratio_key",
              "fuse_kv_swa", "has_local_index", "is_c1", "current_hidden_proj_layout", "use_fp8_einsum_output",
              "einsum_out_clamp_value", "use_q_b_norm")
    observed = {k: getattr(obj, k) for k in simple if hasattr(obj, k)}
    observed["modules"] = list(dict(obj.named_modules())) if hasattr(obj, "_modules") else []
    if hasattr(obj, "_parameters"):
        observed["state"] = {k: tensor_record(v) for k, v in obj.state_dict().items()}
    for name in ("q_b_proj", "wv_weight", "shared_hidden_kv_proj", "current_hidden_proj"):
        if hasattr(obj, name) and getattr(obj, name) is not None:
            component = getattr(obj, name)
            w = getattr(component, "weight", component)
            if hasattr(w, "sf"):
                observed[name + "_sf"] = tensor_record(w.sf)
            if hasattr(component, "use_fp32_output"):
                observed[name + "_fp32"] = component.use_fp32_output
    return observed


def observe(api, cls_name, opt, should_fail=None, project=False):
    raw, cfg, topo = fixture(api, opt)
    mock = Boundary(opt)
    cls = getattr(api, cls_name)
    obj = object.__new__(cls)
    with ExitStack() as stack, torch.no_grad():
        mock.install(stack, api)
        api._get_kv_stream.cache_clear()
        try:
            if cls_name == "V4Attention":
                cls.__init__(obj, raw, opt.get("layer", 2), cfg, shared_topology=topo)
            elif cls_name == "DFlashAttention":
                cls.__init__(obj, raw, 2, cfg, prefill_only=opt.get("prefill_only", False))
            else:
                cls.__init__(obj, raw, 2, cfg)
        except Exception as e:
            if not should_fail or type(e).__name__ != should_fail:
                raise
            return {"exception": [type(e).__name__, str(e)], "partial": snapshot(obj), "events": mock.events}
        if should_fail:
            raise AssertionError(f"expected {should_fail}")
        state = snapshot(obj)
        if opt.get("swa", True):
            assert obj.kv_stream is api._get_kv_stream(2)
            assert api._get_kv_stream(4) is not obj.kv_stream
            assert api._get_kv_stream(4) is api._get_kv_stream(4)
        if cls_name != "V4AttentionBase" and not opt.get("prefill_only"):
            assert obj.out_proj.weight is raw.out_proj.weight
            state["q_b_source_alias"] = obj.q_b_proj.weight is raw.Wq.B.weight
            state["source_q_b_after"] = tensor_record(raw.Wq.B.weight)
            state["source_q_b_sf_after"] = tensor_record(raw.Wq.B.weight.sf)
            state["wv_shares_raw_storage"] = (obj.wv_weight.untyped_storage().data_ptr()
                                              == raw.Wv.weight.untyped_storage().data_ptr())
            assert state["q_b_source_alias"] == (cls_name == "DFlashAttention")
            assert state["wv_shares_raw_storage"] == (not obj.use_fused_norm_rope_attn_rope_cast)
            assert obj.use_fp8_einsum_output == (mock.gran == 32 and opt.get("clamp") is None)
        if cls_name == "V4Attention" and opt.get("sparse") and obj.has_local_index:
            assert torch.equal(obj.q_b_proj.weight[-6:], raw.index_attn.q_B.weight)
            assert torch.equal(obj.q_b_proj.weight.sf[-6:], raw.index_attn.q_B.weight.sf)
        if project:
            positions = torch.tensor([2, 5, 3])
            kwargs = obj._fused_norm_rope_cast_kwargs(positions)
            if kwargs is not None:
                assert kwargs["token_positions"] is positions and kwargs["cos_sin_cache"] is obj.rotary_emb.cos_sin_cache
                state["fused_kwargs"] = {k: v for k, v in kwargs.items() if not torch.is_tensor(v)}
            x = (torch.arange(3 * obj.num_heads * obj.qk_head_dim).bfloat16() % 14).view(3, obj.num_heads, obj.qk_head_dim)
            def q_transform(q, *, norm_args, rope_args):
                assert q is x and rope_args.positions is positions
                assert rope_args.cos_sin_cache is obj.rotary_emb.cos_sin_cache
                assert rope_args.offset == obj.qk_head_dim - obj.qk_rope_head_dim
                if norm_args is not None:
                    assert norm_args.weight is obj.q_b_norm.weight
                mock.events.append(["q-norm-rope", None if norm_args is None else norm_args.eps,
                                    rope_args.rotary_dim, rope_args.offset, rope_args.is_neox])
                return q + 1

            with patch.object(api, "fused_norm_rope_cast_store_kvcache", q_transform):
                transformed = obj._q_b_norm_rope(x, positions)
            assert (transformed is x) is obj.use_fused_norm_rope_attn_rope_cast
            state["q_rope_result"] = tensor_record(transformed)
            if opt.get("tuple_input"):
                x = (x.view(3, obj.n_wv_group, obj.wv_group_dim).to(torch.float8_e4m3fn),
                     torch.ones(3, obj.n_wv_group, obj.wv_group_dim // (32 * mock.sf_type.itemsize), dtype=mock.sf_type))
            result = obj._wv_and_o_proj(x, positions, is_prompt=opt.get("prompt", False))
            assert result.shape == (3, cfg.hidden_size)
            state["output"] = tensor_record(result)
            state["context_after"] = tensor_record(x[0] if isinstance(x, tuple) else x)
        return {"state": state, "events": mock.events}


def run(api):
    patterns = {
        "base-default-cfg": ("V4AttentionBase", {"default_cfg": True}),
        "base-unsupported-head-count": ("V4AttentionBase", {"heads": 7}),
        "base-invariant-dense": ("V4AttentionBase", {"packed": True, "prompt": True, "invariant": True}),
        "base-scaled-q": ("V4AttentionBase", {"scale": 2}, "AssertionError"),
        "base-scaled-v": ("V4AttentionBase", {"vscale": 2}, "AssertionError"),
        "base-no-swa-no-packed": ("V4AttentionBase", {"swa": False}, "AssertionError"),
        "base-no-swa-sparse": ("V4AttentionBase", {"swa": False, "sparse": True, "packed": True}, "AssertionError"),
        "v4-dense-unfused-clamp": ("V4Attention", {"packed": True, "clamp": 2}, None, True),
        "v4-no-swa": ("V4Attention", {"packed": True, "swa": False, "qnorm": False}, None, True),
        "v4-sparse-fused64": ("V4Attention", {"packed": True, "sparse": True, "gran": 64, "qnorm": False}, None, True),
        "v4-tma-fp8": ("V4Attention", {"sparse": True, "packed": True, "aligned": True, "wide_sf": True}, None, True),
        "v4-prompt-dense": ("V4Attention", {"prompt": True, "packed": True}, None, True),
        "v4-compact-yoco-source": ("V4Attention", {"sparse": True, "packed": True, "yoco": True, "topo": (True, True, False)}),
        "v4-yoco-later-consumer": ("V4Attention", {"sparse": True, "packed": True, "yoco": True, "layer": 4,
                                                    "share_hidden": False, "topo": (False, False, False)}),
        "v4-c1-index-only": ("V4Attention", {"sparse": True, "packed": True, "ratio": 1, "topo": (False, True, True)}),
        "v4-c1-both": ("V4Attention", {"sparse": True, "packed": True, "ratio": 1, "topo": (True, True, True)}),
        "v4-fused-tuple": ("V4Attention", {"tuple_input": True}, None, True),
        "v4-fast-output": ("V4Attention", {"v41f": True, "tuple_input": True}, None, True),
        "v4-window-mismatch": ("V4Attention", {"cfg_window": 2}, "AssertionError"),
        "v4-sink-mismatch": ("V4Attention", {"sink": "other"}, "AssertionError"),
        "v4-shared-index-required": ("V4Attention", {"packed": True, "sparse": True,
                                                      "topo": (True, False, True)}, "AssertionError"),
        "v4-compressor-ratio-mismatch": ("V4Attention", {"packed": True, "compressor_ratio": 7}, "AssertionError"),
        "v4-index-ratio-mismatch": ("V4Attention", {"packed": True, "sparse": True, "index_ratio": 9}, "AssertionError"),
        "v4-qnorm-with-weight": ("V4Attention", {"norm_weight": True}, "AssertionError"),
        "v4-fused-invalid-gran": ("V4Attention", {"gran": 16}, "AssertionError"),
        "dflash-prefill-only": ("DFlashAttention", {"prefill_only": True, "sink": "other"}),
        "dflash-decoder": ("DFlashAttention", {"sink": None, "tuple_input": True}, None, True),
        "dflash-bad-sink": ("DFlashAttention", {"sink": "other"}, "AssertionError"),
    }
    rows = {name: observe(api, *args) for name, args in patterns.items()}
    for name, expected in (("base-default-cfg", True), ("base-unsupported-head-count", False),
                           ("base-invariant-dense", False), ("v4-prompt-dense", True)):
        assert rows[name]["state"]["use_fused_norm_rope_attn_rope_cast"] is expected
    assert rows["v4-compact-yoco-source"]["state"]["current_hidden_proj_layout"] == (("index_weights", 3),)
    assert rows["v4-c1-both"]["state"]["current_hidden_proj_layout"] == (("kv", 8), ("index_weights", 3))
    assert rows["v4-window-mismatch"]["exception"] == ["AssertionError", "layer_idx=2: attn_module.window_size=(5, 0)"]
    return rows
