"""四个物理专家。CPU 执行参考门控、两次分组矩阵乘、SwiGLU 及回收。"""
import ast
from contextlib import ExitStack, contextmanager, nullcontext
from functools import lru_cache
import hashlib
import runpy
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
import torch.nn.functional as F

DG = "vendor/DeepGEMM/"
GATE = DG + "tests/test_mega_gate.py"
COMBINE = DG + "tests/test_mega_moe_inference.py"
MATH = DG + "deep_gemm/utils/math.py"
DIFF = DG + "deep_gemm/testing/numeric.py"
SWIGLU = DG + "third-party/tilelang_ops/swiglu_apply_weight_to_fp8.py"
MAP = DG + "deep_gemm/include/deep_gemm/epilogue/sm100_mega_gate.cuh"
LINEAR = "deepinfer/model_executor/layers/linear.py"
FILES = [GATE, COMBINE, MATH, DIFF, SWIGLU, MAP, LINEAR]


def must(value, message="上游数值参照校验失败"):
    if not value:
        raise AssertionError(message)


def bind_function(root, path, name, ns):
    tree = ast.parse((root / path).read_bytes())
    fn = next(node for node in tree.body if getattr(node, "name", "") == name)
    # Keep the source's annotation semantics, including eager evaluation in Python 3.12.
    imports = [node for node in tree.body if isinstance(node, ast.ImportFrom)
               and node.module in {"__future__", "typing"}]
    extracted = ast.Module(body=[*imports, fn], type_ignores=[])
    exec(compile(extracted, path, "exec", dont_inherit=True), ns)


@lru_cache(maxsize=4)
def references(project, reference):
    # 单 rank 同槽 reduce_scatter，接收整个发送分块。跨 rank 的通信由单独试卷验证。
    def local_reduce(out, values, group):
        assert group.size() == 1
        out.copy_(values)
    ns = dict(torch=torch, F=F, assert_check=must, NUM_TOPK=2,
              ROUTED_SCALING_FACTOR=1.5, dist=NS(reduce_scatter_tensor=local_reduce, ProcessGroup=object))
    bind_function(reference, DIFF, "calc_diff", ns)
    bind_function(reference, GATE, "check_topk_weights", ns)
    bind_function(reference, COMBINE, "_fp32_combine_reference", ns)
    for name in ("get_fp8_casting_granularity", "get_fp8_cast_params"):
        bind_function(project, LINEAR, name, ns)
    return NS(**{k: v for k, v in (ns | runpy.run_path(str(reference / MATH))).items() if not k.startswith("__")})


def signature(t):
    raw = t.detach().contiguous().view(torch.uint8).flatten().tolist()
    return {"shape": list(t.shape), "dtype": str(t.dtype), "sha256": hashlib.sha256(bytes(raw)).hexdigest()}


def at_rows(values, ids):
    if isinstance(values, tuple):
        return tuple(at_rows(x, ids) for x in values)
    # Some CPU builds lack FP8 gather while integer byte gathers work.
    if values.dtype == torch.float8_e4m3fn:
        return values.view(torch.uint8).index_select(0, ids).view(values.dtype)
    return values.index_select(0, ids)


class Event:
    def __init__(self, fixture, name, result):
        self.fixture, self.name, self.result = fixture, name, result

    def current_stream_wait(self):
        self.fixture.trace.append(["wait", self.name])
        return self.result


class LocalBuffer:
    def __init__(self, fixture):
        self.f = fixture
        self.ev = object()

    def dispatch(self, *, x, topk_idx, topk_weights, cumulative_local_expert_recv_stats, num_experts,
                 num_max_tokens_per_rank, do_expand, expert_alignment, **options):
        assert do_expand and expert_alignment == 1 and num_experts == 4 and self.f.size == 1
        ids = topk_idx
        n, k = ids.shape
        metadata = torch.full((n, k+2), -1, dtype=torch.int32)
        metadata[:, 0] = torch.arange(n)
        token_ids, slot_weights, counts = [], [], []
        for e in range(num_experts):
            rows, slots = torch.where(ids == e)
            metadata[rows, 2 + slots] = torch.arange(len(token_ids), len(token_ids)+len(rows), dtype=torch.int32)
            token_ids.extend(rows.tolist())
            slot_weights.extend(topk_weights[rows, slots].tolist())
            counts.append(len(token_ids))
            cumulative_local_expert_recv_stats[e] += len(rows)
        token_ids = torch.tensor(token_ids, dtype=torch.int64)
        handle = NS(topk_idx=ids, psum_num_recv_tokens_per_expert=torch.tensor(counts, dtype=torch.int32),
                    recv_src_metadata=metadata, do_expand=True, num_max_tokens_per_rank=num_max_tokens_per_rank,
                    psum_num_recv_tokens_per_rank=torch.tensor([n]))
        self.f.trace.append(["dispatch", counts, token_ids.tolist(), options["do_cpu_sync"]])
        return Event(self.f, "dispatch", (at_rows(x, token_ids), None, torch.tensor(slot_weights), handle))

    def capture(self):
        self.f.trace.append(["capture"])
        return self.ev

    def combine(self, x, handle, bias, previous_event, **options):
        assert previous_event is self.ev and options["allocate_on_comm_stream"]
        values = self.f.ref._fp32_combine_reference(x, handle, bias, NS(size=lambda:1))
        self.f.trace.append(["combine", bias is not None])
        return Event(self.f, "combine", (values.bfloat16(), None))


class Fixture:
    hidden = intermediate = 128
    topk = 2

    def __init__(self, api, *, rank=0, size=1, layer_idx=1, fmt="bf16", shared=True, mega=False):
        assert fmt in ("bf16", "fp8", "fp4") and 4 % size == 0
        self.api, self.ref = api, references(api._sealed_root, api._reference_root)
        self.rank, self.size, self.layer_idx = rank, size, layer_idx
        self.fmt, self.shared, self.mega = fmt, shared, mega
        self.mapping = [2, 0, 3, 1]
        self.map = torch.tensor(self.mapping, dtype=torch.int32).view(4,1)
        self.logical_count = torch.ones(4, dtype=torch.int32)
        self.count = torch.zeros(4 // size, dtype=torch.int32)
        self.finish, self.trace = [], []
        self.buf = LocalBuffer(self)
        self.clamp = 1.25
        self.bias = torch.tensor([.13, -.12, .33, -.07])
        self.image_bias = torch.tensor([-1.4, .8, -.8, 1.2])
        gen = torch.Generator().manual_seed(20261202)
        def matrix(*shape):
            return (torch.randint(-15, 16, shape, generator=gen).float()/64).bfloat16()
        self.gate = matrix(4, self.hidden)
        self.l1 = matrix(4, 2*self.intermediate, self.hidden)
        self.l2 = matrix(4, self.hidden, self.intermediate)
        self.s1 = matrix(2*self.intermediate, self.hidden)
        self.s2 = matrix(self.hidden, self.intermediate)
        self.gate_result = None
        self.wx1 = self.pack_weight(self.l1)
        self.wx2 = self.pack_weight(self.l2)
        self.ws1 = self.pack_shared(self.s1)
        self.ws2 = self.pack_shared(self.s2)
        self.buffer = self.buf

    def pack_weight(self, w):
        if self.fmt == "bf16":
            return w.clone()
        if self.fmt == "fp4":
            pairs = [self.ref.per_token_cast_to_fp4(row, True, gran_k=32, use_packed_ue8m0=True) for row in w]
        else:
            pairs = [self.ref.per_block_cast_to_fp8(row, True, gran_k=32) for row in w]
        return tuple(torch.stack(plane) for plane in zip(*pairs))

    def pack_shared(self, w):
        if self.fmt == "bf16":
            return w.unsqueeze(0)
        # The vendor Mega-MoE baseline uses FP8 per-32 shared weights in both quantized modes.
        return tuple(x.unsqueeze(0) for x in self.ref.per_token_cast_to_fp8(w,True,32,use_packed_ue8m0=True))

    def pack_act(self, x):
        if self.fmt == "bf16":
            return x.bfloat16()
        return self.ref.per_token_cast_to_fp8(x, True, gran_k=32, use_packed_ue8m0=True)

    def act(self, x):
        if isinstance(x, tuple):
            return self.ref.cast_back_from_fp8(*x, gran_k=32, use_packed_ue8m0=True)
        return x.float()

    def matrix(self, pair, expert):
        if not isinstance(pair, tuple):
            return pair[expert].float()
        values, scales = (x[expert] for x in pair)
        if values.dtype == torch.int8:
            return self.ref.cast_back_from_fp4(values, scales, gran_k=32, use_packed_ue8m0=True)
        if scales.dtype == torch.int32:
            return self.ref.cast_back_from_fp8(values,scales,gran_k=32,use_packed_ue8m0=True)
        return values.float() * scales.repeat_interleave(32, 0).repeat_interleave(32, 1)

    def inputs(self, prompt=False):
        gen = torch.Generator().manual_seed(309 + self.rank)
        x = (torch.randint(-32, 33, (4,self.hidden), generator=gen).float()/16).bfloat16()
        valid = torch.tensor([True, True, True, False])
        image = torch.tensor([False, True, False, True])
        return self.pack_act(x), x, NS(is_prompt=prompt, gate_force_random=None, gate_force_random_cp=None,
                                       images_seq_mask=image, valid_token_mask=valid)

    def bf16_gate(self, x, w, **kw):
        assert kw["scoring_func"] == "sqrtsoftplus" and not kw["use_shared_as_routed"] and kw["num_shared_experts"] == 0
        assert kw["force_random"] is None and kw["ep_rank"] == self.rank and kw["routed_scaling_factor"] == 1.5
        scores = F.softplus(x.float() @ w.float().T).sqrt()
        bias, image = kw["bias"], kw["image_token_mask"]
        if image is not None:
            bias = torch.where(image[:, None], kw["image_bias"], bias)
        logical = torch.topk(scores + bias, kw["num_topk"]).indices
        selected = scores.gather(1, logical)
        weights = selected / (selected.sum(1, keepdim=True) + 1e-20) * kw["routed_scaling_factor"]
        dup = (torch.arange(len(x))[:,None] * 23333 + kw["ep_rank"]) % kw["logical_count"][logical]
        physical = kw["to_physical_map"][logical, dup.long()].long()
        mask = kw["mask"]
        if mask is None:
            mask = torch.ones((len(x),), dtype=torch.bool)
        physical.masked_fill_(~mask[:,None], -1)
        logical.masked_fill_(~mask[:,None], -1)
        weights.masked_fill_(~mask[:,None], 0)
        if kw["out"] is not None:
            dst, dst_w = kw["out"]
            dst.copy_(physical)
            dst_w.copy_(weights)
            physical, weights = dst, dst_w
        # Both mask and bias are passed so the upstream check allocates on the input's device.
        self.ref.check_topk_weights(dict(to_physical_map=kw["to_physical_map"], bias=kw["bias"],
                 image_token_mask=image, image_bias=kw["image_bias"]), dict(topk_idx=physical,
                 topk_weights=weights, unmapped_topk_idx=logical), x.float()@w.float().T,
                 mask=mask, num_topk=kw["num_topk"])
        self.gate_result = (physical.clone(), weights.clone())
        self.trace.append(["gate", physical.tolist(), kw["out"] is not None])
        return physical, weights

    def swiglu(self, x, *, fmt, num_per_channels, topk_weights=None, clamp_value=None, **options):
        assert (fmt, num_per_channels) == (("bf16",None) if self.fmt == "bf16" else ("e4m3",32))
        gate, up = x.float().chunk(2, -1)
        if clamp_value is not None:
            gate, up = gate.clamp(max=clamp_value), up.clamp(-clamp_value, clamp_value)
        values = F.silu(gate) * up
        if topk_weights is not None:
            values = values * topk_weights.reshape(-1,1)
        self.trace.append(["swiglu", fmt, topk_weights is not None, len(x)])
        return self.pack_act(values)

    def grouped(self, a, b, d, psum, **kw):
        assert kw["use_psum_layout"] and kw["expected_m_for_psum_layout"] is None
        if self.fmt != "bf16":
            assert kw["recipe_a"] == (1,32) and kw["recipe_b"] == (1,32)
        x = self.act(a)
        start = 0
        for expert, finish in enumerate(psum.tolist()):
            d[start:finish].copy_(x[start:finish] @ self.matrix(b, expert).T)
            start = finish
        assert start == len(d)
        self.trace.append(["gemm", list(d.shape), psum.tolist(), list(kw.get("recipe_b",()))])

    def physical_weights(self, global_weights):
        nlocal = 4 // self.size
        offset = self.rank*nlocal
        if isinstance(global_weights, tuple):
            weight, sf = global_weights
            p = torch.nn.Parameter(weight[offset:offset+nlocal].clone(), requires_grad=False)
            p.sf = sf[offset:offset+nlocal].clone()
            return p
        return torch.nn.Parameter(global_weights[offset:offset+nlocal].clone(), requires_grad=False)

    def layer(self):
        # The per-rank parameter tensors have the runtime layouts produced by process_moe_weight.
        m = self.api.DeepseekMoE.__new__(self.api.DeepseekMoE)
        torch.nn.Module.__init__(m)
        m.layer_idx, m.activation_type = self.layer_idx, "swiglu"
        m.num_physical_experts = m.num_logical_experts = 4
        m.num_physical_topk = m.num_topk = self.topk
        m.ep_rank, m.ep_size = self.rank, self.size
        m.num_local_physical_experts = 4 // self.size
        m.simulated_imbalance_ratio = 0
        m.routed_scaling_factor, m.scoring_func, m.hidden_size = 1.5, "sqrtsoftplus", self.hidden
        m.e_score_correction_bias = self.bias
        m.e_score_correction_bias_vl = self.image_bias
        m.gate = NS(weight=self.gate)
        m.max_num_prefilling_tokens, m.max_num_decoding_tokens = 16, 8
        m.has_shared, m.num_shared_experts = self.shared, int(self.shared)
        m.swiglu_clamp_value = self.clamp
        m.gate_up_proj_weight, m.down_proj_weight = self.physical_weights(self.wx1), self.physical_weights(self.wx2)
        m.use_fp8_act, m.use_fp4_weight = self.fmt != "bf16", self.fmt == "fp4"
        m.use_mega_moe, m.ep_buffer = self.mega, self.buffer
        m.mma_type = {"bf16":"bf16xbf16","fp8":"fp8xfp8","fp4":"fp8xfp4"}[self.fmt]
        m.shared_gate_up_proj = lambda x:(self.act(x) @ self.matrix(self.ws1,0).T).bfloat16()
        m.shared_down_proj = lambda x:(self.act(x) @ self.matrix(self.ws2,0).T).bfloat16()
        m.shared_weights_kwargs = {"shared_l1_weights":self.ws1, "shared_l2_weights":self.ws2} if self.shared else {}
        m.mega_moe_func = self.fused
        m.sym_buffer = None
        return m

    def sym_inputs(self, model, hidden, bf16):
        rows = len(bf16)
        def storage(x):
            return torch.zeros((rows+2, *x.shape[1:]), dtype=x.dtype)
        sx = storage(hidden[0] if isinstance(hidden,tuple) else bf16)
        sf = storage(hidden[1]) if isinstance(hidden,tuple) else None
        model.sym_buffer = NS(x=sx, x_sf=sf, topk_idx=torch.full((rows+2,self.topk),-13,dtype=torch.int64),
                             topk_weights=torch.full((rows+2,self.topk),-13,dtype=torch.float32))
        if sf is not None:
            sx[:rows].copy_(hidden[0])
            sf[:rows].copy_(hidden[1])
            return sx[:rows], sf[:rows]
        return hidden

    def fused(self, out, w1, w2, sym, **kw):
        assert self.size == 1 and kw["fast_math"] and kw["activation"] == "swiglu"
        assert ("shared_l1_weights" in kw) == self.shared
        ids, ws = sym.topk_idx[:len(out)], sym.topk_weights[:len(out)]
        x = sym.x[:len(out)] if self.fmt == "bf16" else (sym.x[:len(out)],sym.x_sf[:len(out)])
        # Independently supplied operator consumes the actual buffer / positional weights.
        vals = torch.zeros_like(out, dtype=torch.float32)
        for group in range(4):
            rows, slots = torch.where(ids == group)
            kw["cumulative_local_expert_recv_stats"][group] += len(rows)
            inp = self.act(at_rows(x, rows))
            projection = (inp @ self.matrix(w1,group).T).bfloat16()
            acts = self.swiglu(projection, fmt="bf16" if self.fmt=="bf16" else "e4m3",
                               num_per_channels=None if self.fmt=="bf16" else 32,
                               clamp_value=kw["activation_clamp"], topk_weights=ws[rows,slots])
            result = (self.act(acts) @ self.matrix(w2,group).T).bfloat16()
            vals.index_add_(0,rows,result.float())
        if self.shared:
            proj = (self.act(x) @ self.matrix(kw["shared_l1_weights"],0).T).bfloat16()
            acts = self.swiglu(proj, fmt="bf16" if self.fmt=="bf16" else "e4m3",
                               num_per_channels=None if self.fmt=="bf16" else 32, clamp_value=kw["activation_clamp"])
            vals += (self.act(acts) @ self.matrix(kw["shared_l2_weights"],0).T).bfloat16().float()
        out.copy_(vals)
        self.trace.append(["fused",self.shared,kw.get("low_latency",False)])

    def expected(self, x, md):
        # Per-token oracle ranks the logical experts in Python, multiplies each expert row
        # separately and never dispatches. Use the vendor casts for both rounding boundaries.
        quantized = self.act(self.pack_act(x))
        physical, route_weights, outputs = [], [], []
        gweights = self.gate.float()
        def apply(v,w1,w2,expert,weight):
            proj = torch.mv(self.matrix(w1,expert), v).bfloat16().float()
            g,u = proj.chunk(2)
            g = g.clamp(max=self.clamp)
            z = (g * torch.sigmoid(g)) * u.clamp(-self.clamp,self.clamp) * weight
            z = self.act(self.pack_act(z[None]))[0]
            return torch.mv(self.matrix(w2,expert), z).bfloat16().float()
        for row in range(len(x)):
            logits = torch.mv(gweights, x[row].float())
            scores = F.softplus(logits).sqrt()
            bias = self.image_bias if md.images_seq_mask is not None and md.images_seq_mask[row] else self.bias
            logical = sorted(range(len(self.logical_count)), key=lambda e:-(scores[e]+bias[e]).item())[:self.topk]
            unnorm = scores[logical]
            weights = unnorm / (unnorm.sum() + 1e-20) * 1.5
            active = md.valid_token_mask is None or bool(md.valid_token_mask[row])
            selected = [int(self.map[e, (self.rank + 23333*row) % int(self.logical_count[e])]) for e in logical] if active else [-1]*self.topk
            weights = weights if active else torch.zeros_like(weights)
            v = quantized[row]
            total = apply(v,self.ws1,self.ws2,0,1.) if self.shared else torch.zeros(self.hidden)
            for k, expert in enumerate(selected):
                if expert >= 0:
                    total += apply(v,self.wx1,self.wx2,expert,weights[k])
            outputs.append(total.bfloat16())
            physical.append(selected)
            route_weights.append(weights)
        output = torch.stack(outputs) if outputs else torch.empty((0,self.hidden),dtype=torch.bfloat16)
        return output, torch.tensor(physical,dtype=torch.int64).reshape(-1,self.topk), (
            torch.stack(route_weights) if route_weights else torch.empty((0,self.topk)))

    @contextmanager
    def patches(self):
        # Relocate only the hard-coded output allocator. CPU float8 values stay in their
        # original types and shapes throughout the public method call.
        real_empty = torch.empty
        def empty(*args,**kw):
            if kw.get("device") == "cuda":
                kw["device"] = "cpu"
            return real_empty(*args,**kw)
        balance = NS(logical_to_physical_map=self.map, logical_count=self.logical_count,
                     expert_count=self.count)
        eplb = NS(layer=lambda idx:balance, num_moe_layers=2, update_step=self.finish.append)
        dg = NS(bf16_mega_gate=self.bf16_gate, m_grouped_bf16_gemm_nt_contiguous=self.grouped,
                m_grouped_fp8_fp4_gemm_nt_contiguous=self.grouped, get_mk_alignment_for_contiguous_layout=lambda:1)
        names = dict(deep_gemm=dg, PG=NS(context_parallel_group=lambda:NS(size=lambda:1), get_rank=lambda:self.rank),
                     PLATFORM=NS(is_gpu=True,is_npu=False), envs=NS(DEEPINFER_USERBUFFER_COMM_SMS=8,
                     DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE="compact"), eplb=NS(current=lambda:eplb),
                     get_fp8_casting_granularity=self.ref.get_fp8_casting_granularity,
                     get_fp8_cast_params=self.ref.get_fp8_cast_params, swiglu_forward_and_per_token_cast=self.swiglu,
                     limit_num_sms=lambda *a,**k:nullcontext(), cuda_graph_timer=NS(record=lambda *a,**k:nullcontext()))
        with patch.multiple(self.api, **names), patch.object(torch, "empty", empty):
            yield self


@contextmanager
def built_layer(f):
    """从 FusedExperts 的二维 HF 参数到原 DeepseekMoE.__init__ / allocate_userbuffer / forward。"""
    api = f.api
    cfg = api.AttrDict(hidden_size=f.hidden,fp8_mlp=f.fmt!="bf16",mxfp4=f.fmt=="fp4",
             activation_type="swiglu",swiglu_limit=f.clamp,vision=True,
             engine_type=api.EngineType.COMPLETION,num_hidden_layers=2,
             max_num_decoding_tokens=8,max_num_prefilling_tokens=16,
             moe=dict(n_routed_experts=4,n_shared_experts=1,moe_intermediate_size=f.intermediate,
                      num_experts_per_tok=2,topk_method="noaux_tc",norm_topk_prob=True,
                      scoring_func="sqrtsoftplus",routed_scaling_factor=1.5))
    group = NS(rank=lambda:0,size=lambda:1)
    def param(t):
        return torch.nn.Parameter(t.clone(),requires_grad=False)
    def hf_weight(linear,packed):
        if isinstance(packed, tuple):
            data, sf = packed
        else:
            data, sf = packed, None
        if f.fmt == "fp4":
            linear.weight = param(data)
            linear.weight.sf = sf.clone()
        else:
            linear.weight = param(data.mT.contiguous().flatten(0,1))
            if sf is not None:
                linear.weight.sf = sf.mT.contiguous().flatten(0,1)
    def shared_weight(linear,packed):
        if isinstance(packed,tuple):
            linear.weight = param(packed[0][0])
            linear.weight.sf = packed[1][0].clone()
        else:
            linear.weight = param(packed[0])
    def shared_fp8(a,b,out,acc,recipe):
        assert acc is None and recipe==(1,1,32)
        w=f.ref.cast_back_from_fp8(*b,gran_k=32,use_packed_ue8m0=True)
        out.copy_(f.act(a) @ w.T)
    def shared_bf16(x,w,out,c):
        assert c is None
        out.copy_(x.float() @ w.float().T)
    container_pg=api.FusedExperts.__init__.__globals__["PG"]
    linear_gemm=api.ReplicatedLinear.__init__.__globals__["deep_gemm"]
    with ExitStack() as stack, torch.random.fork_rng(devices=[]):
        for pg in (api.PG, container_pg):
            for name,method in (("expert_parallel_group",lambda:group),("context_parallel_group",lambda:group),
                                ("is_within_nvl_domain",lambda group:False)):
                stack.enter_context(patch.object(pg,name,method,create=True))
        for name,method in (("get_theoretical_mk_alignment_for_contiguous_layout",lambda:1),
                            ("set_mk_alignment_for_contiguous_layout",lambda n:must(n==1)),
                            ("transform_sf_into_required_layout",lambda sf,*a,**k:sf.clone())):
            stack.enter_context(patch.object(api.deep_gemm,name,method,create=True))
        stack.enter_context(patch.object(api.tile_kernels, "set_token_alignment",lambda n:must(n==1),create=True))
        stack.enter_context(patch.object(linear_gemm,"bf16_gemm_nt",shared_bf16,create=True))
        stack.enter_context(patch.object(linear_gemm,"fp8_fp4_gemm_nt",shared_fp8,create=True))
        stack.enter_context(patch.object(api,"userbuffer",NS(allocate_ep=lambda *a,**k:f.buffer)))
        torch.manual_seed(3901)
        c=api.FusedExperts(cfg,f.layer_idx)
        hf_weight(c.linear1,f.wx1)
        hf_weight(c.linear2,f.wx2)
        c.gate.Wgate.weight=param(f.gate)
        c.gate.e_score_correction_bias=param(f.bias)
        c.gate.e_score_correction_bias_vl=param(f.image_bias)
        shared_weight(c.shared_experts[0].linear1,f.ws1)
        shared_weight(c.shared_experts[0].linear2,f.ws2)
        m=api.DeepseekMoE(c,f.layer_idx,cfg)
        assert isinstance(m.gate,api.ReplicatedLinear) and not m.use_mega_moe
        m.allocate_userbuffer()
        assert m.ep_buffer is f.buffer
        assert (c.linear1.weight.untyped_storage().nbytes()==0) == (f.fmt!="fp4")
        yield m


def scenario(api, fmt, *, prompt=False, mega=False, shared=True, image=True, mask="mixed", built=False, replicas=False):
    f = Fixture(api, fmt=fmt, mega=mega, shared=shared)
    if replicas:
        f.logical_count = torch.tensor([1,2,1],dtype=torch.int32)
        f.map = torch.tensor([[2,-1], [0,3], [1,-1]],dtype=torch.int32)
        f.bias, f.image_bias, f.gate = f.bias[:3], f.image_bias[:3], f.gate[:3]
        f.wx1[3].copy_(f.wx1[0])
        f.wx2[3].copy_(f.wx2[0])
    hidden,x,md = f.inputs(prompt)
    if not image:
        md.images_seq_mask = None
    if mask == "none":
        md.valid_token_mask = None
    if mask == "all-off":
        md.valid_token_mask.fill_(False)
    if mask == "empty":
        x = x[:0]
        hidden = f.pack_act(x)
        md.valid_token_mask = md.valid_token_mask[:0]
        md.images_seq_mask = None if md.images_seq_mask is None else md.images_seq_mask[:0]
    expected, ids, w = f.expected(x,md)
    before = signature(x)
    with f.patches(), ExitStack() as constructor:
        m = constructor.enter_context(built_layer(f)) if built else f.layer()
        if mega:
            hidden = f.sym_inputs(m,hidden,x)
        out = m(hidden,x,md)
    assert torch.equal(out,expected), (fmt,mega,(out.float()-expected.float()).abs().max())
    assert torch.equal(f.gate_result[0],ids) and torch.allclose(f.gate_result[1],w,atol=1e-7,rtol=1e-7)
    counts = torch.bincount(ids[ids>=0],minlength=4)
    assert f.count.tolist() == counts.tolist() and f.finish == ([] if prompt else [False])
    assert before == signature(x)
    if mega:
        assert m.sym_buffer.topk_idx[len(x):].eq(-13).all() and m.sym_buffer.topk_weights[len(x):].eq(-13).all()
    return {"input":before, "physical_topk":ids.tolist(), "topk_weights":w.tolist(), "output":signature(out),
            "first_four":out[:,:4].float().tolist(), "expert_counts":f.count.tolist(),
            "weights":{"L1":signature(m.gate_up_proj_weight),"L2":signature(m.down_proj_weight)},
            "events":f.trace, "finish":f.finish}


def single_down_projection_weight(api):
    rows = []
    for delta in (0, 8):
        fixture = Fixture(api)
        fixture.wx2[2, 0, 0] += delta
        weight = fixture.wx2[2, 0, 0].item()
        hidden, x, metadata = fixture.inputs()
        expected, ids, _ = fixture.expected(x, metadata)
        with fixture.patches(), built_layer(fixture) as layer:
            actual = layer(hidden, x, metadata)
        assert torch.equal(actual, expected) and torch.equal(fixture.gate_result[0], ids)
        rows.append((actual, ids, weight))

    (before, ids, old_weight), (after, changed_ids, new_weight) = rows
    assert torch.equal(ids, changed_ids) and old_weight != new_weight
    routed_tokens = (ids == 2).any(dim=1).nonzero().flatten().tolist()
    changed = (before != after).nonzero().tolist()
    assert routed_tokens == [2] and changed == [[2, 0]]
    return {"changed": changed, "route": ids.tolist(), "weight": [old_weight, new_weight],
            "output": [before[:, 0].tolist(), after[:, 0].tolist()]}


def run(api):
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.inference_mode():
            out = {}
            for fmt in ("bf16","fp8","fp4"):
                out[fmt+"/expanded"] = scenario(api,fmt)
                out[fmt+"/mega"] = scenario(api,fmt,mega=True)
                for key in ("physical_topk","topk_weights","output","expert_counts"):
                    assert out[fmt+"/expanded"][key] == out[fmt+"/mega"][key]
            out["bf16/text"] = scenario(api,"bf16",image=False)
            out["bf16/without-shared"] = scenario(api,"bf16",shared=False)
            out["bf16/prefill"] = scenario(api,"bf16",prompt=True)
            out["fp4/no-mask"] = scenario(api,"fp4",mask="none")
            out["bf16/all-off"] = scenario(api,"bf16",mask="all-off",shared=False)
            out["fp8/empty"] = scenario(api,"fp8",mask="empty")
            for fmt in ("bf16","fp8","fp4"):
                out[fmt+"/from-container"] = scenario(api,fmt,built=True)
                assert out[fmt+"/from-container"]["output"] == out[fmt+"/expanded"]["output"]
            out["bf16/replica"] = scenario(api,"bf16",replicas=True)
            out["bf16/down-projection-one-weight"] = single_down_projection_weight(api)
            base = out["bf16/expanded"]
            assert out["bf16/text"]["physical_topk"] != base["physical_topk"]
            assert out["bf16/text"]["first_four"][1] != base["first_four"][1]
            assert out["bf16/without-shared"]["output"] != base["output"]
            assert out["bf16/all-off"]["expert_counts"] == [0,0,0,0]
            return out
    finally:
        torch.set_num_threads(previous)
