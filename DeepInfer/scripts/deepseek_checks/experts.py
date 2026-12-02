"""核对异构专家分组、模拟偏载、路由缓冲及两个 Gloo rank 的负载统计。"""
from __future__ import annotations

import ast
from contextlib import ExitStack, contextmanager, nullcontext
import math
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from torch import nn
import torch.distributed as dist

BASE = "deepinfer/model_executor/"
MLP = BASE + "models/v4_modules/mlp.py"
ATTN = BASE + "models/v4_modules/attn.py"
UB = BASE + "parallel_utils/userbuffer.py"
STEP = BASE + "layers/tilelang_ops/update_eplb_step.py"
FILES = [MLP, ATTN, UB, STEP, BASE + "eplb/__init__.py"]
COLLECTIVE = "Gloo reduce (per-layer physical counts to logical owner) + all_gather_into_tensor (per-rank two-step load)"


def extract(root, path, namespace, selected, owner=None):
    """取指定依赖的实际定义，保留函数体。被移植的 deepseek.py 始终由正常装入器提供。"""
    path = Path(root) / path
    tree = ast.parse(path.read_text(), str(path))
    if owner:
        tree = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == owner)
    found = [node for node in tree.body if getattr(node, "name", None) in selected]
    assert {node.name for node in found} == set(selected)
    tree = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias("annotations")], level=0), *found], type_ignores=[])
    exec(compile(ast.fix_missing_locations(tree), str(path), "exec"), namespace)
    return namespace


class CpuTorch:
    """只替换本卷调用到的设备参数。PyTorch 张量与算子仍用真实实现。"""
    def __getattr__(self, name):
        return getattr(torch, name)

    def device(self, device):
        assert device == "cuda"
        return torch.device("cpu")

    def empty(self, *args, **kw):
        if kw.get("device") == "cuda":
            kw["device"] = "cpu"
        return torch.empty(*args, **kw)

    def zeros(self, *args, **kw):
        if kw.get("device") == "cuda":
            kw["device"] = "cpu"
        return torch.zeros(*args, **kw)


class LocalGroup:
    def size(self): return 1
    def rank(self): return 0


def expected_error(kind, call):
    try:
        call()
    except kind as exc:
        return [type(exc).__name__, str(exc)]
    raise AssertionError(f"expected {kind.__name__}")


@contextmanager
def expert_scope(api):
    cpu = CpuTorch()
    ep = api.eplb
    assert ep.current() is None
    env = NS(DEEPINFER_EXPERT_COUNT_WINDOW_SIZE=2, DEEPINFER_EXPERT_REARRANGEMENT_STEP_INTERVAL=0,
             DEEPINFER_REARRANGE_AFTER_PREFILL_IN_NORMAL_ENGINE=True, DEEPINFER_MOE_LB_STAT_INTERVAL=2)
    ref = extract(api._sealed_root, STEP, {"torch": torch}, ["update_eplb_step_ref"])["update_eplb_step_ref"]
    resets = []
    shuffle = NS(configure_mirrors=lambda entries: resets.append(["configure", len(entries)]), reset=lambda: resets.append(["reset"]))
    with ExitStack() as stack:
        for obj, attrs in ((api, {"torch": cpu}), (ep, {"torch": cpu, "envs": env, "update_eplb_step": ref,
                            "SHUFFLE_OPS": shuffle, "PG": NS(is_within_nvl_domain=lambda group: False)})):
            for k, v in attrs.items():
                stack.enter_context(patch.object(obj, k, v, create=True))
        try:
            yield env, resets
        finally:
            ep.destroy_current()


def row_tensor(n, a, b, seed, dtype):
    data = (torch.arange(n * a * b).reshape(n, a, b) + seed) % 19
    return data.to(dtype)


def make_layers(moe_class, group, second_group):
    # The same byte layout at indices 0/2 is backed by opposite input strides.
    specs = [("fp4", 4, 3, group), ("bf16", 4, 3, group), ("fp4", 4, 3, group),
             ("mxfp8", 4, 3, group), ("fp4", 4, 5, group), ("fp4", 4, 3, second_group),
             ("fp4", 6, 3, group)]
    layers, normalized = [], []
    for i, (fmt, physical, width, pg) in enumerate(specs):
        moe = moe_class.__new__(moe_class)
        nn.Module.__init__(moe)
        moe.ep_group, moe.ep_size = pg, pg.size()
        moe.num_logical_experts = moe.num_routed_experts = 3
        moe.num_extra_experts = physical - 3
        moe.num_physical_experts, moe.num_local_physical_experts = physical, physical // pg.size()
        moe.num_physical_topk, moe.simulated_imbalance_ratio = 1, 0.0
        dtype = {"fp4": torch.int8, "mxfp8": torch.float8_e4m3fn, "bf16": torch.bfloat16}[fmt]
        n = moe.num_local_physical_experts
        weights = [row_tensor(n, a, b, 2*i+j, dtype) for j, (a,b) in enumerate(((8,width),(6,2)))]
        scale = []
        for j, (key, base) in enumerate(zip(("gate_up_proj_weight","down_proj_weight"), weights)):
            value = base.mT if (i+j) % 3 == 0 else base
            if fmt != "bf16":
                sf = row_tensor(n, 3, 2, 31+i+j, torch.int32)
                scale.append(sf)
                value.sf = sf if j else sf.mT
            setattr(moe, key, value)
        layers.append(moe)
        normalized.append(weights + scale)
    return layers, normalized


def eplb_layout(api, group, other_group):
    cls, ep = api.DeepseekForCausalLM, api.eplb
    with expert_scope(api) as (env, resets):
        layers, expected = make_layers(api.DeepseekMoE, group, other_group)
        cfg = NS(engine_type=api.EngineType.NORMAL)
        # A late missing scale prevents installing the global manager.
        del layers[-1].down_proj_weight.sf
        err_scale = expected_error(AttributeError, lambda: cls._init_eplb(layers,cfg))
        assert ep.current() is None
        layers[-1].down_proj_weight.sf = expected[-1][-1]
        env.DEEPINFER_EXPERT_COUNT_WINDOW_SIZE = -1
        err_window = expected_error(ValueError, lambda: cls._init_eplb(layers,cfg))
        assert ep.current() is None
        env.DEEPINFER_EXPERT_COUNT_WINDOW_SIZE = 2
        cls._init_eplb(layers,cfg)
        manager = ep.current()
        assert type(manager) is ep.ExpertLoadBalancerManager and manager.num_moe_layers == 7
        refs = manager._layer_refs
        indices = [[i for i, (bal, _) in enumerate(refs) if bal is group_lb] for group_lb in manager._load_balancers]
        assert indices == [[0,2],[1],[3],[4],[5],[6]]
        maps, buffers = [], []
        for i, (moe, (lb, local), target) in enumerate(zip(layers, refs, expected, strict=True)):
            assert type(lb) is ep.ExpertLoadBalancer and lb._schedule_rearrangement_after_prefill
            assert lb._ep_group is moe.ep_group
            weights = lb._expert_weights[local]
            assert len(weights) == len(target)
            for value, original in zip(weights, target, strict=True):
                assert value.dtype == original.dtype and tuple(value.shape) == tuple(original.shape)
                assert value.data_ptr() == original.data_ptr() and value.stride() == original.stride()
                assert torch.equal(value.view(torch.uint8),original.view(torch.uint8))
            state = manager.layer(i)
            local_n = moe.num_local_physical_experts
            assert state.expert_count.shape == (local_n,) and state.expert_count.data_ptr() == lb.expert_count[local].data_ptr()
            state.expert_count.fill_(17+i)
            assert lb.expert_count[local].tolist() == [17+i]*local_n
            physical_map = [j % 3 for j in range(moe.num_physical_experts)]
            inverse = [[k for k,v in enumerate(physical_map) if v == j] for j in range(3)]
            expected_count = list(map(len, inverse))
            slots = moe.num_extra_experts+1
            assert state.logical_to_physical_map.tolist() == [row+[-1]*(slots-len(row)) for row in inverse]
            assert state.logical_count.tolist() == expected_count
            assert lb.physical_to_logical_map[local].tolist() == physical_map
            maps.append(physical_map)
            buffers.append([[list(w.shape),str(w.dtype),list(w.stride())] for w in weights])
        err_reinit = expected_error(AssertionError, lambda: cls._init_eplb(layers,cfg))
        assert ep.current() is manager
        cls.__del__(None)
        assert ep.current() is None
        cls.__del__(None)
        with patch.object(api, "eplb", None):
            cls.__del__(None)
        assert resets[-2:] == [["reset"],["reset"]]
        cls._init_eplb([],NS(engine_type=api.EngineType.COMPLETION))
        assert ep.current().num_moe_layers == 0
        cls.__del__(None)
        return dict(groups=indices, maps=maps, weights=buffers,
                    failures=[err_scale,err_window,err_reinit], empty_layers=0, reset_calls=sum(x==["reset"] for x in resets))


def dependencies(api):
    moe=api.DeepseekMoE
    mlp=sys.modules[moe.__module__]
    assert Path(mlp.__file__).name == "mlp.py"
    ag_fns=[]
    for cl in ("V4AttentionBase","V4Attention"):
        d=extract(api._sealed_root, ATTN, {"torch":torch}, ["get_max_ag_bytes_per_rank"], cl)
        ag_fns.append(d["get_max_ag_bytes_per_rank"])
    return moe,mlp,ag_fns


def new_moe(cls):
    m=cls.__new__(cls)
    nn.Module.__init__(m)
    return m


def imbalance(api, moe_class):
    class Tree(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks=nn.ModuleList([new_moe(moe_class),nn.Identity(),new_moe(moe_class)])
            self.reused=self.blocks[0]
    tree=Tree()
    a,other,b=tree.blocks
    for m in (a,b):
        m.ep_size,m.num_local_physical_experts,m.num_physical_experts,m.num_physical_topk=2,2,4,1
        m.simulated_imbalance_ratio=0.0
    def ratios():
        assert not hasattr(other,"simulated_imbalance_ratio")
        return [a.simulated_imbalance_ratio,b.simulated_imbalance_ratio]
    cm=lambda r:api.DeepseekForCausalLM.simulated_moe_imbalance(tree,r)
    def invalid():
        with cm(0.75):
            raise RuntimeError("unexpected yield")
    records=[]
    err=expected_error(AssertionError,invalid)
    assert ratios()==[0,0]
    with torch.random.fork_rng(devices=[]), cm(3) as entered:
        assert entered is None and ratios()==[3,3]
        # x=3/4, k=1, n_local=n_remote=2, hence f=(7/8)/(5/8)=1.4.
        assert math.isclose(a._map_unbalanced_ratio_to_factor(3),1.4)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(421)
            scores=torch.empty((40,4))
            scores[:,:2].uniform_(to=1.4)
            scores[:,2:].uniform_(to=1)
            expected_ids=scores.argmax(-1,keepdim=True)
            expected_values=scores.gather(1,expected_ids)
        torch.manual_seed(421)
        output=(torch.full((40,1),-1,dtype=torch.long),torch.full((40,1),-1.0))
        ids,vals=a.gate_forward(torch.zeros(40,2),None,out=output)
        assert ids is output[0] and vals is output[1]
        assert torch.equal(ids,expected_ids) and torch.equal(vals,expected_values)
        histogram=ids.flatten().bincount(minlength=4).tolist()
        records.append(ratios())
        with cm(7):
            records.append(ratios())
        records.append(ratios())
    records.append(ratios())
    assert records==[[3,3],[7,7],[0,0],[0,0]]
    raised=ArithmeticError("body")
    try:
        with cm(2):
            assert ratios()==[2,2]
            raise raised
    except ArithmeticError as exc:
        assert exc is raised
    assert ratios()==[0,0]
    with cm(3):
        try:
            with cm(7):
                assert ratios()==[7,7]
                raise raised
        except ArithmeticError as exc:
            assert exc is raised and ratios()==[0,0]
            after_exception=ratios()
    return dict(after_inner_exception=after_exception,nested=records,invalid=err,body_error=str(raised),seed=421,top1_histogram=histogram)


class EpMemory:
    @staticmethod
    def get_buffer_size_hint(**kw):
        return kw["num_max_tokens_per_rank"] * kw["hidden"] * 2
    def __init__(self,**kw):
        self.kw=kw
        self.num_bytes=self.get_buffer_size_hint(**kw)
        self.buffer=torch.zeros(self.num_bytes,dtype=torch.uint8)
    def destroy(self): pass


class SymMemory:
    def __init__(self,base,**kw):
        self.kw=kw
        self.buffer=torch.zeros(kw["num_experts"]*kw["hidden"]*8,dtype=torch.uint8) if base is None else base.buffer.view(-1)
    def destroy(self): pass


class CpMemory:
    def __init__(self,group,num_bytes):
        self.num_bytes=num_bytes
        self.buffer=torch.zeros(num_bytes,dtype=torch.uint8)
    def destroy(self): pass


def buffers(api,moe_class,mlp,ag_fns,cp_group):
    events=[]
    pg=NS(context_parallel_group=lambda:cp_group,wait_device_groups=lambda group:None,
          device_fence=nullcontext)
    env=NS(DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE="compact",DEEPINFER_MAX_BACKTRACKING_TOKENS=2,
           DEEPINFER_BATCH_INVARIANT=True,DEEPINFER_EXPERT_REARRANGEMENT_STEP_INTERVAL=4,
           DEEPINFER_USERBUFFER_COMM_SMS=6)
    u=sys.modules[api.userbuffer.__class__.__module__]
    assert Path(u.__file__).name=="userbuffer.py"
    class Observed(u._UserBufferManager):
        def allocate_cp(self,group,max_ag_bytes_per_rank):
            events.append(["cp",max_ag_bytes_per_rank])
            return super().allocate_cp(group,max_ag_bytes_per_rank)
    ub=Observed()
    class Attention:
        def __init__(self,i): self.i=i
        def get_max_ag_bytes_per_rank(self,n,t):
            if self.i==1:
                att=NS(qk_head_dim=4,use_swa=True,is_c1=False,current_hidden_proj_layout=[("kv",4),("index_kv",2),("q",8)],
                       shared_hidden_kv_proj=NS(output_size=2),kv_compress_ratio=4,PackedWkv=True)
                v=ag_fns[1](att,n,t)
                assert v == n*4*4 + n*2*4 + (n//4)*3*2 + t*6*4
            else:
                v=ag_fns[0](NS(qk_head_dim=5),n,t)
                assert v==n*10
            events.append(["attention",self.i,n,t,v])
            return v
    layers=[]
    for i,mma in enumerate(("fp8xfp4","fp8xfp8","fp8xfp8","fp8xfp4")):
        m=new_moe(moe_class)
        m.ep_group,m.use_mega_moe,m.use_fp8_act=cp_group,i!=1,True
        m.num_physical_experts,m.max_num_tokens,m.num_physical_topk,m.hidden_size=4,8,1,8
        m.gate_up_proj_weight=torch.zeros(2,12,4,dtype=torch.int8)
        m.num_shared_experts,m.mma_type,m.activation_type=1,mma,"swiglu"
        layers.append(NS(mlp=m,self_attn=Attention(i)))
    class Engram:
        fail=True
        def initialize(self):
            events.append(["engram"])
            if self.fail:
                self.fail=False
                raise RuntimeError("engram init")
    engram=Engram()
    model=NS(hidden_size=8,cfg=NS(max_num_prefilling_tokens=8,max_num_batched_tokens=14,max_num_seqs=2,hc_mult=6),
             model=NS(yoco_boundary_layer_idx=1,layers=layers[:2],engram_runtime=engram),
             model_metadata=NS(kv_compress_ratio_list=[1,4]),num_mtp_moe_layers=2,
             MTP_module=NS(moe_layer_list=lambda:layers[2:]))
    alloc=lambda:api.DeepseekForCausalLM.allocate_userbuffer(model)
    with ExitStack() as mocks:
        for obj, fields in ((api,dict(envs=env,PG=pg,userbuffer=ub)),(mlp,dict(userbuffer=ub)),
                (u,dict(PG=pg,envs=env,CPManager=CpMemory,EPBuffer=EpMemory,PLATFORM=NS(is_gpu=False),
                        deep_ep=NS(get_num_rdma_alignment=lambda:16,get_num_allocation_alignment=lambda:64),
                        deep_gemm=NS(SymmBuffer=SymMemory)))):
            for k,v in fields.items():
                mocks.enter_context(patch.object(obj,k,v))
        err=expected_error(RuntimeError,alloc)
        assert err==["RuntimeError","engram init"]
        assert events==[["attention",0,8,10,80],["attention",1,8,10,444],["attention",2,8,10,80],
                        ["attention",3,8,10,80],["cp",768],["engram"]]
        first=list(events); events.clear()
        s1,ep,s2,s3=(layers[0].mlp.sym_buffer,layers[1].mlp.ep_buffer,layers[2].mlp.sym_buffer,layers[3].mlp.sym_buffer)
        assert s1 is s3 and s2 is not s1 and s1.buffer.data_ptr()==s2.buffer.data_ptr()
        assert s1.kw["mma_type"]=="fp8xfp4" and s2.kw["mma_type"]=="fp8xfp8"
        assert s1.kw["intermediate_hidden"]==6 and ep.kw["use_fp8_dispatch"] and not ep.kw["allow_multiple_reduction"]
        alloc()
        assert events==first and s1 is layers[0].mlp.sym_buffer and ep is layers[1].mlp.ep_buffer
        cp=ub.cp
        if cp_group.size()==1:
            assert cp is None
        else:
            assert cp.num_bytes==((768*cp_group.size()+8*16+63)//64)*64
        env.DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE="mask"
        model.model.engram_runtime=None
        model.num_mtp_moe_layers=0
        events.clear()
        alloc()
        assert events==[["attention",0,8,10,80],["attention",1,8,10,444],["cp",444]] and ub.cp is cp
        mask=list(events); events.clear()
        model.model.yoco_boundary_layer_idx=None
        env.DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE="compact"
        model.cfg.max_num_batched_tokens=4
        alloc()
        assert events==[["attention",0,8,4,80],["attention",1,8,4,300],["cp",300]]
        tight=list(events); events.clear()
        model.model.layers=[]
        model.model_metadata.kv_compress_ratio_list=[]
        del model.cfg.hc_mult
        model.model.yoco_boundary_layer_idx=0
        alloc()
        assert events==[["cp",128]]
        result=dict(compact=first,mask=mask,clamped_tail=tight,no_layers=list(events),init_failure=err,
                    cp_bytes=cp.num_bytes if cp else 0,specs=[s1.kw["mma_type"],s2.kw["mma_type"]],
                    equal_spec_identity=s1 is s3,different_spec_shared_storage=s1.buffer.data_ptr()==s2.buffer.data_ptr(),
                    ep_bytes=ep.num_bytes,ep_fp8_dispatch=ep.kw["use_fp8_dispatch"])
        ub.close()
        assert ub.cp is ub.ep is None and not ub._sym_buffers
        return result


def run(api):
    moe,mlp_ns,ags=dependencies(api)
    group=LocalGroup()
    with patch.object(mlp_ns,"torch",CpuTorch()):
        return dict(layout=eplb_layout(api,group,LocalGroup()), imbalance=imbalance(api,moe),
                    buffers=buffers(api,moe,mlp_ns,ags,group))


def hist_value(rank,history,layer,slot):
    return (rank+1)*100 + 20*history + 3*layer + slot


def request_counts(rank,tick,layer):
    # 刻意交替最忙的 rank，使逐步最大值与两步先相加后取最大值不同。
    largest = (tick+layer)%2 == rank
    return [20 + layer*2 + tick, 8] if largest else [1, tick+layer]


def collective_case(api,rank):
    group=dist.group.WORLD
    cls=api.DeepseekForCausalLM
    ep=api.eplb
    moes,_,ags=dependencies(api)
    with expert_scope(api), ExitStack() as patches:
        layers,_=make_layers(moes,group,group)
        # Three original global layer positions, two layouts. Rank 1 owns the
        # second layer of group 0 and still contributes to the single-layer group.
        layers=layers[:3]
        cls._init_eplb(layers,NS(engine_type=api.EngineType.NORMAL))
        manager=ep.current()
        owners,reduce_count=[],0
        original_reduce=dist.reduce
        def reduce(tensor,dst,op,group):
            nonlocal reduce_count
            reduce_count+=1
            return original_reduce(tensor,dst=dst,op=op,group=group)
        scoped_dist=NS(reduce=reduce,get_global_rank=dist.get_global_rank,ReduceOp=dist.ReduceOp)
        patches.enter_context(patch.object(ep,"dist",scoped_dist))
        for gi,lb in enumerate(manager._load_balancers):
            indices=[i for i,(bal,_) in enumerate(manager._layer_refs) if bal is lb]
            for h in range(2):
                for li,glob in enumerate(indices):
                    lb._expert_count_window[h,li].copy_(torch.tensor([hist_value(rank,h,glob,k) for k in range(2)]))
            actual=lb._aggregate_local_history()
            nums=[]
            for li in range(rank,len(indices),2):
                glob=indices[li]
                row=[]
                for h in range(2):
                    expected=[0]*3
                    for source_rank in (0,1):
                        for slot in range(2):
                            logical=[0,1,2,0][2*source_rank+slot]
                            expected[logical]+=hist_value(source_rank,h,glob,slot)
                    assert actual[h,len(nums)].tolist()==expected
                    row.append(expected)
                nums.append(dict(layer=glob,logical_counts=row))
            assert list(actual.shape)==[2,len(nums),3]
            owners.extend(nums)
        assert reduce_count==3 and [x["layer"] for x in owners]==([0,1] if rank==0 else [2])
        # Current Gloo builds may require a concatenated output view. Measure
        # the raw form first, then adapt only that view for the sealed EPLB call.
        inp=torch.tensor([[rank+1],[rank+3]])
        stack=torch.zeros((2,2,1),dtype=inp.dtype)
        direct_error=None
        try:
            dist.all_gather_into_tensor(stack,inp,group=group)
        except RuntimeError as err:
            direct_error=str(err).split("ProcessGroupGloo::")[-1]
            assert "size" in direct_error.lower()
            dist.all_gather_into_tensor(stack.flatten(0,1),inp,group=group)
        assert stack.tolist()==[[[1],[3]],[[2],[4]]]
        gathers=[]
        def gather(dst,src,group):
            assert dst.shape==(2,*src.shape)
            gathers.append([list(dst.shape),list(src.shape)])
            return dist.all_gather_into_tensor(dst.flatten(0,1) if direct_error else dst,src,group=group)
        scoped_dist.all_gather_into_tensor=gather
        results=[]
        holder=NS(MTP_module=None,lm_head=NS(weight=None))
        def sample_placeholder(*args,hidden_states,**kwargs):
            assert hidden_states.move().tolist()==[9]
            return NS(post_funcs=[],moe_load_balance_ratio=None)
        holder.sampler=sample_placeholder
        assert manager.steps_until_lb_stat_flush()==2
        for t in range(2):
            for layer in range(3):
                counts=manager.layer(layer).expert_count
                counts.copy_(torch.tensor(request_counts(rank,t,layer)))
            if t==1:
                manager.update_step(is_prompt=False)
            out=cls.sample(holder,api.Movable(NS(hidden_states=torch.tensor([9]))),None,NS(is_prompt=t==0),None,None)
            assert len(out.post_funcs)==1 and out.moe_load_balance_ratio is None
            out.post_funcs[0]()
            results.append(out.moe_load_balance_ratio)
            assert all(manager.layer(i).expert_count.tolist()==[0,0] for i in range(3))
            assert manager.steps_until_lb_stat_flush()==(1 if t==0 else 2)
        by_step=[[sum(request_counts(r,t,l)) for r in (0,1)] for t in range(2) for l in range(3)]
        expected_ratio=[sum(sum(row) for row in by_step)/2,sum(max(row) for row in by_step)]
        assert results==[None,tuple(expected_ratio)] and len(gathers)==2 and manager.take_moe_load_balance_ratio() is None
        cls.__del__(None)
        assert ep.current() is None
        b=buffers(api,moes,sys.modules[moes.__module__],ags,group)
        assert b["cp_bytes"]==1664
        return dict(rank=rank,owners=owners,reduce_calls=reduce_count,collective_shapes=gathers,
                    gloo_requires_concatenated_view=bool(direct_error),two_step_stat=expected_ratio,
                    cp_bytes=b["cp_bytes"],local_route_counts=[request_counts(rank,t,l) for t in range(2) for l in range(3)])
