"""Exercise construction, cache configuration, profile samples and partial failure recovery."""
from __future__ import annotations

import ast
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import itertools
import math
import random
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch
import weakref

import numpy as np
import torch

EXTRA_FILES = [
    "deepinfer/model_config_loader.py",
    "deepinfer/model_executor/layers/tilelang_ops/cache_common.py",
    "deepinfer/model_executor/models/v4_modules/engram.py",
    "deepinfer/model_executor/models/deepseek.py",
    "csrc/engine/flops_estimator.hpp",
]
FILES = EXTRA_FILES
TABLE = [2, 0, 1, 3, 2, 1, 0, 3, 1, 2, 3]


def selected(source, rel, names, namespace):
    """Load named sealed definitions without initializing device-only imports."""
    tree = ast.parse((source / rel).read_bytes())
    keep = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "DeepseekForCausalLM":
            keep += [method for method in node.body if getattr(method, "name", "") in names]
            continue
        name = getattr(node, "name", None)
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
        if name in names:
            keep.append(node)
    assert len(keep) == len(names)
    exec(compile(ast.Module(keep, []), str(source / rel), "exec"), namespace)
    return namespace


def setfields(stack, obj, **values):
    for name, value in values.items():
        stack.enter_context(patch.object(obj, name, value, create=True))


def expect_error(kind, func, *args, **kwargs):
    try:
        func(*args, **kwargs)
    except kind as ex:
        return str(ex)
    raise AssertionError("expected " + kind.__name__)


def configs(api):
    attr = sys.modules["deepinfer.attrdict"].AttrDict
    cfg = attr(num_hidden_layers=1, attn_module_list=[attr(cfg=attr(kv_compress_ratio=1, sink_mode="swa", use_swa=True)), None],
               kv_lora_rank=448, qk_rope_head_dim=64, head_dim=512, hidden_size=8,
               num_attention_heads=1, q_lora_rank=2, o_lora_rank=2, o_groups=1,
               moe=dict(moe_intermediate_size=4, n_routed_experts=2, num_experts_per_tok=1, n_shared_experts=0),
               use_ape=False, use_fp4_sparse_kv=False, num_key_value_heads=1, window_size=(4, 0),
               vocab_size=11, dflash_cfg=dict(dspark_block_size=2))
    mc = NS(get_vocab_size=lambda: 11, runtime_max_model_len=13, max_num_seqs=3, use_compressed_tokenizer=False,
            engram_tokenizer="fixture-vocabulary", seed=1729)
    return cfg, mc, NS(max_num_seqs=3, max_num_batched_tokens=8)


def check_construct(api, cfg, mc, sc, cache):
    results = []
    for role, driver, nextn, eager, target_eager, dflash_eager, zos in [
        ("NORMAL", True, 2, False, False, False, True),
        ("COMPLETION", False, 2, False, False, False, False),
        ("NORMAL", True, 0, False, False, False, False),
        ("NORMAL", True, 2, False, True, True, False),
        ("PROMPT", True, 2, False, False, False, False),
        ("NORMAL", True, 2, True, False, False, False),
    ]:
        with ExitStack() as st:
            setfields(st, api.envs, DEEPINFER_USE_NEXTN_DECODE=nextn, DEEPINFER_ENFORCE_EAGER=eager,
                      DEEPINFER_TARGET_SAMPLING_ENFORCE_EAGER=target_eager, DEEPINFER_DFLASH_ENFORCE_EAGER=dflash_eager,
                      DEEPINFER_ZERO_OVERHEAD_SCHEDULING=zos)
            pc = NS(engine_type=api.EngineType[role])
            runner = api.ModelRunner(mc, pc, sc, driver, block_size=4)
            assert runner.model_config is mc and runner.parallel_config is pc and runner.scheduler_config is sc
            assert runner.model is None and runner.vocab_size == 11 and runner.nextn == nextn
            g = not eager and role != "PROMPT"
            flags = [g, g and driver and not target_eager, g and nextn > 0 and not dflash_eager]
            assert flags == [runner.use_cuda_graph, runner.target_sampling_use_cuda_graph, runner.dflash_use_cuda_graph]
            graphs = [runner.cuda_graph_runner, runner.target_sampling_cuda_graph_runner, runner.dflash_cuda_graph_runner]
            assert flags == [x is not None for x in graphs]
            if g:
                assert graphs[0].max_batch_size == 3*(1+nextn) and graphs[0].input_on_device == zos
            if flags[1]:
                assert graphs[1].max_batch_size == 3*(1+nextn)
            if flags[2]:
                assert graphs[2].max_num_seqs == 3 and graphs[2].do_sample == driver
            for prompt in [False, True]:
                dummy = runner._placeholder_seq_metadata(prompt)
                assert dummy.request_id == api.PLACEHOLDER_REQUEST_ID and dummy.is_placeholder
                assert (dummy.seq_id, dummy.is_prompt, dummy.seqlen_q, dummy.seqlen_k) == (0, prompt, 1, 1)
                assert dummy.raw_tokens == dummy.compressed_tokens == dummy.block_table == [0]
                assert dummy.last_accepted_token == [] and dummy.last_next_n_token == ([] if prompt else [10]*nextn)
                assert dummy.read_slot == dummy.write_slot == dummy.state_id == dummy.last_output_token == 0
                assert dummy.sampling_params.temperature == sys.modules["deepinfer.sampling_params"].SAMPLING_EPS
            results.append([role, driver, nextn, *flags, zos])

    pc = NS(engine_type=api.EngineType.NORMAL)
    runner = api.ModelRunner(mc, pc, sc, True, block_size=4)
    lengths = []
    for n,b,k,eq,ek in [(3,8,-1,[3,3,2],[13,3,2]), (3,8,23,[3,3,2],[13,6,4]),
                          (3,8,100,[3,3,2],[13,13,13]), (1,1,0,[1],[13]), (3,2,13,[1,1,0],[13,1,0])]:
        with patch.object(api.envs, "DEEPINFER_PREFILL_MAX_SUM_SEQLEN_K", k):
            q, observed = runner._build_prompt_profile_seq_lens(n,b)
            assert q == eq and observed == ek and q is not observed
            lengths.append([q,observed])
    expect_error(IndexError, runner._build_prompt_profile_seq_lens, 0, 1)
    expect_error(AssertionError, runner._build_prompt_profile_seq_lens, 2, 27)
    loads = []
    model = NS(cfg=cfg, MTP_module=NS(init_mtp_info_pool=lambda n: loads.append(["pool",n])))
    with ExitStack() as st:
        setfields(st, api, get_model=lambda conf,skip: (loads.append(["load", skip]),model)[1])
        setfields(st, api.envs, DEEPINFER_USE_NEXTN_DECODE=2,
                  DEEPINFER_MAX_BACKTRACKING_TOKENS=2, DEEPINFER_PREFILL_STORE_EXTRA_STATE=False)
        mc.runtime_max_model_len=257
        runner.load_model(True)
        assert runner.model is model and (runner.max_num_blocks, runner.window_size,runner.swa_block_size)==(128,4,11)
        runner.set_block_size(8)
        assert (runner.block_size, runner.max_num_blocks)==(8,128)
        with patch.object(api.envs,"DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE","mask"), patch.object(api.envs,"DEEPINFER_YOCO_PREFILL_KEEP_TOKENS",5):
            message=expect_error(AssertionError,runner.load_model)
            assert "window_size (4)" in message and runner.model is model and runner.max_num_blocks==128
        for mode in ["mask","compact"]:
            with patch.object(api.envs,"DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE",mode), patch.object(api.envs,"DEEPINFER_YOCO_PREFILL_KEEP_TOKENS",6):
                runner.load_model(False)
                assert (runner.yoco_prefill_truncation_mode,runner.max_num_blocks)==(mode,64)
        cfg.pop("window_size")
        try:
            with patch.object(api.envs,"DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE","mask"):
                expect_error(AssertionError,runner.load_model)
            runner.load_model()
            assert runner.window_size==-1 and runner.swa_block_size==0
        finally:
            cfg.window_size=(4,0)
            mc.runtime_max_model_len=13
        prior = runner.model
        with patch.object(api,"get_model",side_effect=OSError("load failure")):
            expect_error(OSError,runner.load_model,True)
            assert runner.model is prior
        before = loads.count(["pool",3])
        for role, driver, head in [("PROMPT",True,True),("COMPLETION",False,True),("NORMAL",True,False)]:
            rc=api.ModelRunner(mc, NS(engine_type=api.EngineType[role]),sc,driver,block_size=4)
            model.MTP_module=NS(init_mtp_info_pool=lambda n: loads.append(["pool",n])) if head else None
            rc.load_model()
        assert loads.count(["pool",3]) == before
    return {"constructor":results, "lengths":lengths, "load_and_pool":loads}


class Marker(torch.nn.Module):
    simulated_imbalance_ratio = 0.0


class Vocabulary:
    def __init__(self, path):
        assert path=="fixture-vocabulary"
        self.old2new = TABLE.copy()
        self.lookup_table = np.asarray(self.old2new, dtype=np.int32)
    def __len__(self):
        return len(set(self.old2new))


def profile(api, cfg, mc, sc, cache, mm, codec, imbalance, role, step, compressed, fault=None):
    native=api._bound_native
    mc.use_compressed_tokenizer=compressed
    prompt=role!="COMPLETION"
    qs,ks=([3,3,2],[13,6,4]) if prompt else ([1+step]*3,[1+step]*3)
    sizes=ks if prompt else [1]*3
    numpy_rng=np.random.default_rng
    expected_numpy=numpy_rng(31415)
    expected_torch=torch.Generator().manual_seed(1729)
    raw=[expected_numpy.integers(0,len(TABLE),size=n,dtype=np.int32).tolist() if compressed
         else torch.randint(0,11,(n,),generator=expected_torch).tolist() for n in sizes]
    comp=[[TABLE[x] for x in row] for row in raw] if compressed else raw
    ids=[i for rawrow,q in zip(raw,qs) for i in (rawrow[-q:] if prompt else rawrow+[10]*step)]
    positions=[p for q,k in zip(qs,ks) for p in range(k-q,k)]
    py_rng=random.Random(4242)
    seeds=[py_rng.getrandbits(64) for _ in qs]
    blocks=[]
    nextblock=0
    for k in ks:
        count=math.ceil(k/4)
        blocks.append(list(range(nextblock,nextblock+count)))
        nextblock+=count
    slots = [table[pos//4]*4+pos%4 for table,q,k in zip(blocks,qs,ks) for pos in range(k-q,k)]
    trace=[]
    alloc=[]
    allocated_views=[]
    findings={}
    stage=[fault]
    def event(where):
        trace.append(where)
        if stage[0]==where:
            stage[0]=None
            raise RuntimeError("injected "+where)
    def allocate(size, *, is_kvcache):
        assert not is_kvcache and size > 0
        t=torch.full((size,),0xe7,dtype=torch.uint8)
        alloc.append(t)
        return t
    class Tiny(torch.nn.Module):
        simulated_moe_imbalance=imbalance
        def __init__(self):
            super().__init__()
            self.cfg=cfg
            self.model_metadata=cache.ModelMetadata(cfg)
            self.marker=Marker()
            self.MTP_module=NS(init_mtp_info_pool=lambda n: trace.append("pool"+str(n))) if step else None
        def forward(self, *, kv_caches,input_metadata):
            event("forward")
            m=input_metadata
            assert self.marker.simulated_imbalance_ratio==1.8 and torch.is_inference_mode_enabled()
            assert m.is_prompt==prompt and m.num_reqs==3 and m.input_ids.tolist()==ids and m.positions.tolist()==positions
            assert m.slot_mapping_store_ca["1"].tolist()==slots
            swa=kv_caches[0].swa_cache
            ca=kv_caches[0].ca_cache
            ring=swa.shape[1]
            assert ca.shape==(nextblock,4,1,528) and swa.shape==(2,ring,1,528)
            assert len(alloc)==2 and all(t.count_nonzero().item()==0 for t in alloc)
            assert ca.untyped_storage().data_ptr()==alloc[0].data_ptr() and swa.untyped_storage().data_ptr()==alloc[1].data_ptr()
            allocated_views.extend(map(weakref.ref, [kv_caches.gpu_blocks, ca, swa]))
            alloc.clear()
            s_slots=[(i%2)*ring+p%ring for i,(q,k) in enumerate(zip(qs,ks)) for p in range(k-q,k)]
            assert m.slot_mapping_store_swa.tolist()==s_slots
            expected_ca={}
            expected_swa={}
            for i,(a,b) in enumerate(zip(slots,s_slots)):
                ca[a//4,a%4,0,0]=ids[i]+1
                swa[b//ring,b%ring,0,0]=i+1
                expected_ca[a]=ids[i]+1
                expected_swa[b]=i+1
            assert ca.count_nonzero().item()==len(expected_ca) and swa.count_nonzero().item()==len(expected_swa)
            assert all(int(ca[a//4,a%4,0,0])==v for a,v in expected_ca.items())
            assert all(int(swa[b//ring,b%ring,0,0])==v for b,v in expected_swa.items())
            findings["physical"]=[list(ca.shape),list(swa.shape),slots,s_slots]
            token_values=(m.input_ids.long()+m.positions.long())%11
            return api.CausalLMForwardOutput(torch.nn.functional.one_hot(token_values,11).float())
        def sample(self, *, model_output,sampler_inputs,input_metadata,seq_metadata_list,**kwargs):
            event("sample")
            assert list(kwargs)==(["kv_caches"] if step else [])
            native_seqs=seq_metadata_list
            assert all(isinstance(s,native.SequenceMetadata) for s in native_seqs)
            for i,s in enumerate(native_seqs):
                assert (s.request_id,s.seq_id,s.is_prompt,s.seqlen_q,s.seqlen_k)==(str(i),i,prompt,qs[i],ks[i])
                assert s.raw_tokens==raw[i] and s.compressed_tokens==comp[i] and s.block_table==blocks[i]
                assert (s.write_slot,s.read_slot,s.state_id,s.last_output_token)==(i+1,0,i%2,0)
                assert s.last_next_n_token==([] if prompt else [10]*step) and s.last_accepted_token==[]
                assert s.sampling_params.seq_seed==seeds[i] and s.sampling_params.top_p==0.99 and s.sampling_params.top_logprobs==2
            indices = [j-1 for j in itertools.accumulate(qs)] if prompt else list(range(sum(qs)))
            assert sampler_inputs.selected_token_indices.tolist()==indices
            assert sampler_inputs.driver.kernel.seq_seeds.tolist()==seeds
            assert (sampler_inputs.decode is None)==prompt
            output=model_output.move()
            expect_error(RuntimeError,model_output.move)
            sampled=output.hidden_states.index_select(0,sampler_inputs.selected_token_indices.long()).argmax(-1).tolist()
            assert sampled==[(ids[i]+positions[i])%11 for i in indices]
            findings.update(sampled=sampled, raw=raw, compressed=comp, blocks=blocks, seeds=seeds)
            sched=native.flop_scheduler(self.model_metadata,"off",0)
            measured=worker.model_runner.prepare_sampler_inputs(seq_metadata_list,input_metadata,sched)
            assert measured.selected_token_indices.tolist()==indices
            attn=round(sched.attn_tflops*1e12)
            total=round(sched.total_tflops*1e12)
            expected_attention=12352*len(ids)+2048*sum(min(p+1,4) for p in positions)
            assert attn==expected_attention and total==attn+224*len(ids)+176*len(indices),(attn,total,expected_attention)
            findings["flops"]=[attn,total]
            out=api.SamplerOutput(post_funcs=[lambda:event("post")],prompt_logprobs=[None]*3)
            self.last_output=out
            return out
    with ExitStack() as st:
        setfields(st, api.envs, DEEPINFER_USE_NEXTN_DECODE=step, DEEPINFER_ENFORCE_EAGER=True,
                  DEEPINFER_ZERO_OVERHEAD_SCHEDULING=False,DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE="off",
                  DEEPINFER_YOCO_PREFILL_KEEP_TOKENS=6, DEEPINFER_PREFILL_MAX_SUM_SEQLEN_K=23,
                  DEEPINFER_MAX_BACKTRACKING_TOKENS=2, DEEPINFER_PREFILL_STORE_EXTRA_STATE=False,
                  DEEPINFER_NUM_STATE_SLOTS_RATIO=.5, DEEPINFER_MAX_TOP_LOGPROBS=2,
                  DEEPINFER_DISABLE_SYNC_GUARD=True,DEEPINFER_ENABLE_MEMORY_TRACING=False,
                  DEEPINFER_ENGRAM_PAD_TOKEN=0)
        group=NS(size=lambda:1)
        pg=NS(context_parallel_group=lambda:group,world_group=lambda:group,wait_device_groups=lambda:event("loaded"))
        base=api._worker._base
        dist=NS(get_rank=lambda:0, ReduceOp=torch.distributed.ReduceOp,all_reduce=lambda tensor,op,group:event("reduce"))
        setfields(st, api, PG=pg, CompressedTokenizer=codec,get_model=lambda conf,skip:(event("load"),Tiny())[1])
        setfields(st, base,PG=pg,dist=dist,PLATFORM=NS(is_npu=False),set_engram_lookup_table=native.set_engram_lookup_table)
        setfields(st, sys.modules["deepinfer.model_executor.models.v4_modules.engram"], CompressedTokenizer=codec)
        setfields(st, mm,PG=pg,CompressedTokenizer=codec)
        setfields(st, cache,dist=dist,show_gpu_memory_stats=lambda msg:None,cuda_utils=NS(alloc_tensor=allocate))
        setfields(st, api.copy_streams,to_device=lambda xs:[x.clone() for x in xs])
        stream=NS(synchronize=lambda:event("sync"))
        setfields(st,torch.cuda,current_stream=lambda:stream, Event=lambda **kw:NS(record=lambda:None,query=lambda:True,
                    synchronize=lambda:None,elapsed_time=lambda end:1.0))
        original_flush=api.cuda_timer.flush_out
        setfields(st,api.cuda_timer,flush_out=lambda non_blocking:(event("flush"),original_flush(non_blocking=non_blocking))[1])
        st.enter_context(api._cpu_storage())
        worker=base.WorkerBase.__new__(base.WorkerBase)
        worker.model_config=mc
        worker.cache_config=NS(block_size=4,num_gpu_blocks=0,gpu_memory_utilization=.5)
        worker.model_runner=api.ModelRunner(mc,NS(engine_type=api.EngineType[role]),sc,True,block_size=4)
        codec.release()
        worker.load_model(skip_load=True)
        assert bool(codec.lookup_table)==compressed
        if compressed:
            assert codec.lookup_table_gpu.tolist()==TABLE and codec.encode(np.array([-1,11,0],np.int32)).tolist()==[-1,-1,TABLE[0]]
        def attempt():
            with ExitStack() as inner:
                meminfo=iter([(2**24-256,2**24),(2**24-768,2**24)])
                mem_alloc=iter([128,512])
                setfields(inner,torch.cuda,mem_get_info=lambda:next(meminfo),memory_allocated=lambda:next(mem_alloc),
                          max_memory_allocated=lambda:1024,empty_cache=lambda:None,reset_peak_memory_stats=lambda:None)
                setfields(inner,np.random,default_rng=lambda:numpy_rng(31415))
                setfields(inner,random,getrandbits=random.Random(4242).getrandbits)
                inner.enter_context(torch.random.fork_rng(devices=[]))
                torch.random.default_generator.manual_seed(1729)
                return worker.profile_num_available_blocks()
        if fault:
            message=expect_error(RuntimeError,attempt)
            assert message=="injected "+fault and worker.cache_config.num_gpu_blocks==0
            assert worker.model_runner.model.marker.simulated_imbalance_ratio==0.0
            assert not alloc and all(ref() is None for ref in allocated_views)
            trace.append("retry")
        capacity=attempt()
        assert not alloc and all(ref() is None for ref in allocated_views)
        assert worker.model_runner.model.marker.simulated_imbalance_ratio==0.0
        out=worker.model_runner.model.last_output
        assert out.post_funcs==[] and out.prompt_logprobs==([[]]*3 if prompt else [None]*3)
        cc=worker.cache_config
        assert cc.num_state_seqs==2 and cc.bytes_per_block==4224
        ring=4+(7 if step else 2)
        bps=math.ceil(math.ceil(ring*528/32)*32/1056)*1056
        assert cc.bytes_of_state_per_seqs==bps,(cc.bytes_of_state_per_seqs,bps)
        expected_budget=max(0,2**23-1280-2*2*bps)
        assert expected_budget//4224//2*2==cc.num_gpu_blocks==capacity
        assert trace[-5:]==["sample","sync","post","flush","reduce"]
        findings.update(trace=trace, capacity=[capacity,cc.bytes_per_block,bps], role=role, nextn=step, use_compressed=compressed)
    return findings


def run(api):
    native=api._bound_native
    assert native and hasattr(native,"prepare_prompt_v4")
    source=api._sealed_root
    cache=sys.modules[api.CacheEngine.__module__]
    mm=sys.modules[cache.ModelMetadata.__module__]
    cfg,mc,sc=configs(api)
    maximum=selected(source,EXTRA_FILES[0],["get_max_nextn"],{})["get_max_nextn"]
    formats=selected(source,EXTRA_FILES[1],["KVCacheFormat","V41_FORMAT","V41_FP4_FORMAT"],dict(dataclass=dataclass,torch=torch))
    codec=selected(source,EXTRA_FILES[2],["CompressedTokenizer"],dict(np=np,torch=torch,envs=api.envs,
                     CompressedVocabulary=Vocabulary,encode_compressed=native.encode_compressed))["CompressedTokenizer"]
    imbalance=selected(source,EXTRA_FILES[3],["simulated_moe_imbalance"],dict(contextmanager=contextmanager,
                         DeepseekMoE=Marker))["simulated_moe_imbalance"]
    with ExitStack() as st:
        setfields(st,cache,get_max_nextn=maximum,V41_FORMAT=formats["V41_FORMAT"],V41_FP4_FORMAT=formats["V41_FP4_FORMAT"])
        setfields(st,api.envs,DEEPINFER_ENFORCE_EAGER=True,DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE="off")
        result=check_construct(api,cfg,mc,sc,cache)
        result["profiles"]=[profile(api,cfg,mc,sc,cache,mm,codec,imbalance,*case) for case in
            [("PROMPT",0,False,None),("NORMAL",2,True,"sample"),("COMPLETION",2,True,"sync"),("COMPLETION",0,False,None)]]
        codec.release()
        native.set_engram_lookup_table([])
        return result
