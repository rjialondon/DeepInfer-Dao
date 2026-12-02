"""从封存 Sampler.forward 到 prefill、结构化掩码、提示词概率及 ModelRunner.post_process。"""
import ast
from contextlib import contextmanager, ExitStack
import importlib
import importlib.util
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import sysconfig
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from . import numerics


LAYERS = "deepinfer/model_executor/layers/"
GATHER = LAYERS + "tilelang_ops/gather.py"
MASK = LAYERS + "tilelang_ops/structure_output.py"
NORM = LAYERS + "layernorm.py"
WORKER = "deepinfer/worker/model_runner.py"
PREP = "csrc/engine/prepare_sample.cpp"
OUTPUT = "csrc/engine/process_output.hpp"
SEQ = "csrc/engine/sequence.hpp"
FILES = [GATHER, MASK, NORM, WORKER, PREP, OUTPUT, SEQ, LAYERS + "sampler_utils.py", LAYERS + "sampler.py",
         "deepinfer/structure_output/mask.py", "deepinfer/sequence.py"]


def definition(root, rel, name, scope, cls=None):
    source = (root / rel).read_text()
    nodes = ast.parse(source).body
    if cls is not None:
        nodes = next(n.body for n in nodes if isinstance(n, ast.ClassDef) and n.name == cls)
    node = next(n for n in nodes if getattr(n, "name", None) == name)
    exec(compile("from __future__ import annotations\n"+ast.unparse(node), str(root / rel), "exec"), scope)
    return scope[name]


@contextmanager
def native_functions(root):
    """Compile the two sealed C++ function bodies using only the metadata fields they access."""
    text = (root / PREP).read_text()
    start = text.index("py::object prepare_so_rows(")
    select = text[start:text.index("\n}",start)+2]
    update = (root / OUTPUT).read_text().split('#include "sequence.hpp"',1)[1]
    last = next(line.strip() for line in (root / SEQ).read_text().splitlines() if "bool is_last_prompt_chunk() const" in line)
    with TemporaryDirectory(prefix="deepinfer-sampling-prompt-") as tmp:
        folder = Path(tmp)
        src = folder/"prepare.cpp"
        src.write_text('''
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <optional>
#include <stdexcept>
#include <vector>
namespace py = pybind11;
#define TORCH_CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while (0)
struct SequenceData {
    std::vector<int> tokens{0, 1, 2, 3, 4, 5};
    int get_len() const { return static_cast<int>(tokens.size()); }
};
struct SequenceMetadata {
    SequenceData data;
    SequenceData* seq_data = &data;
    const std::vector<int>* prompt_tokens = &data.tokens;
    int so_status = 0;
    bool is_prompt = true;
    int seqlen_k = 0;
    std::optional<std::vector<double>> prompt_logprobs;
''' + last + '\n};\n' + select + '\n' + update + '''
PYBIND11_MODULE(_diyong_prompt_rows, m) {
    py::class_<SequenceMetadata>(m,"SequenceMetadata",py::module_local(),py::dynamic_attr())
        .def(py::init<>())
        .def_readwrite("so_status",&SequenceMetadata::so_status)
        .def_readwrite("seqlen_k",&SequenceMetadata::seqlen_k)
        .def_readwrite("prompt_logprobs",&SequenceMetadata::prompt_logprobs);
    m.def("prepare_so_rows",&prepare_so_rows);
    m.def("update_prompt_logprobs",&update_prompt_logprobs);
}
''')
        out = folder/("_diyong_prompt_rows"+sysconfig.get_config_var("EXT_SUFFIX"))
        shared = ["-bundle","-undefined","dynamic_lookup"] if sys.platform == "darwin" else ["-shared","-fPIC"]
        cmd = [*shlex.split(os.environ.get("CXX","c++")),"-std=c++17","-O1",*shared,
               "-I"+sysconfig.get_path("include"),"-I"+str(Path(torch.__file__).parent/"include"),str(src),"-o",str(out)]
        compiled = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if compiled.returncode:
            raise RuntimeError(f"Could not build the CPU prompt reference: {compiled.stderr}")
        spec = importlib.util.spec_from_file_location("_diyong_prompt_rows",out)
        native = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(native)
        yield native


def norm(x, w, eps, **kw):
    values=x.float()
    result=(values * (values.square().mean(-1, keepdim=True)+eps).rsqrt() * w.float() * kw["out_scale"]).to(x.dtype)
    return result, None, None


def inputs(api, prompt_mode, eos=True):
    types = importlib.import_module("deepinfer.model_executor.sampling_inputs")
    def transform(temps, ks):
        return types.LogitsTransformInputs(torch.tensor(temps,dtype=torch.float32),
                                          torch.ones(len(temps)),torch.tensor(ks,dtype=torch.int32))
    kernel=types.SamplingKernelInputs(transform([1,1,1],[1,1,1]),torch.tensor([85,42,99],dtype=torch.uint64),
                                      torch.tensor([7,2,5],dtype=torch.int32))
    # selected rows are intentionally out of order and repeated on the prompt side.
    have = prompt_mode!="absent"
    prompt_ids = [34,9,34] if prompt_mode=="with" else []
    lp=NS(logits=transform([1.,2.,.5][:len(prompt_ids)],[-1]*len(prompt_ids)),enabled=[True,False,True],
          prompt_logprobs_lens=[2,0,1] if prompt_ids else [0,0,0],
          prompt_tokens=torch.tensor(prompt_ids,dtype=torch.int32))
    prefill=NS(prompt_logprobs=lp,eos_suppression_rows=[0,1] if eos else [],eos_token_ids=[31,9] if eos else [])
    driver=api.DriverSamplingInputs(kernel=kernel,prefill=prefill,golden_output=None,speculative=None)
    selected=torch.tensor([3,1,3] if prompt_ids else [],dtype=torch.int32) if have else None
    return NS(driver=driver,selected_prompt_indices=selected,selected_token_indices=torch.tensor([3,1,2]),decode=None)


def tensors():
    h=torch.tensor([[0,0,1,0],[0,1,0,0],[0,0,0,1],[1,0,0,0]],dtype=torch.bfloat16)
    e=torch.arange(37*4).reshape(37,4).remainder(19).float().mul_(.007).bfloat16()
    for col, ids in enumerate(([34,31,6,3],[9,21,7,35],[8,2,17,32],[36,2,4,0])):
        for i,token in enumerate(ids):
            e[token,col] = 6-i
    return h,e


class Matcher:
    def __init__(self, label, log, allowed, aborted=False):
        self.label,self.log,self.allowed,self.aborted=label,log,allowed,aborted

    def is_aborted(self):
        self.log.append(["check",self.label])
        return self.aborted

    def accept_token(self, token):
        self.log.append(["accept",self.label,token])
        return token != 999

    def constrained(self):
        return self.allowed is not None

    def fill_vocab_mask(self, mask, row):
        self.log.append(["mask",self.label,row])
        mask[row].zero_()
        for token in self.allowed:
            word=token//32
            mask[row,word] |= torch.tensor(1<<(token%32),dtype=torch.int64).to(torch.int32)
        return True

    def rollback(self, count):
        self.log.append(["rollback",self.label,count])

    def set_aborted(self, detail):
        self.aborted=True
        self.log.append(["aborted",self.label,detail])


def requests(native, log, *, constraints=True):
    entries=[native.SequenceMetadata() for _ in range(3)]
    for row, obj in enumerate(entries):
        obj.so_status = [2,0,1][row] if constraints else 0
        obj.last_output_token=5
        obj.last_accepted_token=[4]
        obj.last_next_n_token=[10,999]
        obj.request_id="seq-"+str(row)
        obj.seqlen_k=6
        obj.so_matcher=Matcher(row,log,[3,6,31] if row==0 else None)
    return entries


def independent_prompt(h,e,idx,ids,temps,k,weight):
    if idx is None:
        return [[] ,None, []]
    raw=h[idx.to(torch.long)].float()
    normalized=(raw / (raw.square().mean(-1,keepdim=True)+.125).sqrt() * weight).to(h.dtype)
    scores=normalized.float() @ e.float().T
    out=[]
    for row,token,temp in zip(scores,ids,temps,strict=True):
        if k:
            best=sorted(range(len(row)),key=lambda i:-float(row[i]))[:k]
            if token not in best:
                out.append(-math.inf)
                continue
            loc=best.index(token)
            probs=torch.log_softmax(row[best]/temp,-1)
        else:
            loc=token
            probs=torch.log_softmax(row/temp,-1)
        out.append(float(probs[loc]))
    return [out[:2],None,out[2:]]


def same_prompt(seq,expected):
    assert len(seq)==len(expected)
    for vals,reference in zip(seq,expected,strict=True):
        if reference is None:
            assert vals is None
        else:
            torch.testing.assert_close(torch.tensor(vals),torch.tensor(reference),rtol=2e-5,atol=2e-6)


def marked(data):
    if isinstance(data,list):
        return [marked(x) for x in data]
    return "-inf" if isinstance(data,float) and data==-math.inf else data


def run(api):
    root = api._project_root
    utils=importlib.import_module("deepinfer.model_executor.layers.sampler_utils")
    masks=importlib.import_module("deepinfer.structure_output.mask")
    modutils=importlib.import_module("deepinfer.model_executor.utils")
    Mask=definition(root,MASK,"apply_token_bitmask_ref",{"torch":torch,"_BITS_PER_BLOCK":32})
    gather_env={"torch":torch}
    definition(root,GATHER,"_flat_dense_int8",gather_env)
    gather=definition(root,GATHER,"gather",gather_env)
    cls=definition(root,NORM,"RMSNorm",{"torch":torch,"nn":torch.nn,"reconstruct_param":modutils.reconstruct_param,"norm_forward":norm})
    events=[]
    def byte_copy(x, ids, y):
        valid=(ids>=0) & (ids<len(x))
        y.zero_()
        if bool(valid.any()):
            y[valid]=x.index_select(0,ids[valid].long())
    gather_env["ops"]=NS(gather_tl=lambda width,a,b,s:byte_copy)
    class Event:
        def __init__(self,*a,**kw):
            self.ready=False
        def record(self,stream):
            events.append("record")
            self.ready=False
        def query(self):
            events.append("query")
            return self.ready
        def synchronize(self):
            events.append("wait")
            self.ready=True

    samples={}
    with native_functions(api._sealed_root) as native, api._cpu_storage(), torch.inference_mode(), ExitStack() as scope:
        ref=scope.enter_context(numerics.patches(api))
        scope.enter_context(patch.object(torch.cuda,"Event",Event))
        scope.enter_context(patch.object(torch.cuda,"current_stream",lambda:"cpu-test-stream"))
        scope.enter_context(patch.object(masks,"prepare_so_rows",native.prepare_so_rows))
        scope.enter_context(patch.object(api,"gather",gather))
        scope.enter_context(patch.object(api,"apply_token_bitmask",Mask))
        # Use the original chunked helper and process_sampling with identical external operations.
        scope.enter_context(patch.multiple(utils,topk=ref.topk,fused_sample=ref.fused_sample,map_lookup=api.map_lookup,
                                         bf16_gemm_nt=lambda x,w,o:o.copy_(x.float()@w.float().T)))
        scope.enter_context(patch.multiple(api,get_logits=utils.get_logits,compute_prompt_logprobs=utils.compute_prompt_logprobs,
                                         split_prompt_logprobs=utils.split_prompt_logprobs))
        def setup(force=0,nextn=0):
            with patch.multiple(api.envs,DEEPINFER_SAMPLER_FORCE_TOPK=force,DEEPINFER_MAX_TOP_LOGPROBS=1,
                                DEEPINFER_USE_NEXTN_DECODE=nextn,DEEPINFER_COMPUTE_SUM_SMALLER_PROBS=True,
                                DEEPINFER_DECODE_TOKEN_BLACKLIST="",create=True):
                sampler=api._sampler.Sampler(37,4)
            sampler.target_sampling.output_norm=cls(4,eps=.125,weight=torch.tensor([1.,.75,1.25,.5]))
            sampler.target_sampling.so_mask_buffer.blacklist=torch.tensor([6])
            return sampler
        post_env={"torch":torch,"update_prompt_logprobs":native.update_prompt_logprobs,
                  "cuda_timer":NS(flush_out=lambda **kw:events.append("flush")),
                  "envs":NS(DEEPINFER_ZERO_OVERHEAD_SCHEDULING=False)}
        post=definition(api._sealed_root,WORKER,"post_process",post_env,"ModelRunner")
        h,e=tensors()
        for force,mode,constrained,nextn in ((0,"with",True,2),(4,"with",True,0),(0,"with",False,0),
                                             (0,"absent",True,0),(4,"empty",True,2)):
            label=f"force={force}/{mode}/mask={constrained}/nextn={nextn}"
            events.clear()
            model=setup(force,nextn)
            md=requests(native,events,constraints=constrained)
            # The third request has another prefill chunk; the native scheduler sets last_output_token=-1.
            md[2].seqlen_k,md[2].last_output_token=3,-1
            src=inputs(api,mode)
            if mode=="with" and force:
                src.driver.prefill.prompt_logprobs.prompt_tokens[1]=36
            movable=api.Movable(h.clone())
            # Save a deliberately incorrect stale mask in the inactive row; prepare_so_masks resets row controls.
            model.target_sampling.so_mask_buffer.allocate()
            model.target_sampling.so_mask_buffer.bitmask[1].zero_()
            output=model(None,e,movable,src,NS(is_prompt=True,num_reqs=3),seq_metadata_list=md)
            assert output.sampled_token_ids_gpu.tolist()==([3,21,36] if constrained else [34,21,36])
            assert not movable and output.prompt_logprobs is None and len(output.post_funcs)==1
            assert output.token_ids.dtype==torch.int32 and output.top_token_ids[:,0].tolist()==output.token_ids.tolist()
            assert output.token_logprobs.tolist()==[0.]*3 and output.so_status==([2,0,1] if constrained else None)
            assert output.predict_token_ids_gpu is None if not nextn else output.predict_token_ids_gpu.tolist()==[[36]*nextn]*3
            assert model.target_sampling.so_mask_buffer.row_mask[:3].tolist()==([True,False,False] if constrained else [False]*3)
            lp=src.driver.prefill.prompt_logprobs
            expected=independent_prompt(h,e,src.selected_prompt_indices,lp.prompt_tokens.tolist(),lp.logits.temperatures.tolist(),force,
                                        model.target_sampling.output_norm.weight)
            # Observe the deferred per-request lists immediately before the native worker consumes them.
            deferred = []
            def update(requests, values):
                same_prompt(values,expected)
                deferred.append(marked(values))
                return native.update_prompt_logprobs(requests,values)
            with patch.dict(post_env,{"update_prompt_logprobs":update}):
                post(NS(is_driver_worker=True),md,output,True)
            assert len(deferred) == 1 and not output.post_funcs and output.prompt_logprobs[1:]==[[],[]]
            same_prompt([output.prompt_logprobs[0],None,md[2].prompt_logprobs],expected)
            first_events=list(events)
            # Two fresh requests share a batch with the final chunk of the third request.
            next_md=requests(native,events,constraints=constrained)
            next_md[2]=md[2]
            next_md[2].seqlen_k,next_md[2].last_output_token=6,5
            second=model(None,e,api.Movable(h.clone()),src,NS(is_prompt=True,num_reqs=3),seq_metadata_list=next_md)
            post(NS(is_driver_worker=True),next_md,second,True)
            same_prompt([second.prompt_logprobs[0],None,second.prompt_logprobs[2]],[expected[0],None,expected[2]*2])
            assert first_events.count("record")==1 and "query" not in first_events and events.count("wait")==1
            samples[label]={"tokens":output.token_ids.tolist(),"so_status":output.so_status,"deferred":deferred[0],
                            "request_accumulated":marked(second.prompt_logprobs),"events":list(events)}
        model=setup()
        chunked=inputs(api,"with")
        plen=8193
        chunked.selected_prompt_indices=torch.tensor([3]*(plen-1)+[1],dtype=torch.int32)
        lp=chunked.driver.prefill.prompt_logprobs
        lp.prompt_tokens=torch.tensor([34]*(plen-1)+[9],dtype=torch.int32)
        lp.prompt_logprobs_lens=[plen-1,0,1]
        cls_inputs=type(lp.logits)
        lp.logits=cls_inputs(torch.ones(plen),torch.ones(plen),torch.full((plen,),-1,dtype=torch.int32))
        old_logits=utils.get_logits
        sizes=[]
        def tracked_logits(hidden, embedding, vocab):
            sizes.append(len(hidden))
            return old_logits(hidden,embedding,vocab)
        with patch.object(utils,"get_logits",tracked_logits):
            out=model(None,e,api.Movable(h.clone()),chunked,NS(is_prompt=True,num_reqs=3))
        assert sizes==[8192,1]
        out.post_funcs[0]()
        p0,p1,p2=out.prompt_logprobs
        assert len(p0)==8192 and p1 is None and len(p2)==1 and all(i==p0[0] for i in p0)
        expect=independent_prompt(h,e,torch.tensor([3,3,1]),[34,34,9],[1.,1.,1.],0,model.target_sampling.output_norm.weight)
        same_prompt([[p0[0],p0[-1]],None,p2],expect)
        samples["prompt-real-chunk-boundary"]={"sizes":sizes,"returned_rows":[len(p0),None,len(p2)],"edge_logprobs":[p0[-1],p2[0]]}
        model=setup()
        # Driver absent: move the input exactly once and return before any mask or projection.
        buf=model.target_sampling.so_mask_buffer
        mv=api.Movable(h.clone())
        no=model(None,e,mv,NS(driver=None),NS(is_prompt=True,num_reqs=3))
        assert not mv and no.post_funcs==[] and no.sampled_token.token_ids is None and buf.bitmask is None
        samples["non-driver"]={"moved":True,"post":no.post_funcs}
        no_mask=model.target_sampling.forward_logits(e,api.Movable(h.clone()),None)
        raw=(h.float() / (h.float().square().mean(-1,keepdim=True)+.125).sqrt() * model.target_sampling.output_norm.weight).to(h.dtype)
        torch.testing.assert_close(no_mask,raw.float()@e.float().T,rtol=0,atol=0)
        buf.allocate()
        buf.row_mask.zero_()
        given=torch.zeros(len(h),37)
        same=model.target_sampling.forward_logits(e,api.Movable(h.clone()),buf,row_mask=buf.row_mask,out=given,blacklist=torch.tensor([6,9]))
        assert same is given and torch.isneginf(given[:,[6,9]]).all() and torch.equal(given[:,34],no_mask[:,34])
        samples["forward-logits-out"]={"same_object":True,"token34":given[:,34].tolist(),"excluded":[6,9]}
        invalid=inputs(api,"absent")
        invalid.driver.prefill.eos_token_ids=[31]
        events.clear(); bad=api.Movable(h.clone())
        try:
            model(None,e,bad,invalid,NS(is_prompt=True,num_reqs=3))
        except ValueError as exc:
            assert not bad and events==["record"] and "zip" in str(exc)
            samples["strict-eos-failure"]={"exception":type(exc).__name__,"message":str(exc),"events":list(events),"moved":True}
        else:
            raise AssertionError("strict tuple mismatch was accepted")
    return samples
