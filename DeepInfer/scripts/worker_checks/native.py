"""Compile e52cbdd's ZOS preparation, metadata update and sampler input producer on CPU.

Both Worker implementations receive the same immutable reference Sequence and SchedulerOutputs.
Pinned storage and H2D are replaced by CPU storage and ATen clones.
"""
import importlib.util
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import sysconfig
from types import SimpleNamespace as NS

import torch

from target_sampling_checks.native import FILES as SAMPLER_FILES, HEADER_FILES
ENGINE = "csrc/engine/"
EXTRA_FILES = [ENGINE+i for i in ("zos.cpp","process_output.hpp","scheduler.hpp","pybind_scheduler.cpp","pybind_sequence.cpp")]
NAME = "_worker_zos_ref"

CPP = r"""
#include "csrc/engine/prepare_sample.hpp"
#include "csrc/engine/process_output.hpp"
#include "csrc/engine/flops_estimator.hpp"
#include <algorithm>
#include <limits>
#include <numeric>
#include <type_traits>
#include <unordered_map>
#include <utility>
using SequencePtr = std::shared_ptr<Sequence>;
ENUMERATION
SCHEDULER_OUTPUTS
static torch::TensorOptions pinned(torch::ScalarType t) { return torch::TensorOptions().dtype(t).device(torch::kCPU); }
namespace deepinfer::copy_streams {
using Tensors = std::vector<torch::Tensor>;
Tensors to_device(const Tensors &sources) {
    Tensors result;
    for (const auto &tensor : sources) result.push_back(tensor.clone());
    return result;
}
}
PRODUCER
namespace deepinfer::engine {
PREPARE_ZOS
UPDATE_ZOS
}

PYBIND11_MODULE(_worker_zos_ref, engine) {
    using namespace deepinfer::engine;
    py::class_<Sequence,SequencePtr>(engine,"Sequence",py::module_local())
        .def_property_readonly("pending",[](const Sequence& s){return s.mtp.has_draft_info;})
        .def_property_readonly("cache_len",[](const Sequence& s){return s.cache.num_tokens;});
    py::class_<SequenceMetadata>(engine,"SequenceMetadata",py::module_local())
        .def_readonly("read_slot",&SequenceMetadata::mtp_info_read_slot)
        .def_readonly("write_slot",&SequenceMetadata::mtp_info_write_slot)
        .def_readonly("golden",&SequenceMetadata::golden_token)
        META_PROPERTIES
    py::class_<SchedulerOutputs>(engine,"SchedulerOutputs",py::module_local())
        .def_readonly("seqlens_q",&SchedulerOutputs::seqlens_q)
        SCHED_PROPERTIES
        UPDATE_BINDING;
    ENUM_BINDING
    SAMPLER_BINDINGS
    PREPARE_BINDING
    PROMPT_BINDING
    engine.def("make_sequence", [](int64_t id, std::vector<int> tokens,int slot,py::object params,
                                  std::optional<std::vector<int64_t>> golden,std::vector<int> draft,int cache) {
        SequenceInit init;
        init.request.seq_id=id;
        init.request.request_id=std::to_string(id);
        init.input.tokens=SequenceData(tokens);
        init.input.compressed_tokens=SequenceData(std::move(tokens));
        init.generation.params=std::move(params);
        init.mtp.info_slot=slot;
        init.mtp.golden_tokens=std::move(golden);
        init.mtp.draft_tokens=std::move(draft);
        init.mtp.has_draft_info=slot!=0;
        init.cache.num_tokens=cache;
        init.cache.block_size=4;
        return std::make_shared<Sequence>(std::move(init));
    });
    engine.def("metadata", [](Sequence &s,bool is_prompt,int q,int k){
        return std::make_unique<SequenceMetadata>(&s,is_prompt,q,k,std::nullopt,false);
    },py::keep_alive<0,1>());
    engine.def("placeholder", [](Sequence &s){
        return std::make_unique<SequenceMetadata>(std::string(PLACEHOLDER_REQUEST_ID),s.request.seq_id,false,
            &s.input.tokens,&s.input.compressed_tokens,py::none(),s.generation.params,std::vector<int>{},
            1,1,-1,std::vector<int>{},std::vector<int>{},0,-1);
    },py::keep_alive<0,1>());
    engine.def("schedule", [](std::vector<SequencePtr> seq,std::vector<int> qs,bool prompt){
        static const std::vector<int> empty;
        const int total=std::accumulate(qs.begin(),qs.end(),0);
        return std::make_unique<SchedulerOutputs>(std::move(seq),prompt,total,std::vector<SequencePtr>{},
            std::vector<SequencePtr>{},std::move(qs),0,empty,empty,empty);
    }, py::arg("seqs"),py::arg("qs"),py::arg("is_prompt")=false);
    engine.def("feedback",[](Sequence &s,int cache,int slot,int last,std::vector<int> draft,std::vector<int> accepted,
                        std::optional<std::vector<int64_t>> golden,int so,py::object matcher,std::vector<int> appended){
        s.cache.set_num_tokens(cache);
        s.mtp.info_slot=slot;
        s.mtp.has_draft_info=slot!=0;
        s.mtp.last_output_token=last;
        s.mtp.draft_tokens=std::move(draft);
        s.mtp.accepted_tokens=std::move(accepted);
        s.mtp.golden_tokens=std::move(golden);
        s.structured_output.status=so;
        s.structured_output.matcher=std::move(matcher);
        for(int token:appended) {
            s.append_token_id(token);
            s.append_compressed_token_id(token);
        }
    },py::arg("seq"),py::arg("cache"),py::arg("slot"),py::arg("last"),py::arg("draft"),py::arg("accepted"),
       py::arg("golden"),py::arg("so_status")=0,py::arg("so_matcher")=py::none(),py::arg("append")=std::vector<int>{});
    engine.def("set_pending",[](Sequence &seq,bool flag){seq.mtp.has_draft_info=flag;});
}
"""


def between(txt,start,end):
    return txt[txt.index(start):txt.index(end,txt.index(start)+len(start))]


def load_binary(path):
    spec=importlib.util.spec_from_file_location(NAME,path)
    ext=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ext)
    return ext


def build(original,work,*,fragment=CPP):
    sealed, work = Path(original).resolve(), Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    read=lambda name:(sealed/name).read_text()
    for name in [*HEADER_FILES,ENGINE+"process_output.hpp"]:
        target=work/name
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(sealed/name,target)
    pool=work/HEADER_FILES[-1]
    old=pool.read_text()
    assert old.count("p.cast<T *>()")==1
    pool.write_text(old.replace("p.cast<T *>()","p.template cast<T *>()"))
    seq=read(ENGINE+"pybind_sequence.cpp")
    sched=read(ENGINE+"pybind_scheduler.cpp")
    out=read(ENGINE+"pybind_output.cpp")
    zs=read(ENGINE+"zos.cpp")
    producer=read(SAMPLER_FILES[0])
    replacements={
        "ENUMERATION":between(read(SAMPLER_FILES[4]),"enum class YocoPrefillTruncationMode :","};")+"};",
        "SCHEDULER_OUTPUTS":between(read(ENGINE+"scheduler.hpp"),"struct SchedulerOutputs {","struct Scheduler {"),
        "PRODUCER":producer[producer.index("namespace {"):],
        "PREPARE_ZOS":between(zs,"std::tuple<std::optional<torch::Tensor>, std::optional<torch::Tensor>, std::optional<torch::Tensor>, bool> prepare_zos_inputs(","PreparedDecodeZOSInputs prepare_decode_zos_inputs("),
        "UPDATE_ZOS":between(zs,"void update_metadata_for_sampling_zos(","} // namespace deepinfer::engine"),
        "META_PROPERTIES":between(seq,'.def_property_readonly("request_id", [](const SequenceMetadata', '    engine.attr("PLACEHOLDER_REQUEST_ID")'),
        "SCHED_PROPERTIES":between(sched,'.def_readonly("scheduled_seqs"', '        // Skip NumPy'),
        "UPDATE_BINDING":between(sched,'.def("update_metadata_for_sampling_zos"', '        .def_property_readonly(').strip(),
        "ENUM_BINDING":between(out,"py::enum_<YocoPrefillTruncationMode>","    py::class_<PrepareArgs>"),
        "SAMPLER_BINDINGS":between(out,"py::class_<LogitsTransformInputs>",'\n}',),
        "PROMPT_BINDING":between(sched,'engine.def("update_prompt_logprobs"','    py::class_<FlopsEstimator'),
        "PREPARE_BINDING":between(seq,'engine.def("prepare_zos_inputs"', '    engine.def("prepare_decode_zos_inputs"'),
    }
    src=fragment
    for key,val in replacements.items():
        if key in ("ENUM_BINDING","SAMPLER_BINDINGS"):
            val=re.sub(r'(py::(?:class_|enum_)<[^>]+>\(engine, "[^"]+")\)',r'\1, py::module_local())',val)
        assert src.count(key)==1,key
        src=src.replace(key,val)
    path=work/"worker_zos.cpp"
    path.write_text(src)
    pkg=Path(torch.__file__).parent
    lib=pkg/"lib"
    binary=work/(NAME+sysconfig.get_config_var("EXT_SUFFIX"))
    cmd=[*shlex.split(os.environ.get("CXX","c++")),"-std=c++20","-g0","-O0","-shared","-fPIC","-fvisibility=hidden",
         "-I"+sysconfig.get_path("include"),"-I"+str(pkg/"include"),"-I"+str(pkg/"include/torch/csrc/api/include"),
         str(path),"-L"+str(lib),"-Wl,-rpath,"+str(lib),"-ltorch_python","-ltorch","-ltorch_cpu","-lc10",
         *(["-undefined","dynamic_lookup"] if sys.platform=="darwin" else
           [f"-D_GLIBCXX_USE_CXX11_ABI={int(torch.compiled_with_cxx11_abi())}"]),"-o",str(binary)]
    subprocess.run(cmd,cwd=work,check=True,timeout=300)
    return binary


def make_seq(ext,seq_id,*,tokens=(1,2,3),slot=1,seed=11,golden=None,draft=(),cache=None,eos=15):
    params=NS(temperature=1.,top_p=1.,top_k=1,seq_seed=seed,top_logprobs=2,prompt_logprobs=False,
              first_n_token_no_eos=0,eos_id=eos,ignore_eos=False,max_tokens=64)
    return ext.make_sequence(seq_id,list(tokens),slot,params,golden,list(draft),len(tokens)-1 if cache is None else cache)
