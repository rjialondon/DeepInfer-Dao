"""Compile the reference sequence, V4 input and block-load planners against CPU PyTorch."""
from pathlib import Path
import shutil

from check_process_output import verify_delivery
from worker_checks import native as worker_native


PREFIX = "csrc/engine/input_metadata/"
BINDING = "csrc/engine/pybind_output.cpp"
V4_FILES = [BINDING, *(PREFIX+name for name in (
    "prepare_tensor_input.hpp", "block_load_plan.hpp", "block_load_plan.cpp",
    "prepare_tensor_input_base.cpp", "prepare_tensor_input_v4.cpp"))]


def extend_v4(source, folder, fragment):
    for name in V4_FILES[1:]:
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        body = (source / name).read_text()
        if name.endswith(("block_load_plan.cpp", "prepare_tensor_input_base.cpp")):
            assert body.count(".pinned_memory(true)") == 1
            body = body.replace(".pinned_memory(true)", ".pinned_memory(false)")
        path.write_text(body)
    start = 'py::class_<PrepareArgs>(engine, "PrepareArgs")'
    stop = 'py::class_<LogitsTransformInputs>'
    bindings = (source/BINDING).read_text()
    block = bindings[bindings.index(start):bindings.index(stop)]
    block = block.replace(start, start[:-1]+", py::module_local())")
    # The previous fixture supplies the same enum and an ordinary CPU allocator.
    # Use this snapshot's full header and CPU tensor producers in this single translation unit.
    fragment = fragment.replace("ENUMERATION", "#if 0\nENUMERATION\n#endif\n" +
        "\n".join('#include "'+name+'"' for name in V4_FILES if name.endswith(".cpp") and name != BINDING))
    old = "static torch::TensorOptions pinned(torch::ScalarType t) { return torch::TensorOptions().dtype(t).device(torch::kCPU); }"
    assert fragment.count(old) == 1 and fragment.count("SAMPLER_BINDINGS") == 1
    return fragment.replace(old, "").replace("SAMPLER_BINDINGS", block+"\nSAMPLER_BINDINGS")

FILES = sorted(set(V4_FILES) | set(worker_native.SAMPLER_FILES) | set(worker_native.EXTRA_FILES))
# The mixed model/worker matrix has a fixed native sampling and scheduling stack.
BASELINE_ABI = {"csrc/engine/process_output.hpp", "csrc/engine/scheduler.hpp", "csrc/engine/sequence.hpp",
                "csrc/engine/flops_estimator.hpp", "csrc/engine/prepare_sample.cpp", "csrc/engine/zos.cpp",
                PREFIX + "prepare_tensor_input_base.cpp", PREFIX + "prepare_tensor_input_v4.cpp"}
DELIVERED_FILES = sorted(set(FILES) - BASELINE_ABI)
load_binary = worker_native.load_binary


def build(original, workdir, native_source=None):
    original, workdir = Path(original).resolve(), Path(workdir).resolve()
    native_source = Path(native_source or original).resolve()
    if native_source != original:
        verify_delivery(native_source)
    headers = workdir / "reference"
    for name in FILES:
        reference = original / name
        selected = reference if name in BASELINE_ABI else native_source / name
        if selected.read_bytes() != reference.read_bytes():
            raise ValueError(f"Native input differs from the reference: {name}")
        target = headers / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(selected, target)
    source = (headers / "csrc/engine/pybind_sequence.cpp").read_text()
    def before(start,end):
        assert source.count(start)==1, start
        return source.split(start,1)[1].split(end,1)[0]
    encode="static void do_encode_compressed("+before("static void do_encode_compressed(","} // namespace")
    compressed='engine.def(\n        "encode_compressed"'+before('engine.def(\n        "encode_compressed"','    py::enum_<SequenceStatus>')
    data=before('py::class_<SequenceData>(engine, "SequenceData")','    auto sequence =')
    constructor=before('py::class_<SequenceMetadata>(engine, "SequenceMetadata")','.def_property_readonly("request_id"')
    fragment=worker_native.CPP
    before_module="PYBIND11_MODULE(_worker_zos_ref, engine) {"
    fragment=fragment.replace(before_module,encode+"\n"+before_module)
    sequence='py::class_<Sequence,SequencePtr>(engine,"Sequence",py::module_local())'
    fragment=fragment.replace(sequence,compressed+'\npy::class_<SequenceData>(engine,"SequenceData",py::module_local())'+data+'\n'+sequence)
    observed=(
        '.def_readonly("state_id",&SequenceMetadata::state_id)\n'
        '.def_property_readonly("block_table",[](const SequenceMetadata& s){ return s.block_table; })\n'
        '.def_property_readonly("raw_tokens",[](const SequenceMetadata& s){ return s.seq_data->get_token_ids(); })\n'
        '.def_property_readonly("compressed_tokens",[](const SequenceMetadata& s){return s.compressed_seq_data->get_token_ids();})\n'
    )
    fragment=fragment.replace("        META_PROPERTIES",observed+constructor+'        META_PROPERTIES')
    fragment=fragment.replace("    ENUM_BINDING","    engine.attr(\"PLACEHOLDER_REQUEST_ID\")=PLACEHOLDER_REQUEST_ID;\n    ENUM_BINDING")
    metrics='engine.def("flop_scheduler",[](py::object meta,std::string mode,int keep) { SchedulerOutputs r({},false,0,{},{},{},0,{},{},{}); r.flops_estimator=std::make_shared<FlopsEstimator>(meta,mode,keep); return r; });'
    fragment=fragment.replace("    PROMPT_BINDING",metrics+"\n    PROMPT_BINDING")
    fragment = extend_v4(headers, workdir, fragment)
    return worker_native.build(headers, workdir, fragment=fragment)
