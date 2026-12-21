"""Build native sampler inputs and feed the read-only pybind objects through target sampling on CPU."""
from contextlib import ExitStack
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

# The worker runs in an isolated interpreter, so the two versions can register
# their upstream pybind classes using their original names and global scope.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from target_sampling_checks import loader, numerics, rounds

ENGINE = "csrc/engine/"
FILES = tuple(ENGINE + name for name in ("prepare_sample.cpp", "prepare_sample.hpp", "sequence.hpp",
              "pybind_output.cpp", "input_metadata/prepare_tensor_input.hpp", "flops_estimator.hpp")) + (
                  "csrc/utils/object_pool.hpp",)
# Keep the inputs fixed while varying SequenceMetadata and the target sampler independently.
SEALED_INPUTS = {ENGINE + "flops_estimator.hpp", ENGINE + "prepare_sample.cpp"}
SEQUENCE_FILES = tuple(ENGINE + name for name in
                       ("sequence.hpp", "_sequence_transport.hpp", "_sequence_driver.dao", "sequence.dao"))
HEADER_FILES = (FILES[1], FILES[2], FILES[5], FILES[6])


CPP = r'''
#include "csrc/engine/prepare_sample.hpp"
#include "csrc/engine/flops_estimator.hpp"
#include <algorithm>
#include <limits>
#include <memory>
#include <type_traits>
#include <utility>
ENUMERATION
// No SchedulerOutputs is supplied in this fixture. The optional metrics branch is never entered.
struct SchedulerOutputs { std::shared_ptr<FlopsEstimator> flops_estimator; double attn_tflops, total_tflops; };
static torch::TensorOptions pinned(torch::ScalarType t) { return torch::TensorOptions().dtype(t).device(torch::kCPU); }
namespace deepinfer::copy_streams {
using Tensors = std::vector<torch::Tensor>;
Tensors to_device(const Tensors &sources) {
    Tensors result;
    for (const auto &tensor : sources) result.push_back(tensor.clone());
    return result;
}
}
PREPARE

PYBIND11_MODULE(_target_input_ref, engine) {
BINDINGS
CLOSE_SEQUENCE
    py::class_<SequenceMetadata, std::shared_ptr<SequenceMetadata>>(engine, "SequenceMetadata", py::module_local())
        .def_readonly("so_status", &SequenceMetadata::so_status)
        .def_readonly("seqlen_q", &SequenceMetadata::seqlen_q);
    engine.def("prepare_so_rows", &prepare_so_rows);
    engine.def("row", [](py::dict row) {
        auto tokens = std::make_shared<SequenceData>(row["tokens"].cast<std::vector<int>>());
        auto m = std::make_unique<SequenceMetadata>(
            row["id"].cast<std::string>(), int64_t{0}, row["is_prompt"].cast<bool>(),
            tokens.get(), tokens.get(), py::none(), py::reinterpret_borrow<py::object>(row["params"]),
            std::vector<int>{}, row["q"].cast<int>(), row["k"].cast<int>(), -1, std::vector<int>{},
            row["draft"].cast<std::vector<int>>(), row["write"].cast<int>(), 0);
        m->mtp_info_read_slot = row["read"].cast<int>();
        if (!row["golden"].is_none()) m->golden_token = row["golden"].cast<std::vector<int64_t>>();
        return std::shared_ptr<SequenceMetadata>(m.release(), [tokens](SequenceMetadata *p) { delete p; });
    });
    engine.def("prepare", [](std::vector<SequenceMetadata*> batch, int width, int mode, int keep, py::object metrics) {
        if (!metrics.is_none()) throw std::invalid_argument("the fixture has no FLOPs estimator");
        return prepare_sampler_inputs(batch, width, static_cast<YocoPrefillTruncationMode>(mode), keep, nullptr);
    });
}
'''


def build(cpp_root, work, dao_sequence, original):
    headers = HEADER_FILES + ((SEQUENCE_FILES[1],) if dao_sequence else ())
    for name in headers:
        dest = work / name
        dest.parent.mkdir(exist_ok=True, parents=True)
        # This input-only fixture always passes a null estimator.
        selected = original if name in SEALED_INPUTS else cpp_root
        shutil.copyfile(selected / name, dest)
    # Specify the dependent template in the temporary copy of an unused pool member.
    pool = work / "csrc/utils/object_pool.hpp"
    text = pool.read_text()
    assert text.count("p.cast<T *>()") == 1
    pool.write_text(text.replace("p.cast<T *>()", "p.template cast<T *>()"))
    producer = (original / FILES[0]).read_text()
    bindings = (cpp_root / FILES[3]).read_text()
    enum = (cpp_root / FILES[4]).read_text().split("enum class YocoPrefillTruncationMode :", 1)[1].split("};", 1)[0]
    source = CPP.replace("ENUMERATION", "enum class YocoPrefillTruncationMode :" + enum + "};")
    source = source.replace("PREPARE", producer[producer.index("namespace {"):])
    source = source.replace("BINDINGS", bindings[bindings.index("    py::class_<LogitsTransformInputs>"):
                                                bindings.index('    engine.def("prepare_sampler_inputs"')])
    source = source.replace("CLOSE_SEQUENCE", 'engine.def("close_sequence", &deepinfer::sequence_dao::close_session);'
                            if dao_sequence else "")
    path = work / "target.cpp"
    path.write_text(source)
    package = Path(torch.__file__).resolve().parent
    lib = package / "lib"
    binary = work / ("_target_input_ref" + sysconfig.get_config_var("EXT_SUFFIX"))
    platform_flags = (["-undefined", "dynamic_lookup"] if sys.platform == "darwin" else
                      [f"-D_GLIBCXX_USE_CXX11_ABI={int(torch.compiled_with_cxx11_abi())}"])
    cmd = [*shlex.split(os.environ.get("CXX", "c++")), "-std=c++20", "-O0", "-g0", "-shared", "-fPIC", "-fvisibility=hidden",
           "-I" + sysconfig.get_path("include"), "-I" + str(package / "include"),
           "-I" + str(package / "include/torch/csrc/api/include"), str(path), "-L" + str(lib),
           "-Wl,-rpath," + str(lib), "-ltorch_python", "-ltorch", "-ltorch_cpu", "-lc10", *platform_flags, "-o", str(binary)]
    subprocess.run(cmd, cwd=work, check=True, timeout=300)
    spec = importlib.util.spec_from_file_location("_target_input_ref", binary)
    extension = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(extension)
    return extension


def stream_row(name, *, tokens, q, k, is_prompt, seed=7, prompt_log=False, eos=1, suppress=0,
               read=0, write=0, draft=(), golden=None):
    params=NS(temperature=1., top_p=1., top_k=1, seq_seed=seed, top_logprobs=2,
              prompt_logprobs=prompt_log, first_n_token_no_eos=suppress, eos_id=eos, ignore_eos=False)
    return dict(id=name,tokens=tokens,q=q,k=k,is_prompt=is_prompt,params=params,read=read,write=write,
                draft=draft,golden=golden)


def exercise(api, native):
    so_module=sys.modules[api.SoMaskBuffer.__module__]
    env={"torch":torch,"DRAFT_POS_HASH_MUL":rounds.integer_constant(api._sealed_root,rounds.COMMON,"DRAFT_POS_HASH_MUL"),
         "_BITS_PER_BLOCK":32, "Self":object, "YOCO_PREFILL_TRUNCATION_MODES":{"off":0,"mask":1,"compact":2},
         "cpu_timer":api.cpu_timer, "PG":NS(context_parallel_group=lambda:NS(size=lambda:1)), "envs":api.envs, "prepare_sampler_inputs":native.prepare}
    define=rounds.definitions
    for rel,names in ((rounds.PREPARE,["prepare_verification_input_ref"]),(rounds.MASK,["apply_token_bitmask_ref"])):
        define(api._sealed_root,rel,names,env)
    define(api._sealed_root,rounds.POST,["prepare_sampler_inputs"],env,cls="ModelRunner")
    prepare_method=env["prepare_sampler_inputs"]
    env["prepare_sampler_inputs"]=native.prepare
    records={}
    def prepare(rows, *, width=0, keep=0, prompt=True):
        seq=[native.row(row) for row in rows]
        runner=NS(is_driver_worker=True,nextn=width,yoco_prefill_truncation_mode="compact" if keep else "off")
        with patch.object(api.envs,"DEEPINFER_YOCO_PREFILL_KEEP_TOKENS",keep,create=True):
            value=prepare_method(runner,seq,NS(is_prompt=prompt))
        assert isinstance(value,native.SamplerInputs) and isinstance(value.driver,native.DriverSamplingInputs)
        return value,seq
    embedding=torch.eye(rounds.VOCAB,dtype=torch.bfloat16)
    with ExitStack() as st:
        st.enter_context(api._cpu_storage())
        st.enter_context(rounds.stream_and_capture())
        st.enter_context(numerics.patches(api))
        st.enter_context(patch.object(so_module, "prepare_so_rows", native.prepare_so_rows))
        st.enter_context(patch.multiple(api, gather=rounds.cpu_gather, prepare_verification_input=env["prepare_verification_input_ref"],
                                       apply_token_bitmask=env["apply_token_bitmask_ref"]))
        st.enter_context(patch.object(api._sampler_utils,"bf16_gemm_nt",lambda x,w,out:out.copy_(x.float()@w.float().T)))
        st.enter_context(patch.multiple(api.envs,DEEPINFER_MAX_TOP_LOGPROBS=2,DEEPINFER_COMPUTE_SUM_SMALLER_PROBS=True))
        for keep, with_prompt in ((0,True),(2,False)):
            a=stream_row("a",tokens=[0,2,3,4],q=4,k=4,is_prompt=True,prompt_log=with_prompt,eos=1,suppress=1,golden=[3])
            b=stream_row("b",tokens=[1,2],q=2,k=2,is_prompt=True,seed=2**63+13)
            batch,seq=prepare([a,b],keep=keep)
            ids=batch.selected_token_indices.tolist()
            assert ids == ([1,3] if keep else [3,5])
            pl=batch.driver.prefill.prompt_logprobs
            assert pl.prompt_logprobs_lens == ([3,0] if with_prompt else [0,0]) and pl.enabled==[with_prompt,False]
            copied=pl.enabled
            copied.clear()
            assert pl.enabled==[with_prompt,False] and batch.driver.golden_output.tolist()==[3,-1]
            assert batch.driver.kernel.seq_seeds.tolist()==[7,2**63+13]
            # The C++ owner yields read-only fields and a fresh vector snapshot on each access.
            try:
                batch.driver.golden_output=None
            except AttributeError:
                pass
            else:
                raise AssertionError("native driver field was writable")
            winner=([2,1,4,6] if keep else [2,3,4,1,4,6])
            outer=api._sampler.Sampler(rounds.VOCAB,3)
            hidden=api.Movable(rounds.score(winner))
            out=outer(None,embedding,hidden,batch,NS(is_prompt=True,num_reqs=2),seq_metadata_list=seq)
            assert not hidden and out.sampled_token.token_ids.tolist()==[3,6] and out.prompt_logprobs is None
            for callback in out.post_funcs:
                callback()
            if with_prompt:
                assert len(out.prompt_logprobs[0])==3 and out.prompt_logprobs[1] is None
            else:
                assert out.prompt_logprobs==[None,None]
            records["prefill-compact" if keep else "prefill-prompt"]={
                "selected":ids,"seeds":batch.driver.kernel.seq_seeds.tolist(),"prompt_lens":pl.prompt_logprobs_lens,
                "golden":batch.driver.golden_output.tolist(),"output":out.token_ids.tolist(),"readonly":True,
                "prompt":numerics.unpack_fields(out.prompt_logprobs)}
        a = stream_row("a", tokens=[2, 3, 4, 5, 6], q=3, k=5, is_prompt=False,
                       read=1, write=3, draft=[2, 3], golden=[-1, 4], eos=4)
        b = stream_row("b", tokens=[4, 6, 5, 7], q=2, k=4, is_prompt=False,
                       read=2, write=1, draft=[5, 6], eos=8)
        st.enter_context(patch.object(api.envs, "DEEPINFER_USE_NEXTN_DECODE", 2))

        def decode(rows):
            batch, seq = prepare(rows, width=2, prompt=False)
            assert batch.decode.mtp_first_token_positions.tolist() == [0, 3]
            assert batch.decode.mtp_seqlens_q.tolist() == [3, 2]
            speculative = batch.driver.speculative
            assert speculative.mtp_info_read_rows.tolist() == [2, 3, 0, 4, 0]
            assert speculative.mtp_info_write_slots.tolist() == [3, 1]
            assert batch.driver.golden_output.tolist() == [-1, 4, -1, -1, -1]
            target = api.TargetSampling(rounds.VOCAB, 3, api.nn.Identity())
            pool = api.MTPInfoPool(3, 2, rounds.VOCAB, 0, True)
            pool.token_ids[2:6] = torch.tensor([2, 3, 5, 6])
            pool.logprobs.fill_(-torch.inf)
            pool.logprobs.scatter_(1, pool.token_ids.long()[:, None], 0.)
            hidden = api.Movable(rounds.score([2, 4, 6, 5, 0]))
            out, verified = target(embedding, hidden, batch, is_prompt=False, req_cnt=2,
                                   mtp_info_pool=pool, seq_metadata_list=seq)
            for callback in out.post_funcs:
                callback()
            assert not hidden and out.token_ids.tolist() == [4, 0]
            assert verified.last_valid_offset.tolist() == [1, 1]
            assert out.verified_tokens.token_ids.tolist() == [2, -1, -1, 5, -1]
            assert out.num_generated_tokens == [2, 2, 0] and out.num_verified_tokens == [2, 2, 1]
            return {
                "packed_rows": speculative.mtp_info_read_rows.tolist(),
                "write_slots": speculative.mtp_info_write_slots.tolist(),
                "golden": batch.driver.golden_output.tolist(), "output": out.token_ids.tolist(),
                "offset": verified.last_valid_offset.tolist(), "verified": out.verified_tokens.token_ids.tolist(),
                "stop": verified.emitted_stop_token.tolist(), "generated_counts": out.num_generated_tokens,
                "verified_counts": out.num_verified_tokens,
            }

        baseline = decode([a, b])
        alternate = a | {"params": NS(**(vars(a["params"]) | {"eos_id": 8}))}
        changed = decode([alternate, b])
        assert baseline["stop"] == [True, False] and changed == baseline | {"stop": [False, False]}
        records["decode-two-requests"] = baseline | {
            "eos_change": {"request": "a", "from": 4, "to": 8, "stop": changed["stop"]}
        }
        for name, rows, msg in (("mixed-batch",[a,stream_row("p",tokens=[1],q=1,k=1,is_prompt=True)],"Mixed prefill"),
                                ("bad-draft-width",[b | {"draft":[5]}],"fixed per-request width"),
                                ("golden-overflow",[b | {"golden":[2**34]}],"cannot be represented as int32")):
            try:
                prepare(rows,width=2,prompt=False)
            except RuntimeError as exc:
                assert msg in str(exc), str(exc)
                # c10 adds a per-call timestamp. Keep the emitting file, line and full diagnostic.
                message = str(exc).splitlines()[0]
                message = re.sub(r"^\[F\d{4} \d{2}:\d{2}:\d{2}\.\d+ ", "[F ", message)
                records[name] = {"error": type(exc).__name__, "text": message}
            else:
                raise AssertionError(name)
    return records


def sequence_driver(project):
    if (project / "csrc/engine").is_dir():
        return project / SEQUENCE_FILES[2]
    return project / "deepinfer/_dao/_sequence_driver.dao"


def worker(project, original, cpp_root, work, sampler_projects):
    torch.set_num_threads(1)
    dao_sequence = project != original
    for name in FILES:
        if name not in {SEQUENCE_FILES[0], *SEALED_INPUTS} and (cpp_root / name).read_bytes() != (original / name).read_bytes():
            raise ValueError(f"Native sampler dependency differs from the original: {name}")
    native = build(cpp_root, work, dao_sequence, original)
    if dao_sequence:
        driver = sequence_driver(project)
        for name in ("_sequence_driver.dao", "sequence.dao"):
            if (driver.parent / name).read_bytes() != (cpp_root / ENGINE / name).read_bytes():
                raise ValueError(f"Sequence package resource differs from the headers' release: {name}")
        os.environ["DEEPINFER_DAO_SEQUENCE_DRIVER"] = str(driver)
    results = {}
    for sampler in sampler_projects:
        version = "source" if sampler == original else "dao"
        if version in results:
            raise ValueError(f"Repeated {version} sampler in the native input comparison")
        # Each implementation gets an independent sequence session. The outer
        # furnace launcher records the tag alongside the actual driver's path.
        with patch.dict(os.environ, {"DEEPINFER_TEST_ATTENTION_RANK": version}):
            try:
                with loader.loaded(sampler, original, native=native, mask_project=sampler) as api:
                    assert Path(api.__file__).resolve() == sampler / loader.REL / "target_sampling.py"
                    results[version] = exercise(api, native)
            finally:
                if dao_sequence:
                    native.close_sequence()
    return results


def run(project, original, *, cpp_root=None, sampler_projects=None):
    project, original = Path(project).resolve(), Path(original).resolve()
    cpp_root = Path(cpp_root).resolve() if cpp_root is not None else project
    if not (cpp_root / FILES[0]).is_file():
        raise ValueError("Supply the unpacked source distribution to compile the installed wheel's native sampler-input probe")
    sampler_projects = [Path(p).resolve() for p in sampler_projects] if sampler_projects is not None else [project]
    with tempfile.TemporaryDirectory(prefix="deepinfer-target-input-") as tmp:
        work = Path(tmp)
        subprocess.run([sys.executable, "-I", "-B", str(Path(__file__).resolve()), str(project), str(original),
                        str(cpp_root), str(work), *map(str, sampler_projects)], cwd=work, check=True, timeout=450)
        return json.loads((work / "result.json").read_bytes())


if __name__ == "__main__":
    project, original, cpp_root, work, *samplers = map(Path, sys.argv[1:])
    result = worker(project, original, cpp_root, work, samplers)
    (work / "result.json").write_text(json.dumps(result, ensure_ascii=False, allow_nan=False))
