"""Install and relocate the Python part of the release and exercise its packaged Dao programs."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import runpy
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
from unittest.mock import patch
import zipfile

ENTRYPOINTS = {
    "DEEPINFER_DAO_PROCESS_OUTPUT_DRIVER": "process_output.dao",
    "DEEPINFER_DAO_SCHEDULER_DRIVER": "_scheduler_driver.dao",
    "DEEPINFER_DAO_BLOCK_ALLOCATOR_DRIVER": "_block_allocator_driver.dao",
    "DEEPINFER_DAO_BLOCK_MANAGER_DRIVER": "_block_manager_driver.dao",
    "DEEPINFER_DAO_FLOPS_ESTIMATOR_DRIVER": "_flops_estimator_driver.dao",
    "DEEPINFER_DAO_PREPARE_SAMPLE_DRIVER": "_prepare_sample_driver.dao",
    "DEEPINFER_DAO_ZOS_DRIVER": "_zos_driver.dao",
    "DEEPINFER_DAO_OUTPUTS_DRIVER": "_outputs_driver.dao",
    "DEEPINFER_DAO_PREPARE_TENSOR_INPUT_BASE_DRIVER": "input_metadata/_prepare_tensor_input_base_driver.dao",
    "DEEPINFER_DAO_PREPARE_TENSOR_INPUT_V4_DRIVER": "input_metadata/_prepare_tensor_input_v4_driver.dao",
    "DEEPINFER_DAO_SEQUENCE_DRIVER": "_sequence_driver.dao",
    "DEEPINFER_DAO_MTP_HOST": "_mtp_host.py",
}
PROGRAMS = (*ENTRYPOINTS.values(), "block_allocator.dao", "block_manager.dao", "flops_estimator.dao",
            "prepare_sample.dao", "zos.dao", "outputs.dao", "input_metadata/prepare_tensor_input_base.dao",
            "input_metadata/prepare_tensor_input_v4.dao",
            "input_metadata/_prepare_tensor_input_v4_prompt.dao",
            "input_metadata/_prepare_tensor_input_v4_yoco.dao",
            "_scheduler_native.dao", "scheduler.dao", "sequence.dao", "_mtp_driver.dao", "mtp_varlen.dao")
ATTENTION_PACKAGE = "deepinfer.model_executor.models.v4_modules"
ATTENTION_DIR = Path(*ATTENTION_PACKAGE.split("."))
ATTENTION_FILES = ("attn.py", "_attn_runtime.py", "_attn_driver.dao", "attn.dao")
INDEX_FILES = ("index_attn.py", "_index_attn_runtime.py", "_index_attn_driver.dao", "index_attn.dao")
MLP_FILES = ("mlp.py", "_mlp_runtime.py", "_mlp_driver.dao", "mlp.dao")
MODEL_FILES = (*ATTENTION_FILES, *INDEX_FILES, *MLP_FILES)
YOCO_FILES = ("yoco.py", "_yoco_runtime.py", "_yoco_driver.dao", "yoco.dao")
LAYER_PACKAGE = "deepinfer.model_executor.layers"
LAYER_DIR = Path(*LAYER_PACKAGE.split("."))
SAMPLING_FILES = ("target_sampling.py", "_target_sampling_runtime.py", "_target_sampling_driver.dao", "target_sampling.dao")
SAMPLER_FILES = ("sampler.py", "_sampler_runtime.py", "_sampler_driver.dao", "sampler.dao")
SAMPLER_UTILS_FILES = ("sampler_utils.py", "_sampler_utils_runtime.py", "_sampler_utils_driver.dao", "sampler_utils.dao")
DFLASH_PACKAGE = "deepinfer.model_executor.models.mtp"
DFLASH_DIR = Path(*DFLASH_PACKAGE.split("."))
DFLASH_FILES = ("dflash.py", "_dflash_runtime.py", "_dflash_driver.dao", "dflash.dao")
WORKER_PACKAGE = "deepinfer.worker"
WORKER_DIR = Path(*WORKER_PACKAGE.split("."))
WORKER_FILES = ("worker.py", "_worker_runtime.py", "_worker_driver.dao", "worker.dao")
RUNNER_FILES = ("model_runner.py", "_model_runner_runtime.py", "_model_runner_driver.dao", "model_runner.dao")
DEEPSEEK_PACKAGE = "deepinfer.model_executor.models"
DEEPSEEK_DIR = Path(*DEEPSEEK_PACKAGE.split("."))
DEEPSEEK_FILES = ("deepseek.py", "_deepseek_runtime.py", "_deepseek_driver.dao", "deepseek.dao")
DECODER_FILES = ("decoder_layer.py", "_decoder_layer_runtime.py", "_decoder_layer_driver.dao", "decoder_layer.dao")
EPLB_PACKAGE = "deepinfer.model_executor.eplb"
EPLB_FILES = ("policy.py", "_policy_runtime.py", "_policy_driver.dao", "policy.dao")
HC_FILES = ("hc.py", "_hc_runtime.py", "_hc_driver.dao", "hc.dao")
CROSS_LAYER_FILES = ("cross_layer.py", "_cross_layer_runtime.py", "_cross_layer_driver.dao", "cross_layer.dao")
SAMPLING_PARAMS_FILES = ("sampling_params.py", "_sampling_params_runtime.py", "_sampling_params_driver.dao", "sampling_params.dao")
VL_MODEL_FILES = ("deepseek_vl.py", "deepseek_vl.dao")
VISION_ENCODER_FILES = ("downsample.py", "downsample.dao", "mlp_projector.py", "mlp_projector.dao", "vl_aligner.py", "vl_aligner.dao")
MM_FILES = ("multimodal_processor.py", "multimodal_processor.dao")
VL_INPUT_FILES = ("prepare_tensor_input_vl.py", "prepare_tensor_input_vl.dao")
SEGMENT_FILES = ("common.py", "common.dao", "text_processor.py", "text_processor.dao",
                 "mm_processor.py", "mm_processor.dao", "_segment_runtime.py")
IMAGE_PROCESSOR_FILES = ("image_processor.py", "image_processor.dao", "_image_processor_runtime.py")
PROCESSOR_FILES = ("processor.py", "processor.dao", "_processor_runtime.py")
TOKENIZER_FILES = ("tokenizer.py", "tokenizer.dao", "_tokenizer_runtime.py")
HF_CONFIG_FILES = ("config.py", "_config_runtime.py", "_config_driver.dao", "config.dao")
MODEL_CONFIG_FILES = ("model_config_loader.py", "_model_config_loader_runtime.py", "_model_config_loader_driver.dao", "model_config_loader.dao")
MODEL_METADATA_FILES = ("model_metadata_utils.py", "_model_metadata_utils_runtime.py", "model_metadata_utils.dao")
LAYER_UTILS_FILES = ("layer_utils.py", "_layer_utils_runtime.py", "_layer_utils_driver.dao", "layer_utils.dao")
MODEL_OUTPUT_FILES = ("model_output.py", "_model_output_runtime.py", "_model_output_driver.dao", "model_output.dao")
DECODE_PERF_FILES = ("decode_perf_cache.py", "_decode_perf_cache_runtime.py", "_decode_perf_cache_driver.dao", "decode_perf_cache.dao")
MASK_FILES = ("mask.py", "mask.dao", "_mask_runtime.py")
MATCHER_FILES = (*MASK_FILES, "compiler.py", "_compiler_runtime.py", "compiler.dao",
                 "matcher.py", "_matcher_runtime.py", "matcher.dao",
                 "so_matcher_builder.py", "_so_matcher_builder_runtime.py", "so_matcher_builder.dao")
RESOURCE_PACKAGES = {
    "deepinfer.model_executor.models.vision_encoder": VISION_ENCODER_FILES,
    "deepinfer.ve": (*VL_INPUT_FILES, *MM_FILES),
    "deepinfer.ve.processor": (*IMAGE_PROCESSOR_FILES, *SEGMENT_FILES),
    "deepinfer.structure_output": MATCHER_FILES,
    "deepinfer": (*SAMPLING_PARAMS_FILES, *MODEL_CONFIG_FILES),
    "deepinfer.model_executor": (*LAYER_UTILS_FILES, *MODEL_METADATA_FILES, *MODEL_OUTPUT_FILES),
    EPLB_PACKAGE: EPLB_FILES,
    "deepinfer.model_executor.layers.tilelang_ops": ("eplb_schedule.py", "_eplb_schedule_runtime.py",
                                                   "_eplb_schedule_driver.dao", "eplb_schedule.dao"),
    "deepinfer.hugging_face": (*HF_CONFIG_FILES, *PROCESSOR_FILES, *TOKENIZER_FILES, "weights.py", "weights.dao", "names.py", "names.dao", "_weights_runtime.py",
                              "_weights_reader.py", "_weights_experts.py", "_weights_engram.py",
                              "loading.py", "_loading_runtime.py", "loading.dao", "_loading_driver.dao"),
    DEEPSEEK_PACKAGE: (*DEEPSEEK_FILES, *DECODER_FILES, *VL_MODEL_FILES),
    ATTENTION_PACKAGE: (*MODEL_FILES, *YOCO_FILES, *HC_FILES, *CROSS_LAYER_FILES), LAYER_PACKAGE: (*SAMPLING_FILES, *SAMPLER_UTILS_FILES, *SAMPLER_FILES),
    DFLASH_PACKAGE: DFLASH_FILES, WORKER_PACKAGE: (*WORKER_FILES, *RUNNER_FILES, *DECODE_PERF_FILES),
}
HEADERS = ("process_output.hpp", "scheduler.hpp", "block_manager.hpp", "flops_estimator.hpp", "sequence.hpp", "mtp_varlen.hpp", "_scheduler_transport.hpp", "_sequence_transport.hpp")



def compare_relocated_cpu_report(component, checkout, installed):
    """Check behavioral evidence while allowing idle Dao sessions to expire."""
    assert checkout.keys() == installed.keys(), component
    for field, expected in checkout.items():
        if field == "project_root":
            continue
        if field == "furnace_starts" and component in {
            "hf_config", "model_config_loader", "model_metadata", "matcher", "layer_utils", "model_output", "decode_perf_callers"
        }:
            actual = installed[field]
            assert expected and expected.keys() == actual.keys(), (component, field)
            for driver, count in expected.items():
                assert count > 0 and actual[driver] > 0, (component, driver)
                if component in {"hf_config", "model_config_loader"}:
                    if driver.endswith(("/_config_driver.dao", "/_cross_layer_driver.dao")):
                        continue
                    assert count == actual[driver], (component, driver)
                elif component == "decode_perf_callers" and not driver.endswith("/_model_output_driver.dao"):
                    assert count == actual[driver], (component, driver)
        else:
            assert expected == installed[field], (component, field)


def run(*args, cwd, env=None, **kwargs):
    return subprocess.run(args, cwd=cwd, env=env, check=True, **kwargs)


def build(source, command, dist):
    # CPU runners have no accelerator SDK. Keep setup.py's package discovery, source
    # manifest, build_py and wheel installation intact; omit its accelerator extension.
    import setuptools
    import torch.utils.cpp_extension as cpp

    real_setup = setuptools.setup

    def setup(**kwargs):
        return real_setup(**{**kwargs, "ext_modules": []})

    os.chdir(source)
    sys.path.insert(0, str(source))
    sys.argv = ["setup.py", "--quiet", command, "--dist-dir", str(dist)]
    with patch.dict(os.environ, DEEPINFER_ACCELERATOR="nvidia"), patch.object(cpp, "CUDA_HOME", str(source)), \
         patch.object(cpp, "CUDAExtension", setuptools.Extension), patch.object(setuptools, "setup", setup):
        runpy.run_path("setup.py", run_name="__main__")


def probe(installed, binary, expected):
    # The original package uses Linux CPU affinity at import. Supply only this OS
    # call on macOS; Linux CI imports the installed package without an adapter.
    if sys.platform == "darwin" and not hasattr(os, "sched_getaffinity"):
        os.sched_getaffinity = lambda pid: {0}
    sys.path.insert(0, str(installed))
    from deepinfer import __file__ as package_file

    assert Path(package_file).resolve() == installed / "deepinfer/__init__.py"
    for name, path in zip(ENTRYPOINTS, expected, strict=True):
        assert Path(os.environ[name]).resolve() == path
    assert "torch" not in sys.modules
    run(binary, cwd=Path.cwd())
    manager = run(os.environ["DEEPINFER_DAO_FURNACE"], os.environ["DEEPINFER_DAO_BLOCK_MANAGER_DRIVER"],
                  input='["can",4,2,3]\n["can",4,2,4]\n', text=True, capture_output=True, cwd=Path.cwd(), timeout=30)
    assert [json.loads(line) for line in manager.stdout.splitlines()] == [[0, 1], [0, 2]]
    # MTPVarlen launches its isolated Python helper by looking up python3 on PATH.
    # Exercise that same command against an actual curve write and read from the furnace.
    curve = "curve 2 4 3ff4000000000000 6 4004000000000000"
    response = run("python3", "-I", "-B", os.environ["DEEPINFER_DAO_MTP_HOST"],
                   cwd=Path.cwd(), input=f"new\n{curve}\nget\nquit\n", text=True, capture_output=True)
    assert response.stdout.splitlines() == ["ok", "ok", curve, "ok"], response.stdout


def probe_attention_install(installed):
    from importlib.resources import files

    if sys.platform == "darwin" and not hasattr(os, "sched_getaffinity"):
        os.sched_getaffinity = lambda pid: {0}
    sys.path.insert(0, str(installed))
    for package_name, names in RESOURCE_PACKAGES.items():
        directory = installed.joinpath(*package_name.split("."))
        # EPLB initializes device-specific dependencies on import. Its full import is exercised
        # in the two-rank manager test with the installed package and CPU hardware adapters.
        if package_name == EPLB_PACKAGE:
            from importlib.machinery import PathFinder

            package = files("deepinfer.model_executor").joinpath("eplb")
        else:
            package = files(package_name)
        for name in names:
            resource = Path(package.joinpath(name))
            assert resource.is_file() and resource.resolve() == directory / name
            if name.endswith(".py"):
                module = f"{package_name}.{Path(name).stem}"
                spec = PathFinder.find_spec(module, [str(directory)]) if package_name == EPLB_PACKAGE else importlib.util.find_spec(module)
                assert spec is not None and Path(spec.origin).resolve() == resource.resolve()


def verify_worker_components(evidence, label, relocated, resource_hashes, *, extra_components=()):
    execution = evidence["execution"][label]
    components = [("worker", WORKER_DIR, WORKER_FILES), ("dflash", DFLASH_DIR, DFLASH_FILES),
                  ("target", LAYER_DIR, SAMPLING_FILES)]
    components.extend(extra_components)
    shared = ATTENTION_DIR / "_attn_runtime.py"
    paths = {shared}
    for role, directory, names in components:
        for field, name in zip(("module_paths", "host_paths", "driver_paths"), names[:3], strict=True):
            assert Path(execution[field][role]).resolve() == relocated / directory / name, (role, field)
        assert Path(execution["shared_host_paths"][role]).resolve() == relocated / shared
        assert execution["dao_calls"][role]
        paths.update(directory / name for name in names)
    assert evidence["runtime_sha256"] == {path.as_posix(): resource_hashes[path] for path in paths}


def compare_decoder_checkout(checkout, installed, root, relocated):
    assert checkout.keys() == installed.keys()
    for key in checkout.keys() - {"execution", "native"}:
        assert checkout[key] == installed[key], f"Relocation changed {key}"
    assert checkout["native"]["native_source"] == str(root)
    assert checkout["native"] | {"native_source": installed["native"]["native_source"]} == installed["native"]

    def normalize(value, project, field=None):
        if isinstance(value, str) and value.startswith(str(project) + os.sep):
            return Path(value).relative_to(project).as_posix()
        if isinstance(value, dict):
            return {name: normalize(item, project, name) for name, item in value.items()}
        if isinstance(value, list):
            items = [normalize(item, project) for item in value]
            if field in ("driver_starts", "mirror_driver_starts"):
                # Arrival order of launcher records varies between Gloo ranks.
                return sorted(items, key=lambda row: (row["argv"], str(row["rank"])))
            return items
        return value

    assert checkout["execution"].keys() == installed["execution"].keys()
    for label, expected in checkout["execution"].items():
        actual = installed["execution"][label]
        assert normalize(expected, root) == normalize(actual, relocated), f"Relocation changed calls in {label}"


def verify_decoder_reference(evidence, original, resource_hashes):
    # The standalone Worker and ModelRunner fixtures use the original decoder as a controlled dependency.
    decoder = DEEPSEEK_DIR / "decoder_layer.py"
    reference_hash = hashlib.sha256((original / decoder).read_bytes()).hexdigest()
    assert evidence["source_sha256"][decoder.as_posix()] == reference_hash
    assert reference_hash != resource_hashes[decoder]


def check(root, tmp, native, attention_original, index_original, index_previous, mlp_original=None, mlp_previous=None,
          sampling_original=None, dflash_original=None, worker_original=None, runner_original=None, deepseek_original=None,
          decoder_layer_original=None, decoder_layer_checkout=None, eplb_original=None, eplb_checkout=None,
          hc_original=None, hc_checkout=None, cross_layer_original=None, cross_layer_previous=None, cross_layer_checkout=None,
          sampling_params_original=None, model_config_original=None, layer_utils_original=None, model_output_original=None,
          decode_perf_original=None, flops_original=None, prepare_sample_original=None, zos_original=None,
          hf_config_original=None, outputs_original=None, tensor_input_base_original=None, tensor_input_v4_original=None,
          matcher_original=None, processor_original=None, tokenizer_original=None):
    src = tmp / "source"
    src.mkdir()
    for folder in ("csrc", "deepinfer", "deep_cluster"):
        shutil.copytree(root / folder, src / folder, ignore=shutil.ignore_patterns("__pycache__", "*.so"))
    for name in ("setup.py", "pyproject.toml", "LICENSE", "README.md", "requirements.txt", "MANIFEST.in"):
        shutil.copyfile(root / name, src / name)
    dist = tmp / "dist"
    dist.mkdir()
    this = Path(__file__).resolve()
    python = [sys.executable, "-I", "-B"]
    run(*python, this, "build", src, "sdist", dist, cwd=tmp)
    extract = tmp / "unpacked"
    with tarfile.open(next(dist.glob("*.tar.gz"))) as archive:
        archive.extractall(extract, filter="data")
    unpacked, = extract.iterdir()
    for name in (*PROGRAMS, *HEADERS, "block_allocator.cpp", "block_allocator.hpp",
                 "prepare_sample.cpp", "prepare_sample.hpp", "zos.cpp", "zos.hpp", "outputs.hpp",
                 "input_metadata/prepare_tensor_input_base.cpp", "input_metadata/prepare_tensor_input_v4.cpp"):
        assert (unpacked / "csrc/engine" / name).read_bytes() == (root / "csrc/engine" / name).read_bytes()
    resource_hashes = {}
    for package_name, names in RESOURCE_PACKAGES.items():
        for name in names:
            path = Path(*package_name.split("."), name)
            source_bytes = (root / path).read_bytes()
            assert (unpacked / path).read_bytes() == source_bytes
            resource_hashes[path] = hashlib.sha256(source_bytes).hexdigest()
    model_hashes = {name: resource_hashes[ATTENTION_DIR / name] for name in MODEL_FILES}
    run(*python, this, "build", unpacked, "bdist_wheel", dist, cwd=tmp)
    wheel, = dist.glob("*.whl")
    with zipfile.ZipFile(wheel) as archive:
        assert {n for n in archive.namelist() if n.startswith("deepinfer/_dao/")} == {"deepinfer/_dao/" + n for n in PROGRAMS}
        for name in PROGRAMS:
            assert archive.read("deepinfer/_dao/" + name) == (root / "csrc/engine" / name).read_bytes()
        for path, expected in resource_hashes.items():
            assert hashlib.sha256(archive.read(path.as_posix())).hexdigest() == expected
    installed = tmp / "installed"
    run(*python, "-m", "pip", "--disable-pip-version-check", "install", "--no-deps", "--no-index", "--no-compile", "--target", installed, wheel, cwd=tmp)
    relocated = tmp / "relocated"
    installed.rename(relocated)
    # Compile the real public C++ transport with its build-time driver path; remove
    # that tree before testing the wheel so a source fallback cannot pass.
    source_cpp = tmp / "probe.cpp"
    source_cpp.write_text("""#include "_scheduler_transport.hpp"
#include "block_allocator.hpp"
int main() {
    using deepinfer::scheduler_dao::run;
    using deepinfer::sequence_dao::call;
    using V = std::vector<int64_t>;
    bool ok = run("is_empty", {0}) == V{1} && run("is_empty", {2}) == V{0}
        && run("has_clone_or_zero", {0,0,0}) == V{0} && run("has_clone_or_zero", {0,2,0}) == V{1}
        && run("has_unfinished_seqs", {3}) == V{1} && run("get_num_unfinished_seqs", {1,2,3,4}) == V{10};
    for (const std::string strategy : {"freelist", "buddy"}) {
        auto allocator = make_block_allocator(4, strategy);
        std::vector<int> blocks(3);
        allocator->allocate_batch(blocks.data(), 3);
        const std::vector<int> expected = strategy == "freelist" ? std::vector<int>{1, 2, 3} : std::vector<int>{2, 3, 1};
        if (blocks != expected) return 1;
        allocator->free_batch(blocks.data(), 3);
    }
    return ok && call("SequenceData.get_output_len", {8, 3}) == V{5}
        && call("KvCacheState.advance_optimistically", {4, 3}) == V{4, 7}
        && call("SequenceScheduleState.start_inflight_step", {2, 6}) == V{8, 6}
        ? 0 : 1;
}
""")
    binary = tmp / "probe"
    import torch
    torch_dir = Path(torch.__file__).resolve().parent
    engine = unpacked / "csrc/engine"
    abi = [] if sys.platform == "darwin" else [f"-D_GLIBCXX_USE_CXX11_ABI={int(torch.compiled_with_cxx11_abi())}"]
    run(*shlex.split(os.environ.get("CXX", "c++")), "-std=c++20", "-pthread", *abi, "-I", engine,
        "-I", torch_dir / "include", source_cpp, engine / "block_allocator.cpp", "-L", torch_dir / "lib",
        "-Wl,-rpath," + str(torch_dir / "lib"), "-lc10", "-o", binary, cwd=tmp)
    env = {name: value for name, value in os.environ.items() if name not in ENTRYPOINTS}
    source_programs = src / "csrc/engine"
    run(*python, this, "probe", src, binary, *(source_programs/name for name in ENTRYPOINTS.values()),
        cwd=tmp, env=env)
    src.rename(tmp / "retired-source")
    unpacked.rename(tmp / "retired-sdist")
    programs = relocated / "deepinfer/_dao"
    driver = programs / "_scheduler_driver.dao"
    sequence_driver = programs / "_sequence_driver.dao"
    mtp_host = programs / "_mtp_host.py"
    allocator_driver = programs / "_block_allocator_driver.dao"
    manager_driver = programs / "_block_manager_driver.dao"
    defaults = {key: programs / name for key, name in ENTRYPOINTS.items()}
    run(*python, this, "probe", relocated, binary, *defaults.values(), cwd=tmp, env=env)

    # Override each entry point independently while its peers use installed resources.
    custom = tmp / "custom-drivers"
    shutil.copytree(programs, custom)
    for name, filename in ENTRYPOINTS.items():
        override = custom / filename
        expected = {**defaults, name: override}
        run(*python, this, "probe", relocated, binary, *expected.values(), cwd=tmp,
            env={**env, name: str(override)})
    native_cases = []
    sequence_cases = []
    installed_runtime = {}
    if native:
        report = tmp / "installed-scheduler.json"
        run(*python, root / "scripts/check_scheduler.py", "--project", root, "--expect", "dao",
            "--expect-sequence", "dao", "--driver", driver, "--sequence-driver", sequence_driver,
            "--expect-mtp", "dao", "--mtp-host", mtp_host, "--expect-allocator", "dao",
            "--allocator-driver", allocator_driver, "--expect-manager", "dao", "--installed", relocated,
            "--native-source", tmp / "retired-sdist",
            "--report", report, cwd=tmp, env=env)
        evidence = json.loads(report.read_bytes())
        native_cases = sorted(evidence["cases"])
        sequence_cases = sorted(evidence["sequence_cases"])
        assert len(native_cases) == 6 and len(sequence_cases) == 24
        assert all(evidence["driver_starts"][component] > 0 for component in ("scheduler", "sequence", "mtp", "block_allocator", "block_manager"))
        assert evidence["process_output_driver_paths"] == [str(programs / "process_output.dao")]
        assert evidence["allocator_driver_paths"] == [str(allocator_driver)]
        assert evidence["manager_driver_paths"] == [str(manager_driver)]
        assert all(evidence["manager_starts_by_strategy"][strategy] > 0 for strategy in ("freelist", "buddy"))
        assert all(evidence["allocator_starts_by_strategy"][strategy] > 0 for strategy in ("freelist", "buddy"))
        assert evidence["mtp_host_starts"] > 0
        assert evidence["mtp_host_sha256"] == hashlib.sha256(mtp_host.read_bytes()).hexdigest()
        assert evidence["driver_sha256"] == {
            "process_output": hashlib.sha256((programs / "process_output.dao").read_bytes()).hexdigest(),
            "block_allocator": hashlib.sha256(allocator_driver.read_bytes()).hexdigest(),
            "block_manager": hashlib.sha256(manager_driver.read_bytes()).hexdigest(),
            "scheduler": hashlib.sha256(driver.read_bytes()).hexdigest(),
            "sequence": hashlib.sha256(sequence_driver.read_bytes()).hexdigest(),
            "mtp": hashlib.sha256((programs / "_mtp_driver.dao").read_bytes()).hexdigest(),
        }
        params_trace = evidence["sampling_params"]
        assert params_trace["driver_starts"] > 0
        assert params_trace["module_sha256"] == resource_hashes[Path("deepinfer/sampling_params.py")]
        assert params_trace["driver_sha256"] == resource_hashes[Path("deepinfer/_sampling_params_driver.dao")]
        installed_runtime = {key: evidence[key] for key in (
            "sampling_params", "prompt_trajectory", "process_output_driver_paths",
            "driver_starts", "driver_sha256", "mtp_host_starts", "mtp_host_sha256", "allocator_trajectory",
            "allocator_driver_paths", "allocator_starts_by_strategy",
            "manager_trajectory", "manager_driver_paths", "manager_starts_by_strategy",
        )}
    result = {
        "installed_native_cases": native_cases,
        "wheel_resources": {name: hashlib.sha256((programs / name).read_bytes()).hexdigest() for name in PROGRAMS},
        "installed_sequence_cases": sequence_cases,
        "sdist_headers": list(HEADERS),
        "installed_runtime": installed_runtime,
        "source_and_relocated_wheel_dispatches": [6, 6],
        "sequence_dispatches_per_probe": 3,
        "allocator_strategies_per_probe": ["freelist", "buddy"],
        "mtp_curve_per_probe": [[4, 1.25], [6, 2.5]],
        "explicit_overrides": list(ENTRYPOINTS),
        "explicit_override": True,
        "attention_files_sha256": {name: model_hashes[name] for name in ATTENTION_FILES},
        "index_attention_files_sha256": {name: model_hashes[name] for name in INDEX_FILES},
        "mlp_files_sha256": {name: model_hashes[name] for name in MLP_FILES},
        "target_sampling_files_sha256": {name: resource_hashes[LAYER_DIR / name] for name in SAMPLING_FILES},
        "dflash_files_sha256": {name: resource_hashes[DFLASH_DIR / name] for name in DFLASH_FILES},
        "worker_files_sha256": {name: resource_hashes[WORKER_DIR / name] for name in WORKER_FILES},
        "deepseek_files_sha256": {name: resource_hashes[DEEPSEEK_DIR / name] for name in DEEPSEEK_FILES},
        "decoder_layer_files_sha256": {name: resource_hashes[DEEPSEEK_DIR / name] for name in DECODER_FILES},
        "model_runner_files_sha256": {name: resource_hashes[WORKER_DIR / name] for name in RUNNER_FILES},
    }
    attention_dir = relocated / ATTENTION_DIR
    if any((attention_original, index_original, mlp_original, sampling_original,
            dflash_original, worker_original, runner_original, deepseek_original, decoder_layer_original, eplb_original, hc_original, cross_layer_original)):
        run(*python, this, "probe-attention", relocated, cwd=tmp, env=env)
    if attention_original:
        report = tmp / "installed-attention.json"
        run(*python, root / "scripts/check_attention.py", "--project", relocated, "--original", attention_original,
            "--implementation-dir", attention_dir, "--report", report, cwd=tmp, env=env)
        evidence = json.loads(report.read_bytes())
        execution = evidence["execution"]
        for field, name in (("implementation_path", "attn.py"), ("host_path", "_attn_runtime.py"),
                            ("driver_path", "_attn_driver.dao")):
            assert Path(execution[field]).resolve() == attention_dir / name, execution[field]
        assert execution["furnace_starts"] > 0 and execution["driver_sha256"] == model_hashes["_attn_driver.dao"]
        result["installed_attention"] = evidence
    if index_original:
        for name in ATTENTION_FILES:
            expected_root = root if name == "_attn_runtime.py" else index_previous
            assert (expected_root / ATTENTION_DIR / name).read_bytes() == (attention_dir / name).read_bytes()
        report = tmp / "installed-index-attention.json"
        run(*python, root / "scripts/check_index_attention.py", "--project", relocated, "--original", index_original,
            "--previous", index_previous, "--report", report, cwd=tmp, env=env)
        evidence = json.loads(report.read_bytes())
        execution = evidence["execution"]["attn=dao/index=dao"]
        paths = {
            "attention_path": "attn.py",
            "attention_host": "_attn_runtime.py",
            "attention_driver": "_attn_driver.dao",
            "index_path": "index_attn.py",
            "index_host": "_index_attn_runtime.py",
            "index_driver": "_index_attn_driver.dao",
        }
        for field, name in paths.items():
            actual = Path(execution[field]).resolve()
            assert actual == attention_dir / name, (field, actual)
            assert hashlib.sha256(actual.read_bytes()).hexdigest() == model_hashes[name]
        assert all(execution["driver_starts"][role] > 0 for role in ("attention", "index"))
        result["installed_index_attention"] = evidence
    if mlp_original:
        for name in (*ATTENTION_FILES, *INDEX_FILES):
            expected_root = root if name == "_attn_runtime.py" else mlp_previous
            assert (expected_root / ATTENTION_DIR / name).read_bytes() == (attention_dir / name).read_bytes()
        report = tmp / "installed-mlp.json"
        run(*python, root / "scripts/check_mlp.py", "--project", relocated, "--original", mlp_original,
            "--previous", mlp_previous, "--report", report, cwd=tmp, env=env)
        evidence = json.loads(report.read_bytes())
        execution = evidence["execution"]["attn=dao/index=dao/mlp=dao"]
        for role, component in (("attn", ATTENTION_FILES), ("index", INDEX_FILES), ("mlp", MLP_FILES)):
            module, host, driver, _ = component
            for field, name in (("module_paths", module), ("host_paths", host), ("driver_paths", driver)):
                actual = Path(execution[field][role]).resolve()
                assert actual == attention_dir / name, (role, field, actual)
                assert hashlib.sha256(actual.read_bytes()).hexdigest() == model_hashes[name]
            assert execution["driver_starts"][role] > 0
            assert execution["driver_sha256"][role] == model_hashes[driver]
        result["installed_mlp"] = evidence
    if sampling_original:
        report = tmp / "installed-target-sampling.json"
        run(*python, root / "scripts/check_target_sampling.py", "--project", relocated, "--original", sampling_original,
            "--native-source", tmp / "retired-sdist", "--report", report, cwd=tmp, env=env)
        evidence = json.loads(report.read_bytes())
        execution = evidence["execution"]["dao"]
        paths = {
            "module_path": LAYER_DIR / "target_sampling.py",
            "host_path": LAYER_DIR / "_target_sampling_runtime.py",
            "driver_path": LAYER_DIR / "_target_sampling_driver.dao",
            "mask_driver_path": Path("deepinfer/structure_output/mask.dao"),
            "shared_host_path": ATTENTION_DIR / "_attn_runtime.py",
            "graph_path": Path("deepinfer/worker/target_sampling_cuda_graph_runner.py"),
            "sequence_driver_path": Path("deepinfer/_dao/_sequence_driver.dao"),
        }
        assert Path(execution["caller_path"]).resolve() == sampling_original / LAYER_DIR / "sampler.py"
        for field, path in paths.items():
            assert Path(execution[field]).resolve() == relocated / path, (field, execution[field])
        expected_resources = {path.as_posix(): resource_hashes[path]
                              for path in [*(LAYER_DIR / n for n in SAMPLING_FILES), paths["shared_host_path"],
                                           *(paths["mask_driver_path"].parent / n for n in MASK_FILES)]}
        assert evidence["runtime_sha256"] == expected_resources
        for label, cell in evidence["execution"]["native_matrix"].items():
            sequence, sampler = label.split("/")
            for component, field in ((sequence, "sequence_driver"), (sampler, "driver")):
                expected_path = str(relocated / paths[field + "_path"]) if component.endswith("=dao") else None
                assert cell[field + "_path"] == expected_path, (label, field)
                assert (cell[field + "_starts"] > 0) == (expected_path is not None)
        assert execution["driver_starts"] > 0 and execution["sequence_driver_starts"] > 0
        result["installed_target_sampling"] = evidence
        report = tmp / "installed-sampler-utils.json"
        run(*python, root / "scripts/check_sampler_utils_callers.py", "--project", relocated,
            "--original", sampling_original, "--report", report, cwd=tmp, env=env)
        helpers = json.loads(report.read_bytes())
        assert helpers["verification_ok"]
        assert helpers["runtime_sha256"] == {name: resource_hashes[LAYER_DIR / name] for name in SAMPLER_UTILS_FILES}
        result["installed_sampler_utils"] = helpers
    if dflash_original:
        report = tmp / "installed-dflash.json"
        run(*python, root / "scripts/check_dflash.py", "--project", relocated, "--original", dflash_original,
            "--report", report, cwd=tmp, env=env)
        evidence = json.loads(report.read_bytes())
        execution = evidence["execution"]["dflash=dao/target=dao"]
        components = (("dflash", DFLASH_DIR, DFLASH_FILES), ("target", LAYER_DIR, SAMPLING_FILES),
                      ("attn", ATTENTION_DIR, ATTENTION_FILES), ("mlp", ATTENTION_DIR, MLP_FILES))
        for role, directory, names in components:
            for field, name in zip(("module_paths", "host_paths", "driver_paths"), names[:3], strict=True):
                path = Path(execution[field][role]).resolve()
                assert path == relocated / directory / name, (role, field, path)
                assert hashlib.sha256(path.read_bytes()).hexdigest() == resource_hashes[directory / name]
            assert Path(execution["shared_host_paths"][role]).resolve() == attention_dir / "_attn_runtime.py"
            assert execution["driver_starts"][role] > 0
        assert Path(execution["caller_path"]).resolve() == dflash_original / LAYER_DIR / "sampler.py"
        dflash_graph = Path("deepinfer/worker/dflash_cuda_graph_runner.py")
        assert Path(execution["graph_path"]).resolve() == relocated / dflash_graph
        expected_resources = {(directory / name).as_posix(): resource_hashes[directory / name]
                              for _, directory, names in components for name in names}
        assert evidence["runtime_sha256"] == expected_resources
        result["installed_dflash"] = evidence
        report = tmp / "installed-sampler-coordinator.json"
        run(*python, root / "scripts/check_sampler_callers.py", "--project", relocated,
            "--original", dflash_original, "--report", report, cwd=tmp, env=env)
        coordinator = json.loads(report.read_bytes())
        assert coordinator["verification_ok"]
        assert coordinator["runtime_sha256"] == {(LAYER_DIR / n).as_posix(): resource_hashes[LAYER_DIR / n] for n in SAMPLER_FILES}
        result["installed_sampler_coordinator"] = coordinator
    if worker_original:
        report = tmp / "installed-worker.json"
        run(*python, root / "scripts/check_worker.py", "--project", relocated, "--original", worker_original,
            "--native-source", tmp / "retired-sdist", "--report", report, cwd=tmp, env=env)
        evidence = json.loads(report.read_bytes())
        verify_worker_components(evidence, "worker=dao/sampling=dao", relocated, resource_hashes)
        verify_decoder_reference(evidence, worker_original, resource_hashes)
        assert Path(evidence["native"]["ring_source"]).resolve() == tmp / "retired-sdist"
        assert Path(evidence["native"]["zos_source"]).resolve() == worker_original
        assert evidence["verification_ok"]
        result["installed_worker"] = evidence
    if runner_original:
        report = tmp / "installed-model-runner.json"
        run(*python, root / "scripts/check_model_runner.py", "--project", relocated, "--original", runner_original,
            "--native-source", tmp / "retired-sdist", "--report", report, cwd=tmp, env=env)
        evidence = json.loads(report.read_bytes())
        verify_worker_components(evidence, "worker=dao/model_runner=dao/sampling=dao", relocated, resource_hashes,
                                 extra_components=(("model_runner", WORKER_DIR, RUNNER_FILES),))
        verify_decoder_reference(evidence, runner_original, resource_hashes)
        assert Path(evidence["native"]["native_source"]).resolve() == tmp / "retired-sdist"
        assert Path(evidence["native"]["original"]).resolve() == runner_original
        assert evidence["verification_ok"]
        result["installed_model_runner"] = evidence
    if deepseek_original:
        report = tmp / "installed-deepseek.json"
        run(*python, root / "scripts/check_deepseek.py", "--project", relocated, "--original", deepseek_original,
            "--native-source", tmp / "retired-sdist", "--report", report, cwd=tmp, env=env)
        evidence = json.loads(report.read_bytes())
        verify_worker_components(evidence, "execution=dao/deepseek=dao/sampling=dao", relocated, resource_hashes,
                                 extra_components=(("model_runner", WORKER_DIR, RUNNER_FILES),
                                                   ("deepseek", DEEPSEEK_DIR, DEEPSEEK_FILES),
                                                   ("attn", ATTENTION_DIR, ATTENTION_FILES),
                                                   ("index", ATTENTION_DIR, INDEX_FILES),
                                                   ("mlp", ATTENTION_DIR, MLP_FILES)))
        assert Path(evidence["native"]["native_source"]).resolve() == tmp / "retired-sdist"
        assert Path(evidence["native"]["original"]).resolve() == deepseek_original
        assert evidence["verification_ok"]
        result["installed_deepseek"] = evidence
    if decoder_layer_original:
        report = tmp / "installed-decoder-layer.json"
        run(*python, root / "scripts/check_decoder_layer.py", "--project", relocated, "--original", decoder_layer_original,
            "--native-source", tmp / "retired-sdist", "--report", report, cwd=tmp, env=env)
        evidence = json.loads(report.read_bytes())
        verify_worker_components(evidence, "full=dao", relocated, resource_hashes,
                                 extra_components=(("model_runner", WORKER_DIR, RUNNER_FILES),
                                                   ("deepseek", DEEPSEEK_DIR, DEEPSEEK_FILES),
                                                   ("decoder", DEEPSEEK_DIR, DECODER_FILES),
                                                   ("attn", ATTENTION_DIR, ATTENTION_FILES),
                                                   ("index", ATTENTION_DIR, INDEX_FILES),
                                                   ("mlp", ATTENTION_DIR, MLP_FILES)))
        assert Path(evidence["native"]["native_source"]).resolve() == tmp / "retired-sdist"
        assert Path(evidence["native"]["original"]).resolve() == decoder_layer_original
        assert evidence["verification_ok"]
        if decoder_layer_checkout:
            compare_decoder_checkout(json.loads(decoder_layer_checkout.read_bytes()), evidence, root, relocated)
            result["decoder_layer_checkout_equals_wheel"] = True
        result["installed_decoder_layer"] = evidence
    if hc_original:
        for name, script, args in (
            ("hc", "check_hc.py", []),
            ("hc-callers", "check_decoder_layer.py", ["--hc-only"]),
        ):
            report = tmp / f"installed-{name}.json"
            run(*python, root / "scripts" / script, *args, "--project", relocated,
                "--original", hc_original, "--report", report, cwd=tmp, env=env, timeout=600)
            evidence = json.loads(report.read_bytes())
            assert evidence == json.loads((hc_checkout / f"{name}.json").read_bytes()), name
            result[f"installed_{name.replace('-', '_')}"] = evidence
        result["hc_checkout_equals_wheel"] = True
    if cross_layer_original:
        for label, script, flags, extra in (
            ("cross-layer", "check_cross_layer.py", [], []),
            ("cross-layer-optimized", "check_cross_layer.py", ["-O"], []),
            ("cross-layer-lattice", "check_cross_layer.py", [], ["--lattice"]),
            ("cross-layer-callers", "check_cross_layer_callers.py", [], ["--previous", cross_layer_previous]),
        ):
            report = tmp / f"installed-{label}.json"
            run(*python, *flags, root / "scripts" / script, "--project", relocated,
                "--original", cross_layer_original, *extra, "--report", report, cwd=tmp, env=env, timeout=600)
            evidence = json.loads(report.read_bytes())
            if evidence != json.loads((cross_layer_checkout / f"{label}.json").read_bytes()):
                raise ValueError(f"Installed cross-layer report differs from checkout: {label}")
            result["installed_" + label.replace("-", "_")] = evidence
        result["cross_layer_checkout_equals_wheel"] = True
    if eplb_original:
        manager = tmp / "installed-eplb-manager.json"
        run(*python, root / "scripts/check_eplb_manager.py", "--project", relocated, "--original", eplb_original,
            "--report", manager, cwd=tmp, env=env, timeout=300)
        evidence = json.loads(manager.read_bytes())
        assert Path(evidence["project"]) == relocated
        expected = json.loads((eplb_checkout / "manager.json").read_bytes())
        assert Path(expected["project"]) == root
        assert evidence == {**expected, "project": str(relocated)}
        policy = tmp / "installed-eplb-policy.json"
        run(*python, root / "scripts/compare_eplb_policy.py", "--tree", relocated, "--tests", eplb_original,
            "--output", policy, "--expect", eplb_checkout / "policy.json", cwd=tmp, env=env, timeout=600)
        result["eplb_policy_sha256"] = hashlib.sha256(policy.read_bytes()).hexdigest()
        assert result["eplb_policy_sha256"] == hashlib.sha256((eplb_checkout / "policy.json").read_bytes()).hexdigest()
        schedule = tmp / "installed-eplb-schedule.json"
        run(*python, root / "scripts/compare_eplb_schedule.py", "--tree", relocated,
            "--output", schedule, "--expect", eplb_checkout / "schedule.json", cwd=tmp, env=env, timeout=600)
        result["eplb_schedule_sha256"] = hashlib.sha256(schedule.read_bytes()).hexdigest()
        assert result["eplb_schedule_sha256"] == hashlib.sha256((eplb_checkout / "schedule.json").read_bytes()).hexdigest()
        result["installed_eplb_manager"] = evidence
        result["eplb_checkout_equals_wheel"] = True
    native_products = {
        "prepare_sample": ("prepare_sample", "prepare_sample.cpp"),
        "zos": ("zos", "zos.cpp"),
        "request_outputs": ("outputs", "outputs.hpp"),
        "tensor_input_base": ("input_metadata/prepare_tensor_input_base", "input_metadata/prepare_tensor_input_base.cpp"),
        "tensor_input_v4": ("input_metadata/prepare_tensor_input_v4", "input_metadata/prepare_tensor_input_v4.cpp"),
    }
    for reference, suites in (
        (flops_original, ("flops_estimator", "flops_callers")),
        (prepare_sample_original, ("prepare_sample",)),
        (zos_original, ("zos",)),
        (outputs_original, ("request_outputs",)),
        (tensor_input_base_original, ("tensor_input_base",)),
        (tensor_input_v4_original, ("tensor_input_v4",)),
    ):
        if reference is None:
            continue
        for suite in suites:
            report = tmp / f"installed-{suite}.json"
            run(*python, root / f"scripts/check_{suite}.py", "--project", relocated,
                "--native-source", tmp / "retired-sdist", "--original", reference,
                "--furnace", env["DEEPINFER_DAO_FURNACE"], "--report", report, cwd=tmp, env=env)
            evidence = json.loads(report.read_bytes())
            assert evidence["verification_ok"] and Path(evidence["project_root"]).resolve() == relocated
            if suite in native_products:
                program, bridge_name = native_products[suite]
                program = Path(program)
                driver_path = program.with_name(f"_{program.name}_driver.dao")
                assert Path(evidence["native_source"]).resolve() == tmp / "retired-sdist"
                assert Path(evidence["driver_path"]).resolve() == programs / driver_path
                products = evidence["product_sha256"]
                resource_paths = [program.with_suffix(".dao"), driver_path]
                if suite == "tensor_input_v4":
                    resource_paths.extend(program.with_name(f"_{program.name}_{leaf}.dao") for leaf in ("prompt", "yoco"))
                for resource in resource_paths:
                    assert products[resource.name] == result["wheel_resources"][resource.as_posix()], resource
                bridge = root / "csrc/engine" / bridge_name
                assert products[bridge.name] == hashlib.sha256(bridge.read_bytes()).hexdigest()
            result[f"installed_{suite}"] = evidence
    if sampling_params_original:
        report = tmp / "installed-sampling-params.json"
        run(*python, root / "scripts/check_sampling_params_callers.py", "--project", relocated,
            "--original", sampling_params_original, "--report", report, cwd=tmp, env=env)
        params = json.loads(report.read_bytes())
        assert params["verification_ok"]
        result["installed_sampling_params"] = params
    component_checks = (
        ("multimodal_processor", "check_multimodal_processor.py", processor_original, Path("deepinfer/ve"), MM_FILES),
        ("deepseek_vl", "check_deepseek_vl.py", processor_original, Path("deepinfer/model_executor/models"), VL_MODEL_FILES),
        ("vision_encoder", "check_vision_encoder.py", processor_original,
         Path("deepinfer/model_executor/models/vision_encoder"), VISION_ENCODER_FILES),
        ("vl_inputs", "check_vl_inputs.py", processor_original, Path("deepinfer/ve"), VL_INPUT_FILES),
        ("image_processor", "check_image_processor.py", processor_original, Path("deepinfer/ve/processor"), IMAGE_PROCESSOR_FILES),
        ("processor", "check_processor.py", processor_original, Path("deepinfer/hugging_face"), PROCESSOR_FILES),
        ("tokenizer", "check_tokenizer.py", tokenizer_original, Path("deepinfer/hugging_face"), TOKENIZER_FILES),
        ("matcher", "check_matcher.py", matcher_original, Path("deepinfer/structure_output"), MATCHER_FILES),
        ("hf_config", "check_hf_config.py", hf_config_original, Path("deepinfer/hugging_face"), HF_CONFIG_FILES),
        ("model_config", "check_model_config_loader.py", model_config_original, Path("deepinfer"), MODEL_CONFIG_FILES),
        ("model_metadata", "check_model_metadata.py", layer_utils_original, Path("deepinfer/model_executor"), MODEL_METADATA_FILES),
        ("layer_utils", "check_layer_utils.py", layer_utils_original, Path("deepinfer/model_executor"), LAYER_UTILS_FILES),
        ("model_output", "check_model_output.py", model_output_original, Path("deepinfer/model_executor"), MODEL_OUTPUT_FILES),
        ("decode_perf_cache", "check_decode_perf_cache.py", decode_perf_original, WORKER_DIR, DECODE_PERF_FILES),
        ("decode_perf_callers", "check_decode_perf_callers.py", decode_perf_original, WORKER_DIR, DECODE_PERF_FILES),
    )
    for component, script, original, directory, filenames in component_checks:
        if original is None:
            continue
        reports = {}
        modes = (("normal", ()),) if component == "decode_perf_callers" else (("normal", ()), ("optimized", ("-O",)))
        for mode, flags in modes:
            report = tmp / f"installed-{component}-{mode}.json"
            run(*python, *flags, root / "scripts" / script, "--project", relocated,
                "--original", original, "--furnace", env["DEEPINFER_DAO_FURNACE"],
                "--report", report, cwd=tmp, env=env)
            config = json.loads(report.read_bytes())
            assert config["verification_ok"] and config["direct_project_import"]
            assert Path(config["project_root"]).resolve() == relocated
            hashes = config["product_sha256"]
            assert all((directory / name).as_posix() in hashes for name in filenames)
            assert all(resource_hashes[Path(name)] == digest for name, digest in hashes.items())
            reports[mode] = config
        result[f"installed_{component}"] = reports
        result[f"{component}_files_sha256"] = {name: resource_hashes[directory / name] for name in filenames}
    return result


if __name__ == "__main__":
    if sys.argv[1:2] == ["build"]:
        build(Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]))
    elif sys.argv[1:2] == ["probe-attention"]:
        probe_attention_install(Path(sys.argv[2]).resolve())
    elif sys.argv[1:2] == ["probe"]:
        probe(Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve(), [Path(arg).resolve() for arg in sys.argv[4:]])
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
        parser.add_argument("--native", action="store_true", help="also run the CPU pybind regressions using the relocated scheduler, sequence, MTP, allocator and block manager components")
        parser.add_argument("--attention-original", type=Path, help="also run the attention regression from the relocated wheel against this original DeepInfer tree")
        parser.add_argument("--index-original", type=Path, help="original DeepInfer tree for the installed sparse indexer regression")
        parser.add_argument("--index-previous", type=Path, help="previous DeepInfer delivery with Dao attention and the original indexer")
        parser.add_argument("--mlp-original", type=Path, help="original DeepInfer tree for the installed expert-layer regression")
        parser.add_argument("--mlp-previous", type=Path, help="previous delivery with Dao attention and indexer and the original expert layer")
        parser.add_argument("--flops-original", type=Path, help="compare original FLOP estimates and native sampler accounting with the relocated wheel")
        parser.add_argument("--zos-original", type=Path, help="compare native ZOS remapping, decode inputs and sampling updates from the relocated wheel")
        parser.add_argument("--outputs-original", type=Path, help="compare native request outputs and the engine caller from the relocated wheel")
        parser.add_argument("--tensor-input-base-original", type=Path, help="compare native tensor input metadata and V4 callers from the relocated wheel")
        parser.add_argument("--processor-original", type=Path, help="check the installed HF factory and CPU image processor against the baseline")
        parser.add_argument("--tokenizer-original", type=Path, help="compare the installed tokenizer policy with the original HF loader")
        parser.add_argument("--matcher-original", type=Path, help="compare structured output matchers in the relocated wheel")
        parser.add_argument("--tensor-input-v4-original", type=Path, help="compare native V4 input metadata from the relocated wheel")
        parser.add_argument("--prepare-sample-original", type=Path, help="exercise the native sampling inputs and their callers with relocated programs")
        parser.add_argument("--sampling-params-original", type=Path, help="compare request parameters through admission and CPU scheduling from the relocated wheel")
        parser.add_argument("--hf-config-original", type=Path, help="compare Hugging Face checkpoint parsing and its callers from the relocated wheel")
        parser.add_argument("--model-config-original", type=Path, help="compare checkpoint configuration and candidate capacity from the relocated wheel")
        parser.add_argument("--layer-utils-original", type=Path, help="compare lazy attention-layer iteration and its callers from the relocated wheel")
        parser.add_argument("--model-output-original", type=Path, help="compare model output views and copies from the relocated wheel")
        parser.add_argument("--decode-perf-original", type=Path, help="compare decode profile cache operations and their two-rank caller from the relocated wheel")
        parser.add_argument("--sampling-original", type=Path, help="run target sampling from the relocated wheel against the original DeepInfer tree")
        parser.add_argument("--dflash-original", type=Path, help="run the relocated DFlash draft model against the original DeepInfer tree")
        parser.add_argument("--worker-original", type=Path, help="run the relocated Worker against the original DeepInfer tree")
        parser.add_argument("--deepseek-original", type=Path, help="run the relocated DeepSeek model against the original DeepInfer tree")
        parser.add_argument("--decoder-layer-original", type=Path, help="run the relocated DeepSeek and DFlash decoder layers against the original DeepInfer tree")
        parser.add_argument("--decoder-layer-checkout", type=Path, help="also compare all decoder observations and driver calls with this checkout report")
        parser.add_argument("--hc-original", type=Path, help="original DeepInfer tree for residual mixing and its callers")
        parser.add_argument("--hc-checkout", type=Path, help="directory containing hc.json and hc-callers.json from the checkout")
        parser.add_argument("--cross-layer-original", type=Path, help="original DeepInfer tree for the topology regression")
        parser.add_argument("--cross-layer-previous", type=Path, help="previous DeepInfer tree for the topology consumers")
        parser.add_argument("--cross-layer-checkout", type=Path, help="directory containing the checkout topology reports")
        parser.add_argument("--eplb-original", type=Path, help="original DeepInfer tree for the two-rank EPLB manager and policy regressions")
        parser.add_argument("--eplb-checkout", type=Path, help="directory with manager.json, policy.json and schedule.json from the same checkout")
        parser.add_argument("--runner-original", type=Path, help="run the relocated ModelRunner against the original DeepInfer tree")
        parser.add_argument("--report", type=Path, help="write the packaging observations to a JSON file")
        args = parser.parse_args()
        if bool(args.index_original) != bool(args.index_previous):
            parser.error("supply --index-original and --index-previous together")
        if bool(args.mlp_original) != bool(args.mlp_previous):
            parser.error("supply --mlp-original and --mlp-previous together")
        if bool(args.hc_original) != bool(args.hc_checkout):
            parser.error("supply --hc-original and --hc-checkout together")
        cross_layer = (args.cross_layer_original, args.cross_layer_previous, args.cross_layer_checkout)
        if any(cross_layer) and not all(cross_layer):
            parser.error("supply --cross-layer-original, --cross-layer-previous and --cross-layer-checkout together")
        if bool(args.eplb_original) != bool(args.eplb_checkout):
            parser.error("supply --eplb-original and --eplb-checkout together")
        if args.decoder_layer_checkout and not args.decoder_layer_original:
            parser.error("--decoder-layer-checkout requires --decoder-layer-original")
        with tempfile.TemporaryDirectory(prefix="deepinfer-scheduler-wheel-", dir=os.environ.get("RUNNER_TEMP", "/tmp")) as path:
            result = check(args.root.resolve(), Path(path).resolve(), args.native,
                           args.attention_original.resolve() if args.attention_original else None,
                           args.index_original.resolve() if args.index_original else None,
                           args.index_previous.resolve() if args.index_previous else None,
                           args.mlp_original.resolve() if args.mlp_original else None,
                           args.mlp_previous.resolve() if args.mlp_previous else None,
                           args.sampling_original.resolve() if args.sampling_original else None,
                           args.dflash_original.resolve() if args.dflash_original else None,
                           args.worker_original.resolve() if args.worker_original else None,
                           args.runner_original.resolve() if args.runner_original else None,
                           args.deepseek_original.resolve() if args.deepseek_original else None,
                           args.decoder_layer_original.resolve() if args.decoder_layer_original else None,
                           args.decoder_layer_checkout,
                           args.eplb_original.resolve() if args.eplb_original else None,
                           args.eplb_checkout.resolve() if args.eplb_checkout else None,
                           args.hc_original.resolve() if args.hc_original else None,
                           args.hc_checkout.resolve() if args.hc_checkout else None,
                           *(path.resolve() if path else None for path in cross_layer),
                           sampling_params_original=args.sampling_params_original.resolve() if args.sampling_params_original else None,
                           model_config_original=args.model_config_original.resolve() if args.model_config_original else None,
                           layer_utils_original=args.layer_utils_original.resolve() if args.layer_utils_original else None,
                           model_output_original=args.model_output_original.resolve() if args.model_output_original else None,
                           decode_perf_original=args.decode_perf_original.resolve() if args.decode_perf_original else None,
                           flops_original=args.flops_original.resolve() if args.flops_original else None,
                           prepare_sample_original=args.prepare_sample_original.resolve() if args.prepare_sample_original else None,
                           zos_original=args.zos_original.resolve() if args.zos_original else None,
                           outputs_original=args.outputs_original.resolve() if args.outputs_original else None,
                           tensor_input_base_original=args.tensor_input_base_original.resolve() if args.tensor_input_base_original else None,
                           processor_original=args.processor_original.resolve() if args.processor_original else None,
                           tokenizer_original=args.tokenizer_original.resolve() if args.tokenizer_original else None,
                           matcher_original=args.matcher_original.resolve() if args.matcher_original else None,
                           tensor_input_v4_original=args.tensor_input_v4_original.resolve() if args.tensor_input_v4_original else None,
                           hf_config_original=args.hf_config_original.resolve() if args.hf_config_original else None)
        if args.report:
            args.report.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result))
