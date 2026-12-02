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
    "DEEPINFER_DAO_SCHEDULER_DRIVER": "_scheduler_driver.dao",
    "DEEPINFER_DAO_SEQUENCE_DRIVER": "_sequence_driver.dao",
    "DEEPINFER_DAO_MTP_HOST": "_mtp_host.py",
}
PROGRAMS = (*ENTRYPOINTS.values(), "_scheduler_native.dao", "scheduler.dao", "sequence.dao", "_mtp_driver.dao", "mtp_varlen.dao")
ATTENTION_PACKAGE = "deepinfer.model_executor.models.v4_modules"
ATTENTION_DIR = Path(*ATTENTION_PACKAGE.split("."))
ATTENTION_FILES = ("attn.py", "_attn_runtime.py", "_attn_driver.dao", "attn.dao")
INDEX_FILES = ("index_attn.py", "_index_attn_runtime.py", "_index_attn_driver.dao", "index_attn.dao")
MLP_FILES = ("mlp.py", "_mlp_runtime.py", "_mlp_driver.dao", "mlp.dao")
MODEL_FILES = (*ATTENTION_FILES, *INDEX_FILES, *MLP_FILES)
HEADERS = ("scheduler.hpp", "sequence.hpp", "mtp_varlen.hpp", "_scheduler_transport.hpp", "_sequence_transport.hpp")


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
    directory = installed / ATTENTION_DIR
    for module in (Path(name).stem for name in MODEL_FILES if name.endswith(".py")):
        spec = importlib.util.find_spec(f"{ATTENTION_PACKAGE}.{module}")
        assert spec is not None and Path(spec.origin).resolve() == directory / f"{module}.py"
    package = files(ATTENTION_PACKAGE)
    for filename in MODEL_FILES:
        resource = Path(package.joinpath(filename))
        assert resource.is_file() and resource.resolve() == directory / filename


def check(root, tmp, native, attention_original, index_original, index_previous, mlp_original=None, mlp_previous=None):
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
    for name in (*PROGRAMS, *HEADERS):
        assert (unpacked / "csrc/engine" / name).read_bytes() == (root / "csrc/engine" / name).read_bytes()
    model_hashes = {}
    for name in MODEL_FILES:
        source_bytes = (root / ATTENTION_DIR / name).read_bytes()
        assert (unpacked / ATTENTION_DIR / name).read_bytes() == source_bytes
        model_hashes[name] = hashlib.sha256(source_bytes).hexdigest()
    run(*python, this, "build", unpacked, "bdist_wheel", dist, cwd=tmp)
    wheel, = dist.glob("*.whl")
    with zipfile.ZipFile(wheel) as archive:
        assert {n for n in archive.namelist() if n.startswith("deepinfer/_dao/")} == {"deepinfer/_dao/" + n for n in PROGRAMS}
        for name in PROGRAMS:
            assert archive.read("deepinfer/_dao/" + name) == (root / "csrc/engine" / name).read_bytes()
        for name, expected in model_hashes.items():
            assert hashlib.sha256(archive.read((ATTENTION_DIR / name).as_posix())).hexdigest() == expected
    installed = tmp / "installed"
    run(*python, "-m", "pip", "--disable-pip-version-check", "install", "--no-deps", "--no-index", "--no-compile", "--target", installed, wheel, cwd=tmp)
    relocated = tmp / "relocated"
    installed.rename(relocated)
    # Compile the real public C++ transport with its build-time driver path; remove
    # that tree before testing the wheel so a source fallback cannot pass.
    source_cpp = tmp / "probe.cpp"
    source_cpp.write_text("""#include "_scheduler_transport.hpp"
int main() {
    using deepinfer::scheduler_dao::run;
    using deepinfer::sequence_dao::call;
    using V = std::vector<int64_t>;
    bool ok = run("is_empty", {0}) == V{1} && run("is_empty", {2}) == V{0}
        && run("has_clone_or_zero", {0,0,0}) == V{0} && run("has_clone_or_zero", {0,2,0}) == V{1}
        && run("has_unfinished_seqs", {3}) == V{1} && run("get_num_unfinished_seqs", {1,2,3,4}) == V{10};
    return ok && call("SequenceData.get_output_len", {8, 3}) == V{5}
        && call("KvCacheState.advance_optimistically", {4, 3}) == V{4, 7}
        && call("SequenceScheduleState.start_inflight_step", {2, 6}) == V{8, 6}
        ? 0 : 1;
}
""")
    binary = tmp / "probe"
    run(*shlex.split(os.environ.get("CXX", "c++")), "-std=c++20", "-pthread", "-I", unpacked / "csrc/engine", source_cpp, "-o", binary, cwd=tmp)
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
            "--expect-mtp", "dao", "--mtp-host", mtp_host, "--report", report, cwd=tmp, env=env)
        evidence = json.loads(report.read_bytes())
        native_cases = sorted(evidence["cases"])
        sequence_cases = sorted(evidence["sequence_cases"])
        assert len(native_cases) == 6 and len(sequence_cases) == 24
        assert all(evidence["driver_starts"][component] > 0 for component in ("scheduler", "sequence", "mtp"))
        assert evidence["mtp_host_starts"] > 0
        assert evidence["mtp_host_sha256"] == hashlib.sha256(mtp_host.read_bytes()).hexdigest()
        assert evidence["driver_sha256"] == {
            "scheduler": hashlib.sha256(driver.read_bytes()).hexdigest(),
            "sequence": hashlib.sha256(sequence_driver.read_bytes()).hexdigest(),
            "mtp": hashlib.sha256((programs / "_mtp_driver.dao").read_bytes()).hexdigest(),
        }
        installed_runtime = {key: evidence[key] for key in (
            "driver_starts", "driver_sha256", "mtp_host_starts", "mtp_host_sha256",
        )}
    result = {
        "installed_native_cases": native_cases,
        "wheel_resources": {name: hashlib.sha256((programs / name).read_bytes()).hexdigest() for name in PROGRAMS},
        "installed_sequence_cases": sequence_cases,
        "sdist_headers": list(HEADERS),
        "installed_runtime": installed_runtime,
        "source_and_relocated_wheel_dispatches": [6, 6],
        "sequence_dispatches_per_probe": 3,
        "mtp_curve_per_probe": [[4, 1.25], [6, 2.5]],
        "explicit_overrides": list(ENTRYPOINTS),
        "explicit_override": True,
        "attention_files_sha256": {name: model_hashes[name] for name in ATTENTION_FILES},
        "index_attention_files_sha256": {name: model_hashes[name] for name in INDEX_FILES},
        "mlp_files_sha256": {name: model_hashes[name] for name in MLP_FILES},
    }
    attention_dir = relocated / ATTENTION_DIR
    if attention_original or index_original or mlp_original:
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
            assert (index_previous / ATTENTION_DIR / name).read_bytes() == (attention_dir / name).read_bytes()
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
            assert (mlp_previous / ATTENTION_DIR / name).read_bytes() == (attention_dir / name).read_bytes()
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
        parser.add_argument("--native", action="store_true", help="also run the CPU pybind regressions using all three relocated components")
        parser.add_argument("--attention-original", type=Path, help="also run the attention regression from the relocated wheel against this original DeepInfer tree")
        parser.add_argument("--index-original", type=Path, help="original DeepInfer tree for the installed sparse indexer regression")
        parser.add_argument("--index-previous", type=Path, help="previous DeepInfer delivery with Dao attention and the original indexer")
        parser.add_argument("--mlp-original", type=Path, help="original DeepInfer tree for the installed expert-layer regression")
        parser.add_argument("--mlp-previous", type=Path, help="previous delivery with Dao attention and indexer and the original expert layer")
        parser.add_argument("--report", type=Path, help="write the packaging observations to a JSON file")
        args = parser.parse_args()
        if bool(args.index_original) != bool(args.index_previous):
            parser.error("supply --index-original and --index-previous together")
        if bool(args.mlp_original) != bool(args.mlp_previous):
            parser.error("supply --mlp-original and --mlp-previous together")
        with tempfile.TemporaryDirectory(prefix="deepinfer-scheduler-wheel-", dir=os.environ.get("RUNNER_TEMP", "/tmp")) as path:
            result = check(args.root.resolve(), Path(path).resolve(), args.native,
                           args.attention_original.resolve() if args.attention_original else None,
                           args.index_original.resolve() if args.index_original else None,
                           args.index_previous.resolve() if args.index_previous else None,
                           args.mlp_original.resolve() if args.mlp_original else None,
                           args.mlp_previous.resolve() if args.mlp_previous else None)
        if args.report:
            args.report.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result))
