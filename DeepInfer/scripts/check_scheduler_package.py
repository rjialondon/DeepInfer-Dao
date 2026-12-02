"""Build, install and relocate the Python portion of the release, then call its scheduler and sequence programs."""
import argparse
import hashlib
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

PROGRAMS = ("_scheduler_driver.dao", "_scheduler_native.dao", "scheduler.dao", "_sequence_driver.dao", "sequence.dao")
HEADERS = ("scheduler.hpp", "sequence.hpp", "_scheduler_transport.hpp", "_sequence_transport.hpp")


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


def probe(installed, scheduler_driver, sequence_driver, binary):
    # The original package uses Linux CPU affinity at import. Supply only this OS
    # call on macOS; Linux CI imports the installed package without an adapter.
    if sys.platform == "darwin" and not hasattr(os, "sched_getaffinity"):
        os.sched_getaffinity = lambda pid: {0}
    sys.path.insert(0, str(installed))
    from deepinfer import __file__ as package_file

    assert Path(package_file).resolve() == installed / "deepinfer/__init__.py"
    assert Path(os.environ["DEEPINFER_DAO_SCHEDULER_DRIVER"]).resolve() == scheduler_driver
    assert Path(os.environ["DEEPINFER_DAO_SEQUENCE_DRIVER"]).resolve() == sequence_driver
    assert "torch" not in sys.modules
    run(binary, cwd=Path.cwd())


def check(root, tmp, native):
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
    run(*python, this, "build", unpacked, "bdist_wheel", dist, cwd=tmp)
    wheel, = dist.glob("*.whl")
    with zipfile.ZipFile(wheel) as archive:
        assert {n for n in archive.namelist() if n.startswith("deepinfer/_dao/")} == {"deepinfer/_dao/" + n for n in PROGRAMS}
        for name in PROGRAMS:
            assert archive.read("deepinfer/_dao/" + name) == (root / "csrc/engine" / name).read_bytes()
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
    env = dict(os.environ)
    env.pop("DEEPINFER_DAO_SCHEDULER_DRIVER", None)
    env.pop("DEEPINFER_DAO_SEQUENCE_DRIVER", None)
    source_programs = src / "csrc/engine"
    run(*python, this, "probe", src, source_programs / "_scheduler_driver.dao",
        source_programs / "_sequence_driver.dao", binary, cwd=tmp, env=env)
    src.rename(tmp / "retired-source")
    unpacked.rename(tmp / "retired-sdist")
    programs = relocated / "deepinfer/_dao"
    driver = programs / "_scheduler_driver.dao"
    sequence_driver = programs / "_sequence_driver.dao"
    run(*python, this, "probe", relocated, driver, sequence_driver, binary, cwd=tmp, env=env)

    # Override one driver at a time while its peer continues using installed resources.
    custom = tmp / "custom-drivers"
    shutil.copytree(programs, custom)
    run(*python, this, "probe", relocated, custom / driver.name, sequence_driver, binary, cwd=tmp,
        env={**env, "DEEPINFER_DAO_SCHEDULER_DRIVER": str(custom / driver.name)})
    run(*python, this, "probe", relocated, driver, custom / sequence_driver.name, binary, cwd=tmp,
        env={**env, "DEEPINFER_DAO_SEQUENCE_DRIVER": str(custom / sequence_driver.name)})
    native_cases = []
    sequence_cases = []
    if native:
        report = tmp / "installed-scheduler.json"
        run(*python, root / "scripts/check_scheduler.py", "--project", root, "--expect", "dao",
            "--expect-sequence", "dao", "--driver", driver, "--sequence-driver", sequence_driver,
            "--report", report, cwd=tmp, env=env)
        evidence = json.loads(report.read_bytes())
        native_cases = sorted(evidence["cases"])
        sequence_cases = sorted(evidence["sequence_cases"])
        assert len(native_cases) == 6 and len(sequence_cases) == 24
        assert all(evidence["driver_starts"][component] > 0 for component in ("scheduler", "sequence"))
        assert evidence["driver_sha256"] == {
            "scheduler": hashlib.sha256(driver.read_bytes()).hexdigest(),
            "sequence": hashlib.sha256(sequence_driver.read_bytes()).hexdigest(),
        }
    print(json.dumps({"installed_native_cases": native_cases, "wheel_resources": {name: hashlib.sha256((driver.parent / name).read_bytes()).hexdigest() for name in PROGRAMS},
                      "installed_sequence_cases": sequence_cases, "sdist_headers": list(HEADERS),
                      "source_and_relocated_wheel_dispatches": [6, 6], "sequence_dispatches_per_probe": 3,
                      "explicit_override": True}))


if __name__ == "__main__":
    if sys.argv[1:2] == ["build"]:
        build(Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]))
    elif sys.argv[1:2] == ["probe"]:
        probe(*(Path(arg).resolve() for arg in sys.argv[2:]))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
        parser.add_argument("--native", action="store_true", help="also run the CPU pybind regressions using both relocated drivers")
        args = parser.parse_args()
        with tempfile.TemporaryDirectory(prefix="deepinfer-scheduler-wheel-", dir=os.environ.get("RUNNER_TEMP", "/tmp")) as path:
            check(args.root.resolve(), Path(path).resolve(), args.native)
