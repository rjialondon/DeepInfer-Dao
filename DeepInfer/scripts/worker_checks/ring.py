"""Compile the supplied POSIX byte ring and open its production single-host MessageQueue."""
from contextlib import ExitStack
import errno
import importlib.util
import os
from pathlib import Path
import shlex
import subprocess
import sys
import sysconfig
from types import SimpleNamespace
from unittest.mock import patch
import uuid

import torch


FILES = ("csrc/shm_broadcast.cpp", "csrc/shm_broadcast.hpp")


def compile_cpp(project, folder):
    sources, work = Path(project).resolve(), Path(folder).resolve()
    work.mkdir(parents=True, exist_ok=True)
    binding = work / "binding.cpp"
    binding.write_text('#include "shm_broadcast.hpp"\n'
                       'PYBIND11_MODULE(_worker_shm, m) { deepinfer::shm_broadcast::pymodule_init(m); }\n')
    library = work / ("_worker_shm" + sysconfig.get_config_var("EXT_SUFFIX"))
    platform_flags = ["-undefined", "dynamic_lookup"] if sys.platform == "darwin" else ["-lrt"]
    subprocess.run([*shlex.split(os.environ.get("CXX", "c++")), "-std=c++17", "-O2", "-shared", "-fPIC",
                    "-I" + sysconfig.get_path("include"), "-I" + str(Path(torch.__file__).parent / "include"),
                    "-I" + str(sources / "csrc"), str(binding), str(sources / FILES[0]), *platform_flags,
                    "-o", str(library)], cwd=work, check=True, timeout=120)
    return library


def create_queue(queue_type, rank, library):
    dist = torch.distributed
    spec = importlib.util.spec_from_file_location("_worker_shm", library)
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    report = [None]
    if rank == 0:
        # The production writer opens before broadcasting; avoid leaving a reader waiting if this OS
        # rejects the default name. Record the actual open result before applying a short fixture ID.
        name = f"/deepinfer_bcst_{os.getpid()}_{uuid.uuid4().hex}"
        try:
            writer = native.ShmBroadcast(name, 0, 2, 64)
        except RuntimeError as exc:
            if sys.platform != "darwin" or os.strerror(errno.ENAMETOOLONG) not in str(exc):
                raise
            report[0] = "ENAMETOOLONG"
        else:
            writer.unlink_name()
            report[0] = "opened"
    dist.broadcast_object_list(report, src=0)
    with ExitStack() as patches:
        patches.enter_context(patch.dict(sys.modules, {"deepinfer._C.shm_broadcast": native}))
        if report[0] == "ENAMETOOLONG":
            namespace = queue_type.create_from_process_group.__globals__
            patches.enter_context(patch.dict(namespace, {"uuid": SimpleNamespace(
                uuid4=lambda: SimpleNamespace(hex=uuid.uuid4().hex[:7]))}))
        queue = queue_type.create_from_process_group(dist.group.WORLD, 64)
    assert queue._ring is not None and queue._remote_group is None and queue._is_writer == (rank == 0)
    return queue, report[0]
