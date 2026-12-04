"""Compare the original native FLOPs API and Dao with the upstream per-query NumPy calculation."""
import argparse
import ast
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import shlex
import subprocess
import sys
import sysconfig
import tempfile
from types import SimpleNamespace

HEADER = "csrc/engine/flops_estimator.hpp"
BINDINGS = "csrc/engine/pybind_scheduler.cpp"
TEST = "tests/engine/test_flops_estimator.py"
SOURCE_SHA = {
    HEADER: "f40e36f36b962dfa9b0c5bcbe3e21d89040d9fd7fcff84d787db5db5ba93f5ea",
    BINDINGS: "53badc8aa9d809a219f098732389ffec1cae7607006acd87d2eae314e2e042ad",
    TEST: "325e977940c30eb6d6b856642ef39b2182761119913755a777fa2550e6c96fed",
}
PROGRAMS = ("flops_estimator.dao", "_flops_estimator_driver.dao")
SCRIPT = Path(__file__).resolve()


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def signature(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode()


def build_native(original, engine, work):
    import torch
    work.mkdir(parents=True, exist_ok=True)
    source = (original / BINDINGS).read_text()
    start = source.index("    py::class_<FlopsEstimator,")
    end = source.index("    py::class_<SchedulerOutputs>", start)
    path = work / "probe.cpp"
    path.write_text('#include "flops_estimator.hpp"\nPYBIND11_MODULE(_flops_probe, engine) {\n' + source[start:end] + '}\n')
    package = Path(torch.__file__).resolve().parent
    lib = package / "lib"
    binary = work / ("_flops_probe" + sysconfig.get_config_var("EXT_SUFFIX"))
    platform_flags = ["-undefined", "dynamic_lookup"] if sys.platform == "darwin" else [
        f"-D_GLIBCXX_USE_CXX11_ABI={int(torch.compiled_with_cxx11_abi())}"]
    cmd = [*shlex.split(os.environ.get("CXX", "c++")), "-std=c++20", "-O0", "-g0", "-shared", "-fPIC",
           "-fvisibility=hidden", "-I" + str(engine), "-I" + sysconfig.get_path("include"),
           "-I" + str(package / "include"), "-I" + str(package / "include/torch/csrc/api/include"),
           str(path), "-L" + str(lib), "-Wl,-rpath," + str(lib), "-ltorch_python", "-ltorch", "-ltorch_cpu", "-lc10",
           *platform_flags, "-o", str(binary)]
    subprocess.run(cmd, cwd=work, check=True, timeout=300)
    return binary


def load_native(binary):
    import torch  # Load the native libraries first.
    spec = importlib.util.spec_from_file_location("_flops_probe", binary)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def metadata():
    """Four layers mix uncapped/capped packed KV, SWA, shared sources and grouped candidate slots."""
    return SimpleNamespace(n_layer=4, n_prefill_layer=2, n_embed=37, vocab_size=101, n_head=5, q_lora_rank=7,
                           q_head_dim=9, o_head_dim=11, n_wv_group=3, window_size=16,
                           kv_compress_ratio_list=[1, 4, 4, 8], topk_tokens=[0, 3, 3, 2],
                           index_attn_num_heads=[0, 3, 2, 5], index_attn_head_dim=[0, 5, 7, 4],
                           has_packed_kv_list=[True, True, True, True], use_swa_list=[True, False, True, True],
                           indexer_use_kproj_list=[False, True, True, True],
                           shared_layer_metadata=SimpleNamespace(
                               index_candidate_blocks=[0, 2, 0, 1], index_candidate_block_size=[1, 3, 1, 2],
                               is_kv_source_list=[True, True, False, True], is_index_source_list=[False, True, True, False],
                               is_index_k_source_list=[False, True, False, True]),
                           moe_intermediate_size=17, moe_top_k=3, n_shared_experts=1, n_routed_experts=13,
                           hc_enabled=True, hc_mult=3, hc_shifted=False,
                           engram_cfg={"n_embed_per_ngram": [3, 5, 7], "engram_layer_ids": [0, 3]})


def upstream(original, cls):
    import numpy as np
    from collections.abc import Iterator
    selected = {"_reference_flops", "_cases", "test_non_attention_variants", "test_mask_consumer_engram"}
    tree = ast.parse((original / TEST).read_text())
    nodes = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in selected:
            node.decorator_list.clear()
            nodes.append(node)
        elif isinstance(node, ast.Assign) and any(isinstance(k, ast.Name) and k.id == "KEEP_TOKENS" for k in node.targets):
            nodes.append(node)
    require({n.name for n in nodes if isinstance(n, ast.FunctionDef)} == selected, "missing upstream computation")
    globs = dict(np=np, ModelMetadata=SimpleNamespace, Iterator=Iterator, random=random, copy=copy, FlopsEstimator=cls)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(original / TEST), "exec", optimize=0), globs)
    return globs


def errors(call):
    try:
        call()
    except Exception as exc:
        # Native TORCH_CHECK appends a build-location backtrace after the primary message.
        message = str(exc).partition("\nException raised from ")[0]
        return [type(exc).__name__, message]
    raise AssertionError("expected original exception")


def query(estimator, q, k, prompt=True, full=-1, start=0):
    return estimator.calc_flops(q, k, is_prompt=prompt, full_len=full, swa_valid_start=start)


def numeric(cls, original):
    up = upstream(original, cls)
    m = metadata()
    expected = up["_reference_flops"]
    runs = {}
    for mode in ("off", "mask", "compact"):
        estimator = cls(m, yoco_mode=mode, keep_tokens=up["KEEP_TOKENS"])
        for prompt in (True, False):
            digest = hashlib.sha256()
            cases = 0
            for q, k, full, start in up["_cases"](m, prompt):
                kw = dict(is_prompt=prompt, full_len=full, swa_valid_start=start)
                oracle = expected(m, q, k, mode=mode, **kw)
                actual = estimator.calc_flops(q, k, **kw)
                require(type(actual) is tuple and all(type(x) is int for x in actual), "native integer result")
                require(actual == oracle, (mode, q, k, kw, actual, oracle))
                digest.update(encode([q, k, full, start, actual]) + b"\n")
                cases += 1
            runs[mode + ("-prefill" if prompt else "-decode")] = dict(cases=cases, digest=digest.hexdigest())
    for shifted in (True, False):
        up["test_non_attention_variants"](m, shifted)
    up["test_mask_consumer_engram"](m)

    branch_rows = {}
    for variant in ("no-swa", "no-hc", "one-producer", "all-producer", "no-packed-index",
                    "shared-kproject", "no-engram", "no-candidate", "shared-count", "shifted", "unbounded-index"):
        alt = metadata()
        if variant == "no-swa":
            alt.window_size = 0
        elif variant == "no-hc":
            alt.hc_enabled = False
        elif variant == "one-producer":
            alt.n_prefill_layer = 1
        elif variant == "all-producer":
            alt.n_prefill_layer = alt.n_layer
        elif variant == "no-packed-index":
            alt.has_packed_kv_list = [False] * alt.n_layer
            alt.topk_tokens = [0] * alt.n_layer
        elif variant == "shared-kproject":
            alt.shared_layer_metadata.is_index_k_source_list = [False] * alt.n_layer
        elif variant == "no-engram":
            alt.engram_cfg = {}
        elif variant == "no-candidate":
            alt.shared_layer_metadata.index_candidate_blocks = [0] * alt.n_layer
        elif variant == "shared-count":
            alt.shared_layer_metadata.index_candidate_block_size[1] = 1
            alt.shared_layer_metadata.index_candidate_blocks[1] = alt.topk_tokens[1]
        elif variant == "shifted":
            alt.hc_shifted = True
        else:
            alt.shared_layer_metadata.is_index_source_list[3] = True
            alt.shared_layer_metadata.index_candidate_blocks[3] = 0
        est = cls(alt, yoco_mode="compact", keep_tokens=up["KEEP_TOKENS"])
        for q, k, prompt, full, start in ((7, 19, False, -1, 0), (13, 49, True, 208, 19),
                                          (12, 2147483647, False, -1, 2147483630)):
            actual = query(est, q, k, prompt, full, start)
            oracle = expected(alt, q, k, mode="compact", is_prompt=prompt, full_len=full, swa_valid_start=start)
            key = f"{variant}-{q}"
            if (variant, q) == ("all-producer", 13):
                # Record the upstream C++ / per-layer oracle divergence for this synthetic configuration.
                branch_rows[key] = {"compiled": actual, "upstream_numpy": oracle}
            else:
                require(actual == oracle, (variant, q, k, actual, oracle))
                branch_rows[key] = actual
    return runs, branch_rows


class Traced:
    def __init__(self, fields, prefix, history, stop, dynamic):
        self._fields = fields
        self._prefix = prefix
        self._history = history
        self._stop = stop
        self._dynamic = dynamic

    def __getattr__(self, key):
        if key.startswith("_"):
            raise AttributeError(key)
        label = self._prefix + key
        self._history.append(label)
        if len(self._history) == self._stop:
            raise ValueError("metadata read interrupted at " + label)
        value = getattr(self._fields, key)
        if key == "shared_layer_metadata":
            return Traced(value, "shared.", self._history, self._stop, self._dynamic)
        if self._dynamic and key == "n_embed":
            return value + self._history.count(label)
        return value


def constructor(cls):
    branches = {}
    for hc, engram in ((False, False), (False, True), (True, False), (True, True)):
        m = metadata()
        m.hc_enabled = hc
        if not engram:
            m.engram_cfg = {}
        trace = []
        est = cls(Traced(m, "", trace, -1, True), yoco_mode="compact", keep_tokens=3)
        before = trace.copy()
        val = query(est, 4, 16, True, 18, 9)
        require(trace == before, "estimator reread mutable metadata")
        branches[f"hc={hc},engram={engram}"] = {"reads": trace, "estimate": val}

    trace = branches["hc=True,engram=True"]["reads"]
    cuts = []
    for stop, name in enumerate(trace, 1):
        history = []
        exc = errors(lambda: cls(Traced(metadata(), "", history, stop, True)))
        require(history == trace[:stop], (stop, history))
        require(exc == ["ValueError", "metadata read interrupted at " + name], exc)
        cuts.append([stop, name, exc[0]])

    malformed = {}
    for label in ("kproject-before-mlp", "scalar-cast", "vector-element", "missing-engram-widths",
                  "engram-ids-cast", "missing-vocab", "huge-int"):
        m = metadata()
        if label == "kproject-before-mlp":
            m.indexer_use_kproj_list[1] = False
            del m.moe_intermediate_size
        elif label == "scalar-cast":
            m.q_head_dim = "seven"
        elif label == "vector-element":
            m.topk_tokens[1] = "wrong"
        elif label == "missing-engram-widths":
            del m.engram_cfg["n_embed_per_ngram"]
        elif label == "engram-ids-cast":
            m.engram_cfg["engram_layer_ids"] = ["one"]
        elif label == "missing-vocab":
            del m.vocab_size
        elif label == "huge-int":
            m.n_embed = 2**40
        history = []
        exc = errors(lambda: cls(Traced(m, "", history, -1, False)))
        malformed[label] = {"exception": exc, "reads": history}
    return dict(branches=branches, interrupted=cuts, malformed=malformed)


def precision_and_state(cls):
    wide = metadata()
    wide.n_layer = wide.n_prefill_layer = 0
    wide.hc_enabled = False
    wide.engram_cfg = {}
    wide.n_embed = 100000003
    wide.vocab_size = 100000007
    estimate = query(cls(wide), 1, 1)
    exact = 2 * wide.n_embed * wide.vocab_size
    require(estimate == (0, exact) and exact != int(float(exact)), estimate)

    m = metadata()
    first = cls(m, yoco_mode="compact", keep_tokens=5)
    a = query(first, 5, 21)
    m.vocab_size += 17
    second = cls(m, yoco_mode="compact", keep_tokens=5)
    b = query(second, 5, 21)
    require(a == query(first, 5, 21) and b[1] - a[1] == 2 * 17 * m.n_embed and a[0] == b[0], (a, b))
    default = cls(m)
    inputs = [(0, 0, True, -1, 5), (2, 1, False, 0, -1), (1, 1, True, 0, -1),
              (1, 3, True, 3, -1), (1, 3, False, -123, 3), (3, 5, True, 4, 5)]
    failures = [errors(lambda: query(default, *args)) for args in inputs]
    healthy = query(default, 3, 7, False, -23, 4)
    modes = {}
    for mode in ("off", "mask", "compact", "new-mode", "compact\x00", "掩"):
        est = cls(m, yoco_mode=mode, keep_tokens=3)
        modes[mode] = query(est, 11, 20, True, 20, 0)
    require(modes["mask"] == modes["new-mode"] == modes["compact\x00"] == modes["掩"], modes)
    clipping = {str(keep): query(cls(m, yoco_mode="compact", keep_tokens=keep), 10, 20, True, 34, 7)
                for keep in (-3, 0, 4, 24, 90)}
    return dict(wide_output=estimate, original_snapshot=a, new_snapshot=b, invalid_queries=failures, after_error=healthy,
                modes=modes, clipping=clipping)


def measure(binary, original):
    cls = load_native(binary).FlopsEstimator
    runs, variants = numeric(cls, original)
    return dict(oracle=runs, variants=variants, constructor=constructor(cls), state=precision_and_state(cls))


def native_dir(root):
    for engine in (root / "csrc/engine", root / "deepinfer/_dao", root):
        if (engine / "flops_estimator.hpp").is_file():
            return engine
    raise ValueError(f"cannot locate flops_estimator.hpp under {root}")


def program_dir(root):
    for engine in (root / "deepinfer/_dao", root / "csrc/engine", root):
        if all((engine / name).is_file() for name in PROGRAMS):
            return engine
    raise ValueError(f"cannot locate delivered FlopsEstimator programs under {root}")


def run_side(label, original, engine, folder, driver, furnace, prebuilt=None):
    output = folder / (label + ".json")
    marker = folder / (label + "-starts")
    wrapper = folder / "record_furnace.py"
    wrapper.write_text("#!" + sys.executable + "\nimport json, os,sys\n"
                       "with open(os.environ['FLOPS_PROBE_TRACE'],'a') as stream:\n"
                       "    stream.write(json.dumps(sys.argv[1:])+'\\n')\n"
                       "os.execv(os.environ['FLOPS_PROBE_FURNACE'],[os.environ['FLOPS_PROBE_FURNACE'],*sys.argv[1:]])\n")
    wrapper.chmod(0o755)
    env = dict(os.environ, DEEPINFER_DAO_FURNACE=str(wrapper), FLOPS_PROBE_TRACE=str(marker),
               FLOPS_PROBE_FURNACE=str(furnace or ""), DEEPINFER_DAO_FLOPS_ESTIMATOR_DRIVER=str(driver or ""),
               TORCH_SHOW_CPP_STACKTRACES="0")
    binary = prebuilt or build_native(original, engine, folder / label)
    args = [sys.executable, "-I", "-B", str(SCRIPT), "--worker", str(binary), "--original", str(original), "--report", str(output)]
    subprocess.run(args, env=env, cwd=folder, check=True, timeout=900)
    starts = [json.loads(line) for line in marker.read_text().splitlines()] if marker.exists() else []
    if driver:
        require(starts and all(len(argv) == 1 and Path(argv[0]).resolve() == driver for argv in starts), starts)
    else:
        require(not starts, starts)
    return json.loads(output.read_bytes()), len(starts)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("original", "project", "furnace", "report", "canon", "native-source"):
        p.add_argument("--"+key, type=Path)
    p.add_argument("--list-sources", action="store_true")
    p.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.list_sources:
        print("\n".join(SOURCE_SHA))
        return
    if not args.original or not args.report:
        p.error("--original and --report are required")
    original = args.original.resolve()
    require({f: signature(original / f) for f in SOURCE_SHA} == SOURCE_SHA, "unexpected sealed sources")
    if args.worker:
        args.report.write_text(json.dumps(measure(args.worker.resolve(), original), ensure_ascii=False))
        return
    with tempfile.TemporaryDirectory(prefix="deepinfer-flops-check-") as temporary:
        folder = Path(temporary).resolve()
        baseline, _ = run_side("source", original, original / "csrc/engine", folder, None, None)
        suite = baseline["oracle"]
        oracle_cases = sum(x["cases"] for x in suite.values()) + 3 + len(baseline["variants"]) - 1
        c = baseline["constructor"]
        state = baseline["state"]
        cases = (oracle_cases + 1 + len(c["branches"]) + len(c["interrupted"]) + len(c["malformed"]) +
                 len(state["invalid_queries"]) + len(state["modes"]) + len(state["clipping"]) + 3)
        result = dict(cases=cases, upstream_oracle_cases=oracle_cases, observations=baseline,
                      observations_sha256=hashlib.sha256(encode(baseline)).hexdigest(), source_sha256=SOURCE_SHA,
                      script_sha256=signature(SCRIPT), metadata_fixture="synthetic CPU configuration", verification_ok=False)
        if args.project:
            project = args.project.resolve()
            engine = native_dir((args.native_source or project).resolve())
            programs = program_dir(project)
            furnace = Path(args.furnace or os.environ["DEEPINFER_DAO_FURNACE"]).resolve()
            driver = programs / PROGRAMS[1]
            actual, starts = run_side("port", original, engine, folder, driver, furnace)
            for key in baseline:
                require(actual[key] == baseline[key], (key, "source", baseline[key], "port", actual[key]))
            products = {k:signature(programs / k) for k in PROGRAMS}
            for file in ("flops_estimator.hpp", "_sequence_transport.hpp"):
                products[file] = signature(engine / file)
            case = "all-producer-13"
            synthetic = metadata()
            synthetic.n_prefill_layer = synthetic.n_layer
            inputs = dict(vars(synthetic), shared_layer_metadata=vars(synthetic.shared_layer_metadata))
            result.update(verification_ok=True, project_root=str(project), furnace_sha256=signature(furnace),
                          product_sha256=products, candidate_starts=starts,
                          upstream_difference={"case": case, "metadata": inputs,
                              "query": dict(q=13, k=49, is_prompt=True, full_len=208, swa_valid_start=19,
                                            yoco_mode="compact", keep_tokens=140),
                              "sealed_cpp": baseline["variants"][case]["compiled"],
                              "sealed_numpy": baseline["variants"][case]["upstream_numpy"],
                              "candidate": actual["variants"][case]["compiled"]})
        if args.canon:
            result["canon_sha256"] = signature(args.canon)
    args.report.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k:result[k] for k in ("verification_ok","cases","upstream_oracle_cases","observations_sha256","candidate_starts") if k in result}))


if __name__ == "__main__":
    main()
