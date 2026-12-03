"""Compare live layer enumeration and its effects on model metadata and YOCO."""
import argparse
from collections import Counter
import hashlib
import importlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace


MODEL = "deepinfer/model_executor"
V4 = MODEL + "/models/v4_modules"
TARGET = MODEL + "/layer_utils.py"
DRIVER = MODEL + "/_layer_utils_driver.dao"
RUNTIME = MODEL + "/_layer_utils_runtime.py"
PROGRAM = MODEL + "/layer_utils.dao"
METADATA = MODEL + "/model_metadata_utils.py"
YOCO = V4 + "/yoco.py"
SOURCES = (TARGET, METADATA, YOCO, "deepinfer/__init__.py", "deepinfer/attrdict.py", "deepinfer/environ.py",
           "deepinfer/logger.py", MODEL + "/__init__.py", MODEL + "/models/__init__.py",
           V4 + "/__init__.py", V4 + "/cross_layer.py", V4 + "/hc_lazy.py")


def require(condition, detail):
    if not condition:
        raise AssertionError(detail)


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def caught(action):
    try:
        value = action()
    except BaseException as exc:
        return ["error", type(exc).__name__, str(exc)]
    return ["ok", value]


def direct(make, attr):
    rows = {}
    def item(tag):
        return attr(tag=tag)

    def row(fields, pool):
        require(type(fields) is tuple and len(fields) == 3, "original API yields 3-tuples")
        runtime_id, config_idx, node = fields
        require(node is pool[config_idx], ("lost input object", config_idx))
        return [runtime_id, config_idx, None if node is None else node.tag]

    for size in range(6):
        pool = [item(str(i)) for i in range(size)]
        for head in range(-2, size + 3):
            rows[f"size={size},head={head}"] = [row(fields, pool) for fields in make(pool, head)]

    pool = [item("a"), item("head"), item("old")]
    generator = make(pool, 1)
    require(inspect.isgenerator(generator), "public entry must return a generator")
    pool[0] = item("replaced before first next")
    first = next(generator)
    result = [row(first, pool)]
    first[2].tag = "visible mutation"
    result.append(pool[0].tag)
    pool[2] = item("replaced after first yield")
    pool.append(pool[0])
    second = generator.send(73)
    third = next(generator)
    result.extend((row(second, pool), row(third, pool), first is not third, first[2] is third[2]))
    pool.clear()
    result.append(caught(lambda: next(generator)))
    rows["live replace, append, clear and repeated object"] = result

    events = []
    class Entries:
        def __iter__(self):
            events.append("iter")
            yield item("a")
            events.append("between")
            yield None
            events.append("before failure")
            raise LookupError("input failed")
    generator = make(Entries(), 1)
    rows["creation has no reads"] = list(events)
    rows["first read"] = [next(generator)[2].tag, list(events)]
    rows["source error beyond skipped head"] = [caught(lambda: next(generator)), list(events)]
    rows["after source error"] = caught(lambda: next(generator))

    for mode in ("close", "send", "throw", "throw-stop", "pre-close", "pre-send", "pre-throw"):
        pool = [item("first"), item("second")]
        generator = make(pool, -1)
        values = []
        if not mode.startswith("pre-"):
            values.append(row(next(generator), pool))
        operation = mode.removeprefix("pre-")
        def step():
            if operation == "close":
                return generator.close()
            if operation == "send":
                return row(generator.send(31), pool)
            if operation == "throw-stop":
                return generator.throw(StopIteration("inside"))
            return generator.throw(KeyError("stopped by caller"))
        values.append(caught(step))
        values.append(caught(lambda: row(next(generator), pool)))
        generator.close()
        rows["protocol." + mode] = values

    pool = [item("x"), None, item("y")]
    for head in (0, 1, 2, None, True, 0.5, 2**180):
        generator = make(pool, head)
        values = []
        for _ in range(4):
            one = caught(lambda: row(next(generator), pool))
            values.append(one)
        rows["none-and-boundary." + repr(head)] = values

    cmp_log = []
    class Flag:
        def __init__(self, value):
            self.value = value
        def __bool__(self):
            cmp_log.append(["bool", self.value])
            return self.value
    class Head:
        def __eq__(self, idx):
            cmp_log.append(["eq", idx])
            return Flag(idx == 1)
        def __gt__(self, idx):
            cmp_log.append(["gt", idx])
            if idx == 2:
                raise ArithmeticError("comparison interrupted")
            return Flag(idx < 1)
    pool = [item("a"), None, item("b")]
    generator = make(pool, Head())
    rows["comparison callbacks"] = [caught(lambda: row(next(generator), pool)) for _ in range(3)] + [cmp_log]

    pool = [item("shared"), item("middle"), item("last")]
    outer = make(pool, 1)
    inners = []
    for fields in outer:
        inner = make(pool, fields[1])
        inners.append([row(fields, pool), [row(v, pool) for v in inner]])
    rows["nested independent cursors"] = inners

    events = []
    class IndexOnly:
        def __getitem__(self, idx):
            events.append(idx)
            if idx >= len(pool):
                raise IndexError
            return pool[idx]
    generator = make(IndexOnly(), 1)
    first = next(generator)
    pool.clear()
    rows["sequence protocol sees clear"] = [first[0:2], caught(lambda: next(generator)), events]
    return rows


def stub(name, **members):
    module = ModuleType(name)
    vars(module).update(members)
    sys.modules[name] = module


def callers(api, root):
    # Only import-time device/native leaves are supplied. None is executed in these calls.
    def unused(*args, **kwargs):
        raise AssertionError("a device adapter or prepare kernel was called")
    stub("deepinfer._C.engine", YocoPrefillTruncationMode=SimpleNamespace(OFF=0, MASK=1, COMPACT=2),
         PrepareArgs=unused, prepare_decode_v4=unused, prepare_prompt_v4=unused)
    stub("deepinfer.model_executor.input_metadata", InputMetadata=object, InputMetadataV4=object, InputMetadataV4VL=object)
    stub("deepinfer.model_executor.input_metadata.prepare_tensor_input_zos", prepare_decode_v4_zos=unused)
    stub("deepinfer.model_executor.models.v4_modules.engram", CompressedTokenizer=unused)
    stub("deepinfer.model_executor.parallel_utils.parallel_state", PG=unused)
    stub("deepinfer.ve.prepare_tensor_input_vl", prepare_input_metadata_vl=unused)
    stub("deepinfer.worker.zos_status", MetadataZOS=object)
    stub("deepinfer.model_executor.input_metadata.yoco", YocoMetadataMixin=object)
    stub("deepinfer.model_executor.layers.tilelang_ops.gather", gather=unused)
    stub("deepinfer.model_executor.parallel_utils.userbuffer", userbuffer=unused)
    import deepinfer
    metadata = importlib.import_module("deepinfer.model_executor.model_metadata_utils")
    yoco = importlib.import_module("deepinfer.model_executor.models.v4_modules.yoco")
    for module, path in ((metadata, METADATA), (yoco, YOCO)):
        require(Path(module.__file__).resolve() == root/path, module.__file__)
        require(module.iter_runtime_attn_modules is api.iter_runtime_attn_modules, path)
    attr = deepinfer.AttrDict
    def node(ratio, sparse=False, swa=False):
        return attr(cfg=attr(kv_compress_ratio=ratio, index_topk=4 if sparse else 0, use_swa=swa))
    cfg = attr(num_hidden_layers=3, n_prefill_layer=1, use_fp4_sparse_kv=False, use_ape=False,
               moe={"moe_intermediate_size": 8},
               attn_module_list=[node(1), node(1), node(2, True), node(128, True, True), node(2, True)])
    deepinfer.envs.DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE = "off"
    def observe():
        m = metadata.ModelMetadata(cfg)
        return dict(ratios=m.kv_compress_ratio_list, dense=m.dense_compress_ratios, sparse=m.sparse_compress_ratios,
                    topk=m.topk_tokens, swa=m.use_swa_list,
                    yoco=yoco.yoco_shared_hidden_required(cfg, None))
    baseline = observe()
    require(baseline == dict(ratios=[1,1,2,2], dense=[1], sparse=[2], topk=[0,0,4,4],
                             swa=[False]*4, yoco=False), ("baseline", baseline))
    cfg.attn_module_list[2].cfg.update(index_topk=0, use_swa=True)
    changed = observe()
    require(changed == dict(ratios=[1,1,2,2], dense=[1,2], sparse=[2], topk=[0,0,0,4],
                            swa=[False,False,True,False], yoco=True), ("changed", changed))
    cfg.attn_module_list[3] = None
    require(observe() == changed, "ignored lm_head changed observations")
    cfg.attn_module_list[2].cfg.update(index_topk=4, use_swa=False)
    require(observe() == baseline, "restoring a consumer must restore both callers")
    return {"model metadata and YOCO": [baseline, changed, "ignored head replaced", "consumer restored"]}


def measure(root, candidate, furnace):
    if sys.platform == "darwin" and not hasattr(os, "sched_getaffinity"):
        os.sched_getaffinity = lambda pid: {0}
    sys.path.insert(0, str(root))
    os.environ["DEEPINFER_ACCELERATOR"] = "nvidia"
    import deepinfer
    api = importlib.import_module("deepinfer.model_executor.layer_utils")
    require(Path(api.__file__).resolve() == root/TARGET, api.__file__)
    require(Path(deepinfer.__file__).resolve() == root/"deepinfer/__init__.py", deepinfer.__file__)
    starts = Counter()
    dispatch = Counter()
    caller_dispatch = Counter()
    in_callers = False
    origins = {"module": TARGET, "metadata": METADATA, "yoco": YOCO}
    if candidate:
        runtime = importlib.import_module("deepinfer.model_executor._layer_utils_runtime")
        invoke = api._dao_invoke
        require(invoke is runtime.invoke and Path(runtime.__file__).resolve() == root/RUNTIME, "runtime module path")
        require(runtime._host._DRIVER.resolve() == root/DRIVER, "driver path")
        def counted(scope, method, arguments):
            require(method == "iter_runtime_attn_modules", method)
            dispatch[method] += 1
            if in_callers:
                caller_dispatch[method] += 1
            return invoke(scope, method, arguments)
        api._dao_invoke = counted
        def watch(event, args):
            if event == "subprocess.Popen" and Path(args[0]).resolve() == furnace:
                starts[str(Path(args[1][1]).resolve().relative_to(root))] += 1
        sys.addaudithook(watch)
        origins.update(driver=DRIVER, runtime=RUNTIME, program=PROGRAM)
    rows = direct(api.iter_runtime_attn_modules, deepinfer.AttrDict)
    in_callers = True
    rows.update(callers(api, root))
    if candidate:
        require(dispatch["iter_runtime_attn_modules"] > caller_dispatch["iter_runtime_attn_modules"] > 0, dispatch)
        require(starts[DRIVER] > 0, ("missing layer driver", starts))
    return dict(rows=rows, dispatch=dict(dispatch), caller_dispatch=dict(caller_dispatch),
                furnace_starts=dict(starts), optimized=not __debug__, loaded_from=origins)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("original", "project", "furnace", "report", "canon", "worker"):
        p.add_argument("--"+flag, type=Path)
    p.add_argument("--candidate", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--list-sources", action="store_true")
    args = p.parse_args()
    if args.list_sources:
        print("\n".join(SOURCES))
        return
    if not args.report:
        p.error("--report is required")
    if args.worker:
        result = measure(args.worker.resolve(), args.candidate, args.furnace.resolve() if args.furnace else None)
        args.report.write_text(json.dumps(result))
        return
    if not args.original:
        p.error("--original is required")
    original = args.original.resolve()
    project = args.project.resolve() if args.project else None
    furnace = args.furnace or os.environ.get("DEEPINFER_DAO_FURNACE")
    if project and not furnace:
        p.error("--project requires --furnace or DEEPINFER_DAO_FURNACE")
    furnace = Path(furnace).resolve() if furnace else None
    env = dict(os.environ)
    if furnace:
        env["DEEPINFER_DAO_FURNACE"] = str(furnace)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    def run(directory, output, migrated):
        cmd = [sys.executable, "-I", "-B", *([] if __debug__ else ["-O"]), str(Path(__file__).resolve()),
               "--worker", str(directory), "--report", str(output)]
        if migrated:
            cmd.extend(("--candidate", "--furnace", str(furnace)))
        subprocess.run(cmd, cwd=output.parent, env=env, check=True, timeout=150)
        return json.loads(output.read_bytes())
    with tempfile.TemporaryDirectory(prefix="deepinfer-layer-check-") as tmp:
        temp = Path(tmp).resolve()
        reference = run(original, temp/"reference.json", False)
        result = dict(cases=len(reference["rows"]), rows=reference["rows"], optimized=not __debug__,
                      sealed_sha256=digest(original/TARGET), sources_sha256={n:digest(original/n) for n in SOURCES},
                      script_sha256=digest(Path(__file__)))
        if project:
            actual = run(project, temp/"actual.json", True)
            require(actual["rows"].keys() == reference["rows"].keys(), "observation keys")
            for name, expected in reference["rows"].items():
                require(actual["rows"][name] == expected, (name, expected, actual["rows"][name]))
            result.update({k:v for k,v in actual.items() if k != "rows"}, verification_ok=True,
                          project_root=str(project), direct_project_import=True, product_sha256={n:digest(project/n) for n in (TARGET,RUNTIME,DRIVER,PROGRAM)},
                          furnace_sha256=digest(furnace))
        if args.canon:
            result["canon_sha256"] = digest(args.canon)
        args.report.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
        print(json.dumps({k:result[k] for k in ("cases","optimized","verification_ok","dispatch","caller_dispatch","furnace_starts") if k in result}))


if __name__ == "__main__":
    main()
