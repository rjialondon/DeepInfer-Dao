"""Compare the V4 topology, its failure states and its data contracts against the sealed module."""
import argparse
import ast
from collections import Counter
from contextlib import contextmanager
from dataclasses import fields
import hashlib
import importlib.util
import inspect
from itertools import product
import json
import os
from pathlib import Path
import shutil
import sys
from types import GeneratorType, ModuleType
from unittest.mock import patch


V4 = Path("deepinfer/model_executor/models/v4_modules")
PACKAGE = ".".join(V4.parts)
SEALED = {
    V4 / "cross_layer.py": "250c1815a4ccb286d040c5c2773f337d7fee03b645f13004c7cdf70704ee9536",
    Path("deepinfer/attrdict.py"): "3fa75e9374e76468539e42927a1157f75faa6afb458c2e280ab2f8aaa183694a",
}
PRODUCT = ("cross_layer.py", "cross_layer.dao", "_cross_layer_runtime.py", "_cross_layer_driver.dao", "_attn_runtime.py")
MAP_KEYS = (("index_sources", "layer_index_module_map"), ("index_k_sources", "layer_index_k_map"), ("kv_sources", "layer_kv_map"))


def require(condition, reason):
    if not condition:
        raise AssertionError(reason)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@contextmanager
def loaded(original, impl, migrated):
    # The production file uses Torch solely for annotations. The data-class
    # tests below use caller-owned mutable stand-ins and compare their identity.
    package_modules = {}
    for i in range(1, len(V4.parts) + 1):
        name = ".".join(V4.parts[:i])
        package_modules[name] = ModuleType(name)
        package_modules[name].__path__ = [str(impl)] if name == PACKAGE else []
    torch = ModuleType("torch")
    torch.Tensor = type("Tensor", (), {"__module__": "torch"})
    with patch.dict(sys.modules, package_modules | {"torch": torch}):
        cfg_type = load_module("deepinfer.attrdict", original / "deepinfer/attrdict.py").AttrDict
        package_modules["deepinfer"].AttrDict = cfg_type
        module = load_module(PACKAGE + ".cross_layer", impl / "cross_layer.py")
        runtime = sys.modules[PACKAGE + "._cross_layer_runtime"] if migrated else None
        try:
            yield module, cfg_type, runtime
        finally:
            if runtime:
                runtime._close_sessions()


def entry_names(path):
    result = []
    for node in ast.parse(path.read_bytes()).body:
        if isinstance(node, ast.FunctionDef):
            result.append(node.name)
        if isinstance(node, ast.ClassDef):
            result.extend(f"{node.name}.{method.name}" for method in node.body if isinstance(method, ast.FunctionDef))
    require(len(result) == 17, result)
    return result


def native_methods(module, names):
    return {name: getattr(getattr(module, owner), method) if sep else getattr(module, name)
            for name in names for owner, sep, method in [name.partition(".")]}


@contextmanager
def observe_calls(methods, runtime):
    # Profile both source and facade calls. Also observe actual requests written
    # to the production session, independently of the facade profiler.
    calls, wire = Counter(), Counter()
    by_code = {fn.__code__: name for name, fn in methods.items()}
    def track(frame, event, _arg):
        if event == "call" and frame.f_code in by_code:
            calls[by_code[frame.f_code]] += 1

    original_profiler = sys.getprofile()
    session_type = runtime._host._Session if runtime else None
    send = session_type.send if runtime else None
    def observed(session, message):
        result = send(session, message)
        if len(message) == 2 and type(message[1]) is int and message[0] in methods:
            wire[message[0]] += 1
        return result

    try:
        if session_type:
            session_type.send = observed
        sys.setprofile(track)
        yield calls, wire
    finally:
        sys.setprofile(original_profiler)
        if session_type:
            session_type.send = send


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, set):
        return sorted(map(plain, value))
    if isinstance(value, (tuple, list)):
        return list(map(plain, value))
    return value


def structure(value):
    """Snapshot content, key types, iteration order and identity of config containers."""
    if isinstance(value, dict):
        children = [(type(k).__name__, k, structure(v)) for k, v in value.items()]
    elif isinstance(value, (list, tuple)):
        children = [structure(v) for v in value]
    else:
        return value
    return (type(value).__name__, id(value), children)


def capture(function, *args):
    try:
        return {"return": function(*args)}
    except Exception as exc:
        return {"error": type(exc).__name__, "args": list(exc.args)}


def configuration(cls):
    kinds = [cls(cfg=cls(kv_compress_ratio=4, index_topk=32)) for _ in range(4)]
    shared = dict(layers=[0, 1, 2, 3], index_sources=[0, 1, 2, 3], index_k_sources=[0, 2], kv_sources=[0],
                  layer_candidate_source_map={0: 0, 2: 0}, candidate_source_cfg={
                      0: dict(candidate_topk_blocks=8, candidate_block_size=4, topk_block_score_reduce="max")
                  }, extra=["kept"])
    return cls(num_hidden_layers=4, attn_module_list=kinds, share_attn=shared)


def explicit(cfg):
    shared = cfg.share_attn
    for short, full in MAP_KEYS:
        sources = shared.pop(short)
        shared[full] = {str(layer): str(max(x for x in sources if x <= layer)) for layer in shared.layers}
    for key in ("layer_candidate_source_map", "candidate_source_cfg"):
        shared[key] = {str(k): str(v) if type(v) is int else v for k, v in shared[key].items()}


def assemble_cases(cls):
    # Each mutation is made on a fresh config. Candidate errors share the same
    # valid prefix so a change in which validation runs first is observable.
    mutators = {
        "sources/main+mtp": lambda c: None,
        "explicit/string-keys": explicit,
        "nonzero-first-shared": lambda c: c.share_attn.update(
            layers=[1, 2], index_sources=[1, 2], index_k_sources=[1], kv_sources=[1],
            layer_candidate_source_map=None, candidate_source_cfg=None),
        "two-disjoint-segments": lambda c: c.share_attn.update(
            layers=[0, 1, 3], index_sources=[0, 1, 3], index_k_sources=[0, 3], kv_sources=[0, 3],
            layer_candidate_source_map={}, candidate_source_cfg={}),
        "second-candidate-source": lambda c: c.share_attn.update(
            layer_candidate_source_map={0: 0, 1: 0, 2: 2, 3: 2},
            candidate_source_cfg={0: c.share_attn.candidate_source_cfg[0], 2: c.share_attn.candidate_source_cfg[0]}),
        "empty-layers": lambda c: c.share_attn.update(layers=[]),
        "unsorted-layers": lambda c: c.share_attn.update(layers=[0, 2, 1, 3]),
        "duplicate-layers": lambda c: c.share_attn.update(layers=[0, 1, 1, 3]),
        "nextn-cannot-share": lambda c: c.share_attn.layers.append(4),
        "both-map-and-sources": lambda c: c.share_attn.update(layer_kv_map={}),
        "missing-map-and-sources": lambda c: c.share_attn.pop("kv_sources"),
        "empty-sources": lambda c: c.share_attn.update(kv_sources=[]),
        "duplicate-sources": lambda c: c.share_attn.update(kv_sources=[0, 0]),
        "source-start-after-consumer": lambda c: c.share_attn.update(index_sources=[1, 2]),
        "source-outside-shared": lambda c: c.share_attn.update(index_k_sources=[0, 9]),
        "gap-interrupts-segment": lambda c: c.share_attn.update(
            layers=[0, 2, 3], index_sources=[0, 2, 3], index_k_sources=[0, 2], kv_sources=[0]),
        "index-topk-crosses-index-k": lambda c: c.share_attn.update(index_sources=[0], index_k_sources=[0, 2]),
        "index-k-crosses-kv": lambda c: c.share_attn.update(index_k_sources=[0], kv_sources=[0, 2]),
        "yoco-boundary-crossed": lambda c: c.update(n_prefill_layer=2),
        "yoco-boundary-self": lambda c: (c.update(n_prefill_layer=2), c.share_attn.update(kv_sources=[0, 2])),
        "short-attention-list": lambda c: c.attn_module_list.pop(),
        "kv-layout-mismatch": lambda c: c.attn_module_list[3].cfg.update(use_swa=False),
        "compress-ratio-mismatch": lambda c: c.attn_module_list[2].cfg.update(kv_compress_ratio=1),
        "index-topk-mismatch": lambda c: c.attn_module_list[2].cfg.update(index_topk=16),
        "candidate-nextn": lambda c: c.share_attn.layer_candidate_source_map.update({4: 0}),
        "candidate-negative-id": lambda c: c.share_attn.layer_candidate_source_map.update({-1: 0}),
        "candidate-regression": lambda c: c.share_attn.update(layer_candidate_source_map={0: 0, 1: 1, 2: 0}),
        "candidate-future-source": lambda c: c.share_attn.update(layer_candidate_source_map={0: 1, 1: 1},
            candidate_source_cfg={1: c.share_attn.candidate_source_cfg[0]}),
        "candidate-missing-cfg": lambda c: c.share_attn.update(candidate_source_cfg={}),
        "candidate-missing-self": lambda c: c.share_attn.update(layer_candidate_source_map={2: 0}),
        "candidate-not-index-source": lambda c: c.share_attn.update(index_sources=[0, 2],
            layer_candidate_source_map={1: 1}, candidate_source_cfg={1: c.share_attn.candidate_source_cfg[0]}),
        "candidate-zero-topk": lambda c: [layer.cfg.update(index_topk=0) for layer in c.attn_module_list],
        "candidate-no-compression": lambda c: [layer.cfg.update(kv_compress_ratio=0) for layer in c.attn_module_list],
        "candidate-capacity-small": lambda c: [layer.cfg.update(index_topk=33) for layer in c.attn_module_list],
    }
    for field, val in (("candidate_topk_blocks", 0), ("candidate_topk_blocks", 9),
                       ("candidate_block_size", 0), ("candidate_block_size", 17),
                       ("topk_block_score_reduce", "mean")):
        mutators[f"candidate/{field}/{val}"] = lambda c, key=field, v=val: c.share_attn.candidate_source_cfg[0].update({key: v})
    for label, fn in mutators.items():
        cfg = configuration(cls)
        fn(cfg)
        yield label, cfg, 6
    for label, key, change in (("missing", "layer_kv_map", {2: None}), ("forward", "layer_index_k_map", {0: 2}),
                               ("noncontiguous", "layer_index_module_map", {2: 0})):
        c = configuration(cls)
        explicit(c)
        for k, v in change.items():
            if v is None:
                del c.share_attn[key][str(k)]
            else:
                c.share_attn[key][str(k)] = str(v)
        yield "explicit/" + label, c, 6
    c = configuration(cls)
    yield "too-few-total-layers", c, 3


def inspect_topology(module, cls):
    rows = {}
    for name, cfg, count in assemble_cases(cls):
        before = structure(cfg)
        topology = module.SharedLayerTopology.__new__(module.SharedLayerTopology)
        outcome = capture(topology.__init__, cfg, count)
        row = {"init": outcome, "partial_fields": list(vars(topology)), "state": plain(vars(topology))}
        if "return" in outcome:
            metadata = capture(lambda: plain(vars(module.build_shared_layer_metadata(cfg, count))))
            row["metadata"] = metadata
            # The out-of-range condition of each accessor is shared by all configs.
            # Exercise it once rather than forcing dozens of identical cold starts.
            query_ids = (-1, 0, count - 1, count) if name == "sources/main+mtp" else (-1, 0, count - 1)
            row["layer_queries"] = [[capture(getattr(topology, method), idx) for idx in query_ids]
                                    for method in ("is_index_source_layer", "is_index_k_source_layer",
                                                   "is_kv_source_layer", "is_candidate_source_layer")]
            row["candidate_map_alias"] = topology.layer_candidate_source_map is topology._shared_cfg.layer_candidate_source_map
            row["spare_list_is_input"] = topology._shared_cfg.extra is cfg.share_attn.extra
        require(structure(cfg) == before, ("mutated caller config", name))
        rows[name] = row
    gold = rows["sources/main+mtp"]
    require(gold["state"]["layer_kv_map"] == [0, 0, 0, 0, 4, 5], gold)
    require(gold["state"]["layer_index_k_map"] == [0, 0, 2, 2, 4, 5], gold)
    require(gold["metadata"]["return"]["index_candidate_blocks"] == [0, 0, 8, 0, 0, 0], gold)
    require(gold["metadata"]["return"]["index_candidate_block_size"] == [0, 0, 4, 0, 0, 0], gold)
    if __debug__:
        require("index-k map must refine kv map: layer 2 -> index-k source 0" in
                rows["index-k-crosses-kv"]["init"]["args"][0], rows["index-k-crosses-kv"])
    return rows


def other_entries(module, cls):
    rows = {}
    for cfg, count, label in ((cls(), 0, "missing-zero"), (cls(), -1, "missing-negative"),
                              (cls(share_attn=None), 6, "none-six"), (cls(share_attn={}), 1, "empty-map")):
        rows[label] = [capture(module.build_shared_layer_topology, cfg, count),
                       capture(lambda: vars(module.build_shared_layer_metadata(cfg, count)))]
    layer_cfg = {2: cls(index_topk=32), 3: cls(index_topk=2)}
    topo = module.SharedLayerTopology
    rows["missing-source-cfg"] = capture(topo._validate_shared_layer_cfg, "kv", layer_cfg, 2, 8)
    rows["mismatch-fields"] = capture(topo._validate_shared_layer_cfg, "index-k", layer_cfg, 3, 2)
    rows["query-bad-segment"] = capture(topo._validate_segmented_map, "sample-map", [0, 1, 0])
    rows["refine-out-of-bounds"] = capture(topo._validate_map_refines, "custom", [9], "coarse", [0])
    return rows


def expression_order(module, cls):
    rows = {}
    # The invalid first pair makes all() stop early. In optimized mode the
    # assertion and the generator that would have supplied its inputs disappear.
    log = []
    class Items(dict):
        def items(self):
            log.append("items")
            def pairs():
                log.append("first")
                yield (-1, 0)
                log.append("past-first")
                raise LookupError("read beyond first invalid item")
            return pairs()
    raw = Items({-1: 0})
    result = capture(module.SharedLayerTopology._build_candidate_layer_map,
                     {"layer_candidate_source_map": raw}, 4)
    rows["all-short-circuit"] = {"events": list(log), "error": result.get("error"),
                                 "args": result.get("args"), "returned_input": result.get("return") is raw}
    require(log == (["items", "first"] if __debug__ else []), rows["all-short-circuit"])

    log.clear()
    class Key:
        def __init__(self, label, value):
            self.label, self.value = label, value
        def __int__(self):
            log.append(self.label)
            if self.value is None:
                raise ValueError("number unavailable")
            return self.value
    cfg = configuration(cls)
    explicit(cfg)
    cfg.share_attn.layer_index_module_map = {Key("key0", 0): Key("value0", 0),
                                            Key("key1", 1): Key("value1", None), Key("key2", 2): Key("value2", 2)}
    obj = module.SharedLayerTopology.__new__(module.SharedLayerTopology)
    result = capture(obj._process_cfg, cfg)
    rows["dict-key-before-value"] = {"events": list(log), "result": result, "written": list(vars(obj))}
    require(log == ["key0", "value0", "key1", "value1"], rows["dict-key-before-value"])

    received = []
    def inspect_all(arg):
        received.append([isinstance(arg, GeneratorType), next(arg)])
        return False
    with patch.object(module, "all", inspect_all, create=True):
        rows["all-rebinding"] = capture(module.SharedLayerTopology._build_candidate_layer_map,
                                        {"layer_candidate_source_map": {0: 0, 2: 0}}, 4)
    rows["all-rebinding"]["yielded"] = received
    return rows


def dataclass_contracts(module):
    cache, runtime, metadata = module.PrefillKVIndexCache, module.CrossLayerRuntime, module.SharedLayerMetadata
    items = [object() for _ in range(4)]
    record = cache(items[0], items[1], 17, items[2])
    duplicate = cache(items[0], items[1], 17, items[2])
    frozen = capture(setattr, record, "indices", items[3])
    first, second = runtime(), runtime()
    initial = {f.name: getattr(first, f.name) for f in fields(runtime)}
    first.candidate_mqa_schedule_metadata[(3, 4)] = items[0]
    first.shared_hidden = items[1]
    first.prefill_kv_index = record
    first.loaded_prefill_index_kv = (items[2], items[3])
    values = [[True], [False], [True], [8], [4]]
    meta = metadata(*values)
    return {
        "field_names": {cls.__name__: [f.name for f in fields(cls)] for cls in (cache, runtime, metadata)},
        "runtime_initial": {k: v for k, v in initial.items() if k != "candidate_mqa_schedule_metadata"},
        "cache_fields_borrowed": [record.swa_indices is items[0], record.main_indices is items[1],
                                  record.indices is items[2], record.main_kv_offset],
        "frozen_assignment": frozen, "frozen_value_equal": duplicate == record, "frozen_hash_equal": hash(duplicate) == hash(record),
        "runtime_independent": first.candidate_mqa_schedule_metadata is not second.candidate_mqa_schedule_metadata,
        "unaffected_other_runtime": [not second.candidate_mqa_schedule_metadata, second.shared_hidden is None],
        "runtime_aliases": [first.shared_hidden is items[1], first.prefill_kv_index is record,
                            first.loaded_prefill_index_kv[1] is items[3], first.candidate_mqa_schedule_metadata[(3, 4)] is items[0]],
        "metadata_fields_borrowed": [getattr(meta, f.name) is value for f, value in zip(fields(metadata), values)],
    }


def exhaustive(original, impl, names, migrated):
    """All 4³ placements of the two optional boundaries in KV / index-K / index-topk."""
    require(__debug__, "the boundary lattice checks require Python assertions")
    rows = {}
    with loaded(original, impl, migrated) as (module, cls, runtime):
        methods = native_methods(module, names)
        with observe_calls(methods, runtime) as (calls, wire):
            for kv, index_k, topk in product(range(4), repeat=3):
                def sources(bits):
                    return [0] + [i for i in (1, 2) if bits & (1 << (i - 1))]
                cfg = configuration(cls)
                cfg.num_hidden_layers = 3
                cfg.attn_module_list.pop()
                cfg.share_attn.update(layers=[0, 1, 2], kv_sources=sources(kv),
                                      index_k_sources=sources(index_k), index_sources=sources(topk),
                                      candidate_source_cfg={}, layer_candidate_source_map={})
                outcome = capture(module.build_shared_layer_topology, cfg, 4)
                allowed = (kv & index_k) == kv and (index_k & topk) == index_k
                require(("return" in outcome) == allowed, (kv, index_k, topk, outcome))
                if allowed:
                    topology = outcome["return"]
                    maps = [topology.layer_kv_map, topology.layer_index_k_map, topology.layer_index_module_map]
                    expected_maps = [[max(src for src in sources(bits) if src <= layer) for layer in range(3)] + [3]
                                     for bits in (kv, index_k, topk)]
                    require(maps == expected_maps, (maps, expected_maps))
                    outcome = {"maps": maps}
                else:
                    require(outcome.get("error") == "AssertionError", outcome)
                rows[f"{kv}/{index_k}/{topk}"] = outcome
    if migrated:
        require(wire == calls, (wire, calls))
    accepted = sum("maps" in outcome for outcome in rows.values())
    require(accepted == 16 and len(rows) == 64, (accepted, len(rows)))
    return {"accepted": accepted, "rejected": len(rows) - accepted, "cases": rows, "calls": dict(sorted(calls.items()))}


def observe(original, impl, names, migrated):
    with loaded(original, impl, migrated) as (module, cls, runtime):
        methods = native_methods(module, names)
        signatures = {name: str(inspect.signature(fn)) for name, fn in methods.items()}
        with observe_calls(methods, runtime) as (calls, wire):
            rows = {"topologies": inspect_topology(module, cls), "boundaries": other_entries(module, cls),
                    "evaluation_order": expression_order(module, cls), "dataclasses": dataclass_contracts(module)}
    require(set(calls) == set(names), ("missing profiled entries", set(names) - set(calls)))
    if migrated:
        require(wire == calls, ("actual Dao requests differ from facade calls", wire, calls))
    return {"signatures": signatures, "groups": rows, "calls": dict(sorted(calls.items()))}


def compare(project, original, impl, oracle_only, lattice):
    for rel, expected in SEALED.items():
        require(sha(original / rel) == expected, ("sealed file changed", str(rel)))
    names = entry_names(original / V4 / "cross_layer.py")
    if lattice:
        source = exhaustive(original, original / V4, names, False)
        if oracle_only:
            return source
        target = exhaustive(original, impl, names, True)
        require(digest(source) == digest(target), "boundary lattice differs")
        return {"verification_ok": True, "source_digest": digest(source), "dao_digest": digest(target), **target}
    source = observe(original, original / V4, names, False)
    if oracle_only:
        return source
    target = observe(original, impl, names, True)
    for group, rows in source["groups"].items():
        for case, expected in rows.items():
            actual = target["groups"][group][case]
            require(actual == expected, (group, case, expected, actual))
    require(digest(source) == digest(target), "typed outputs, API signatures, method counts or case set differ")
    products = {name: sha(impl / name) for name in PRODUCT}
    require(products == {name: sha(project / V4 / name) for name in PRODUCT}, "unexpected installed product")
    return {"verification_ok": True, "python_assertions": __debug__, "source_sha256": {str(p): h for p, h in SEALED.items()},
            "source_digest": digest(source), "dao_digest": digest(target), "entries": target["calls"],
            "case_counts": {group: len(rows) for group, rows in target["groups"].items() if group != "dataclasses"},
            "product_sha256": products, "furnace_sha256": sha(Path(shutil.which(os.environ["DEEPINFER_DAO_FURNACE"]))),
            "observations": target["groups"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path)
    parser.add_argument("--original", type=Path)
    parser.add_argument("--impl", type=Path)
    parser.add_argument("--oracle-only", action="store_true")
    parser.add_argument("--list-sources", action="store_true")
    parser.add_argument("--lattice", action="store_true", help="check the 64 three-backbone-layer boundary placements only")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.list_sources:
        print("\n".join(str(path) for path in SEALED))
        return
    if args.original is None or (args.project is None and not args.oracle_only):
        parser.error("--original and --project are required for a comparison")
    impl = (args.impl or args.project / V4).resolve() if not args.oracle_only else None
    result = compare(args.project, args.original.resolve(), impl, args.oracle_only, args.lattice)
    output = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.report:
        args.report.write_text(output)
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
