"""Compare the public API, generator lifetimes, decorators and active exception scopes."""
import ast
from dataclasses import fields
import gc
import inspect
from pathlib import Path
import pickle
import sys
from types import SimpleNamespace
from unittest.mock import patch
import weakref

import torch


def interface(api):
    def signature(path):
        records = {}
        for cls in ast.parse(path.read_bytes()).body:
            if not isinstance(cls, ast.ClassDef):
                continue
            records[cls.name] = (ast.get_docstring(cls), [ast.dump(d) for d in cls.decorator_list])
            for n in cls.body:
                if isinstance(n, ast.FunctionDef):
                    records[cls.name + "." + n.name] = (ast.dump(n.args), ast.dump(n.returns), ast.get_docstring(n),
                                                         [ast.dump(d) for d in n.decorator_list])
        return records
    source = api._sealed_root / "deepinfer/worker/model_runner.py"
    a = signature(source)
    assert a == signature(Path(api.__file__)) and len(a) == 23
    assert api._worker._base.ModelRunner is api.ModelRunner
    runner = api.ModelRunner.__new__(api.ModelRunner)
    raw = vars(api.ModelRunner)["_graph_input_metadata"]
    assert isinstance(raw, staticmethod) and runner._graph_input_metadata is api.ModelRunner._graph_input_metadata
    meta = SimpleNamespace(num_reqs=0)
    inp = SimpleNamespace(input_metadata_device=meta)
    assert runner._graph_input_metadata(inp,3) is api.ModelRunner._graph_input_metadata(inp,4) is meta
    assert meta.num_reqs == 4
    output = api.MainModelOutput(None, None)
    assert pickle.loads(pickle.dumps(output)) == output and output.graph_size == 0
    decorators = {}
    for name, method in vars(api.ModelRunner).items():
        if name.startswith("__") or isinstance(method, staticmethod) or not callable(method):
            continue
        n = 0
        current = method
        while hasattr(current, "__wrapped__"):
            n += 1
            current = current.__wrapped__
        if n:
            assert inspect.signature(method) == inspect.signature(current)
            decorators[name] = n
    assert decorators["profile_decode_perf"] == 2
    return {"methods": len(a)-2, "decorators": decorators, "output_fields": [f.name for f in fields(api.MainModelOutput)],
            "static_and_worker_bindings": True}


def generator(api):
    class Maximum:
        value = 4
        def __ge__(self, other):
            return other <= self.value
    class Stop(Exception):
        pass
    saved = []
    def capture(gen):
        saved.append(gen)
        raise Stop
    def produce():
        owner = api.ModelRunner.__new__(api.ModelRunner)
        limit = Maximum()
        refs = weakref.ref(owner), weakref.ref(limit)
        owner.model_config = SimpleNamespace(runtime_max_model_len=limit)
        with patch.object(api, "all", capture, create=True):
            try:
                owner._build_prompt_profile_seq_lens(2, 6)
            except Stop:
                pass
            else:
                raise AssertionError("expected intercepted all")
        return refs
    owner, limit = produce()
    gc.collect()
    gen = saved.pop()
    assert owner() is None and limit() is not None and inspect.isgenerator(gen)
    assert gen.__name__ == "<genexpr>" and gen.__qualname__ == "ModelRunner._build_prompt_profile_seq_lens.<locals>.<genexpr>"
    assert next(gen) is True
    limit().value = 1
    assert next(gen) is False
    gen.close()
    gc.collect()
    assert limit() is None
    return {"consumed": [True, False], "owner_released_before_resume": True, "capture_released_on_close": True}


def decorated_statistics(api):
    names = ("expert_count", "_expert_count_window", "_expert_count_window_index", "_local_tokens_per_step",
             "_load_balance_stat_index")
    balancer = SimpleNamespace(**{name: torch.tensor([i], dtype=torch.int32) for i, name in enumerate(names)})
    managed = SimpleNamespace(_load_balancers=[balancer])
    records = []
    owner = api.ModelRunner.__new__(api.ModelRunner)
    class IsEnabled:
        def __init__(self,fail): self.fail = fail
        def __bool__(self):
            assert torch.is_inference_mode_enabled()
            for name in names:
                getattr(balancer,name).add_(20)
            if self.fail:
                raise LookupError("statistics interrupted")
            return False
    with patch.object(api.eplb, "_current_load_balancer", managed):
        for fail in (False,True):
            owner.use_cuda_graph = IsEnabled(fail)
            try:
                result = owner.profile_decode_perf()
            except LookupError as error:
                assert fail and error.args == ("statistics interrupted",)
            else:
                assert not fail and result == []
            records.append([getattr(balancer,key).item() for key in names])
    assert records == [list(range(5)), list(range(5))]
    return records


def nested(api, mode):
    owner = api.ModelRunner.__new__(api.ModelRunner)
    meta = SimpleNamespace(num_reqs=2)
    owner._prepare_input = lambda *a: (meta, 2, False, None, 0)
    caller, body, guard, gpu = (OSError("caller"), ValueError("body"), ArithmeticError("guard"), KeyError("gpu"))
    stop = StopIteration("device context")
    events = []
    def identify(error):
        return next((k for e,k in ((caller,"caller"),(body,"body"),(guard,"guard"),(gpu,"gpu"),(stop,"stop")) if error is e),
                    None if error is None else type(error).__name__)
    class Truth:
        def __init__(self, value): self.value = value
        def __bool__(self):
            events.append(["truth", self.value])
            return self.value
    class Scope:
        def __init__(self,name): self.name = name
        def __enter__(self):
            events.append(["enter", self.name])
            if self.name == "guard" and mode == "stop-enter":
                raise stop
            if self.name == "guard" and mode == "enter":
                raise guard
        def __exit__(self, kind, error, tb):
            events.append(["exit", self.name, identify(error), identify(error.__context__ if error else None), identify(sys.exception())])
            if self.name == "guard" and mode == "stop-exit":
                raise stop
            if self.name == "guard" and mode in ("replace", "double", "normal-exit-fails"):
                raise guard
            if self.name == "gpu" and mode == "double":
                raise gpu
            return Truth(self.name == "gpu" and mode == "suppress")
    result = object()
    def model(**kwargs):
        events.append(["model", torch.is_inference_mode_enabled()])
        if mode not in ("normal", "normal-exit-fails", "stop-exit"):
            raise body
        return result
    owner.model = model
    with patch.object(api.cpu_timer, "record", lambda *a,**kw: Scope("cpu")), \
            patch.object(api.cuda_timer, "record", lambda *a,**kw: Scope("gpu")), \
            patch.object(api, "forbid_cuda_sync", lambda: Scope("guard")):
        try:
            raise caller
        except OSError:
            try:
                ret = owner.execute_main_model(None, None)
            except BaseException as error:
                chain = []
                while error is not None:
                    chain.append(identify(error))
                    error = error.__context__
            else:
                assert ret.model_output is result and ret.input_metadata is meta
                chain = []
    return {"events": events, "chain": chain}


def run(api):
    results = {mode: nested(api,mode) for mode in ("normal", "body", "enter", "suppress", "replace", "double", "normal-exit-fails","stop-enter","stop-exit")}
    transition = results["normal-exit-fails"]
    exits = [event for event in transition["events"] if event[:2] in (["exit", "gpu"], ["exit", "cpu"])]
    assert exits == [["exit", "gpu", "guard", "caller", "guard"], ["exit", "cpu", "guard", "caller", "guard"]]
    assert transition["chain"] == ["guard", "caller"]
    return {"verification_ok":True, "cases":{"interface":interface(api), "generator":generator(api),
            "statistics":decorated_statistics(api), "three_contexts":results}}
