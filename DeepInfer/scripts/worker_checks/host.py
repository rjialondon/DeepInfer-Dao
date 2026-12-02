"""核对原类型/装饰入口，以及生成器跨线程恢复和 with-as 结果的寿命。"""
import ast
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields, is_dataclass
import gc
import inspect
from pathlib import Path
import pickle
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import patch
import weakref

import numpy as np
import torch


def interface(api):
    def declared(file):
        desc = {}
        for cls in ast.parse(file.read_bytes()).body:
            if not isinstance(cls, ast.ClassDef):
                continue
            desc[cls.name] = (ast.get_docstring(cls), [ast.dump(d) for d in cls.decorator_list],
                             [ast.dump(b) for b in cls.bases])
            for func in cls.body:
                if isinstance(func, ast.FunctionDef):
                    desc[cls.name + "." + func.name] = (
                        ast.dump(func.args), ast.dump(func.returns), ast.get_docstring(func),
                        [ast.dump(d) for d in func.decorator_list])
        return desc
    rel = Path("deepinfer/worker/worker.py")
    ref = declared(api._sealed_root / rel)
    assert ref == declared(Path(api.__file__))
    assert api.Worker.__bases__ == (api._base.WorkerBase,)
    assert api.WorkerStepState is api._zos.WorkerStepState
    assert api.MetadataZOS is api._zos.MetadataZOS
    assert api.SequenceMetadata is api._sequence.SequenceMetadata
    slots = [f.name for f in fields(api.EngineCallbacks)]
    assert is_dataclass(api.EngineCallbacks) and slots == ["post_process_fn", "pre_sampler_sync_fn"]
    callbacks = api.EngineCallbacks()
    assert callbacks.post_process_fn is callbacks.pre_sampler_sync_fn is None
    assert pickle.loads(pickle.dumps(callbacks)) == callbacks
    seq = api._SeqlensCorrection(object(), torch.tensor([3]), None)
    assert type(seq)._fields == ("metadata_zos", "seqlens_q_cpu", "ready_evt")
    assert seq.seqlens_q_cpu is seq[1] and seq._replace(ready_evt=1).ready_evt == 1
    assert type(pickle.loads(pickle.dumps(seq))) is type(seq)
    for name in ("_post_process_step", "execute_model_step"):
        method = getattr(api.Worker, name)
        assert method.__wrapped__.__name__ == name and method.__wrapped__.__qualname__ == "Worker." + name
        assert inspect.signature(method) == inspect.signature(method.__wrapped__)
    return {"declared": sorted(ref), "callback_fields": slots, "correction_fields": list(seq._fields),
            "public_pickle_roundtrips": 2, "decorated": ["_post_process_step", "execute_model_step"]}


def suspended_generators(api):
    barrier = Barrier(2)
    class Value:
        def __init__(self, expected, events):
            self.expected, self.events = expected, events
        @property
        def seqlen_q(self):
            self.events.append(["resume", torch.is_inference_mode_enabled()])
            # Re-enter another decorated worker method from inside the generator element.
            assert api.Worker._post_process_step(None, None).dtype == np.uint64
            barrier.wait(timeout=30)
            return self.expected
    class Tokens:
        def __init__(self, value):
            self.value = value
        def __iter__(self):
            return iter([self.value])

    def capture(expected):
        events, captured = [], []
        worker = api.Worker.__new__(api.Worker)
        worker.is_driver_worker = True
        values = Tokens(Value(expected, events))
        def stop(gen):
            events.append(["capture", torch.is_inference_mode_enabled()])
            captured.append(gen)
            raise LookupError("pause before forward")
        refs = weakref.ref(worker), weakref.ref(values)
        with patch.object(api, "sum", stop, create=True):
            try:
                worker.execute_model_step(True, False, values, None)
            except LookupError as e:
                assert e.args == ("pause before forward",)
            else:
                raise AssertionError("unexpected forward")
        return captured[0], refs, events
    jobs = [capture(7), capture(11)]
    gc.collect()
    assert all(ref() is None for _, refs, _ in jobs for ref in refs)
    def consume(job, mode):
        gen, _, events = job
        assert inspect.isgenerator(gen) and gen.__name__ == "<genexpr>"
        assert gen.__qualname__ == "Worker.execute_model_step.<locals>.<genexpr>"
        with torch.inference_mode(mode):
            data = list(gen)
        assert gen.gi_frame is None
        return [data, events]
    with ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(consume, j, flag) for j, flag in zip(jobs, (False, True))]
        results = [f.result() for f in futures]
    assert results == [[[7], [["capture", True], ["resume", False]]], [[11], [["capture", True], ["resume", True]]]]
    return {"resume": results, "input_containers_and_callers_freed": True,
            "timer_reentries": 2}


def binding_lifetime(api):
    events, refs = [], []
    class Bound:
        def async_copy(self, z, *fields):
            assert fields == ("remap", "seqlens_q", "seqlens_k")
            z.remap = z.remap.clone().add_(1)
            events.append("copy")
    class Manager:
        def __init__(self):
            refs.append(weakref.ref(self))
        def __enter__(self):
            bound = Bound()
            refs.append(weakref.ref(bound))
            events.append("enter")
            return bound
        def __exit__(self, cls, err, trace):
            assert cls is err is trace is None and refs[-1]() is not None
            events.append("exit")

    inp = torch.tensor([1], dtype=torch.int32)
    s = SimpleNamespace(sampled_token_ids_gpu=inp, predict_token_ids_gpu=None, num_accepted_tokens_gpu=None)
    owner = api.Worker.__new__(api.Worker)
    owner.model_runner, owner.nextn = SimpleNamespace(use_cuda_graph=False), 2
    owner.prev_step_state = api.WorkerStepState([1], None, s, True, False, None)
    # The source always copies remap/lengths before it tests the correction flags.
    with patch.object(api, "prepare_zos_inputs", lambda *args: (inp, inp.clone(), inp.clone(), True)), \
            patch.object(api.copy_streams, "h2d_batch", Manager):
        corr = owner._correct_seqlens_qk([object()], 1)
    gc.collect()
    assert all(r() is None for r in refs)
    assert events == ["enter", "copy", "exit"] and corr.metadata_zos.remap.tolist() == [2]
    assert corr.metadata_zos.remap_cpu is inp and corr.seqlens_q_cpu.dtype == torch.int32 and corr.ready_evt is None
    return {"events": events, "bound_and_manager_released": True, "remap_cpu": [1], "observed_remap": [2]}


def run(api):
    return {"verification_ok": True, "cases": {"interface": interface(api),
            "suspended_generators": suspended_generators(api), "binding_lifetime": binding_lifetime(api)}}
