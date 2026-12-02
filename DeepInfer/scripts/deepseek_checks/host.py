"""Check the Python API, context manager, deferred sampling callback and model finalization."""
import ast
from concurrent.futures import ThreadPoolExecutor
import gc
import inspect
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
import weakref

import torch
from torch import nn


def interface(api):
    def records(path):
        signatures = {}
        for cls in ast.parse(path.read_bytes()).body:
            if not isinstance(cls,ast.ClassDef):
                continue
            signatures[cls.name] = [ast.get_docstring(cls), [ast.dump(b) for b in cls.bases]]
            for n in cls.body:
                if isinstance(n,ast.FunctionDef):
                    signatures[cls.name+"."+n.name] = [ast.get_docstring(n),ast.dump(n.args),ast.dump(n.returns),
                                                         [ast.dump(d) for d in n.decorator_list]]
        return signatures
    path = "deepinfer/model_executor/models/deepseek.py"
    original = records(api._sealed_root/path)
    assert original == records(Path(api.__file__)) and len(original)==18
    cls, vl = api.DeepseekForCausalLM, api._vl.DeepseekVLForCausalLM
    assert cls.__bases__ == api.DeepseekModel.__bases__ == (nn.Module,)
    assert vl.__bases__ == (cls,) and api._loader.ModelRegistry.load_model_cls("DeepseekV41ForCausalLM") is vl
    assert api._runner.get_model is api._loader.get_model
    assert api._loader._get_model_architecture(SimpleNamespace(architecture="DeepseekV41ForCausalLM")) is vl
    assert api.DFlash is api._dflash.DFlash and api.Sampler is api._target._sampler.Sampler
    assert isinstance(vars(cls)["_init_eplb"],staticmethod)
    assert all(isinstance(vars(cls)[key],classmethod) for key in ("from_model_cfg","load_model"))
    cm = cls.simulated_moe_imbalance
    assert inspect.isgeneratorfunction(cm.__wrapped__) and inspect.signature(cm)==inspect.signature(cm.__wrapped__)
    # The inherited factory must construct the receiver class with the original arguments.
    class Child(cls):
        def __init__(self,gpt,cfg):
            nn.Module.__init__(self)
            self.args = (gpt,cfg)
    gpt, cfg = object(), object()
    instance=Child.from_model_cfg(gpt,SimpleNamespace(gpt=cfg))
    assert type(instance) is Child and instance.args == (gpt,cfg)
    del instance
    return {"methods":len(original)-2, "static":["_init_eplb"], "classmethod":["from_model_cfg","load_model"],
            "wrapped_generator":True,"vl_registry_and_runner":True,"subclass_factory":True}


def bare(api):
    obj = api.DeepseekForCausalLM.__new__(api.DeepseekForCausalLM)
    nn.Module.__init__(obj)
    return obj


def contexts(api):
    events = []
    class DeviceFailure(Exception):
        pass
    class Expert(nn.Module):
        def __init__(self,label):
            super().__init__()
            self.label, self.fail_on = label, None
            self._ratio = 0.0
        @property
        def simulated_imbalance_ratio(self):
            return self._ratio
        @simulated_imbalance_ratio.setter
        def simulated_imbalance_ratio(self,value):
            events.append([self.label,value])
            if self.fail_on == value:
                raise DeviceFailure(self.label)
            self._ratio = value
    owner = bare(api)
    first, second = Expert("first"), Expert("second")
    owner.layers = nn.ModuleList([first,second,first])
    with patch.object(api,"DeepseekMoE",Expert):
        bad = owner.simulated_moe_imbalance(0.5)
        assert events == []
        try:
            bad.__enter__()
        except AssertionError:
            pass
        else:
            raise AssertionError("invalid ratio was accepted")
        assert events == []
        manager = owner.simulated_moe_imbalance(2.0)
        assert events == [] and manager.__enter__() is None
        with owner.simulated_moe_imbalance(4.0):
            assert first._ratio == second._ratio == 4.0
        assert first._ratio == second._ratio == 0.0
        with ThreadPoolExecutor(1) as pool:
            pool.submit(manager.__exit__,None,None,None).result()
        assert first._ratio == second._ratio == 0.0
        with owner.simulated_moe_imbalance(1.5):
            owner.layers.append(Expert("late"))
            assert owner.layers[-1]._ratio==0.0
        late=owner.layers[-1]
        del owner.layers[-1]
        assert late._ratio==0.0
        second.fail_on = 3.0
        try:
            with owner.simulated_moe_imbalance(3.0):
                raise AssertionError("body should not run")
        except DeviceFailure as exc:
            assert exc.args==("second",)
        assert first._ratio==3.0 and second._ratio==0.0
        second.fail_on = 0.0
        original = ValueError("body")
        try:
            with owner.simulated_moe_imbalance(6.0):
                raise original
        except DeviceFailure as closing:
            assert closing.__context__ is original and closing.args==("second",)
        assert first._ratio==0.0 and second._ratio==6.0
        del original
        second.fail_on = None
        gen=api.DeepseekForCausalLM.simulated_moe_imbalance.__wrapped__(owner,2.5)
        assert next(gen) is None
        ref=weakref.ref(owner)
        del owner,manager,bad
        gc.collect()
        assert ref() is not None
        gen.close()
        gc.collect()
        assert ref() is None and first._ratio==second._ratio==0.0
    return {"events":events,"enter_partial":[3.0,0.0],"exit_partial":[0.0,6.0],
            "caller_released_after_generator_close":True,"cleanup_context_is_body":True}


def callback(api):
    class Balance:
        def __init__(self):
            self.steps = []
            self.calls = 0
        def step(self,is_prompt):
            self.steps.append(is_prompt)
        def take_moe_load_balance_ratio(self):
            self.calls += 1
            return self.calls/4
    class Sampler:
        def __call__(self,mtp,*,hidden_states,**kw):
            assert hidden_states.move().tolist()==[[1.0]]
            return api.SamplerOutput(post_funcs=[])
    def launch():
        owner, lb = bare(api), Balance()
        owner.lm_head = nn.Linear(1,1,bias=False)
        owner.sampler,owner.MTP_module = Sampler(), None
        hidden = torch.ones(1,1)
        wrapped = api.Movable(api.CausalLMForwardOutput(hidden))
        refs = weakref.ref(owner), weakref.ref(hidden), weakref.ref(lb)
        with patch.object(api.eplb,"current",lambda:lb):
            output = owner.sample(wrapped,None,SimpleNamespace(is_prompt=True))
        assert not wrapped and lb.steps==[True]
        return output, refs
    out, (owner,hidden,balance) = launch()
    gc.collect()
    assert owner() is None and hidden() is None and balance() is not None
    cb = out.post_funcs.pop()
    assert cb.__qualname__=="DeepseekForCausalLM.sample.<locals>._moe_lb_post_func"
    assert cb.__module__==api.__name__ and str(inspect.signature(cb))=="()"
    with patch.object(api.eplb,"current",lambda:None), ThreadPoolExecutor(1) as pool:
        assert pool.submit(cb).result() is None and out.moe_load_balance_ratio==0.25
    assert cb() is None and out.moe_load_balance_ratio==0.5
    ref = weakref.ref(out)
    del out
    gc.collect()
    assert ref() is not None
    del cb
    gc.collect()
    assert ref() is balance() is None
    return {"step":[True], "repeated_ratios":[0.25,0.5],"caller_and_hidden_released":True,
            "returned_object_retained_by_callback":True,"captures_released":True}


def destructor(api):
    events=[]
    class Failure(Exception):
        pass
    def trap(error):
        events.append([type(error.exc_value).__name__,str(error.exc_value)])
    with patch.object(api.eplb.SHUFFLE_OPS,"reset",lambda:events.append("reset")):
        obj = bare(api)
        key=object()
        api.eplb.set_current(key)
        ref=weakref.ref(obj)
        obj.loop=obj
        del obj
        assert ref() is not None and api.eplb.current() is key
        gc.collect()
        assert ref() is None and api.eplb.current() is None and events==["reset"]
        with patch.object(api,"eplb",None):
            obj=bare(api)
            del obj
        assert events==["reset"]
    def explode():
        raise Failure("injected EPLB teardown")
    with patch.object(sys,"unraisablehook",trap), patch.object(api.eplb.SHUFFLE_OPS,"reset",explode):
        obj=bare(api)
        del obj
        gc.collect()
    assert events==["reset",["Failure","injected EPLB teardown"]]
    return {"destruction":events,"current_cleared":True}


def overlapping(api):
    def instance():
        obj=api.DeepseekForCausalLM.__new__(api.DeepseekForCausalLM)
        torch.nn.Module.__init__(obj)
        return obj
    def sample(model):
        return model.sample(api.Movable(api.CausalLMForwardOutput(torch.ones(1,1))),None,SimpleNamespace(is_prompt=False))
    def init_manager(model):
        model._init_eplb([],SimpleNamespace(engine_type=api.EngineType.NORMAL))
        manager=api.eplb.current()
        assert isinstance(manager, api.eplb.ExpertLoadBalancerManager)
        return manager
    observations={}
    for trigger in ("dispose-old-model","reject-another-constructor"):
        old=instance()
        old_mgr=init_manager(old)
        api.eplb.destroy_current()
        current=instance()
        current.MTP_module=None
        current.lm_head=torch.nn.Linear(1,1)
        current.sampler=lambda *args,**kw:api.SamplerOutput(post_funcs=[])
        new_mgr=init_manager(current)
        assert new_mgr is not old_mgr
        before=sample(current)
        assert len(before.post_funcs)==1 and api.eplb.current() is new_mgr
        if trigger=="dispose-old-model":
            ref=weakref.ref(old)
            del old
            gc.collect()
            assert ref() is None
        else:
            try:
                api.DeepseekForCausalLM(object(),api.AttrDict())
            except AssertionError:
                pass
            else:
                raise AssertionError("constructor accepted an invalid HF container")
            gc.collect()
        assert api.eplb.current() is None
        after=sample(current)
        assert len(after.post_funcs)==0
        before.post_funcs.pop()()
        assert before.moe_load_balance_ratio is None
        api.eplb.set_current(new_mgr)
        recovered=sample(current)
        assert len(recovered.post_funcs)==1
        recovered.post_funcs.clear()
        observations[trigger]={"before_callbacks":1,"manager_after":None,"after_callbacks":0,
                               "captured_callback_completed":True,"after_explicit_registration":1}
        del current
        if trigger!="dispose-old-model":
            del old
        gc.collect()
        assert api.eplb.current() is None
    return observations


def run(api):
    return {"verification_ok":True, "cases":{"interface":interface(api), "contextmanager":contexts(api),
            "delayed_callback":callback(api), "destructor":destructor(api), "overlapping_lifetimes":overlapping(api)}}
