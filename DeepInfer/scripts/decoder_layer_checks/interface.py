"""Check the decoder interface and the lifetime of a retained Engram callback."""
import ast
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import gc
import inspect
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import weakref

import torch
from torch import nn


def interface(api):
    def declarations(path):
        out = {}
        for item in ast.parse(path.read_bytes()).body:
            if isinstance(item, ast.ClassDef):
                out[item.name] = [ast.dump(base) for base in item.bases]
                entries = [(item.name+"."+method.name,method) for method in item.body if isinstance(method,ast.FunctionDef)]
            elif isinstance(item, ast.FunctionDef):
                entries = [(item.name,item)]
            else:
                continue
            for name, method in entries:
                out[name] = [ast.dump(method.args), ast.dump(method.returns), ast.get_docstring(method),
                             [ast.dump(deco) for deco in method.decorator_list]]
        return out

    original = api._sealed_root/"deepinfer/model_executor/models/decoder_layer.py"
    reference = declarations(original)
    assert reference == declarations(Path(api.__file__))
    assert len(reference) == 9
    assert api.DeepseekDecoderLayer.__base__ is api.DFlashDecoderLayer.__base__ is api.HCLayerMixin
    assert api._deepseek.DeepseekDecoderLayer is api.DeepseekDecoderLayer
    assert api._dflash._decoder is api and api._dflash.DFlashDecoderLayer is api.DFlashDecoderLayer
    signatures = {}
    for name in reference:
        owner, dot, leaf = name.rpartition(".")
        entry = getattr(getattr(api,owner) if dot else api, leaf)
        assert entry.__qualname__ == name and entry.__module__ == api.__name__
        if inspect.isfunction(entry):
            signatures[name] = str(inspect.signature(entry))
            assert entry.__globals__ is vars(api)
    # The compiler records assignments to self even when a fixture doesn't take that branch.
    for item in ast.parse(original.read_bytes()).body:
        if isinstance(item, ast.ClassDef):
            cls = getattr(api,item.name)
            if "__static_attributes__" in vars(cls):
                fields = sorted({ref.attr for ref in ast.walk(item) if isinstance(ref,ast.Attribute)
                                 and isinstance(ref.ctx,ast.Store) and isinstance(ref.value,ast.Name)
                                 and ref.value.id == "self"})
                assert list(cls.__static_attributes__) == fields
                signatures[item.name+".__static_attributes__"] = fields
    return signatures


class _Metadata:
    is_prompt = True


class _Hook:
    pass


class _Attention(nn.Module):
    def forward(self, *, hidden_states, hidden_states_bf16, input_metadata, kv_cache):
        return hidden_states.move() + hidden_states_bf16.move()


class _Experts(nn.Module):
    def forward(self, hidden, bf16, meta):
        assert hidden is bf16 and meta.is_prompt
        return hidden + 1


def callback_lifetime(api):
    retained, events = [], []
    def capture(hidden, residual, intervention):
        assert callable(intervention)
        retained.append(intervention)
        return hidden, hidden, residual

    def make_inputs():
        layer = api.DeepseekDecoderLayer.__new__(api.DeepseekDecoderLayer)
        nn.Module.__init__(layer)
        layer.layer_idx, layer.hc_enabled = 1, True
        layer.dflash_input_index, layer.yoco_captures_shared_hidden = None, False
        layer.num_mlp_layers, layer.num_prefill_mlp_layers = 2, 1
        layer.engram = lambda *args: "initial"
        layer.attn_norm_forward = capture
        layer.ffn_norm_forward = lambda hidden,residual: (hidden,hidden,residual)
        layer.self_attn, layer.mlp = _Attention(), _Experts()
        meta, hook = _Metadata(), _Hook()
        meta.images_seq_mask = "before"
        original = torch.tensor([[2.,7.]])
        residual = torch.tensor([4.])
        cache = _Hook()
        cross = api.CrossLayerRuntime()
        refs = {k:weakref.ref(v) for k,v in dict(layer=layer,meta=meta,hook=hook,original=original,
                                                residual=residual,cache=cache,cross=cross).items()}
        result, saved = layer(api.Movable(original), cache, meta, residual, embed_hook=hook, cross_layer_runtime=cross)
        assert torch.equal(result,original*2+1) and saved is residual and len(retained)==1
        return refs

    timer = SimpleNamespace(record=lambda *a,**k:nullcontext())
    with patch.multiple(api,cuda_timer=timer,cuda_graph_timer=timer,get_enable_timer_layer=lambda i:(0,1,[0,1])):
        refs = make_inputs()
    callback = retained.pop()
    assert callback.__name__ == "<lambda>" and callback.__module__ == api.__name__
    assert callback.__qualname__ == "DeepseekDecoderLayer.forward.<locals>.<lambda>"
    assert str(inspect.signature(callback)) == "(trunk)" and callback.__globals__ is vars(api)
    assert callback.__code__.co_freevars == ("embed_hook", "input_metadata", "self")
    for cell,name in zip(callback.__closure__, ("hook","meta","layer"), strict=True):
        assert cell.cell_contents is refs[name]()
    del cell
    gc.collect()
    released = [n for n,ref in refs.items() if ref() is None]
    assert set(released)=={"original","residual","cache","cross"}
    assert callback(12) == "initial"

    def other(trunk, hook, mask):
        assert hook is refs["hook"]()
        events.append([trunk, mask])
        if trunk == -1:
            raise LookupError("engram failed")
        return [trunk,mask]

    refs["layer"]().engram = other
    refs["meta"]().images_seq_mask = "after"
    with ThreadPoolExecutor(max_workers=1) as pool:
        assert pool.submit(callback, trunk=17).result() == [17,"after"]
    del refs["meta"]().images_seq_mask
    assert callback(3) == [3,None]
    try:
        callback(-1)
    except LookupError as exc:
        assert exc.args == ("engram failed",) and exc.__context__ is None
    else:
        raise AssertionError("callback should propagate Engram failure")
    assert callback(2) == [2,None]
    binding = []
    for args,kwargs in [((),{}), ((1,2),{}), ((1,),{"trunk":2}), ((),{"other":3})]:
        try:
            callback(*args,**kwargs)
        except TypeError as exc:
            binding.append(str(exc))
        else:
            raise AssertionError("invalid callback signature accepted")
    assert len(events) == 4
    del callback
    gc.collect()
    assert all(ref() is None for ref in refs.values())
    return {"released_before_callback":sorted(released), "free_variables":["embed_hook","input_metadata","self"],
            "after_callback":"all collectable","callback_events":events,"invalid_calls":binding}


def active_metadata_cell(api):
    """Rebind a closure cell while the originating forward call is still on its stack."""
    phases = []
    callback = []
    original = SimpleNamespace(is_prompt=True, images_seq_mask="original")
    replacement = SimpleNamespace(is_prompt=False, images_seq_mask="replacement")
    layer = api.DeepseekDecoderLayer.__new__(api.DeepseekDecoderLayer)
    nn.Module.__init__(layer)
    layer.layer_idx, layer.hc_enabled = 1, True
    layer.dflash_input_index, layer.yoco_captures_shared_hidden = None, False
    layer.num_mlp_layers, layer.num_prefill_mlp_layers = 2, 1
    layer.engram = lambda trunk, hook, mask: (hook(trunk), mask)

    def normalize(hidden, residual, intervention):
        cells = dict(zip(intervention.__code__.co_freevars, intervention.__closure__, strict=True))
        assert cells["input_metadata"].cell_contents is original
        cells["input_metadata"].cell_contents = replacement
        callback.append(intervention)
        return hidden, hidden, residual

    class Attention(nn.Module):
        def forward(self, *, hidden_states, hidden_states_bf16, input_metadata, kv_cache):
            assert input_metadata is replacement
            phases.append(["attention", input_metadata.is_prompt])
            return hidden_states.move() + hidden_states_bf16.move()

    class Expert(nn.Module):
        def forward(self, hidden, bf16, meta):
            assert meta is replacement
            phases.append(["mlp", meta.is_prompt])
            return hidden + 1

    layer.attn_norm_forward = normalize
    layer.ffn_norm_forward = lambda hidden, residual: (hidden, hidden, residual)
    layer.self_attn, layer.mlp = Attention(), Expert()
    timer = SimpleNamespace(record=lambda *a, **k: nullcontext())
    with patch.multiple(api, cuda_timer=timer, cuda_graph_timer=timer, get_enable_timer_layer=lambda i: (0, 1, [0, 1])):
        value, residual = layer(api.Movable(torch.tensor([2.])), None, original, None, embed_hook=lambda n: n + 1)
    assert residual is None and value.tolist() == [5.]
    observed = callback[0](3)
    assert observed == (4, "replacement")
    return {"active_forward": phases, "retained_callback": list(observed)}


def run(api):
    return {"signatures": interface(api), "retained_lambda": callback_lifetime(api),
            "active_metadata_cell": active_metadata_cell(api)}
