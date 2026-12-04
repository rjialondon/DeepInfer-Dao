"""Compare the forward-output API on real CPU tensors and the original graph-buffer caller."""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from contextlib import ExitStack, nullcontext
import copy
from dataclasses import fields
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
from unittest.mock import patch


MODEL = "deepinfer/model_executor"
TARGET = MODEL + "/model_output.py"
DRIVER = MODEL + "/_model_output_driver.dao"
PROGRAM = MODEL + "/model_output.dao"
HOST = MODEL + "/_model_output_runtime.py"
GRAPH = "deepinfer/worker/cuda_graph_runner.py"
DEEPSEEK = MODEL + "/models/deepseek.py"
SOURCES = (TARGET, GRAPH, DEEPSEEK, "deepinfer/__init__.py", "deepinfer/attrdict.py",
           "deepinfer/environ.py", MODEL + "/__init__.py")


def require(condition, detail):
    if not condition:
        raise AssertionError(detail)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def outcome(fn):
    try:
        return {"value": fn()}
    except Exception as exc:
        return {"error": [type(exc).__name__, str(exc)]}


def snapshot(tensor):
    return [list(tensor.shape), list(tensor.stride()), tensor.storage_offset(),
            str(tensor.dtype), tensor.detach().tolist()]


def direct(cls, torch):
    rows = {}
    for layout in ("contiguous", "transposed", "offset", "zero-width", "expanded", "rank1", "scalar", "empty"):
        data = torch.arange(48, dtype=torch.float64).reshape(6, 8)
        source = {"contiguous": data, "transposed": data.T, "offset": data[1::2, 1::3],
                  "zero-width": data[:, :0], "expanded": data[:1].expand(4, -1), "rank1": data[0],
                  "scalar": data[0, 0], "empty": data[:0]}[layout]
        base = cls(source)
        for count in (-1, 0, 1, 3, 6, 9):
            def narrow():
                view = base.narrow(count)
                require(type(view) is cls and view is not base, "narrow must produce a new output")
                require(view.hidden_states.untyped_storage().data_ptr() == source.untyped_storage().data_ptr(),
                        "narrow lost source storage")
                return snapshot(view.hidden_states)
            rows[f"narrow.{layout}.{count}"] = outcome(narrow)
    for label, n in (("bool", True), ("float", 2.0), ("text", "2"), ("none", None),
                     ("huge", 2**130), ("torch-int", torch.tensor(2))):
        rows["narrow.count."+label] = outcome(lambda: snapshot(cls(torch.arange(4)).narrow(n).hidden_states))

    class Child(cls):
        pass
    array = torch.arange(30).reshape(5,6)
    output = Child(array[1:,1::2])
    view = output.narrow(2)
    require(type(view) is Child, "narrow lost the subclass")
    array[1,1] = 77
    require(view.hidden_states[0,0].item()==77, "mutation of the input was not visible")
    view.hidden_states[1,1] = -9
    require(array[2,3].item()==-9, "mutation of the view was not visible")
    rows["narrow.shared-offset-child"] = [snapshot(view.hidden_states), array.tolist()]
    rows["dataclass"] = [tuple(f.name for f in fields(cls)), list(cls.__slots__), cls.__match_args__,
                         hasattr(cls(array), "__dict__"), cls.__dataclass_params__.frozen]
    rows["frozen-assignment"] = outcome(lambda: setattr(cls(array), "hidden_states", None))
    clone = copy.copy(output)
    rows["shallow-copy"] = [type(clone) is Child, clone.hidden_states is output.hidden_states]

    # An assertion failure evaluates the diagnostic's size() again; under -O neither size read happens.
    for label, count, fail_on in (("bounds",7,0), ("nonpositive",-1,0), ("first-size",2,1),
                                  ("message-size",7,2), ("slice",2,3)):
        events = []
        class Traced:
            def size(self, dim):
                events.append(["size",dim])
                if len(events) == fail_on:
                    raise LookupError("size probe")
                return 4 if len(events) == 1 else 5
            def __getitem__(self, index):
                events.append(["slice",index.start,index.stop,index.step])
                if fail_on == 3:
                    raise LookupError("slice probe")
                return 918
        rows["narrow.order."+label] = [outcome(lambda: cls(Traced()).narrow(count).hidden_states), events]

    for mode in ("standard", "broadcast", "convert", "stride", "empty", "mismatch", "same", "overlap",
                 "expanded-dest", "scalar", "leaf-grad"):
        backing = torch.arange(20, dtype=torch.float32).reshape(4,5)
        dest = backing[1:3,1:4]
        src = torch.tensor([[80,81,82],[90,91,92]])
        if mode=="broadcast": src=src[0]
        elif mode=="convert": dest=dest.to(torch.int16); src = src.float()+0.6
        elif mode=="stride": dest=backing[::2,::2]
        elif mode=="empty": dest=dest[:0]; src=src[:0]
        elif mode=="mismatch": src=src[:, :2]
        elif mode=="same": src=dest
        elif mode=="overlap": src=backing[1:3,0:3]
        elif mode=="expanded-dest": dest=backing[0,:3].expand(2,3)
        elif mode=="scalar": dest=backing[0,0]; src=src[0,0]
        elif mode=="leaf-grad": dest=dest.detach().requires_grad_()
        owner=cls(dest)
        status=outcome(lambda: owner.copy_(cls(src)))
        require(owner.hidden_states is dest, "copy_ replaced the destination tensor")
        rows["copy."+mode]=[status,snapshot(dest),snapshot(backing),snapshot(src)]
    for label in ("getter", "copy", "return"):
        events=[]
        class Sink:
            def copy_(self, value):
                events.append(["copy_",value])
                if label=="copy":
                    raise ValueError("copy failed")
                return 87
        class Src:
            @property
            def hidden_states(self):
                events.append("source.hidden_states")
                if label=="getter":
                    raise LookupError("read failed")
                return 17
        rows["copy.order."+label]=[outcome(lambda: cls(Sink()).copy_(Src())), events]
    return rows


def fixture(name, **attrs):
    module=ModuleType(name)
    module.__dict__.update(attrs)
    sys.modules[name]=module
    return module


def original_caller(root, cls, torch):
    """Run capture/select/replay/destroy; streams and graph replay are CPU stand-ins."""
    from deepinfer import envs
    import deepinfer
    import deepinfer.model_executor
    ns=SimpleNamespace
    deepinfer.PLATFORM=ns(is_gpu=False)
    fixture("deepinfer._C", graph_timer=ns())
    fixture("deepinfer.logger", init_logger=lambda name: ns(info=lambda *args: None))
    fixture("deepinfer.model_executor.eplb", preserve_statistics=lambda: lambda fn: fn)
    deepinfer.model_executor.eplb=sys.modules["deepinfer.model_executor.eplb"]
    fixture("deepinfer.model_executor.input_metadata",InputMetadata=object)
    fixture("deepinfer.model_executor.parallel_utils.parallel_state",
            PG=ns(context_parallel_group=lambda: ns(rank=lambda: 0,size=lambda: 1)))
    fixture("deepinfer.sequence",SequenceMetadata=object)
    fixture("deepinfer.timer",cuda_graph_timer=ns(unbind_graphs=lambda: None,supported=lambda: False))
    fixture("deepinfer.worker.cache_engine",GPUCacheInterface=object)
    spec=importlib.util.spec_from_file_location("sealed_graph_output_caller",root/GRAPH)
    graph=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=graph
    spec.loader.exec_module(graph)
    require(graph.CausalLMForwardOutput is cls and Path(graph.__file__).resolve()==root/GRAPH,
            "the graph caller must own the tested model output type")
    # Reuse the frozen allocation method, with a real embedding weight and the actual output class.
    tree=ast.parse((root/DEEPSEEK).read_bytes())
    model_class=next(node for node in tree.body if isinstance(node,ast.ClassDef) and node.name=="DeepseekModel")
    method=next(node for node in model_class.body if isinstance(node,ast.FunctionDef) and node.name=="allocate_output")
    scope={"CausalLMForwardOutput": cls}
    exec(compile(ast.Module([method],type_ignores=[]),str(root/DEEPSEEK),"exec"),scope)
    allocate=scope["allocate_output"]

    class Metadata:
        def __init__(self,tokens): self.tokens=tokens
        def recursive_fn(self,f): return Metadata(f(self.tokens))
        def recursive_copy_(self,src): self.tokens.copy_(src.tokens)
        def get_clean_list(self): return []

    class Stream:
        def wait_stream(self,other): pass
    class Graph:
        def __init__(self,**kwargs): self.replays=0
        def pool(self): return (0,1)
        def replay(self): self.replays+=1

    class Model:
        hidden_size=2
        embed_tokens=ns(weight=torch.empty(3,2,dtype=torch.float32))
        def allocate_output(self,n):
            self.buffer=allocate(self,n)
            return self.buffer
        def __call__(self,*,kv_caches,input_metadata):
            tokens=input_metadata.tokens.float()
            return cls(torch.stack((tokens*2,tokens+1),dim=1))
    envs.DEEPINFER_CUDAGRAPH_BATCH_SIZE_INTERVAL=4
    def capture(tokens):
        model=Model()
        runner=graph.CudaGraphRunner(4)
        with ExitStack() as stack:
            stack.enter_context(patch.object(torch.Tensor,"cuda",lambda x,**kwargs:x.clone()))
            for name,value in {"Stream":Stream,"current_stream":Stream,"stream":lambda *a:nullcontext(),
                               "CUDAGraph":Graph,"graph":lambda *a,**kw:nullcontext()}.items():
                stack.enter_context(patch.object(torch.cuda,name,value))
            runner.capture(model,object(),lambda seqs: Metadata(torch.tensor(tokens)),object())
            require(sorted(runner.graphs)==[1,2,4],"three captured buffer sizes")
            result={}
            for req in (1,2,3,4):
                choice,data=runner.select(req)
                ret=runner.replay(data)
                require(ret is data.output and data.graph.replays>0,"replay output identity")
                require(ret.hidden_states.untyped_storage().data_ptr()==model.buffer.hidden_states.untyped_storage().data_ptr(),
                        "captured outputs do not share one backing tensor")
                result[str(req)]=[choice,ret.hidden_states.tolist()]
            saved=runner.graphs[2].output
            model.buffer.hidden_states[0,0]=77
            result["after_parent_write"]=saved.hidden_states.tolist()
            require(result["after_parent_write"][0][0]==77,"live smaller graph view")
            entries=list(runner.graphs.values())
            runner.destroy()
            result["destroyed"]=runner.graphs is None and all(d.output is None and d.graph is None for d in entries)
            require(result["destroyed"],"destroy left graph/output references")
        return result
    first=capture([10,20,30,40]); changed=capture([10,20,73,40])
    require(first["3"]==[4,[[20,11],[40,21],[60,31],[80,41]]],"padded reference")
    require(changed["3"]==[4,[[20,11],[40,21],[146,74],[80,41]]],"single-row change")
    require(first["1"]==changed["1"] and first["2"]==changed["2"],"smaller views changed")
    return {"capture.original":first,"capture.changed-one-row":changed}


def measure(root, sealed, candidate, furnace):
    sys.path.insert(0,str(root))
    if sys.platform=="darwin" and not hasattr(os,"sched_getaffinity"):
        os.sched_getaffinity=lambda pid:{0}
    os.environ["DEEPINFER_ACCELERATOR"]="nvidia"
    import torch
    import deepinfer
    api=importlib.import_module("deepinfer.model_executor.model_output")
    require(Path(api.__file__).resolve()==root/TARGET and Path(deepinfer.__file__).resolve()==root/"deepinfer/__init__.py","unexpected import root")
    dispatch=Counter(); caller_dispatch=Counter(); starts=Counter()
    in_caller=False
    if candidate:
        host=importlib.import_module("deepinfer.model_executor._model_output_runtime")
        require(Path(host.__file__).resolve()==root/HOST and host._host._DRIVER.resolve()==root/DRIVER,
                "unexpected host or driver")
        previous=api._dao_invoke
        def counted(scope,name,args):
            dispatch[name]+=1
            if in_caller: caller_dispatch[name]+=1
            return previous(scope,name,args)
        api._dao_invoke=counted
        def watch(event,args):
            if event=="subprocess.Popen" and Path(args[0]).resolve()==furnace:
                path=Path(args[1][1]).resolve()
                require(path==root/DRIVER,("wrong driver",path))
                starts[DRIVER]+=1
        sys.addaudithook(watch)
    rows=direct(api.CausalLMForwardOutput,torch)
    in_caller=True
    rows.update(original_caller(sealed,api.CausalLMForwardOutput,torch))
    if candidate:
        require(caller_dispatch=={"CausalLMForwardOutput.narrow":6,"CausalLMForwardOutput.copy_":6},caller_dispatch)
        require(starts[DRIVER]>0,"no furnace started")
    return dict(rows=rows,dispatch=dict(dispatch),caller_dispatch=dict(caller_dispatch),furnace_starts=dict(starts))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ("original","project","furnace","canon","report","worker"):
        p.add_argument("--"+flag,type=Path)
    p.add_argument("--candidate",action="store_true",help=argparse.SUPPRESS)
    p.add_argument("--list-sources",action="store_true")
    args=p.parse_args()
    if args.list_sources:
        print("\n".join(SOURCES))
        return
    if not args.original or not args.report:
        p.error("--original and --report are required")
    original=args.original.resolve()
    furnace=args.furnace or os.environ.get("DEEPINFER_DAO_FURNACE")
    furnace=Path(furnace).resolve() if furnace else None
    if args.worker:
        data=measure(args.worker.resolve(),original,args.candidate,furnace)
        args.report.write_text(json.dumps(data))
        return
    def run(root,output,candidate):
        cmd=[sys.executable,"-I","-B",*([] if __debug__ else ["-O"]),str(Path(__file__).resolve()),
             "--worker",str(root),"--original",str(original),"--report",str(output)]
        env=os.environ.copy()
        if candidate:
            require(furnace and furnace.is_file(),"--furnace or DEEPINFER_DAO_FURNACE required")
            cmd.extend(("--candidate","--furnace",str(furnace)))
            env["DEEPINFER_DAO_FURNACE"]=str(furnace)
        subprocess.run(cmd,cwd=output.parent,env=env,check=True,timeout=150)
        return json.loads(output.read_bytes())
    with tempfile.TemporaryDirectory(prefix="deepinfer-model-output-") as temp:
        expected=run(original,Path(temp)/"sealed.json",False)
        data=dict(cases=len(expected["rows"]),optimized=not __debug__,rows=expected["rows"],
                  sealed_sha256=digest(original/TARGET),sources_sha256={name:digest(original/name) for name in SOURCES},
                  script_sha256=digest(Path(__file__)))
        if args.project:
            project=args.project.resolve()
            actual=run(project,Path(temp)/"port.json",True)
            require(actual['rows'].keys()==expected['rows'].keys(),"observation names")
            for k,v in expected["rows"].items():
                require(actual["rows"][k]==v,(k,v,actual["rows"][k]))
            data.update(verification_ok=True,project_root=str(project),direct_project_import=True,
                        loaded_from=[TARGET,HOST,DRIVER,PROGRAM],product_sha256={p:digest(project/p) for p in (TARGET,HOST,DRIVER,PROGRAM)},
                        furnace_sha256=digest(furnace),**{k:actual[k] for k in ("dispatch","caller_dispatch","furnace_starts")})
        if args.canon: data["canon_sha256"]=digest(args.canon)
        args.report.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n")
        print(json.dumps({k:v for k,v in data.items() if k in ("cases","optimized","verification_ok","dispatch","caller_dispatch","furnace_starts")}))


if __name__=="__main__":
    main()
