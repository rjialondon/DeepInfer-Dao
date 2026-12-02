"""Bind YOCO's nested functions and filtered iteration to the existing Dao transport."""
import ast
from functools import lru_cache
import importlib.util
import keyword
from pathlib import Path
from types import CodeType, FunctionType

_directory = Path(__file__).resolve().parent
_shared = _directory.parent / "_decoder_layer_runtime.py"
_spec = importlib.util.spec_from_file_location(__name__+"._transport", _shared)
_transport = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_transport)
_host = _transport._host
_host._DRIVER = _directory / "_yoco_driver.dao"

def _ident(name):
    if not name.isidentifier() or keyword.iskeyword(name):
        raise ValueError("invalid local name in YOCO instruction")
    return name

def _annotation(text):
    if text is None:
        return ""
    expr = ast.parse(text,mode="eval")
    allowed = (ast.Expression, ast.Name, ast.Load, ast.Attribute, ast.BinOp, ast.BitOr, ast.Constant)
    if any(not isinstance(node, allowed) for node in ast.walk(expr)):
        raise ValueError("unsupported local annotation in YOCO instruction")
    return ast.unparse(expr)

def _cells(names):
    return "(lambda: (" + ", ".join(map(_ident,names)) + ",))" if names else "(lambda: ())"

def _code(parent, name):
    return next(c for c in parent.co_consts if isinstance(c,CodeType) and c.co_name==name)

@lru_cache
def _definition(entry, parameters, captures, annotations):
    owner, _, name = entry.rpartition(".")
    name = _ident(name)
    annotated = []
    for parameter, annotation in zip(parameters,annotations[:-1],strict=True):
        annotated.append(_ident(parameter) + (": "+_annotation(annotation) if annotation else ""))
    returns = " -> "+_annotation(annotations[-1]) if annotations[-1] else ""
    args = ", ".join(f"{p!r}: {p}" for p in parameters)
    bindings = "{" + args + (", " if args else "") + "None: "+_cells(captures) + "}"
    src = (f"def bind({', '.join(captures)}):\n"
           f"    def {name}({', '.join(annotated)}){returns}:\n"
           f"        return _dao_invoke(globals(), {entry!r}, {bindings})\n"
           f"    return {name}")
    outer = _code(compile(src,"<YOCO Dao local>","exec",dont_inherit=True),"bind")
    return outer, owner+".<locals>."+name

def _local(namespace, registers, entry, parameters, captures, annotations):
    factory, qualname = _definition(entry, tuple(parameters),tuple(captures),tuple(annotations))
    # Let the interpreter create annotations at the same stage as a nested def on this version.
    template = FunctionType(factory,namespace)(*([None]*len(captures)))
    code = template.__code__.replace(co_qualname=qualname)
    cells = tuple(registers.capture(name) for name in code.co_freevars)
    func = FunctionType(code,namespace,closure=cells)
    if hasattr(template,"__annotate__"):
        func.__annotate__ = template.__annotate__
    else:
        func.__annotations__ = template.__annotations__
    return func


@lru_cache
def _generator_code(entry, item, captures, targets):
    target = ", ".join(map(_ident, targets))
    value = "("+target+",)" if len(targets)>1 else target
    bindings = "{"+repr(item)+": "+value+", None: "+_cells(captures)+"}"
    # The comprehension's first argument is the iterator already acquired by Dao.
    # Only the zero/one result transport is unpacked here. The Dao entry filters and evaluates the row.
    src = (f"def bind({', '.join(captures)}):\n"
           f"    return (pending.pop() for {target} in () for pending in "
           f"([*_dao_invoke(globals(), {entry!r}, {bindings})],) if pending)")
    outer = _code(compile(src,"<YOCO Dao generator>","exec",dont_inherit=True),"bind")
    return _code(outer,"<genexpr>").replace(co_qualname=entry.rpartition(".")[0]+".<locals>.<genexpr>")


class _YocoFrame(_host._Frame):
    def block(self,instructions):
        start = 0
        for index,row in enumerate(instructions):
            if row[0] not in ("local_function","filtered_generator","tuple_from"):
                continue
            if index>start:
                super().block(instructions[start:index])
            if row[0]=="tuple_from":
                _,dest,src=row
                self.reg[dest]=tuple(self.reg[src])
                start=index+1
                continue
            if not isinstance(self.reg,_transport._CellRegisters):
                self.reg = _transport._CellRegisters(self.reg)
            if row[0]=="local_function":
                _,dest,entry,args,captures,annotations=row
                self.reg[dest] = _local(self.namespace,self.reg,entry,args,captures,annotations)
            else:
                _,dest,entry,iterator,item,captures,target_spec=row
                targets=tuple(target_spec)
                code = _generator_code(entry,item,tuple(captures),targets)
                cells = tuple(self.reg.capture(name) for name in code.co_freevars)
                generator = FunctionType(code,self.namespace,closure=cells)
                self.reg[dest] = generator(self.reg[iterator])
            start=index+1
        return super().block(instructions[start:]) if start<len(instructions) else ["ok"]


_host._Frame = _YocoFrame
invoke = _transport.invoke
_close_sessions = _transport._close_sessions
