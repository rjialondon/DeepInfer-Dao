"""Keep mappings, JSON values, image objects and tensor imports on the caller thread."""
from contextlib import closing
import importlib.util
import json
import os
from pathlib import Path

_path = Path(__file__).resolve().parents[1] / "model_executor/models/v4_modules/_attn_runtime.py"
_spec = importlib.util.spec_from_file_location(__name__ + "._transport", _path)
_host = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_host)
_host._DRIVER = Path(__file__).with_name("processor.dao").resolve()
_host._TIMEOUT_SETTINGS[_host._DRIVER.name] = "DEEPINFER_DAO_PROCESSOR_TIMEOUT_MS"



def _request(api, refs, op, *args):
    config = refs["config"]
    if op == "unset_or_equal":
        key, expected = args
        return int(config.get(key) in (None, expected))
    if op == "unset":
        return int(config.get(args[0]) is None)
    if op == "read":
        with (Path(refs["model_path"]) / args[0]).open() as f:
            refs["hf"] = json.load(f)
    elif op == "matches":
        key, expected = args
        return int(not (refs["hf"].get(key) != expected))
    elif op == "path_error":
        raise ValueError(f'{args[0]}{refs["model_path"]}')
    elif op == "error":
        raise ValueError(args[0])
    elif op == "vision":
        refs["vision"] = refs["hf"][args[0]]
    elif op == "validate":
        api["validate_vision_config"](refs[args[0]])
    elif op == "copy":
        source, key = args
        config[key] = refs[source][key]
    elif op == "normalization":
        channels = (args[0] / args[1],) * 3
        config["image_transform"] = {"mean": channels, "std": channels}
    elif op == "kind":
        return {type(None): "none", int: "int", float: "float"}.get(type(config[args[0]]), "other")
    elif op == "below":
        # Keep floats (including NaN) and arbitrary precision integers off the wire.
        key, limit = args
        return int(config[key] < limit)
    elif op == "invalid":
        key, requirement = args
        raise ValueError(f"HF processor {key} must be {requirement}, got {config[key]!r}")
    elif op == "text":
        import torch
        from deepinfer.ve.processor.image_processor import BasicImageTransform, ImageProcessorAnyRes
        from deepinfer.ve.processor.mm_processor import MMProcessor
        from deepinfer.ve.processor.text_processor import TextTokenProcessor

        refs.update(torch=torch, transform=BasicImageTransform, image=ImageProcessorAnyRes,
                    mm=MMProcessor, text=TextTokenProcessor(), params={})
    elif op == "transform":
        refs["params"]["image_transform"] = refs["transform"](**config[args[0]])
    elif op == "parameter":
        parameter, key = args
        refs["params"][parameter] = config[key]
    elif op == "dtype":
        refs["params"]["dtype"] = getattr(refs["torch"], args[0])
    elif op == "assemble":
        refs["processor"] = refs["mm"](text_token_processor=refs["text"], image_processor=refs["image"](**refs["params"]))
    else:
        raise RuntimeError(f"Unknown processor request: {op}")
    return 1


def invoke(api, name, args):
    executable = os.getenv("DEEPINFER_DAO_FURNACE")
    if not executable:
        raise RuntimeError("set DEEPINFER_DAO_FURNACE to the Dao executable")
    refs = {"none": None, "config": {}, **args}
    with closing(_host._Session(executable)) as session:
        session.send([name])
        while True:
            op, *values = session.receive()
            if op == "return":
                result, = values
                return refs[result]
            session.send([_request(api, refs, op, *values)])
