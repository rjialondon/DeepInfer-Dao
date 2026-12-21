"""Keep tokenizer objects, checkpoint paths and vocabulary mappings on the caller's thread."""
from contextlib import closing
import importlib.util
import json
import os
from pathlib import Path

_path = Path(__file__).resolve().parents[1] / "model_executor/models/v4_modules/_attn_runtime.py"
_spec = importlib.util.spec_from_file_location(__name__ + "._transport", _path)
_host = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_host)
_host._DRIVER = Path(__file__).with_name("tokenizer.dao").resolve()
_host._TIMEOUT_SETTINGS[_host._DRIVER.name] = "DEEPINFER_DAO_TOKENIZER_TIMEOUT_MS"


def _load(api, args, refs, op, *values):
    name = args["tokenizer_name"]
    if op == "compatibility":
        config = Path(name) / "config.json"
        default, = values
        mode = json.loads(config.read_text()).get("tokenizer_compatibility", default) if config.is_file() else default
        refs["mode"] = mode
        # Keep the original value for diagnostics, even for malformed Unicode or non-strings.
        return int(mode == default)
    if op == "mode_is":
        return int(refs["mode"] == values[0])
    if op == "unsupported":
        raise ValueError(f"Unsupported tokenizer_compatibility: {refs['mode']!r}")
    if op == "require_file":
        path = os.path.join(name, values[0])
        if not os.path.isfile(path):
            raise FileNotFoundError(f"HF tokenizer file not found: {path}")
    elif op == "get_tokenizer_config":
        refs["config"] = api["get_tokenizer_config"](str(name), **args["kwargs"])
        return int("auto_map" in refs["config"])
    elif op == "load_class":
        key, index = values
        module, cls = refs["config"]["auto_map"][key][index].split(".")
        refs["cls"] = api["load_class_from_file"](os.path.join(str(name), module + ".py"), cls)
    elif op == "select":
        refs["cls"] = api[values[0]]
    elif op == "from_pretrained":
        refs["tokenizer"] = refs["cls"].from_pretrained(
            name, *args["args"], trust_remote_code=args["trust_remote_code"],
            tokenizer_revision=args["tokenizer_revision"], **args["kwargs"])
    else:
        raise RuntimeError(f"Unknown tokenizer loader request: {op}")
    return 1


def _fix(api, refs, op, *values):
    obj = refs["tokenizer"]
    if op == "get_vocab":
        refs["vocab"] = obj.get_vocab()
    elif op in ("matches", "id_matches"):
        field, expected = values
        return int(not (getattr(obj, field + ("_id" if op == "id_matches" else "")) != expected))
    elif op == "pad_vocab":
        return int(not (refs["vocab"].get(api["_RELEASE_PAD_TOKEN"]) != values[0]))
    elif op == "pad_alias":
        return int(obj.pad_token in (obj.eos_token, api["_RELEASE_PAD_TOKEN"]))
    elif op == "configurable_bos":
        return int(getattr(obj, "add_bos_token", None) in (False, True))
    elif op == "no_eos":
        return int(getattr(obj, "add_eos_token", None) is False)
    elif op == "spans":
        refs["spans"] = api["_RELEASE_MM_SPAN_TOKENS"]
        return len(refs["spans"])
    elif op == "contains":
        refs["token"] = refs["spans"][values[0]]
        return int(refs["token"] in refs["vocab"])
    elif op == "existing":
        refs["actual"] = refs["vocab"][refs["token"]]
        return int(not (refs["actual"] != values[0]))
    elif op == "size":
        return len(obj)
    elif op in ("wrong_existing", "wrong_new"):
        actual, expected = (refs["actual"], values[0]) if op == "wrong_existing" else values
        raise ValueError(f"Unsupported HF tokenizer multimodal token layout: {refs['token']} would have id {actual}, expected {expected}")
    elif op == "bos_enabled":
        return int(bool(obj.add_bos_token))
    elif op == "enable_bos":
        obj.add_bos_token = True
    elif op == "pad_changed":
        return int(bool(obj.pad_token != api["_RELEASE_PAD_TOKEN"]))
    elif op == "set_pad":
        obj.pad_token = api["_RELEASE_PAD_TOKEN"]
    elif op == "register":
        obj.add_tokens([refs["spans"][i] for i in values[0]], special_tokens=True)
    elif op == "encode_empty":
        return int(not (obj.encode("", add_special_tokens=True) != [values[0]]))
    elif op == "converted":
        index, expected = values
        return int(not (obj.convert_tokens_to_ids(refs["spans"][index]) != expected))
    elif op == "log":
        repairs, count = values
        api["logger"].info("Configured HF tokenizer BOS/PAD and multimodal token policy: %s",
                           "; ".join(item.format(count) for item in repairs))
    elif op == "error":
        raise ValueError(values[0])
    else:
        raise RuntimeError(f"Unknown tokenizer fixup request: {op}")
    return 1


def invoke(api, name, args):
    # Checkpoint loading is infrequent. Close each child before calling the next public entry.
    executable = os.getenv("DEEPINFER_DAO_FURNACE")
    if not executable:
        raise RuntimeError("set DEEPINFER_DAO_FURNACE to the Dao executable")
    refs = {"tokenizer": args.get("tokenizer")}
    with closing(_host._Session(executable)) as session:
        session.send([name])
        while True:
            op, *values = session.receive()
            if op == "return":
                result, = values
                break
            reply = (_load(api, args, refs, op, *values) if name == "get_hf_tokenizer"
                     else _fix(api, refs, op, *values))
            session.send([reply])
    if result == "_apply_release_fixups":
        return api[result](refs["tokenizer"])
    if result == "tokenizer":
        return refs["tokenizer"]
    raise RuntimeError(f"Unknown tokenizer return: {result}")
