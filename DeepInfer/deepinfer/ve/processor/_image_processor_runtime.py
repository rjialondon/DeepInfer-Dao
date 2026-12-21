"""Object and binary64 operations for the Dao image planner. No pixel data crosses the pipe."""
from contextlib import ExitStack
import importlib.util
import math
import operator
import os
import threading
from pathlib import Path


def _load(name):
    path = Path(__file__).resolve().parents[2] / "model_executor/models/v4_modules" / (name + ".py")
    spec = importlib.util.spec_from_file_location(__name__ + "." + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_host = _load("_attn_runtime")
_cache = _load("_cross_layer_runtime")
_timeout = "DEEPINFER_DAO_IMAGE_PROCESSOR_TIMEOUT_MS"
_host._DRIVER = Path(__file__).with_name("image_processor.dao").resolve()
_host._TIMEOUT_SETTINGS[_host._DRIVER.name] = _timeout

# Keep pop/reinsert and store/evict indivisible across pipe round trips.
_cache_lock = threading.RLock()


def _after_fork():
    global _cache_lock
    _cache_lock = threading.RLock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


_BINARY = dict(add=operator.add, sub=operator.sub, mul=operator.mul, div=operator.floordiv,
               ratio=operator.truediv, pow=operator.pow, min=min, ceil_div=lambda a, b: math.ceil(a / b))
_COMPARE = dict(gt=operator.gt, lt=operator.lt, le=operator.le)
_UNARY = dict(sqrt=math.sqrt, floor=math.floor, int=int)
_NUMERIC = {
    "expanded_image_token_len": ("n_llm_h", "n_llm_w"),
    "downsampled_seqlens": ("n_vit_w", "n_vit_h", "downsample_ratio"),
    "_layout_from_pixels": ("best_width", "best_height", "patch_size", "downsample_ratio"),
    "solve_resize_ratio": ("height", "width", "patch_size", "downsample_ratio", "max_n_token"),
    "safe_resize": ("height", "width", "best_height", "best_width", "patch_size", "downsample_ratio", "max_n_token"),
    "compute_image_layout": ("width", "height", "patch_size", "downsample_ratio", "max_n_token",
                             "min_pixels", "max_wh_ratio"),
}


def _defer(api, owner, image_input, metadata):
    _, width, height, crop, tokens = metadata
    target = width, height

    def image_tensor_loader():
        return api["_dao_invoke"](api, "image_tensor_loader",
                                  dict(self=owner, image_input=image_input, target=target))

    return dict(images=[api["ImageTensorLoader"](image_tensor_loader)],
                images_spatial_crop=crop, mm_token_type=tokens)


class _Frame:
    def __init__(self, namespace, arguments):
        self.api = namespace
        self.args = arguments
        self.obj = arguments.get("self")
        self.refs = {"nil": None, "quarter": .25, "half": .5}

    def wire(self, value):
        if type(value) is int and -(1 << 62) <= value < (1 << 62):
            return value
        if value is None:
            return "nil"
        key = f"@{len(self.refs)}"
        self.refs[key] = value
        return key

    def unwire(self, value):
        if isinstance(value, list):
            return self.api["ImageLayout"](*map(self.unwire, value))
        return self.refs[value] if isinstance(value, str) else value

    def inputs(self, name):
        args, obj = self.args, self.obj
        if name in _NUMERIC:
            return (args[key] for key in _NUMERIC[name])
        if name == "load_image_anyres":
            width, height = args["image_size"]
            return (width, height, args["patch_size"], args["downsample_ratio"],
                    args["max_n_token"], args["min_pixels"], args["max_wh_ratio"])
        if name == "ImageProcessorAnyRes.estimate_num_tokens":
            image = args["image"]
            return (image.width, image.height, obj.patch_size, obj.downsample_ratio,
                    obj.max_n_token, obj.min_pixels, obj.max_wh_ratio)
        if name == "ImageProcessorAnyRes._is_stretched":
            return args["width"], args["height"], obj.max_wh_ratio
        if name == "ImageProcessorAnyRes._prepare_image":
            return (int(bool(args["stretch"])),)
        return ()

    def request(self, op, *params):
        api, args, obj, refs = self.api, self.args, self.obj, self.refs
        if op in _BINARY:
            return self.wire(_BINARY[op](*map(self.unwire, params)))
        if op == "ge":
            # _is_stretched exposes the comparison result, including NumPy scalar types.
            return self.wire(operator.ge(*map(self.unwire, params)))
        if op in _COMPARE:
            return int(bool(_COMPARE[op](*map(self.unwire, params))))
        if op in _UNARY:
            return self.wire(_UNARY[op](self.unwire(params[0])))
        if op == "assert":
            raise AssertionError(*params)
        if op == "assign":
            setattr(obj, params[0], args[params[0]])
        elif op == "missing":
            return int(args[params[0]] is None)
        elif op == "clear":
            setattr(obj, params[0], None)
        elif op == "call_loader":
            refs["result"] = obj.image_tensor_loader()
        elif op == "boolean":
            refs["result"] = bool(params[0]) if isinstance(params[0], int) else self.unwire(params[0])
        elif op == "lookup":
            self.layout = self.unwire(params[0])
            self.contexts.enter_context(_cache_lock)
            self.cache = api["_load_image_anyres_cache"]
            refs["result"] = self.cache.get(self.layout)
            return int(refs["result"] is not None)
        elif op == "promote":
            self.cache.pop(self.layout)
            self.cache[self.layout] = refs["result"]
        elif op == "crop":
            self.crop = api["torch"].tensor([list(map(self.unwire, params))], dtype=api["torch"].int64)
        elif op == "start":
            self.tokens = [api["TokenType"][params[0]]]
        elif op == "row":
            self.row = [api["TokenType"][params[0]]] * self.unwire(params[1])
        elif op == "repeat":
            self.row.append(api["TokenType"][params[0]])
            self.tokens.extend(self.row * self.unwire(params[1]))
        elif op == "end":
            self.tokens.append(api["TokenType"][params[0]])
            self.tensor = api["torch"].tensor(self.tokens, dtype=getattr(api["torch"], params[1]))
        elif op == "token_count":
            return self.tensor.shape[0]
        elif op == "store":
            layout = self.layout
            self.cache[layout] = refs["result"] = (layout.num_tokens, layout.best_width, layout.best_height,
                                                     self.crop, self.tensor)
            return len(self.cache)
        elif op == "capacity":
            return self.wire(api["_LOAD_IMAGE_ANYRES_CACHE_SIZE"])
        elif op == "popitem":
            self.cache.popitem(last=bool(params[0]))
        elif op == "open":
            stream = self.contexts.enter_context(api["io"].BytesIO(args["data"]))
            self.image = api["Image"].open(stream)
        elif op == "decode":
            self.image.load()
        elif op == "convert":
            refs["result"] = self.image.convert(params[0])
        elif op == "all_resized":
            return int(all(isinstance(item, api["ResizedImage"]) for item in args["images"]))
        elif op == "flatten":
            self.raw = api["torch"].cat([item.pixels.reshape(params[0]) for item in args["images"]])
        elif op == "sizes":
            x, y = params
            self.sizes = [(item.pixels.shape[x], item.pixels.shape[y]) for item in args["images"]]
        elif op == "pack":
            sizes = api["torch"].tensor(self.sizes, dtype=getattr(api["torch"], params[0]))
            refs["result"] = {"images_raw": self.raw, "images_input_size": sizes}
        elif op == "contain":
            try:
                self.image = api["ImageOps"].contain(args["image"], args["target"])
            except ValueError:
                return 1
            return 0
        elif op == "resize":
            self.image = args["image"].resize(args["target"])
        elif op == "copy_pixels":
            refs["result"] = api["ResizedImage"](api["torch"].from_numpy(api["np"].asarray(self.image).copy()))
        elif op == "metadata":
            image = args["image_input"]
            self.metadata = api["load_image_anyres"](
                image_size=(image.width, image.height), patch_size=obj.patch_size, max_n_token=obj.max_n_token,
                downsample_ratio=obj.downsample_ratio, min_pixels=obj.min_pixels, max_wh_ratio=obj.max_wh_ratio)
        elif op == "defer":
            refs["result"] = _defer(api, obj, args["image_input"], self.metadata)
        elif op == "decode_binary":
            self.image = api["decode_image"](args["image_input"].binary)
            self.width, self.height = self.image.size
        elif op == "mismatch":
            key, = params
            return int(bool(getattr(args["image_input"], key) != getattr(self, key)))
        elif op == "warn":
            print(params[0].format(self.image.width, self.image.height, *args["target"]))
        elif op == "stretch":
            self.stretch = obj._is_stretched(self.width, self.height)
        elif op == "prepare":
            refs["result"] = obj._prepare_image(self.image, args["target"], stretch=self.stretch)
        else:
            raise RuntimeError(f"Unknown image processor request: {op}")
        return 1

    def run(self, name, session):
        values = [self.wire(x) for x in self.inputs(name)]
        with ExitStack() as self.contexts:
            session.send([name, int(__debug__), values + [0] * (7 - len(values))])
            while True:
                op, *params = session.receive()
                if op == "return":
                    value, = params
                    return self.unwire(value)
                session.send([self.request(op, *params)])


def _invoke(namespace, name, arguments):
    state = _host._ACTIVE
    level = getattr(state, "level", 0)
    session = _host._borrow(level)
    state.level = level + 1
    try:
        return _Frame(namespace, arguments).run(name, session)
    except BaseException:
        session.close()
        raise
    finally:
        state.level = level


def invoke(namespace, name, arguments):
    state = _host._ACTIVE
    if getattr(state, "level", 0):
        return _invoke(namespace, name, arguments)
    idle = _cache._setting("DEEPINFER_DAO_IMAGE_PROCESSOR_IDLE_MS", 1500, 0)
    settings = (os.getenv("DEEPINFER_DAO_FURNACE"), os.getenv(_timeout, "120000"))
    if not hasattr(state, "idle_key"):
        state.idle_key = object()
    key = state.idle_key
    state.pool = _cache._idle.take(key, settings, idle)
    reuse = 0
    try:
        result = _invoke(namespace, name, arguments)
        reuse = idle / 1000
        return result
    finally:
        pool = getattr(state, "pool", {})
        state.pool = {}
        _cache._idle.release(key, settings, pool, reuse)
