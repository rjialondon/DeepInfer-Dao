"""Offline differential test for HF loading, release-token layout and the LLMEngine constructor."""
import argparse
import ast
import errno
from collections import Counter
from hashlib import sha256
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
from unittest.mock import patch

HF = Path("deepinfer/hugging_face")
ENGINE = Path("deepinfer/engine/llm_engine.py")
SOURCE = "a2a205fa71bd6e7f1ad7656ab1a7e15817eaef042f91a50218e69fe0f1e5dc23"
ENGINE_SOURCE = "3ce932c13858116eca7169bf4f4ef4dae573d3a82997f3e8c83d3591fc3c881c"
PRODUCT = ("tokenizer.py", "tokenizer.dao", "_tokenizer_runtime.py")
ENTRIES = ("get_hf_tokenizer", "_apply_release_fixups")
BOS, EOS, PAD = "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜▁pad▁｜>"
SPANS = [f"<|place_holder_mm_span_{i:04d}|>" for i in range(21)]


def require(condition, detail):
    if not condition:
        raise AssertionError(detail)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def capture(fn):
    try:
        return ["ok", fn()]
    except Exception as e:
        return [type(e).__name__, str(e)]


class Probe:
    def __init__(self, prefix=0):
        self.bos_token, self.eos_token, self.pad_token = BOS, EOS, EOS
        self.bos_token_id, self.eos_token_id = 0, 1
        self.add_bos_token, self.add_eos_token = False, False
        self.vocab = {BOS: 0, EOS: 1, PAD: 2, **{s: 129280+i for i, s in enumerate(SPANS[:prefix])}}
        self.size = 129280 + prefix
        self.trace = []
        self.fault = None

    def get_vocab(self):
        self.trace.append("vocab")
        return self.vocab.copy()

    def __len__(self):
        self.trace.append("size")
        return self.size

    @property
    def pad_token_id(self):
        self.trace.append("pad_id")
        return -1 if self.fault == "pad" else self.vocab.get(self.pad_token)

    def add_tokens(self, tokens, *, special_tokens):
        self.trace.append(["add", tokens, special_tokens])
        for i, token in enumerate(tokens):
            self.vocab[token] = self.size
            self.size += 1
            if self.fault == "partial" and i == 1:
                raise RuntimeError("interrupted registration")

    def encode(self, text, *, add_special_tokens):
        self.trace.append(["encode", text, add_special_tokens])
        return [] if self.fault == "encode" else [0]

    def convert_tokens_to_ids(self, token):
        self.trace.append(token)
        return -1 if token == self.fault else self.vocab[token]


def fixups(m, logs):
    rows = {}

    def run(name, probe, **changes):
        vars(probe).update(changes)
        logs.clear()
        answer = capture(lambda: m._apply_release_fixups(probe) is probe)
        rows[name] = [answer, getattr(probe, "add_bos_token", None), probe.pad_token, probe.size,
                      probe.vocab.copy(), probe.trace.copy(), logs.copy()]

    for n in range(22):
        run(f"prefix_{n}", Probe(n))
    run("unchanged", Probe(21), add_bos_token=True, pad_token=PAD)
    for key, bad in (("bos_token", "bad"), ("bos_token_id", 1), ("eos_token", "bad"), ("eos_token_id", 0),
                     ("pad_token", "bad"), ("add_bos_token", None), ("add_eos_token", 0)):
        run(key, Probe(), **{key: bad})
    run("numeric_bos", Probe(), add_bos_token=0)
    for name in ("add_bos_token", "add_eos_token"):
        probe = Probe()
        delattr(probe, name)
        run("missing_" + name, probe)
    probe = Probe()
    del probe.vocab[PAD]
    run("missing_pad", probe)
    for n in (129279, 129281):
        run(f"wrong_size_{n}", Probe(), size=n)
    for index in (0, 10, 20):
        probe = Probe(21)
        probe.vocab[SPANS[index]] = 2**80
        run(f"collision_{index}", probe)
        run(f"convert_{index}", Probe(), fault=SPANS[index])
    for fault in ("partial", "encode", "pad"):
        run(fault, Probe(), fault=fault)
    require(rows["collision_20"][1:4] == [False, EOS, 129301], "mutated before validation")
    require(rows["partial"][1:4] == [True, PAD, 129282], "lost partial mutation")
    require(not rows["unchanged"][-1], "unexpected repair")
    return rows


def dispatch(m, logs):
    root = Path("dispatch")
    root.mkdir()
    cfg, tok, meta = (root / name for name in ("config.json", "tokenizer.json", "tokenizer_config.json"))
    rows, calls = {}, []

    def test(label, config=None):
        calls.clear()
        logs.clear()
        def read_config(name, **kwargs):
            calls.append(["config", name, kwargs])
            return config or {}

        def load(name, *args, **kwargs):
            calls.append(["load", type(name).__name__, str(name), args, kwargs])
            return probe

        def factory(kind):
            def from_pretrained(*args, **kwargs):
                calls.append(kind)
                return load(*args, **kwargs)
            return NS(from_pretrained=from_pretrained)

        probe = Probe(21)
        with (patch.object(m, "get_tokenizer_config", read_config),
              patch.object(m, "AutoTokenizer", factory("auto")),
              patch.object(m, "LlamaTokenizerFast", factory("llama"))):
            result = capture(lambda: m.get_hf_tokenizer(root, "extra", trust_remote_code=True,
                             tokenizer_revision="token", revision="model", local_files_only=True) is probe)
        rows[label] = [result, calls.copy(), logs.copy(), probe.add_bos_token, probe.pad_token]

    test("missing_both")
    tok.write_text("{}")
    test("missing_metadata")
    meta.write_text("{}")
    test("default")
    cfg.write_text("{")
    test("invalid_json")
    cfg.write_text("[]")
    test("invalid_config")
    for i, mode in enumerate((None, [], 0, False, "Release", "native\x00", "任意", "release", "native")):
        cfg.write_text(json.dumps({"tokenizer_compatibility": mode}))
        test(f"mode_{i}")
    for i, ref in enumerate(({}, {"AutoTokenizer": []}, {"AutoTokenizer": [None]},
                             {"AutoTokenizer": ["a.b.C"]}, {"AutoTokenizer": ["absent.Local"]})):
        test(f"map_{i}", {"auto_map": ref})
    # importlib makes the missing class file absolute. Validate the whole diagnostic
    # before removing only the scratch prefix for comparison across isolated workers.
    missing = str((root / "absent.py").resolve())
    expected = str(FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), missing))
    require(rows["map_4"][0] == ["FileNotFoundError", expected], rows["map_4"])
    rows["map_4"][0][1] = expected.replace(missing, "dispatch/absent.py")
    require(rows["default"][1][1] == "llama" and rows["mode_8"][1][1] == "auto", rows)
    return rows


def engine(root, checkpoint, m):
    """Execute the unmodified constructor and stop at the first request to start workers."""
    tree = ast.parse((root / ENGINE).read_bytes())
    imports = [n for n in tree.body if isinstance(n, ast.ImportFrom) and n.module == "deepinfer.hugging_face"]
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "LLMEngine")
    init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    scope = dict(EngineType=NS(NORMAL=NS(name="NORMAL")), os=os, Counter=Counter, RequestOutputPool=object,
                 envs=NS(DEEPINFER_ZERO_OVERHEAD_SCHEDULING=False, DEEPINFER_USE_MULTIMODAL_POOL=False),
                 logger=NS(info=lambda msg: None), _get_model_architecture=lambda cfg: object)
    code = "from __future__ import annotations\n" + ast.unparse(ast.Module(body=[*imports, init], type_ignores=[]))
    exec(compile(code, str(root / ENGINE), "exec"), scope)
    require(scope["get_hf_tokenizer"] is m.get_hf_tokenizer, "lazy export did not resolve to the tested entry")

    class StopWorker(Exception):
        pass

    def stop():
        raise StopWorker

    owner = NS(_init_workers=stop)
    model = NS(model="local", tokenizer=str(checkpoint), revision="local", tokenizer_revision="tok",
               dtype="cpu", trust_remote_code=False, max_model_len=16, load_format="auto", seed=1, model_cfg=NS())
    with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}):
        try:
            scope["__init__"](owner, model, NS(), NS(context_parallel_size=1, expert_parallel_size=1, data_parallel_rank=0),
                              NS(stop_preempted_request=False, max_num_batched_tokens=8, max_num_seqs=1, chunked_prefill=False), False)
        except StopWorker:
            return owner.tokenizer, owner.eos_id
    raise AssertionError("engine failed to reach the worker boundary")


def real(root, m, logs):
    from tokenizers import Tokenizer, models

    path = Path("local")
    vocab = {BOS: 0, EOS: 1, PAD: 2, "hello": 3, "<unk>": 4}
    vocab.update({f"x{i}": i for i in range(5, 129280)})
    obj = m.LlamaTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token="<unk>")),
                               bos_token=BOS, eos_token=EOS, pad_token=EOS, add_bos_token=False, add_eos_token=False)
    obj.save_pretrained(str(path))
    logs.clear()
    tok, eos = engine(root, path, m)
    ids = [tok.convert_tokens_to_ids(s) for s in SPANS]
    require(ids == list(range(129280, 129301)), ids)
    require(tok.encode("") == [0] and tok.encode("hello") == [0, 3] and eos == 1 and tok.pad_token_id == 2, ids)
    require(tok.decode([ids[-1]]) == SPANS[-1], "lost span spelling")
    release = [len(tok), tok.encode(""), tok.encode("hello"), tok.pad_token_id, eos, ids, tok.decode([ids[-1]]), logs.copy()]
    logs.clear()
    require(m._apply_release_fixups(tok) is tok and not logs, "fixup was not idempotent")
    config = path / "config.json"
    config.write_text(json.dumps({"model_type": "llama", "tokenizer_compatibility": "native"}))
    native, eos = engine(root, path, m)
    require(not logs and len(native) == 129280 and native.pad_token_id == 1 and native.encode("") == [], len(native))
    # Only load the local class generated here, never any external checkpoint code.
    (path / "local_tokenizer.py").write_text(
        "from transformers import LlamaTokenizerFast\nclass Local(LlamaTokenizerFast):\n    pass\n")
    meta = path / "tokenizer_config.json"
    data = json.loads(meta.read_text())
    data["auto_map"] = {"AutoTokenizer": ["local_tokenizer.Local", None]}
    meta.write_text(json.dumps(data))
    mapped = []
    for mode in ("native", "release"):
        config.write_text(json.dumps({"tokenizer_compatibility": mode}))
        t = m.get_hf_tokenizer(str(path), local_files_only=True)
        mapped.append([type(t).__name__, len(t), t.encode(""), t.pad_token_id])
    require(mapped == [["Local", 129280, [], 1], ["Local", 129301, [0], 2]], mapped)
    return dict(release=release, native=[len(native), native.encode(""), native.pad_token_id, eos], mapped=mapped)


def worker(root, original, furnace):
    if not hasattr(os, "sched_getaffinity"):
        os.sched_getaffinity = lambda pid: {0}
    sys.path.insert(0, str(root))
    starts, calls, logs = [], Counter(), []

    def audit(event, args):
        if event == "subprocess.Popen" and Path(args[0]).resolve() == furnace:
            starts.append(Path(args[1][1]).resolve())
    sys.addaudithook(audit)
    from deepinfer.hugging_face import get_hf_tokenizer
    from deepinfer.hugging_face import tokenizer as m
    require(get_hf_tokenizer is m.get_hf_tokenizer and Path(m.__file__).resolve() == root/HF/"tokenizer.py", m.__file__)
    if root != original:
        from deepinfer.hugging_face import _tokenizer_runtime as rt
        invoke = m._dao_invoke
        require(rt.invoke is invoke and Path(rt.__file__).resolve() == root/HF/"_tokenizer_runtime.py", rt.__file__)
        require(Path(rt._host.__file__).resolve() == root/"deepinfer/model_executor/models/v4_modules/_attn_runtime.py",
                rt._host.__file__)

        def trace(namespace, name, args):
            calls[name] += 1
            return invoke(namespace, name, args)
        m._dao_invoke = trace
    with patch.object(m, "logger", NS(info=lambda *args: logs.append(args))):
        rows = dict(fixups=fixups(m, logs), dispatch=dispatch(m, logs), real=real(root, m, logs),
                    api={name: str(inspect.signature(getattr(m, name))) for name in ENTRIES})
    require(len(starts) == sum(calls.values()), (starts, calls))
    if root != original:
        require(set(starts) == {root/HF/"tokenizer.dao"} and set(calls) == set(ENTRIES), (starts, calls))
    return dict(rows=rows, calls=dict(calls))


def compare(project, original, furnace):
    require(digest(original/HF/"tokenizer.py") == SOURCE and digest(original/ENGINE) == ENGINE_SOURCE, "baseline changed")
    for path in (ENGINE, HF/"__init__.py", Path("deepinfer/load_class.py"), Path("deepinfer/logger.py")):
        require(digest(project/path) == digest(original/path), path)
    env = dict(os.environ, HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", DEEPINFER_ACCELERATOR="nvidia",
               DEEPINFER_DAO_FURNACE=str(furnace))
    observed = []
    for root in (original, project):
        with tempfile.TemporaryDirectory(prefix="tokenizer-") as folder:
            output = Path(folder)/"results.json"
            subprocess.run([sys.executable, "-I", "-B", *([] if __debug__ else ["-O"]), str(Path(__file__).resolve()),
                            "--worker", "--project", root, "--original", original, "--furnace", furnace,
                            "--report", output], check=True, cwd=folder, env=env, timeout=180)
            observed.append(json.loads(output.read_bytes()))
    source, candidate = observed
    rows = source["rows"]
    for group, expected in rows.items():
        actual = candidate["rows"][group]
        for key, value in expected.items():
            require(value == actual.get(key), (group, key, value, actual.get(key)))
        require(actual == expected, group)
    return dict(verification_ok=True, direct_project_import=True, project_root=str(project), optimized=not __debug__,
                source_sha256=SOURCE, engine_sha256=ENGINE_SOURCE, furnace_sha256=digest(furnace),
                product_sha256={str(HF/name): digest(project/HF/name) for name in PRODUCT},
                cases={key: len(rows[key]) for key in ("fixups", "dispatch")}, real=rows["real"], calls=candidate["calls"],
                observations_sha256=sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--furnace", type=Path, default=os.getenv("DEEPINFER_DAO_FURNACE"))
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    result = (worker if args.worker else compare)(args.project.resolve(), args.original.resolve(), args.furnace.resolve())
    args.report.write_text(json.dumps(result, indent=2) + "\n")
