"""从真实 DFlash/ConfidenceHead 入口检查对象寿命、并发和缓冲分配失败后的状态。"""
import ast
from concurrent.futures import ThreadPoolExecutor
import gc
import inspect
from pathlib import Path
from threading import Barrier, local
from types import SimpleNamespace
from unittest.mock import patch
import weakref

import torch


def buffer_failure(api):
    """单独复跑疑似13。注入一次分配失败及一次注册重名，实跑后续 driver decode。"""
    def blank():
        owner = api.DFlash.__new__(api.DFlash)
        torch.nn.Module.__init__(owner)
        owner.max_num_seqs = owner.max_MTP_value = owner.dflash_block_size = 2
        owner.enable_confidence = True
        owner.window_size = 4
        owner.output_gpu = owner.output_cpu = owner.decode_graph_runner = None
        return owner

    def error_from(call, kind):
        try:
            call()
        except kind as e:
            return [type(e).__name__, str(e)]
        raise AssertionError(f"expected {kind.__name__}")

    cases = {}
    with api._cpu_storage():
        t = torch.tensor([2], dtype=torch.int32)
        decode = SimpleNamespace(req_cnt=1, first_token_positions=t, driver=SimpleNamespace(last_valid_offset=t, golden_tokens=t))
        cache = SimpleNamespace(swa_block_size_kvstore=4)
        for cause in ("cpu-allocation", "cpu-registration"):
            events = []
            def record(action, ret=None):
                def call(*args, **kw):
                    events.append(action)
                    return ret
                return call
            def sample(hidden, driver, *, out, host_out):
                events.append("sample")
                out.token_ids.fill_(23)
                host_out.token_ids.copy_(out.token_ids)
            def use(owner):
                with patch.object(api, "cp_broadcast_multi_tensor", record("broadcast")):
                    owner.forward_drafts = record("forward", t)
                    owner.sample_drafts = sample
                    return owner.decode_forward(SimpleNamespace(build_dflash_input=record("metadata")), cache, decode)

            owner = blank()
            if cause == "cpu-allocation":
                def failing(*args, **kwargs):
                    assert kwargs["pin_memory"] and kwargs["device"] == "cpu"
                    raise MemoryError("injected pinned CPU allocation failure")
                with patch.object(torch, "empty_like", failing):
                    first = error_from(lambda: use(owner), MemoryError)
            else:
                owner.output_cpu__confidence_rates = "name occupied"
                first = error_from(lambda: use(owner), KeyError)
                del owner.output_cpu__confidence_rates
            assert not events and owner.output_cpu is None
            gpu = owner.output_gpu
            assert gpu is not None
            registered = sorted(owner._buffers)
            expect = ["output_gpu__confidence_rates", "output_gpu__token_ids"]
            if cause == "cpu-registration":
                expect.insert(0, "output_cpu__token_ids")
            assert registered == expect and not owner.state_dict()
            assert owner.allocate_decode_buffers() is None
            assert owner.output_gpu is gpu and owner.output_cpu is None and sorted(owner._buffers) == registered
            downstream = error_from(lambda: use(owner), AttributeError)
            assert "narrow" in downstream[1] and events == ["broadcast", "metadata", "forward"]
            before_reset = events.copy()
            events.clear()
            # Explicitly restore the allocation guard as a controlled recovery.
            owner.output_gpu = None
            result = use(owner)
            assert result.token_ids.tolist() == owner.output_cpu.token_ids[:1].tolist() == [[23, 23]]
            assert result.token_ids.data_ptr() == owner.output_gpu.token_ids.data_ptr()
            assert owner.output_gpu is not gpu and not owner.state_dict() and len(owner._buffers) == 4
            cases[cause] = {"first_error": first, "registered_after_failure": registered, "gpu_retained": True,
                            "cpu_after_retry": None, "decode_error": downstream, "decode_before_error": before_reset,
                            "after_explicit_gpu_reset": {"events": events.copy(), "result": result.token_ids.tolist(),
                                                        "registered": sorted(owner._buffers)}}
    return cases


def generator_lifetime(api):
    class Marker:
        pass
    events, captured, iterators = [], [], []

    class Iterator:
        def __init__(self):
            self.left = 2

        def __iter__(self):
            raise AssertionError("iterator acquired twice")

        def __next__(self):
            events.append("next")
            if self.left == 0:
                raise StopIteration
            self.left -= 1
            return Marker()

    class Tail:
        def __iter__(self):
            events.append("iter")
            it = Iterator()
            iterators.append(weakref.ref(it))
            return it

    class Layers:
        def __len__(self):
            return 4
        def __getitem__(self, sl):
            assert sl == slice(2, None)
            return Tail()

    def save(gen):
        captured.append(gen)
        return False
    def construct():
        owner = api.DFlash.__new__(api.DFlash)
        embedding = Marker()
        refs = [weakref.ref(owner), weakref.ref(embedding)]
        with patch.object(api, "all", save, create=True):
            try:
                owner.__init__(SimpleNamespace(module=SimpleNamespace(module=Layers())),
                               SimpleNamespace(num_hidden_layers=0), embedding, None)
            except NotImplementedError as e:
                assert e.args == ("Only DFlash speculative heads are supported",)
            else:
                raise AssertionError("constructor validated unsupported heads")
        return refs

    refs = construct()
    gc.collect()
    assert not any(ref() is not None for ref in refs) and iterators[0]() is not None
    generator = captured.pop()
    assert inspect.isgenerator(generator) and events == ["iter"]
    assert generator.__name__ == "<genexpr>" and generator.__qualname__ == "DFlash.__init__.<locals>.<genexpr>"
    with patch.object(api, "DFlashNextPredictHeadHC", Marker), ThreadPoolExecutor(1) as pool:
        assert pool.submit(next, generator).result() is True
    with patch.object(api, "DFlashNextPredictHeadHC", type(None)):
        assert next(generator) is False
    assert events == ["iter", "next", "next"]
    generator.close()
    assert generator.gi_frame is None
    gc.collect()
    assert iterators[0]() is None
    return {"events": events, "caller_and_embedding_released": True, "late_type_lookups": [True, False],
            "iterator_released_after_close": True}


def concurrent_calls(api):
    # Each outer constructor calls into the Dao again while evaluating tuple(max(...) for ...).
    barrier, state = Barrier(2), local()
    cls = api.ConfidenceHead
    def traced_max(value, threshold):
        if value == 2.0:
            barrier.wait(timeout=20)
        return max(value, threshold) + state.offset
    def make(offset):
        state.offset = offset
        return list(cls(1, 0, 2, torch.nn.Parameter(torch.ones(1, 1))).temperature)
    with patch.object(api, "ConfidenceHead", None), patch.object(api, "max", traced_max, create=True), \
            patch.object(api.envs, "DEEPINFER_DFLASH_CONFIDENCE_HEAD_TEMPERATURE", (2.0, 3.0)), \
            patch.object(api, "ReplicatedLinear", lambda **kw: torch.nn.Identity()), ThreadPoolExecutor(2) as pool:
        a, b = (pool.submit(make, v) for v in [10, 20])
        temperatures = [a.result(), b.result()]
    assert temperatures == [[12.0,13.0], [22.0,23.0]]
    return {"temperatures": temperatures, "class_cell_survived_module_rebinding": True}


def timer_exit(api):
    events = []
    class Result:
        def __bool__(self):
            events.append("test-truth")
            return True
    class Timer:
        def __enter__(self):
            events.append("enter")
        def __exit__(self, cls, value, tb):
            events.append("error-exit" if value is not None else "normal-exit")
            return Result()
    def replay(decode):
        if decode.fail:
            raise LookupError("replay")
        return result
    result = object()
    owner = api.DFlash.__new__(api.DFlash)
    torch.nn.Module.__init__(owner)
    owner.dflash_block_size = 2
    owner.decode_graph_runner = SimpleNamespace(replay=replay)
    with patch.object(api.cpu_timer, "record", lambda *a, **k: Timer()):
        assert owner.decode_forward(None, None, SimpleNamespace(req_cnt=1, fail=False)) is result
        assert owner.decode_forward(None, None, SimpleNamespace(req_cnt=1, fail=True)) is None
    assert events == ["enter", "normal-exit", "enter", "error-exit", "test-truth"]
    return events


def interface(api):
    rel = Path("deepinfer/model_executor/models/mtp/dflash.py")
    def shape(path):
        records = {}
        def signature(body, prefix):
            for node in body:
                if isinstance(node, ast.ClassDef):
                    signature(node.body, node.name + ".")
                if isinstance(node, ast.FunctionDef):
                    records[prefix + node.name] = [ast.dump(node.args), ast.dump(node.returns),
                            [ast.dump(d) for d in node.decorator_list], ast.get_docstring(node)]
        signature(ast.parse(path.read_bytes()).body, "")
        return records
    a, b = shape(api._sealed_root / rel), shape(Path(api.__file__))
    assert a == b
    return sorted(a)


def timer_error_chain(api):
    outer = OSError("caller")
    body = ValueError("draft")
    closing = ArithmeticError("timer exit")
    saw_body = []
    class Timer:
        def __enter__(self):
            pass

        def __exit__(self, kind, error, tb):
            saw_body.append(error is body and kind is ValueError and tb is not None)
            raise closing

    def fail(*args):
        raise body

    owner = api.DFlash.__new__(api.DFlash)
    api.nn.Module.__init__(owner)
    owner.dflash_block_size = 3
    owner.decode_graph_runner = None
    owner.run_drafts = fail
    with patch.object(api.cpu_timer, "record", lambda *args, **kw: Timer()):
        try:
            raise outer
        except OSError:
            try:
                owner.decode_forward(None, None, SimpleNamespace(req_cnt=2, driver=None))
            except ArithmeticError as error:
                assert error is closing and saw_body == [True] and body.__context__ is outer
                chain = []
                link = error
                while link is not None:
                    chain.append([type(link).__name__, str(link)])
                    link = link.__context__
                return {"exit_received_body": True, "closing_context_is_body": error.__context__ is body,
                        "closing_context_is_caller": error.__context__ is outer, "chain": chain}
            else:
                raise AssertionError("timer exit exception must escape")


def run(api):
    chain = timer_error_chain(api)
    assert chain["closing_context_is_body"] and not chain["closing_context_is_caller"]
    assert chain["chain"] == [["ArithmeticError", "timer exit"], ["ValueError", "draft"], ["OSError", "caller"]]
    return {"interface": interface(api), "generator_lifetimes": generator_lifetime(api),
            "parallel_and_nested": concurrent_calls(api), "timer_exit": timer_exit(api),
            "timer_error_chain": chain, "buffer_failure": buffer_failure(api)}
