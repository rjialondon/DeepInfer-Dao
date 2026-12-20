"""Exercise the actual prompt-logprob binding compiled by check_scheduler.py."""
import hashlib
import random
import struct
from types import SimpleNamespace


def verify_delivery(native_source):
    # The isolated sampler and model matrices compile the original scheduling ABI.
    # Pin the replacement separately. The scheduler suite actually executes both.
    for name, expected in {
        "process_output.hpp": "dac9bbbe04008db91aded1b8760efef55027a66377f4d33a0c9421c95275119a",
        "process_output.dao": "9ccf6efd63789cf2dd8df77f77e2402a9e6deb03863b9d7f8849023ad77ffaeb",
    }.items():
        path = native_source / "csrc/engine" / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected prompt history implementation: {path}")


def metadata(engine, length=4, k=4, prompt=True):
    data = engine.SequenceData(list(range(length)))
    params = SimpleNamespace(temperature=0., top_p=1., top_k=-1, seq_seed=0, top_logprobs=0,
                             prompt_logprobs=True, first_n_token_no_eos=0, eos_id=2, ignore_eos=False)
    return engine.SequenceMetadata("r", 1, prompt, data, data, None, params, [0], 1, k, 0, [], [])


def bits(row):
    return None if row is None else [struct.pack(">d", v).hex() for v in row]


def observe(engine):
    update = engine.update_prompt_logprobs
    history = engine._test_history
    a, b, c = metadata(engine, k=2), metadata(engine), metadata(engine, prompt=False)
    assert update([], []) == []
    assert update([a, b, c], [None, [], None]) == [[], [], []]
    assert (history(a), history(b), history(c)) == (None, [], None)
    assert update([a], [[-1., -2.]]) == [[]]
    engine._test_advance(a, 4)
    last = update([a, b, a], [[-3.], None, [-4.]])
    assert last == [[-1., -2., -3.], [], [-1., -2., -3., -4.]]
    assert update([a, a], [None, []]) == [[], last[-1]]
    assert update([metadata(engine, length=0, k=0)], [[7.]]) == [[7.]]
    errors = []
    for rows, values, detail in [
        ([a], [], "seq_metadata_list.size() == prompt_logprobs.size()"),
        ([], [[7.]], "seq_metadata_list.size() == prompt_logprobs.size()"),
        ([a, c, b], [[5.], [6.], [7.]], "seq_metadata->prompt_tokens != nullptr"),
    ]:
        try:
            update(rows, values)
        except RuntimeError as exc:
            assert detail in str(exc), str(exc)
            errors.append(str(exc).splitlines()[0].split(" (CHECK FAILED")[0])
        else:
            raise AssertionError(detail)
    partial = [history(row) for row in (a, b, c)]
    assert partial == [last[-1] + [5.], [], [6.]]
    assert update([a], [[]]) == [partial[0]]
    assert update([c], [None]) == [[]] and history(c) == [6.]

    special = [struct.unpack(">d", bytes.fromhex(v))[0] for v in
               ("8000000000000000", "0000000000000001", "7ff0000000000000",
                "fff0000000000000", "7ff8000000000042", "3fd3333333333334")]
    assert bits(update([b], [special])[0]) == bits(history(b)) == bits(special)
    long_row = [i / -19 for i in range(8193)]
    assert bits(update([b], [long_row])[0]) == bits(special + long_row)

    rng = random.Random(147)
    pool = [metadata(engine) for _ in range(5)]
    expected = [None] * len(pool)
    trace = hashlib.sha256()
    for _ in range(96):
        keys = rng.choices(range(len(pool)), k=rng.randrange(1, 10))
        lengths = [rng.randrange(1, 6) for _ in pool]
        for row, k in zip(pool, lengths):
            engine._test_advance(row, k)
        chunks = [None if rng.randrange(4) == 0 else [rng.random() for _ in range(rng.randrange(4))] for _ in keys]
        result = update([pool[key] for key in keys], chunks)
        reference = []
        for key, chunk in zip(keys, chunks):
            if chunk is not None:
                expected[key] = (expected[key] or []) + chunk
            reference.append(expected[key] if chunk is not None and lengths[key] >= 4 else [])
        assert result == reference and [history(row) for row in pool] == expected
        for row in result:
            trace.update(struct.pack(">I", len(row)))
            trace.update(struct.pack(f">{len(row)}d", *row))
    return dict(last=last, partial=partial, errors=errors, special=bits(special), long_row=len(long_row),
                random_batches=96, trace=trace.hexdigest())


def post_process(engine, project):
    """Use the checkout's ModelRunner method with real pybind metadata and a CPU timer observer."""
    import ast
    import importlib.util
    import torch

    worker = project / "deepinfer/worker"
    path = worker / "model_runner.py"
    cls = next(item for item in ast.parse(path.read_text()).body if isinstance(item, ast.ClassDef) and item.name == "ModelRunner")
    method = next(item for item in cls.body if isinstance(item, ast.FunctionDef) and item.name == "post_process")
    calls = []
    scope = dict(torch=torch, update_prompt_logprobs=engine.update_prompt_logprobs,
                 envs=SimpleNamespace(DEEPINFER_ZERO_OVERHEAD_SCHEDULING=True),
                 cuda_timer=SimpleNamespace(flush_out=lambda non_blocking: calls.append(["flush", non_blocking])))
    runtime = None
    if (worker / "_model_runner_runtime.py").is_file():
        spec = importlib.util.spec_from_file_location("prompt_runner", worker / "_model_runner_runtime.py")
        runtime = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runtime)
        scope["_dao_invoke"] = runtime.invoke
    exec(compile("from __future__ import annotations\n" + ast.unparse(method), str(path), "exec"), scope)
    row = metadata(engine, k=2)
    def step(driver, prompt, scores):
        output = SimpleNamespace(prompt_logprobs=[scores], post_funcs=[lambda: calls.append(["post"])])
        scope["post_process"](SimpleNamespace(is_driver_worker=driver), [row], output, prompt)
        assert not output.post_funcs
        return output.prompt_logprobs

    try:
        rows = [step(True, True, [-1., -2.]), step(False, True, [7.]), step(True, False, [8.])]
        engine._test_advance(row, 4)
        rows.append(step(True, True, [-3.]))
        assert rows == [[[]], [[7.]], [[8.]], [[-1., -2., -3.]]]
        assert engine._test_history(row) == [-1., -2., -3.]
        assert calls == [["post"], ["flush", True]] * 4
        return dict(rows=rows, calls=calls)
    finally:
        if runtime:
            runtime._transport._close_sessions()
