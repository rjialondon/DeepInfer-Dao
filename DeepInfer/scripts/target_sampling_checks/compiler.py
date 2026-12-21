"""Compare the original xgrammar compiler facade, its native cache and the builder path."""
import re
from types import SimpleNamespace as NS
from unittest.mock import patch


def require(condition, detail):
    if not condition:
        raise AssertionError(detail)


def failure(fn, *args, native=False):
    try:
        fn(*args)
    except Exception as error:
        cause = error.__cause__
        message = str(error)
        if cause is None:
            return [type(error).__name__, message, None]
        inner = str(cause)
        require(message.endswith(inner) and cause is error.__context__, (message, inner))
        if native:
            # Only the leading native clock may differ between processes.
            prefix = message[:-len(inner)]
            inner = re.sub(r"^\[\d{2}:\d{2}:\d{2}\] ", "[clock] ", inner)
            message = prefix + inner
        return [type(error).__name__, message, type(cause).__name__, inner]
    raise AssertionError("expected a compiler error")


def settings(disabled, limit):
    return NS(DEEPINFER_XGRAMMAR_DISABLE_CACHE=disabled, DEEPINFER_XGRAMMAR_CACHE_LIMIT_BYTES=limit)


def config_cases(c, tokens):
    rows = []
    for disabled, limit in [(True, 0), (True, 64), (False, -1), (False, 0), (False, 1),
                            (False, 1048575), (False, 1048576), (False, 3145727), (False, 2**80+7)]:
        logs, calls = [], []

        def construct(**kwargs):
            calls.append([kwargs["tokenizer_info"] is tokens, kwargs["cache_enabled"],
                          kwargs["max_threads"], kwargs["cache_limit_bytes"]])
            return NS(clear_cache=lambda: None)

        log = NS(info=lambda msg: logs.append(["info", msg]),
                 warning=lambda msg, *args: logs.append(["warning", msg, list(args)]))
        with patch.object(c, "logger", log), patch.object(c, "envs", settings(disabled, limit)), \
             patch.object(c, "InnerCompiler", construct):
            compiler = c.XGrammarCompiler(tokens, num_threads=3)
            require(calls == [[True, not disabled, 3, limit]], calls)
            require((logs[0][0] == "warning") == (not disabled and limit <= 0), logs)
            rows.append([compiler.vocab_size, compiler.disable_cache, compiler.cache_limit_bytes, calls, logs])
            compiler.close()
    return rows


def lifecycle(c, tokens):
    events = []
    obj = object.__new__(c.XGrammarCompiler)
    obj.clear()
    obj.close()

    def broken(*args, **kwargs):
        events.append("failed")
        raise ValueError("bad constructor")

    with patch.object(c, "InnerCompiler", broken), patch.object(c, "envs", settings(False, 123)):
        problem = failure(obj.__init__, tokens, 4)
        events.append([problem, obj.vocab_size, obj.cache_limit_bytes, obj.disable_cache, obj.inner_compiler is None])

    def fail_clear():
        events.append("clear")
        raise LookupError("clear failed")

    handle = obj.inner_compiler = NS(clear_cache=fail_clear)
    events.append(failure(obj.close))
    require(obj.inner_compiler is handle, "failed clear detached handle")
    obj.__del__()
    require(obj.inner_compiler is handle, "destructor detached after error")
    handle.clear_cache = lambda: events.append("clean")
    obj.__del__()
    obj.close()
    obj.clear()
    require(obj.inner_compiler is None and events[-1] == "clean", events)
    return events


def dispatch_cases(c):
    obj = object.__new__(c.XGrammarCompiler)
    schema, grammar = object(), object()
    calls = []

    def compile_json(value, **kwargs):
        calls.append(["json", value is schema, kwargs])
        return grammar

    def compile_regex(value):
        calls.append(["regex", value is schema])
        raise ValueError("bad pattern")

    def compile_grammar(value):
        calls.append(["ebnf", value is schema])
        raise TypeError("bad grammar")

    obj.inner_compiler = NS(compile_json_schema=compile_json, compile_regex=compile_regex,
                            compile_grammar=compile_grammar, clear_cache=lambda: None)
    require(obj.dispatch_and_compile("json", schema) is grammar, "grammar identity changed")
    require(calls == [["json", True, {"strict_mode": True}]], calls)

    class Exploding:
        def __eq__(self, other):
            raise RuntimeError("comparison failed")

    rows = [failure(obj.dispatch_and_compile, kind, schema) for kind in
            ("regex", "ebnf", "JSON", None, Exploding())]
    obj.close()
    rows.append(failure(obj.dispatch_and_compile, "regex", "ab"))
    return dict(calls=calls, errors=rows)


def native_cases(c, tokens):
    import xgrammar as x
    rows = {}
    for disabled in (False, True):
        with patch.object(c, "envs", settings(disabled, 16*1024*1024)):
            compiler = c.XGrammarCompiler(tokens, 2)
        inner = compiler.inner_compiler
        sizes = [inner.get_cache_size_bytes()]
        for kind, schema, text in (("json", '{"type":"boolean"}', "true"), ("regex", "ab", "ab"),
                                   ("ebnf", 'root ::= "ab"', "ab")):
            for _ in range(2):
                ctx = compiler.dispatch_and_compile(kind, schema)
                matcher = x.GrammarMatcher(ctx)
                for token in [ord(ch)-32 for ch in text]+[95]:
                    require(matcher.accept_token(token), (kind, token))
                require(matcher.is_terminated(), kind)
                sizes.append(inner.get_cache_size_bytes())
        require((sizes[-1] == 0) == disabled, sizes)
        compiler.clear()
        sizes.append(inner.get_cache_size_bytes())
        require(sizes[-1] == 0 and compiler.inner_compiler is inner, sizes)
        compiler.dispatch_and_compile("regex", "ab")
        sizes.append(inner.get_cache_size_bytes())
        compiler.close()
        sizes.append(inner.get_cache_size_bytes())
        require(compiler.inner_compiler is None and sizes[-1] == 0, sizes)
        rows["disabled" if disabled else "enabled"] = sizes
    compiler = c.XGrammarCompiler(tokens, 1)
    rows["errors"] = [failure(compiler.dispatch_and_compile, kind, schema, native=True)
                      for kind, schema in (("regex", "["), ("json", "{"), ("ebnf", "root ::="))]
    require(all(item[2] == "RuntimeError" for item in rows["errors"]), rows)
    compiler.close()
    return rows


def builder_cases():
    from tokenizers import Tokenizer, models, decoders
    from transformers import PreTrainedTokenizerFast
    from deepinfer.structure_output.so_matcher_builder import SOMatcherBuilder

    vocab = {chr(i+32): i for i in range(95)} | {"<eos>": 95}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<eos>"))
    tokenizer.decoder = decoders.ByteLevel()
    builder = SOMatcherBuilder(PreTrainedTokenizerFast(tokenizer_object=tokenizer, eos_token="<eos>"), 96, 95)
    rows = []
    try:
        for kind, schema, sample in (("json", '{"type":"boolean"}', "true"), ("regex", "a(b|c)", "ac"),
                                     ("ebnf", 'root ::= "ab"', "ab")):
            future = builder.build(dict(schema_type=kind, schema=schema), [vocab[ch] for ch in sample[:-1]])
            result = future.result()
            require(not result.is_aborted(), result.aborted_msg)
            rows.append([kind, result.tokens_in_matcher, result.accept_token(vocab[sample[-1]]),
                         result.accept_token(95), result.finished()])
            require(all(rows[-1][2:]), rows)
            future.release()
        bad = builder.build(dict(schema_type="missing", schema="ab"))
        rows.append([bad.result().aborted_msg, failure(bad.task.result)])
        bad.release()
    finally:
        builder.shutdown()
    return rows


def check(tokens):
    import deepinfer.structure_output.compiler as c
    return dict(config=config_cases(c, tokens), lifecycle=lifecycle(c, tokens),
                dispatch=dispatch_cases(c), native=native_cases(c, tokens), builder=builder_cases())
