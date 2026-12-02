"""Exercise both decoder classes inside the Worker, including one physical draft-cache intervention."""
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from deepseek_checks import stack as deepseek_stack
from worker_checks import feedback


STORE = "deepinfer/model_executor/layers/tilelang_ops/dflash.py"
FILES = [*deepseek_stack.FILES, STORE]


class MainAttention(nn.Module):
    def forward(self, *, hidden_states, kv_cache, input_metadata, hidden_states_bf16):
        current = hidden_states.move()
        assert hidden_states_bf16.move() is current
        meta = input_metadata
        ids = meta.input_ids.long()
        assert torch.equal(current, torch.nn.functional.one_hot(ids, 16).bfloat16())
        rows = []
        for req, fresh, end in zip(meta.seq_ids, ids.split(meta.q), meta.k, strict=True):
            start = end - len(fresh)
            history = kv_cache.tokens[req, :end]
            history[start:] = fresh
            assert (history >= 0).all()
            encoded = torch.nn.functional.one_hot(history, 16).float()[None, None]
            queries = torch.zeros(1, 1, len(fresh), 16)
            causal = torch.arange(end)[None, :] <= torch.arange(start, end)[:, None]
            output = torch.nn.functional.scaled_dot_product_attention(
                queries, torch.zeros_like(encoded), encoded, attn_mask=causal)
            expected = torch.stack([history[:n].bincount(minlength=16) / n for n in range(start + 1, end + 1)])
            torch.testing.assert_close(output[0, 0], expected)
            rows.append(output[0, 0])
        return torch.cat(rows).bfloat16()


class MainMLP(nn.Module):
    def forward(self, normed, bf16, input_metadata):
        assert bf16 is normed
        return normed.roll(1, dims=-1) * 24 - 12


class DraftAttention(nn.Module):
    def __init__(self, writer, score, change_key, trace):
        super().__init__()
        self.writer, self.score = writer, score
        self.change_key, self.trace = change_key, trace

    def update_main_cache(self, **kwargs):
        self.writer(**kwargs)
        cache = kwargs["kv_cache"]
        if self.change_key and len(cache.writes) == 2:
            assert cache.writes[-1] == [[18, 33], [3, 9]]
            before = cache.draft_keys.clone()
            cache.draft_keys[18].copy_(before[18].roll(1))
            changed = (before != cache.draft_keys).any(dim=1).nonzero().flatten().tolist()
            assert changed == [18]
            self.trace["intervention"] = {
                "written": cache.writes[-1], "changed_rows": changed,
                "before": before[[18, 33]].argmax(-1).tolist(),
                "after": cache.draft_keys[[18, 33]].argmax(-1).tolist(),
            }

    def forward_drafts(self, *, draft_hiddens, kv_cache, input_metadata):
        windows = input_metadata.dflash_kv_index
        assert torch.equal(windows[::2], windows[1::2])
        slots = windows[::2, 3].long()
        keys = kv_cache.draft_keys[slots]
        ids = keys.argmax(-1)
        assert torch.equal(keys, torch.nn.functional.one_hot(ids, 16).bfloat16())
        read = [slots.tolist(), ids.tolist()]
        kv_cache.reads.append(read)
        self.trace["read_slots"].append(read)
        targets = ((ids[:, None] + torch.tensor([2, 4])) % 16).flatten()
        logits = self.score(targets)
        if not self.change_key:
            assert torch.equal(logits, draft_hiddens)
        return logits


class DraftMLP(nn.Module):
    def forward(self, hidden, bf16, metadata):
        assert hidden is bf16
        return hidden.clone()


class ReachedThirdSample(Exception):
    """The fixed baseline schedule is defined through its fourth step; the changed run ends at the third sample."""


def make_layer(cls):
    obj = cls.__new__(cls)
    nn.Module.__init__(obj)
    return obj


@contextmanager
def wired(api, change_key):
    deep = api._deepseek
    assert deep.DeepseekDecoderLayer is api.DeepseekDecoderLayer and deep._dflash._decoder is api
    old_build = deepseek_stack.build_fixture
    store = feedback.method(api._sealed_root, STORE, "dflash_input_store_ref", {"torch": torch})
    trace = {"read_slots": [], "samples": []}

    def build(deep, sampler, draft, cache):
        model = old_build(deep, sampler, draft, cache)
        main = make_layer(api.DeepseekDecoderLayer)
        main.layer_idx, main.engram, main.dflash_input_index = 0, None, 0
        main.num_mlp_layers = main.num_prefill_mlp_layers = 1
        main.yoco_captures_shared_hidden = False
        main.self_attn, main.mlp = MainAttention(), MainMLP()

        def attn_norm(x, residual, hook):
            assert residual is None and hook is None
            return x, x, SimpleNamespace(residual=x)

        def ffn_norm(context, residual):
            return residual.residual, residual.residual, context

        main.attn_norm_forward, main.ffn_norm_forward = attn_norm, ffn_norm
        model.model.layers = nn.ModuleList([main])

        leaf = make_layer(api.DFlashDecoderLayer)
        leaf.layer_idx = 7
        leaf.self_attn = DraftAttention(draft.layers[0].update_main_cache, draft.embed_tokens.score, change_key, trace)
        leaf.mlp = DraftMLP()

        def draft_norm(x, residual):
            assert residual is None
            return x, x, None

        leaf.attn_norm_forward = draft_norm
        leaf.ffn_norm_forward = lambda x, residual: (x, x, torch.zeros_like(x))
        draft.layers = nn.ModuleList([leaf])
        return model

    sample = deep.DeepseekForCausalLM.sample

    def observe(*args, **kwargs):
        ids = kwargs["input_metadata"].seq_ids
        expected_order = ([1, 2], [1, 2], [2, 1], [1, 2])[len(trace["samples"])]
        assert list(ids) == expected_order
        result = sample(*args, **kwargs)
        observation = {"final": result.token_ids.tolist()}
        if getattr(result.predict_tokens, "token_ids", None) is not None:
            observation["drafts"] = result.predict_tokens.token_ids.tolist()
        if result.num_accepted_tokens_gpu is not None:
            observation["accepted"] = result.num_accepted_tokens_gpu.tolist()
        trace["samples"].append(observation)
        if change_key and len(trace["samples"]) == 3:
            raise ReachedThirdSample()
        return result

    timer = feedback.Timer()
    with patch.object(deepseek_stack, "build_fixture", build), patch.multiple(
            api, get_enable_timer_layer=lambda i: (i, i, [i]), cuda_timer=timer, cuda_graph_timer=timer,
            dflash_input_store=store), patch.object(deep.DeepseekForCausalLM, "sample", observe):
        yield trace


def baseline(api, native, deferred):
    with wired(api, change_key=False) as trace:
        record = deepseek_stack.one(api._deepseek, native, deferred, 2)
    assert trace["read_slots"] == record["draft_reads"]
    assert [s["final"] for s in trace["samples"]] == [s["final"] for s in record["outputs"]]
    return record


def change_one_key(api, native, deferred, baseline):
    with wired(api, change_key=True) as trace:
        try:
            deepseek_stack.one(api._deepseek, native, deferred, 2)
        except ReachedThirdSample:
            pass
        else:
            raise AssertionError("The changed draft key did not reach the third sample")
    first, second, third = trace["samples"]
    untouched = baseline["outputs"]
    assert first["final"] == untouched[0]["final"] == [3, 9]
    assert second["final"] == untouched[1]["final"] == [4, 10]
    assert trace["intervention"]["before"] == [3, 9] and trace["intervention"]["after"] == [4, 9]
    assert trace["read_slots"][0] == [[18, 33], [4, 9]]
    assert untouched[1]["drafts"] == [[5, 7], [11, 13]] and second["drafts"] == [[6, 8], [11, 13]]
    assert untouched[2]["ids"] == [2, 1] and untouched[2]["accepted"] == [1, 1]
    assert untouched[2]["final"] == [12, 6] and third["final"] == [12, 5]
    assert third["accepted"] == [1, 0]
    assert baseline["draft_reads"][1] == [[35, 20], [11, 5]]
    assert trace["read_slots"][1] == [[35, 19], [11, 4]]
    return trace


def run(api, native):
    modes = (("immediate", False), ("deferred", True))
    normal = {name: baseline(api, native, deferred) for name, deferred in modes}
    for field in ("draft_reads", "draft_writes", "outputs", "attention_cache", "histories"):
        assert normal["immediate"][field] == normal["deferred"][field], field
    controls = {name: change_one_key(api, native, deferred, normal[name]) for name, deferred in modes}
    assert controls["immediate"] == controls["deferred"]
    return {**normal, "changed_one_key": controls}
