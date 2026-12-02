"""Observe the local hidden state and residual from both decoder blocks on each Gloo rank."""

import hashlib
from unittest.mock import patch

import torch
from deepseek_checks import backbone, mirror

FILES = mirror.FILES


def digest(tensor):
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def rank_trial(api, rank):
    norm = backbone.norm
    cls = api.DeepseekDecoderLayer
    original = cls.forward
    observed = []
    # Keep the first layer's output in order to validate the following layer's actual input.
    preceding = None

    def forward(self, hidden_states, kv_cache, input_metadata, residual, **kwargs):
        nonlocal preceding
        # Movable exposes its current reference before the normal forward consumes it.
        raw = hidden_states._value
        assert isinstance(raw, torch.Tensor)
        idx = self.layer_idx
        if idx == 1:
            assert preceding is not None and raw is preceding[0] and residual is preceding[1]
        else:
            assert idx == 0 and residual is None
        pre = raw.clone() if residual is None else raw + residual
        weight = torch.ones(4)
        attn = norm(pre, weight, 0.125) + (idx + 1)
        expect_residual = attn + pre
        expect_hidden = norm(expect_residual, weight, 0.125) * (idx + 1)
        hidden, rem = original(self, hidden_states, kv_cache, input_metadata, residual, **kwargs)
        assert torch.equal(hidden, expect_hidden) and torch.equal(rem, expect_residual)
        preceding = (hidden, rem) if idx == 0 else None
        observed.append({"layer": idx, "local_rows": len(pre), "hidden_sha256": digest(hidden), "residual_sha256": digest(rem)})
        return hidden, rem

    with patch.object(cls, "forward", forward):
        record = mirror.scenario(api._deepseek, rank)
    assert [row["layer"] for row in observed] == [0, 1] * 4 and preceding is None
    assert [row["local_rows"] for row in observed] == [6] * 4 + [8] * 4
    return {**record, "decoder_layers": observed}


def validate(ranks):
    mirror.validate(ranks)
    for report in ranks:
        assert [row["local_rows"] for row in report["decoder_layers"]] == [6] * 4 + [8] * 4
    for a, b in zip(ranks[0]["decoder_layers"], ranks[1]["decoder_layers"], strict=True):
        assert a["hidden_sha256"] != b["hidden_sha256"] and a["residual_sha256"] != b["residual_sha256"]
