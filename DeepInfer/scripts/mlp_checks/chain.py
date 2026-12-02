"""Compare the original decoder with an actual attention, MQA indexer and expert layer."""
from contextlib import ExitStack
from unittest.mock import patch

import torch

from index_attention_checks.decoder import scenario
from .numerics import Fixture


def run(mlp, index):
    decoder = index._attention._fixture_decoder_layer
    class SmallExperts(Fixture):
        hidden = 4
        intermediate = 16

    results = {}
    for prompt in (False, True):
        for variant in ("unrestricted", "restricted"):
            expert = SmallExperts(mlp)
            seen = []
            with expert.patches(), ExitStack() as stack:
                model = expert.layer()
                def before_experts(layer, args):
                    hidden, bf16, md = args
                    assert hidden is bf16
                    md.gate_force_random = md.gate_force_random_cp = None
                    md.valid_token_mask = torch.ones(len(bf16), dtype=torch.bool)
                    md.images_seq_mask = torch.tensor([False, True])
                    expected, ids, weights = expert.expected(bf16, md)
                    seen.append({"input": bf16.float().tolist(), "expected": expected.float().tolist(),
                                 "ids": ids.tolist(), "weights": weights.tolist()})
                def after_experts(layer, args, out):
                    row = seen[-1]
                    assert row["expected"] == out.float().tolist() and expert.gate_result[0].tolist() == row["ids"]
                    row["actual"] = out.float().tolist()
                stack.callback(model.register_forward_pre_hook(before_experts).remove)
                stack.callback(model.register_forward_hook(after_experts).remove)
                # Build the fixture's small attention layer normally and insert the actual expert
                # module in its standard slot immediately before the sealed decoder forward.
                def attach(layer, args):
                    if isinstance(layer, decoder.DeepseekDecoderLayer):
                        assert isinstance(model, decoder.DeepseekMoE)
                        layer.mlp = model
                stack.enter_context(patch.object(decoder, "DeepseekMoE", mlp.DeepseekMoE))
                stack.callback(torch.nn.modules.module.register_module_forward_pre_hook(attach).remove)
                result = scenario(index, prompt=prompt, variant=variant)
            stages = result["stages"]
            assert len(seen) == len(stages) == 2
            for row, stage in zip(seen, stages, strict=True):
                assert stage["output"] == row["actual"] and row["actual"] != row["input"]
                row["slots"] = stage["mqa_topk"]
                row["attention_core"] = stage["core"]
            results[f"{'prefill' if prompt else 'decode'}/{variant}"] = seen
        phase = "prefill" if prompt else "decode"
        free, limited = (results[phase + "/" + k] for k in ("unrestricted","restricted"))
        assert free[0] == limited[0]
        assert all(free[1][k] != limited[1][k] for k in ("slots", "input", "actual"))
    return results
