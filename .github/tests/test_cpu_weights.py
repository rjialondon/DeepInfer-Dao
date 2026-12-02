"""Exercise the checked-out DeepInfer HF loader on CPU with two on-disk shards."""
import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from deepinfer.hugging_face import load_covered_params, model_params, prepare_hf_coverage, validate_hf_shapes
from deepinfer.hugging_face.weights import INDEX_FILE


def test_shared_expert_weights_across_two_shards(tmp_path):
    first = "layers.0.ffn.shared_experts.w1.weight"
    second = "layers.0.ffn.shared_experts.w3.weight"
    one = torch.tensor([[1.25, -2.0]], dtype=torch.float32)
    three = torch.tensor([[-4.0, 7.5], [3.5, 0.0]], dtype=torch.float32)
    save_file({first: one}, tmp_path / "a.safetensors")
    save_file({"model." + second: three}, tmp_path / "b.safetensors")
    index = {second: "b.safetensors", first: "a.safetensors"}
    index_file = tmp_path / INDEX_FILE
    index_file.write_text(json.dumps({"weight_map": index}))

    name = "module.module.1.experts.shared_experts.0.linear1.weight"
    model = torch.nn.Module()
    branch = model
    for component in name.split(".")[:-1]:
        child = torch.nn.Module()
        branch.add_module(component, child)
        branch = child
    weight = torch.nn.Parameter(torch.full((3, 2), float("nan")))
    branch.register_parameter("weight", weight)
    cfg = SimpleNamespace(num_hidden_layers=1)
    coverage = prepare_hf_coverage(cfg, hf_dir=tmp_path)
    assert coverage.tensors == {name: (first, second)}
    validate_hf_shapes(model_params(model), coverage, hf_dir=tmp_path)
    stats = load_covered_params(model, coverage, hf_dir=tmp_path)
    assert stats["params"] == 1
    assert weight.detach().tolist() == [[1.25, -2.0], [-4.0, 7.5], [3.5, 0.0]]

    index["missing.weight"] = "a.safetensors"
    index_file.write_text(json.dumps({"weight_map": index}))
    with pytest.raises(ValueError, match="not present in any shard") as caught:
        prepare_hf_coverage(cfg, hf_dir=tmp_path)
    assert "missing.weight" in str(caught.value)
