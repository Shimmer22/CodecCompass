"""Fast correctness tests for delta-guided partial prefill."""

from __future__ import annotations

import torch
from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLTextConfig
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLTextModel

from partial_prefill_core import (
    active_positions,
    capture_full_prefill,
    causal_mask_for_positions,
    partial_prefill,
    topk_mask,
)


def test_topk_and_active_positions() -> None:
    scores = torch.tensor([0.1, 0.9, 0.3, 0.2])
    selected = topk_mask(scores, 0.5)
    assert selected.tolist() == [False, True, True, False]
    positions = active_positions(torch.tensor([1, 2, 3, 4]), selected, 6)
    assert positions.tolist() == [0, 2, 3, 5]


def test_non_contiguous_causal_mask() -> None:
    mask = causal_mask_for_positions(torch.tensor([0, 3, 5]), 6, torch.float32)[0, 0]
    assert torch.isfinite(mask[0, 0])
    assert mask[0, 1] < -1e20
    assert torch.isfinite(mask[1, :4]).all()
    assert (mask[1, 4:] < -1e20).all()
    assert torch.isfinite(mask[2]).all()


def tiny_model() -> Qwen2_5_VLTextModel:
    torch.manual_seed(7)
    config = Qwen2_5_VLTextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        rope_scaling={"rope_type": "default", "mrope_section": [1, 1, 2]},
    )
    return Qwen2_5_VLTextModel(config).eval()


def test_full_refresh_and_identical_reuse_match_native_prefill() -> None:
    model = tiny_model()
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    image_positions = torch.tensor([1, 2, 3, 4])
    attention_mask = torch.ones_like(input_ids)
    positions = torch.arange(input_ids.shape[1]).view(1, 1, -1).expand(3, 1, -1)
    embeds = model.embed_tokens(input_ids)
    native = capture_full_prefill(model, embeds, attention_mask, positions, image_positions)

    refreshed = partial_prefill(model, embeds, positions, native, torch.ones(4, dtype=torch.bool))
    reused = partial_prefill(model, embeds, positions, native, torch.zeros(4, dtype=torch.bool))
    assert torch.allclose(refreshed.first_log_probs, native.first_log_probs, atol=2e-5, rtol=2e-5)
    assert torch.allclose(reused.first_log_probs, native.first_log_probs, atol=2e-5, rtol=2e-5)
    for expected, actual in zip(native.layers, refreshed.layers):
        assert torch.allclose(expected[0], actual[0], atol=2e-5, rtol=2e-5)
        assert torch.allclose(expected[1], actual[1], atol=2e-5, rtol=2e-5)


if __name__ == "__main__":
    test_topk_and_active_positions()
    test_non_contiguous_causal_mask()
    test_full_refresh_and_identical_reuse_match_native_prefill()
    print("passed 3 tests")
