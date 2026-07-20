"""Fast model-independent checks for the TempCompass adapter."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLTextConfig
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLTextModel


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from multiframe_core import adjacent_frame_partial_prefill, extract_choice, full_prefill  # noqa: E402


def tiny_model() -> Qwen2_5_VLTextModel:
    torch.manual_seed(11)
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


def test_full_refresh_matches_native() -> None:
    model = tiny_model()
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    embeddings = model.embed_tokens(input_ids)
    positions = torch.arange(6).view(1, 1, 6).expand(3, 1, 6)
    frames = (torch.tensor([1, 2]), torch.tensor([3, 4]))
    native = full_prefill(model, embeddings, torch.ones_like(input_ids), positions, frames)
    partial = adjacent_frame_partial_prefill(
        model,
        embeddings,
        positions,
        frames,
        (torch.ones(2, dtype=torch.bool), torch.ones(2, dtype=torch.bool)),
    )
    assert torch.allclose(native.first_log_probs, partial.first_log_probs, atol=2e-5, rtol=2e-5)
    for expected, actual in zip(native.layers, partial.layers):
        assert torch.allclose(expected[0], actual[0], atol=2e-5, rtol=2e-5)
        assert torch.allclose(expected[1], actual[1], atol=2e-5, rtol=2e-5)


def test_choice_parser() -> None:
    assert extract_choice("A") == "A"
    assert extract_choice("(c).") == "C"
    assert extract_choice("Option B") == "B"
    assert extract_choice("unknown") is None


if __name__ == "__main__":
    test_full_refresh_matches_native()
    test_choice_parser()
    print("passed 2 tests")
