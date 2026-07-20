"""Model-independent checks for the adaptive post-ViT-delta selector."""

from __future__ import annotations

import sys
from pathlib import Path

import torch


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from adaptive_selector import adaptive_refresh_mask  # noqa: E402


def select(scores, ages=None, **kwargs):
    if ages is None:
        ages = torch.zeros(len(scores), dtype=torch.int64)
    return adaptive_refresh_mask(torch.tensor(scores), ages, **kwargs)


def test_uniform_change_requests_more_tokens_than_concentrated_change() -> None:
    uniform = select([1.0] * 8, magnitude_scale=0.01)
    concentrated = select([7.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], magnitude_scale=0.01)
    assert uniform.mask.sum() == 6  # capped at 75%
    assert concentrated.mask.sum() == 2  # 25% floor
    assert uniform.diagnostics["effective_support_ratio"] > concentrated.diagnostics["effective_support_ratio"]


def test_tiny_uniform_noise_stays_at_minimum_budget() -> None:
    result = select([0.0] * 8)
    assert result.mask.sum() == 2
    assert result.diagnostics["magnitude_gate"] == 0.0


def test_staleness_forces_refresh_beyond_score_budget() -> None:
    ages = torch.tensor([8, 0, 0, 0, 0, 0, 0, 8])
    result = select([0.0] * 8, ages=ages, max_reuse_age=8)
    assert result.mask[0] and result.mask[-1]
    assert result.next_reuse_age[0] == 0 and result.next_reuse_age[-1] == 0
    assert result.diagnostics["stale_forced_tokens"] == 2


if __name__ == "__main__":
    test_uniform_change_requests_more_tokens_than_concentrated_change()
    test_tiny_uniform_noise_stays_at_minimum_budget()
    test_staleness_forces_refresh_beyond_score_budget()
    print("passed 3 tests")
