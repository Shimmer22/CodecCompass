"""Adaptive post-ViT-delta selection for language partial prefill."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class AdaptiveSelection:
    mask: torch.Tensor
    next_reuse_age: torch.Tensor
    diagnostics: dict


def adaptive_refresh_mask(
    scores: torch.Tensor,
    reuse_age: torch.Tensor,
    *,
    target_score_mass: float = 0.90,
    min_ratio: float = 0.25,
    max_ratio: float = 0.75,
    magnitude_scale: float = 0.25,
    max_reuse_age: int = 8,
) -> AdaptiveSelection:
    """Select a dynamic refresh set from score mass, magnitude, and staleness.

    Score-mass coverage makes broad, nearly uniform changes request more tokens.
    The magnitude gate prevents uniformly tiny numerical noise from doing so.
    Reuse age is a hard correctness safeguard and may take the realized ratio
    above ``max_ratio`` when stale tokens must be refreshed.
    """

    values = scores.detach().float().flatten().clamp_min(0)
    ages = reuse_age.detach().to(device=values.device, dtype=torch.int64).flatten()
    if values.shape != ages.shape:
        raise ValueError(f"score/age shape mismatch: {values.shape} vs {ages.shape}")
    if values.numel() == 0:
        raise ValueError("adaptive selector requires at least one score")
    if not 0 < target_score_mass <= 1:
        raise ValueError("target_score_mass must be in (0, 1]")
    if not 0 <= min_ratio <= max_ratio <= 1:
        raise ValueError("ratios must satisfy 0 <= min_ratio <= max_ratio <= 1")
    if magnitude_scale <= 0:
        raise ValueError("magnitude_scale must be positive")
    if max_reuse_age < 1:
        raise ValueError("max_reuse_age must be at least one")

    count = values.numel()
    sorted_values, sorted_index = torch.sort(values, descending=True, stable=True)
    total = float(sorted_values.sum())
    if total <= 1e-12:
        mass_count = max(1, int(math.ceil(count * min_ratio)))
        mass_ratio = min_ratio
    else:
        cumulative = sorted_values.cumsum(0)
        threshold = target_score_mass * total
        mass_count = int(torch.searchsorted(
            cumulative, torch.tensor(threshold, device=cumulative.device)
        ).item()) + 1
        mass_ratio = mass_count / count

    magnitude = float(values.mean())
    magnitude_gate = 1.0 - math.exp(-magnitude / magnitude_scale)
    desired_ratio = min_ratio + magnitude_gate * (max(mass_ratio, min_ratio) - min_ratio)
    desired_ratio = min(max(desired_ratio, min_ratio), max_ratio)
    desired_count = max(1, int(math.ceil(count * desired_ratio)))

    score_mask = torch.zeros(count, dtype=torch.bool, device=values.device)
    score_mask[sorted_index[:desired_count]] = True
    stale_mask = ages >= max_reuse_age
    mask = score_mask | stale_mask
    next_age = torch.where(mask, torch.zeros_like(ages), ages + 1)

    probability = values / values.sum().clamp_min(1e-12)
    nonzero = probability > 0
    entropy = float(-(probability[nonzero] * probability[nonzero].log()).sum())
    effective_support_ratio = math.exp(entropy) / count
    selected_mass = float(values[mask].sum()) / max(total, 1e-12)
    return AdaptiveSelection(
        mask=mask,
        next_reuse_age=next_age,
        diagnostics={
            "tokens": count,
            "score_mean": magnitude,
            "magnitude_gate": magnitude_gate,
            "effective_support_ratio": effective_support_ratio,
            "mass_target": target_score_mass,
            "mass_required_ratio": mass_ratio,
            "base_refresh_ratio": desired_count / count,
            "stale_forced_tokens": int(stale_mask.sum()),
            "realized_refresh_ratio": float(mask.float().mean()),
            "realized_score_mass": selected_mass,
            "max_reuse_age_before": int(ages.max()),
            "max_reuse_age_after": int(next_age.max()),
        },
    )
