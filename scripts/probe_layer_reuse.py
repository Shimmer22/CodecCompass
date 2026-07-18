"""Explore per-layer hidden/KV reuse policies around Qwen full-attention blocks.

The quality simulator evaluates the exact outputs that dynamic queries would get
from a partial-query implementation. It uses native dense blocks, then replaces
static outputs with cached previous-frame states. This is intentionally a quality
probe, not a claim of wall-clock acceleration with stock PyTorch kernels.
"""

from __future__ import annotations

import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoProcessor

from run_vit_probe import (
    ROOT,
    compare,
    decode_pair_and_mvs,
    group_mask,
    load_vision_tower,
    mv_patch_map,
    prepare_layout,
)


DEFAULT_VIDEO = ROOT.parent / "Codec/data/generalization_videos/ucf101_test10/01_applyeyemakeup.mp4"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--frame-index", type=int, default=11)
    parser.add_argument("--thresholds", default="0.25,1.0,2.0")
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/layer_reuse_probe.json")
    return parser.parse_args()


def position_embeddings(rotary: torch.Tensor):
    flat = rotary.reshape(-1, rotary.shape[-1])
    emb = torch.cat((flat, flat), dim=-1)
    return emb.cos(), emb.sin()


def layer_cu(model, layer_num: int, cu_full: torch.Tensor, cu_window: torch.Tensor):
    return cu_full if layer_num in model.fullatt_block_indexes else cu_window


@torch.inference_mode()
def native_cache(model, groups, rotary, cu_window):
    hidden = groups.reshape(-1, groups.shape[-1])
    pos = position_embeddings(rotary)
    cu_full = torch.tensor([0, hidden.shape[0]], dtype=torch.int32, device=hidden.device)
    cache = [hidden]
    for layer_num, block in enumerate(model.blocks):
        hidden = block(hidden, cu_seqlens=layer_cu(model, layer_num, cu_full, cu_window), position_embeddings=pos)
        cache.append(hidden)
    return cache


def patch_dynamic_mask(selected_raster: torch.Tensor, window_index: torch.Tensor, unit: int):
    selected_window = selected_raster.to(window_index.device)[window_index]
    return selected_window.repeat_interleave(unit)


@torch.inference_mode()
def simulate_policy(
    model,
    current_input,
    previous_cache,
    dynamic,
    pos,
    cu_window,
    policy: str,
    refresh_layer: int | None = None,
    baseline_cache=None,
):
    cu_full = torch.tensor([0, current_input.shape[0]], dtype=torch.int32, device=current_input.device)
    hidden = torch.where(dynamic[:, None], current_input, previous_cache[0])
    checkpoints = []
    full_layers = set(model.fullatt_block_indexes)
    for layer_num, block in enumerate(model.blocks):
        candidate = block(
            hidden,
            cu_seqlens=layer_cu(model, layer_num, cu_full, cu_window),
            position_embeddings=pos,
        )
        if policy == "copy_full":
            recompute_all = True
        elif policy == "partial_all":
            recompute_all = False
        elif policy == "partial_fullatt_only":
            recompute_all = layer_num not in full_layers
        elif policy == "partial_prefix":
            if refresh_layer is None:
                raise ValueError("partial_prefix requires refresh_layer")
            recompute_all = layer_num >= refresh_layer
        else:
            raise ValueError(policy)
        hidden = candidate if recompute_all else torch.where(dynamic[:, None], candidate, previous_cache[layer_num + 1])
        if layer_num in full_layers and baseline_cache is not None:
            checkpoints.append(
                {
                    "after_block": layer_num,
                    "dynamic_cosine": float(
                        F.cosine_similarity(hidden[dynamic].float(), baseline_cache[layer_num + 1][dynamic].float(), dim=-1).mean()
                    ),
                    "static_cosine": float(
                        F.cosine_similarity(hidden[~dynamic].float(), baseline_cache[layer_num + 1][~dynamic].float(), dim=-1).mean()
                    )
                    if (~dynamic).any()
                    else 1.0,
                }
            )
    return hidden, checkpoints


def estimated_compute_fraction(depth: int, keep_ratio: float, policy: str, refresh_layer=None, fullatt_count=4):
    # First-order estimate: partial-query blocks scale with the dynamic-query ratio;
    # full blocks cost 1. It excludes cache traffic and kernel inefficiency.
    if policy == "copy_full":
        partial_blocks = 0
    elif policy == "partial_all":
        partial_blocks = depth
    elif policy == "partial_fullatt_only":
        partial_blocks = fullatt_count
    elif policy == "partial_prefix":
        partial_blocks = int(refresh_layer)
    else:
        raise ValueError(policy)
    return (depth - partial_blocks + partial_blocks * keep_ratio) / depth


def main():
    args = parse_args()
    device = torch.device(args.device)
    previous_image, current_image, mvs, picture_type = decode_pair_and_mvs(args.video, args.frame_index)
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True, use_fast=False)
    batch = processor.image_processor(
        images=[previous_image, current_image],
        min_pixels=224 * 224,
        max_pixels=224 * 224,
        return_tensors="pt",
    )
    grid = batch["image_grid_thw"][0:1].to(device)
    count = int(grid.prod())
    raw_previous = batch["pixel_values"][:count].to(device)
    raw_current = batch["pixel_values"][count:].to(device)
    model = load_vision_tower(args.model, device)
    autocast = torch.autocast("cuda", dtype=torch.float16) if device.type == "cuda" else nullcontext()
    records = []
    with torch.inference_mode(), autocast:
        previous_groups, rotary, window_index, cu_window = prepare_layout(model, raw_previous, grid)
        current_groups, _, _, _ = prepare_layout(model, raw_current, grid)
        previous_cache = native_cache(model, previous_groups, rotary, cu_window)
        baseline_cache = native_cache(model, current_groups, rotary, cu_window)
        pos = position_embeddings(rotary)
        baseline_merged = model.merger(baseline_cache[-1])[torch.argsort(window_index)]
        grid_h, grid_w = int(grid[0, 1]), int(grid[0, 2])
        motion = mv_patch_map(mvs, current_image.size, (grid_h, grid_w))
        policies = [
            ("copy_full", None),
            ("partial_fullatt_only", None),
            ("partial_prefix", 7),
            ("partial_prefix", 15),
            ("partial_prefix", 23),
            ("partial_prefix", 31),
            ("partial_all", None),
        ]
        for threshold in [float(item) for item in args.thresholds.split(",")]:
            selected = group_mask(motion, threshold).to(device)
            dynamic = patch_dynamic_mask(selected, window_index, model.spatial_merge_unit)
            selected_ids = torch.nonzero(selected, as_tuple=False).flatten()
            policy_results = []
            for policy, refresh_layer in policies:
                hidden, checkpoints = simulate_policy(
                    model,
                    current_groups.reshape(-1, current_groups.shape[-1]),
                    previous_cache,
                    dynamic,
                    pos,
                    cu_window,
                    policy,
                    refresh_layer,
                    baseline_cache,
                )
                merged = model.merger(hidden)[torch.argsort(window_index)]
                metrics = compare(baseline_merged[selected_ids], merged[selected_ids])
                fraction = estimated_compute_fraction(
                    len(model.blocks), float(selected.float().mean()), policy, refresh_layer, len(model.fullatt_block_indexes)
                )
                policy_results.append(
                    {
                        "policy": policy,
                        "refresh_layer": refresh_layer,
                        "selected_group_metrics": metrics,
                        "estimated_compute_fraction": fraction,
                        "idealized_speedup": 1.0 / fraction,
                        "full_attention_checkpoints": checkpoints,
                    }
                )
            records.append(
                {
                    "mv_threshold_pixels": threshold,
                    "selected_groups": int(selected.sum()),
                    "total_groups": int(selected.numel()),
                    "keep_ratio": float(selected.float().mean()),
                    "policies": policy_results,
                }
            )
    result = {
        "model": args.model,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "video": str(args.video.resolve()),
        "frame_index": args.frame_index,
        "picture_type": picture_type,
        "grid_thw": grid[0].tolist(),
        "full_attention_blocks": list(model.fullatt_block_indexes),
        "records": records,
        "method_note": (
            "Quality simulation uses native dense blocks, then restores static outputs from the previous-frame per-layer cache. "
            "For dynamic queries this is mathematically equivalent to cached static K/V plus recomputed dynamic Q/K/V, but timing "
            "requires custom partial-query kernels and is therefore reported only as an idealized first-order estimate."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
