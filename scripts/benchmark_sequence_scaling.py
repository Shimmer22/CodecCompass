"""Measure how packed pruning scales when full-attention sequence length grows."""

from __future__ import annotations

import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import torch
from transformers import AutoProcessor

from run_vit_probe import (
    DEFAULT_VIDEO,
    ROOT,
    benchmark,
    decode_pair_and_mvs,
    load_vision_tower,
    prepare_layout,
    run_variant,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--frame-index", type=int, default=1)
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--temporal-steps", default="1,2,4,8")
    parser.add_argument("--keep-ratios", default="0.75,0.5,0.25,0.125")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/sequence_scaling.json")
    return parser.parse_args()


def evenly_spaced_mask(groups_per_step: int, steps: int, keep_ratio: float, device) -> torch.Tensor:
    keep = max(1, round(groups_per_step * keep_ratio))
    one = torch.zeros(groups_per_step, dtype=torch.bool, device=device)
    ids = torch.linspace(0, groups_per_step - 1, steps=keep, device=device).round().long().unique()
    one[ids] = True
    return one.repeat(steps)


def main():
    args = parse_args()
    device = torch.device("cuda")
    _, image, _, _ = decode_pair_and_mvs(args.video, args.frame_index)
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True, use_fast=False)
    batch = processor.image_processor(
        images=[image], min_pixels=224 * 224, max_pixels=224 * 224, return_tensors="pt"
    )
    raw_one = batch["pixel_values"].to(device)
    base_grid = batch["image_grid_thw"].to(device)
    groups_per_step = int(base_grid[0, 1] * base_grid[0, 2]) // 4
    model = load_vision_tower(args.model, device)
    autocast = torch.autocast("cuda", dtype=torch.float16)
    records = []
    with torch.inference_mode(), autocast:
        for steps in [int(item) for item in args.temporal_steps.split(",")]:
            raw = raw_one.repeat(steps, 1)
            grid = base_grid.clone()
            grid[0, 0] = steps
            groups, rotary, window_index, cu_window = prepare_layout(model, raw, grid)
            full_mask = torch.ones(groups.shape[0], dtype=torch.bool, device=device)
            full = benchmark(
                lambda: run_variant(model, groups, rotary, window_index, cu_window, full_mask, "full"),
                device,
                args.warmup,
                args.repeats,
            )
            variants = []
            for ratio in [float(item) for item in args.keep_ratios.split(",")]:
                mask = evenly_spaced_mask(groups_per_step, steps, ratio, device)
                timing = benchmark(
                    lambda: run_variant(model, groups, rotary, window_index, cu_window, mask, "compact"),
                    device,
                    args.warmup,
                    args.repeats,
                )
                timing["speedup_vs_full"] = full["median_ms"] / timing["median_ms"]
                variants.append(
                    {
                        "requested_keep_ratio": ratio,
                        "actual_keep_ratio": float(mask.float().mean()),
                        "kept_patches": int(mask.sum()) * 4,
                        "timing": timing,
                    }
                )
            records.append(
                {
                    "temporal_steps": steps,
                    "full_patches": int(groups.shape[0]) * 4,
                    "full_timing": full,
                    "compact": variants,
                }
            )
    result = {
        "model": args.model,
        "gpu": torch.cuda.get_device_name(device),
        "grid_per_step": base_grid[0].tolist(),
        "full_attention_blocks": list(model.fullatt_block_indexes),
        "records": records,
        "note": "Synthetic repeated content isolates sequence-length effects; masks are packed into dense tensors before attention.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
