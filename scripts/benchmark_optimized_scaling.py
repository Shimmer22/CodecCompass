"""Scale the optimized Block31 operator from 216 to 1728 patches."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import torch
from transformers import AutoProcessor

from benchmark_optimized_reuse import make_block_mask, run_optimized_step, transformer_mac_bound
from benchmark_partial_reuse import build_previous_kv
from probe_layer_reuse import DEFAULT_VIDEO, native_cache, patch_dynamic_mask, position_embeddings
from run_vit_probe import (
    ROOT,
    benchmark,
    decode_pair_and_mvs,
    group_mask,
    load_vision_tower,
    mv_patch_map,
    prepare_layout,
    run_variant,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--frame-index", type=int, default=11)
    parser.add_argument("--threshold", type=float, default=2.0)
    parser.add_argument("--temporal-steps", default="1,2,4,8")
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/optimized_reuse_scaling.json")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda")
    previous_image, current_image, vectors, picture_type = decode_pair_and_mvs(args.video, args.frame_index)
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True, use_fast=False)
    batch = processor.image_processor(
        images=[previous_image, current_image], min_pixels=224 * 224,
        max_pixels=224 * 224, return_tensors="pt",
    )
    base_grid = batch["image_grid_thw"][0:1].to(device)
    per_frame = int(base_grid.prod())
    raw_previous = batch["pixel_values"][:per_frame].to(device)
    raw_current = batch["pixel_values"][per_frame:].to(device)
    motion = mv_patch_map(
        vectors, current_image.size, (int(base_grid[0, 1]), int(base_grid[0, 2]))
    )
    selected_one = group_mask(motion, args.threshold).to(device)
    model = load_vision_tower(args.model, device)
    records = []
    torch.cuda.reset_peak_memory_stats()

    for temporal in [int(item) for item in args.temporal_steps.split(",")]:
        grid = base_grid.clone()
        grid[0, 0] = temporal
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            previous_groups, rotary, window_index, cu_window = prepare_layout(
                model, raw_previous.repeat(temporal, 1), grid
            )
            current_groups, _, _, _ = prepare_layout(
                model, raw_current.repeat(temporal, 1), grid
            )
            previous_cache = native_cache(model, previous_groups, rotary, cu_window)
            pos = position_embeddings(rotary)
            previous_kv = build_previous_kv(model, previous_cache, pos)
            selected = selected_one.repeat(temporal)
            dynamic = patch_dynamic_mask(selected, window_index, model.spatial_merge_unit)
            window_mask = make_block_mask(dynamic, cu_window)
            full = benchmark(
                lambda: run_variant(
                    model, current_groups, rotary, window_index, cu_window, selected, "full"
                ), device, args.warmup, args.repeats,
            )
            optimized = benchmark(
                lambda: model.merger(run_optimized_step(
                    model, current_groups, dynamic, previous_cache, previous_kv, pos, window_mask
                )[0][-1]), device, args.warmup, args.repeats,
            )
            bound = transformer_mac_bound(model, dynamic, cu_window)
            records.append({
                "temporal_steps": temporal,
                "patches": int(dynamic.numel()),
                "keep_ratio": float(dynamic.float().mean()),
                "full_ms": full["median_ms"],
                "optimized_ms": optimized["median_ms"],
                "measured_speedup": full["median_ms"] / optimized["median_ms"],
                "bound": bound,
            })
        del previous_cache, previous_kv, previous_groups, current_groups
        gc.collect()
        torch.cuda.empty_cache()

    result = {
        "model": args.model,
        "gpu": torch.cuda.get_device_name(device),
        "video": str(args.video.resolve()),
        "frame_index": args.frame_index,
        "picture_type": picture_type,
        "threshold_pixels": args.threshold,
        "records": records,
        "peak_cuda_gib": torch.cuda.max_memory_allocated() / 2**30,
        "warning": (
            "Temporal repetition is an operator-scaling probe, not a causal P-frame chain. "
            "The current boolean block mask is dense physically; a packed varlen kernel should scale better."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
