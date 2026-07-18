"""Compare window-granular reuse with full-attention refresh-point designs."""

from __future__ import annotations

import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import torch
from transformers import AutoProcessor

from benchmark_partial_reuse import build_previous_kv, partial_block
from probe_layer_reuse import DEFAULT_VIDEO, native_cache, patch_dynamic_mask, position_embeddings
from run_vit_probe import (
    ROOT,
    benchmark,
    compare,
    decode_pair_and_mvs,
    group_mask,
    load_vision_tower,
    mv_patch_map,
    prepare_layout,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--frame-index", type=int, default=11)
    parser.add_argument("--thresholds", default="0.25,1.0,2.0")
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--temporal-steps", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--skip-timing", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/window_refresh_architectures.json")
    return parser.parse_args()


def expand_to_active_windows(dynamic: torch.Tensor, cu_window: torch.Tensor) -> torch.Tensor:
    active = torch.zeros_like(dynamic)
    bounds = cu_window.tolist()
    for start, end in zip(bounds[:-1], bounds[1:]):
        if dynamic[start:end].any():
            active[start:end] = True
    return active


def parse_strategy(name: str):
    if name == "copy_full" or name == "window_reuse_all":
        return name, None
    family, layer = name.rsplit("_", 1)
    return family, int(layer)


@torch.inference_mode()
def run_strategy(
    model,
    initial,
    patch_dynamic,
    window_dynamic,
    previous_cache,
    previous_kv,
    pos,
    cu_window,
    strategy,
):
    family, refresh_layer = parse_strategy(strategy)
    hidden = initial
    cu_full = torch.tensor([0, hidden.shape[0]], dtype=torch.int32, device=hidden.device)
    full_layers = set(model.fullatt_block_indexes)
    for layer_num, block in enumerate(model.blocks):
        cu = cu_full if layer_num in full_layers else cu_window
        if family == "copy_full" or (refresh_layer is not None and layer_num >= refresh_layer):
            hidden = block(hidden, cu_seqlens=cu, position_embeddings=pos)
            continue
        active = window_dynamic if family in ("window_reuse_all", "window_prefix") else patch_dynamic
        hidden = partial_block(
            block,
            hidden,
            active,
            previous_cache[layer_num + 1],
            previous_kv[layer_num],
            pos,
            cu,
        )
    return hidden


def ideal_fraction(depth: int, ratio: float, strategy: str) -> float:
    family, refresh = parse_strategy(strategy)
    if family == "copy_full":
        return 1.0
    partial_layers = depth if refresh is None else refresh
    return (depth - partial_layers + partial_layers * ratio) / depth


def main():
    args = parse_args()
    device = torch.device("cuda")
    previous_image, current_image, mvs, picture_type = decode_pair_and_mvs(args.video, args.frame_index)
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True, use_fast=False)
    batch = processor.image_processor(
        images=[previous_image, current_image], min_pixels=224 * 224, max_pixels=224 * 224, return_tensors="pt"
    )
    grid = batch["image_grid_thw"][0:1].to(device)
    one_count = int(grid.prod())
    raw_previous = batch["pixel_values"][:one_count].to(device).repeat(args.temporal_steps, 1)
    raw_current = batch["pixel_values"][one_count:].to(device).repeat(args.temporal_steps, 1)
    grid[0, 0] = args.temporal_steps
    model = load_vision_tower(args.model, device)
    strategies = [
        "copy_full",
        "window_reuse_all",
        "patch_prefix_7",
        "patch_prefix_15",
        "patch_prefix_23",
        "patch_prefix_31",
        "window_prefix_7",
        "window_prefix_15",
        "window_prefix_23",
        "window_prefix_31",
    ]
    records = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        previous_groups, rotary, window_index, cu_window = prepare_layout(model, raw_previous, grid)
        current_groups, _, _, _ = prepare_layout(model, raw_current, grid)
        previous_cache = native_cache(model, previous_groups, rotary, cu_window)
        current_cache = native_cache(model, current_groups, rotary, cu_window)
        pos = position_embeddings(rotary)
        previous_kv = build_previous_kv(model, previous_cache, pos)
        baseline_merged = model.merger(current_cache[-1])[torch.argsort(window_index)]
        motion = mv_patch_map(mvs, current_image.size, (int(grid[0, 1]), int(grid[0, 2])))
        for threshold in [float(item) for item in args.thresholds.split(",")]:
            selected = group_mask(motion, threshold).to(device).repeat(args.temporal_steps)
            patch_dynamic = patch_dynamic_mask(selected, window_index, model.spatial_merge_unit)
            window_dynamic = expand_to_active_windows(patch_dynamic, cu_window)
            initial = torch.where(
                patch_dynamic[:, None],
                current_groups.reshape(-1, current_groups.shape[-1]),
                previous_cache[0],
            )
            selected_ids = torch.nonzero(selected, as_tuple=False).flatten()
            patch_ratio = float(patch_dynamic.float().mean())
            window_ratio = float(window_dynamic.float().mean())
            strategy_results = []
            full_median = None
            for strategy in strategies:
                output = run_strategy(
                    model,
                    initial,
                    patch_dynamic,
                    window_dynamic,
                    previous_cache,
                    previous_kv,
                    pos,
                    cu_window,
                    strategy,
                )
                merged = model.merger(output)[torch.argsort(window_index)]
                metrics = compare(baseline_merged[selected_ids], merged[selected_ids])
                family, _ = parse_strategy(strategy)
                ratio = window_ratio if family in ("window_reuse_all", "window_prefix") else patch_ratio
                fraction = ideal_fraction(len(model.blocks), ratio, strategy)
                timing = None
                if not args.skip_timing:
                    timing = benchmark(
                        lambda strategy=strategy: run_strategy(
                            model,
                            initial,
                            patch_dynamic,
                            window_dynamic,
                            previous_cache,
                            previous_kv,
                            pos,
                            cu_window,
                            strategy,
                        ),
                        device,
                        args.warmup,
                        args.repeats,
                    )
                    if strategy == "copy_full":
                        full_median = timing["median_ms"]
                    elif full_median is not None:
                        timing["speedup_vs_copy_full"] = full_median / timing["median_ms"]
                strategy_results.append(
                    {
                        "strategy": strategy,
                        "query_ratio_before_refresh": ratio,
                        "metrics": metrics,
                        "ideal_compute_fraction": fraction,
                        "idealized_speedup": 1.0 / fraction,
                        "prototype_timing": timing,
                    }
                )
            records.append(
                {
                    "mv_threshold_pixels": threshold,
                    "selected_groups": int(selected.sum()),
                    "total_groups": int(selected.numel()),
                    "patch_keep_ratio": patch_ratio,
                    "active_window_ratio": window_ratio,
                    "strategies": strategy_results,
                }
            )
    result = {
        "model": args.model,
        "gpu": torch.cuda.get_device_name(device),
        "video": str(args.video.resolve()),
        "frame_index": args.frame_index,
        "picture_type": picture_type,
        "grid_thw": grid[0].tolist(),
        "full_attention_blocks": list(model.fullatt_block_indexes),
        "records": records,
        "timing_warning": (
            "Partial-query timings use a correctness prototype with Python window loops and are not fused-kernel performance. "
            "Idealized speedups are first-order compute bounds, not measured speedups."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
