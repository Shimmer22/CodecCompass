"""Benchmark a single-launch partial-query Block31 reuse implementation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoProcessor
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_rotary_pos_emb_vision

from benchmark_partial_reuse import build_previous_kv
from probe_chain_reuse import (
    DATA_ROOT,
    decode_ipppp,
    ensure_ipppp_clip,
    run_block31_chain_step,
)
from probe_layer_reuse import native_cache, patch_dynamic_mask, position_embeddings
from run_vit_probe import (
    ROOT,
    benchmark,
    compare,
    group_mask,
    load_vision_tower,
    mv_patch_map,
    prepare_layout,
    run_variant,
)


DEFAULT_VIDEOS = [
    DATA_ROOT / "01_applyeyemakeup.mp4",
    DATA_ROOT / "05_balancebeam.mp4",
    DATA_ROOT / "07_baseballpitch.mp4",
    DATA_ROOT / "10_benchpress.mp4",
]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", type=Path, nargs="*", default=DEFAULT_VIDEOS)
    parser.add_argument("--source-start", type=int, default=10)
    parser.add_argument("--threshold", type=float, default=2.0)
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--clip-dir", type=Path, default=ROOT / "outputs/ipppp_clips")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/optimized_reuse.json")
    return parser.parse_args()


def window_segment_ids(length: int, cu_window: torch.Tensor):
    result = torch.empty(length, dtype=torch.int16, device=cu_window.device)
    bounds = cu_window.tolist()
    for segment, (start, end) in enumerate(zip(bounds[:-1], bounds[1:])):
        result[start:end] = segment
    return result


def make_block_mask(dynamic: torch.Tensor, cu_window: torch.Tensor):
    segments = window_segment_ids(dynamic.numel(), cu_window)
    ids = torch.nonzero(dynamic, as_tuple=False).flatten()
    # True means that the Q/K pair participates in attention.
    return (segments[ids, None] == segments[None, :]).unsqueeze(0).unsqueeze(0)


@torch.inference_mode()
def partial_block_single_launch(
    block, hidden, ids, previous_next, previous_kv, dynamic_pos, attention_mask
):
    normalized = block.norm1(hidden.index_select(0, ids))
    count = normalized.shape[0]
    query, key_dynamic, value_dynamic = (
        block.attn.qkv(normalized)
        .reshape(count, 3, block.attn.num_heads, -1)
        .permute(1, 0, 2, 3)
        .unbind(0)
    )
    query, key_dynamic = apply_rotary_pos_emb_vision(query, key_dynamic, *dynamic_pos)
    key = previous_kv[0].clone()
    value = previous_kv[1].clone()
    key.index_copy_(0, ids, key_dynamic)
    value.index_copy_(0, ids, value_dynamic)
    result = F.scaled_dot_product_attention(
        query.transpose(0, 1).unsqueeze(0),
        key.transpose(0, 1).unsqueeze(0),
        value.transpose(0, 1).unsqueeze(0),
        attn_mask=attention_mask,
        dropout_p=0.0,
        is_causal=False,
        scale=block.attn.scaling,
    )
    attention = result.squeeze(0).transpose(0, 1)
    attention = block.attn.proj(attention.reshape(count, -1).contiguous())
    updated = hidden[ids] + attention
    updated = updated + block.mlp(block.norm2(updated))
    output = previous_next.clone()
    output.index_copy_(0, ids, updated)
    return output, (key, value)


@torch.inference_mode()
def run_optimized_step(
    model, current_groups, dynamic, previous_cache, previous_kv, pos, window_mask
):
    current_input = current_groups.reshape(-1, current_groups.shape[-1])
    hidden = torch.where(dynamic[:, None], current_input, previous_cache[0])
    ids = torch.nonzero(dynamic, as_tuple=False).flatten()
    dynamic_pos = (pos[0].index_select(0, ids), pos[1].index_select(0, ids))
    cache = [hidden]
    kv_cache = []
    full_layers = set(model.fullatt_block_indexes)
    for layer_num, block in enumerate(model.blocks):
        if layer_num < 31:
            mask = None if layer_num in full_layers else window_mask
            hidden, mixed_kv = partial_block_single_launch(
                block, hidden, ids, previous_cache[layer_num + 1],
                previous_kv[layer_num], dynamic_pos, mask,
            )
            kv_cache.append(mixed_kv)
        else:
            cu_full = torch.tensor([0, hidden.shape[0]], dtype=torch.int32, device=hidden.device)
            hidden = block(hidden, cu_seqlens=cu_full, position_embeddings=pos)
            kv_cache.append(previous_kv[layer_num])
        cache.append(hidden)
    return cache, kv_cache


def transformer_mac_bound(model, dynamic: torch.Tensor, cu_window: torch.Tensor):
    """First-order MAC count; cache copies and kernel overhead are intentionally absent."""
    n = int(dynamic.numel())
    m = int(dynamic.sum())
    d = int(model.config.hidden_size)
    intermediate = int(model.config.intermediate_size)
    linear_per_token = 4 * d * d + 2 * d * intermediate
    bounds = cu_window.tolist()
    window_full_pairs = sum((end - start) ** 2 for start, end in zip(bounds[:-1], bounds[1:]))
    window_partial_pairs = sum(
        int(dynamic[start:end].sum()) * (end - start)
        for start, end in zip(bounds[:-1], bounds[1:])
    )
    full_layers = set(model.fullatt_block_indexes)
    full_mac = 0
    partial_mac = 0
    for layer_num in range(len(model.blocks)):
        full_pairs = n * n if layer_num in full_layers else window_full_pairs
        full_mac += n * linear_per_token + 2 * d * full_pairs
        if layer_num == 31:
            partial_mac += n * linear_per_token + 2 * d * full_pairs
        else:
            pairs = m * n if layer_num in full_layers else window_partial_pairs
            partial_mac += m * linear_per_token + 2 * d * pairs
    return {
        "full_transformer_tmac": full_mac / 1e12,
        "reuse_transformer_tmac": partial_mac / 1e12,
        "compute_fraction": partial_mac / full_mac,
        "compute_upper_bound_speedup": full_mac / partial_mac,
    }


def main():
    args = parse_args()
    if not 1 <= len(args.videos) <= 4:
        raise ValueError("Use one to four videos")
    device = torch.device("cuda")
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True, use_fast=False)
    model = load_vision_tower(args.model, device)
    records = []
    torch.cuda.reset_peak_memory_stats()

    for source in args.videos:
        clip = args.clip_dir / f"{source.stem}_f{args.source_start}_ipppp.mp4"
        ensure_ipppp_clip(source.resolve(), clip.resolve(), args.source_start)
        images, vectors, _ = decode_ipppp(clip)
        prepared = []
        for image in images:
            batch = processor.image_processor(
                images=[image], min_pixels=224 * 224, max_pixels=224 * 224,
                return_tensors="pt",
            )
            prepared.append((batch["pixel_values"], batch["image_grid_thw"]))

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            raw0, grid_cpu = prepared[0]
            grid = grid_cpu.to(device)
            groups0, rotary, window_index, cu_window = prepare_layout(model, raw0.to(device), grid)
            pos = position_embeddings(rotary)
            previous_cache = native_cache(model, groups0, rotary, cu_window)
            previous_kv = build_previous_kv(model, previous_cache, pos)
            steps = []
            for frame_index in range(1, 5):
                raw, _ = prepared[frame_index]
                groups, _, _, _ = prepare_layout(model, raw.to(device), grid)
                motion = mv_patch_map(
                    vectors[frame_index], images[frame_index].size,
                    (int(grid[0, 1]), int(grid[0, 2])),
                )
                selected = group_mask(motion, args.threshold).to(device)
                dynamic = patch_dynamic_mask(selected, window_index, model.spatial_merge_unit)
                window_mask = make_block_mask(dynamic, cu_window)

                optimized_cache, optimized_kv = run_optimized_step(
                    model, groups, dynamic, previous_cache, previous_kv, pos, window_mask
                )
                # Old implementation is evaluated once per frame as a correctness oracle.
                loop_cache, _ = run_block31_chain_step(
                    model, groups, dynamic, previous_cache, previous_kv, pos, cu_window
                )
                optimized_merged = model.merger(optimized_cache[-1])[torch.argsort(window_index)]
                loop_merged = model.merger(loop_cache[-1])[torch.argsort(window_index)]

                full_timing = benchmark(
                    lambda: run_variant(
                        model, groups, rotary, window_index, cu_window, selected, "full"
                    ), device, args.warmup, args.repeats,
                )
                compact_timing = benchmark(
                    lambda: run_variant(
                        model, groups, rotary, window_index, cu_window, selected, "compact"
                    ), device, args.warmup, args.repeats,
                )
                optimized_timing = benchmark(
                    lambda: model.merger(run_optimized_step(
                        model, groups, dynamic, previous_cache, previous_kv, pos, window_mask
                    )[0][-1]), device, args.warmup, args.repeats,
                )
                bound = transformer_mac_bound(model, dynamic, cu_window)
                steps.append({
                    "p_frame": frame_index,
                    "keep_ratio": float(selected.float().mean()),
                    "optimized_vs_loop": compare(loop_merged, optimized_merged),
                    "max_abs_vs_loop": float((loop_merged.float() - optimized_merged.float()).abs().max()),
                    "full_ms": full_timing["median_ms"],
                    "codecsight_ms": compact_timing["median_ms"],
                    "optimized_reuse_ms": optimized_timing["median_ms"],
                    "codecsight_speedup": full_timing["median_ms"] / compact_timing["median_ms"],
                    "optimized_reuse_speedup": full_timing["median_ms"] / optimized_timing["median_ms"],
                    "bound": bound,
                })
                previous_cache, previous_kv = optimized_cache, optimized_kv
        records.append({"name": source.stem, "steps": steps})

    steps = [step for record in records for step in record["steps"]]
    keys = [
        "keep_ratio", "full_ms", "codecsight_ms", "optimized_reuse_ms",
        "codecsight_speedup", "optimized_reuse_speedup",
    ]
    aggregate = {key: float(np.mean([step[key] for step in steps])) for key in keys}
    aggregate["aggregate_compute_upper_bound_speedup"] = 1.0 / float(np.mean([
        step["bound"]["compute_fraction"] for step in steps
    ]))
    aggregate["aggregate_measured_speedup"] = float(
        sum(step["full_ms"] for step in steps) / sum(step["optimized_reuse_ms"] for step in steps)
    )
    aggregate["max_abs_vs_loop"] = float(max(step["max_abs_vs_loop"] for step in steps))
    aggregate["mean_cosine_vs_loop"] = float(np.mean([
        step["optimized_vs_loop"]["mean_cosine"] for step in steps
    ]))
    result = {
        "model": args.model,
        "gpu": torch.cuda.get_device_name(device),
        "threshold_pixels": args.threshold,
        "records": records,
        "aggregate": aggregate,
        "peak_cuda_gib": torch.cuda.max_memory_allocated() / 2**30,
        "notes": (
            "The upper bound counts transformer MACs and assumes perfect scaling. It excludes cache memory traffic, "
            "masking overhead, launch latency, and merger cost. Timings start after patch embedding."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
