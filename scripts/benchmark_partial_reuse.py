"""Prototype and time partial-query ViT attention with previous-frame KV reuse."""

from __future__ import annotations

import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoProcessor
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_rotary_pos_emb_vision

from probe_layer_reuse import (
    DEFAULT_VIDEO,
    native_cache,
    patch_dynamic_mask,
    position_embeddings,
)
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
    parser.add_argument("--thresholds", default="0.25,2.0")
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--temporal-steps", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/partial_reuse_benchmark.json")
    return parser.parse_args()


@torch.inference_mode()
def build_previous_kv(model, previous_cache, pos):
    cos, sin = pos
    result = []
    for layer_num, block in enumerate(model.blocks):
        normalized = block.norm1(previous_cache[layer_num])
        length = normalized.shape[0]
        _, key, value = (
            block.attn.qkv(normalized)
            .reshape(length, 3, block.attn.num_heads, -1)
            .permute(1, 0, 2, 3)
            .unbind(0)
        )
        dummy = torch.zeros_like(key)
        _, key = apply_rotary_pos_emb_vision(dummy, key, cos, sin)
        result.append((key, value))
    return result


def segment_bounds(cu: torch.Tensor):
    values = cu.tolist()
    return list(zip(values[:-1], values[1:]))


@torch.inference_mode()
def partial_block(block, hidden, dynamic, previous_next, previous_kv, pos, cu):
    ids = torch.nonzero(dynamic, as_tuple=False).flatten()
    normalized = block.norm1(hidden[ids])
    count = normalized.shape[0]
    query, key_dynamic, value_dynamic = (
        block.attn.qkv(normalized)
        .reshape(count, 3, block.attn.num_heads, -1)
        .permute(1, 0, 2, 3)
        .unbind(0)
    )
    cos, sin = pos
    query, key_dynamic = apply_rotary_pos_emb_vision(query, key_dynamic, cos[ids], sin[ids])
    key = previous_kv[0].clone()
    value = previous_kv[1].clone()
    key[ids] = key_dynamic
    value[ids] = value_dynamic

    pieces = []
    offsets = []
    for start, end in segment_bounds(cu):
        local = ids[(ids >= start) & (ids < end)]
        if local.numel() == 0:
            continue
        q_start = int(torch.searchsorted(ids, local[0]))
        q_end = q_start + local.numel()
        output = F.scaled_dot_product_attention(
            query[q_start:q_end].transpose(0, 1).unsqueeze(0),
            key[start:end].transpose(0, 1).unsqueeze(0),
            value[start:end].transpose(0, 1).unsqueeze(0),
            dropout_p=0.0,
            is_causal=False,
            scale=block.attn.scaling,
        )
        pieces.append(output.squeeze(0).transpose(0, 1))
        offsets.append((q_start, q_end))
    attention = torch.empty_like(query)
    for piece, (start, end) in zip(pieces, offsets):
        attention[start:end] = piece
    attention = block.attn.proj(attention.reshape(count, -1).contiguous())
    dynamic_hidden = hidden[ids] + attention
    dynamic_hidden = dynamic_hidden + block.mlp(block.norm2(dynamic_hidden))
    output = previous_next.clone()
    output[ids] = dynamic_hidden
    return output


@torch.inference_mode()
def run_policy(model, initial, dynamic, previous_cache, previous_kv, pos, cu_window, policy):
    hidden = initial
    cu_full = torch.tensor([0, hidden.shape[0]], dtype=torch.int32, device=hidden.device)
    full_layers = set(model.fullatt_block_indexes)
    for layer_num, block in enumerate(model.blocks):
        cu = cu_full if layer_num in full_layers else cu_window
        partial = policy == "partial_all" or (policy == "partial_fullatt_only" and layer_num in full_layers)
        if partial:
            hidden = partial_block(
                block,
                hidden,
                dynamic,
                previous_cache[layer_num + 1],
                previous_kv[layer_num],
                pos,
                cu,
            )
        else:
            hidden = block(hidden, cu_seqlens=cu, position_embeddings=pos)
    return hidden


def main():
    args = parse_args()
    device = torch.device("cuda")
    previous_image, current_image, mvs, _ = decode_pair_and_mvs(args.video, args.frame_index)
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True, use_fast=False)
    batch = processor.image_processor(
        images=[previous_image, current_image], min_pixels=224 * 224, max_pixels=224 * 224, return_tensors="pt"
    )
    grid = batch["image_grid_thw"][0:1].to(device)
    one_frame_count = int(grid.prod())
    raw_previous = batch["pixel_values"][:one_frame_count].to(device).repeat(args.temporal_steps, 1)
    raw_current = batch["pixel_values"][one_frame_count:].to(device).repeat(args.temporal_steps, 1)
    grid[0, 0] = args.temporal_steps
    model = load_vision_tower(args.model, device)
    records = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        previous_groups, rotary, window_index, cu_window = prepare_layout(model, raw_previous, grid)
        current_groups, _, _, _ = prepare_layout(model, raw_current, grid)
        previous_cache = native_cache(model, previous_groups, rotary, cu_window)
        baseline_cache = native_cache(model, current_groups, rotary, cu_window)
        pos = position_embeddings(rotary)
        previous_kv = build_previous_kv(model, previous_cache, pos)
        baseline_merged = model.merger(baseline_cache[-1])[torch.argsort(window_index)]
        motion = mv_patch_map(mvs, current_image.size, (int(grid[0, 1]), int(grid[0, 2])))
        for threshold in [float(item) for item in args.thresholds.split(",")]:
            selected = group_mask(motion, threshold).to(device).repeat(args.temporal_steps)
            dynamic = patch_dynamic_mask(selected, window_index, model.spatial_merge_unit)
            initial = torch.where(
                dynamic[:, None],
                current_groups.reshape(-1, current_groups.shape[-1]),
                previous_cache[0],
            )
            ids = torch.nonzero(selected, as_tuple=False).flatten()
            full_timing = benchmark(
                lambda: run_policy(model, initial, dynamic, previous_cache, previous_kv, pos, cu_window, "full_copy"),
                device,
                args.warmup,
                args.repeats,
            )
            policy_results = []
            for policy in ("partial_fullatt_only", "partial_all"):
                output = run_policy(model, initial, dynamic, previous_cache, previous_kv, pos, cu_window, policy)
                merged = model.merger(output)[torch.argsort(window_index)]
                metrics = compare(baseline_merged[ids], merged[ids])
                timing = benchmark(
                    lambda: run_policy(model, initial, dynamic, previous_cache, previous_kv, pos, cu_window, policy),
                    device,
                    args.warmup,
                    args.repeats,
                )
                timing["speedup_vs_full_copy"] = full_timing["median_ms"] / timing["median_ms"]
                policy_results.append({"policy": policy, "metrics": metrics, "prototype_timing": timing})
            records.append(
                {
                    "threshold": threshold,
                    "keep_ratio": float(selected.float().mean()),
                    "full_copy_timing": full_timing,
                    "policies": policy_results,
                }
            )
    result = {
        "model": args.model,
        "gpu": torch.cuda.get_device_name(device),
        "temporal_steps": args.temporal_steps,
        "patches": int(grid.prod()),
        "records": records,
        "warning": (
            "Prototype latency uses Python loops and one SDPA launch per occupied window. It validates the operator path but is "
            "not an optimized kernel result. Previous-frame cache construction is excluded from current-frame latency."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
