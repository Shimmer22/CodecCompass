"""Measure four-P-frame cache drift and vision-only latency.

The source clip is re-encoded as exactly I + P1 + P2 + P3 + P4, with B
frames disabled and one reference frame.  This makes "previous frame cache"
well-defined and avoids mixing cache drift with bidirectional codec references.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import av
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoProcessor
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_rotary_pos_emb_vision

from benchmark_partial_reuse import build_previous_kv, segment_bounds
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


DATA_ROOT = ROOT.parent / "Codec/data/generalization_videos/ucf101_test10"
DEFAULT_VIDEOS = [
    DATA_ROOT / "01_applyeyemakeup.mp4",
    DATA_ROOT / "05_balancebeam.mp4",
    DATA_ROOT / "07_baseballpitch.mp4",
    DATA_ROOT / "10_benchpress.mp4",
]
PICTURE_TYPES = {1: "I", 2: "P", 3: "B"}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", type=Path, nargs="*", default=DEFAULT_VIDEOS)
    parser.add_argument("--source-start", type=int, default=10)
    parser.add_argument("--threshold", type=float, default=2.0)
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--skip-timing", action="store_true")
    parser.add_argument("--clip-dir", type=Path, default=ROOT / "outputs/ipppp_clips")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/chain_reuse.json")
    return parser.parse_args()


def ensure_ipppp_clip(source: Path, destination: Path, start: int):
    if destination.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(source),
        "-vf", f"trim=start_frame={start}:end_frame={start + 5},setpts=PTS-STARTPTS",
        "-an", "-frames:v", "5", "-c:v", "libx264", "-preset", "medium",
        "-crf", "18", "-bf", "0", "-refs", "1", "-g", "30", "-keyint_min", "30",
        "-sc_threshold", "0", "-x264-params", "scenecut=0:open-gop=0", str(destination),
    ]
    subprocess.run(command, check=True)


def decode_ipppp(path: Path):
    container = av.open(str(path))
    stream = container.streams.video[0]
    stream.codec_context.options = {"flags2": "+export_mvs"}
    images, vectors, types = [], [], []
    for frame in container.decode(stream):
        images.append(frame.to_image())
        types.append(PICTURE_TYPES.get(int(frame.pict_type), str(int(frame.pict_type))))
        side = frame.side_data.get("MOTION_VECTORS")
        vectors.append(None if side is None else side.to_ndarray().copy())
    if len(images) != 5 or types != ["I", "P", "P", "P", "P"]:
        raise RuntimeError(f"Expected I+4P in {path}, got {types}")
    if any(item is None for item in vectors[1:]):
        raise RuntimeError(f"Missing P-frame motion vectors in {path}")
    return images, vectors, types


@torch.inference_mode()
def partial_block_with_kv(block, hidden, dynamic, previous_next, previous_kv, pos, cu):
    """Partial-query block that also returns the mixed KV needed by P(t+1)."""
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

    attention = torch.empty_like(query)
    for start, end in segment_bounds(cu):
        local = ids[(ids >= start) & (ids < end)]
        if local.numel() == 0:
            continue
        q_start = int(torch.searchsorted(ids, local[0]))
        q_end = q_start + local.numel()
        result = F.scaled_dot_product_attention(
            query[q_start:q_end].transpose(0, 1).unsqueeze(0),
            key[start:end].transpose(0, 1).unsqueeze(0),
            value[start:end].transpose(0, 1).unsqueeze(0),
            dropout_p=0.0,
            is_causal=False,
            scale=block.attn.scaling,
        )
        attention[q_start:q_end] = result.squeeze(0).transpose(0, 1)
    attention = block.attn.proj(attention.reshape(count, -1).contiguous())
    updated = hidden[ids] + attention
    updated = updated + block.mlp(block.norm2(updated))
    output = previous_next.clone()
    output[ids] = updated
    return output, (key, value)


@torch.inference_mode()
def run_block31_chain_step(
    model, current_groups, dynamic, previous_cache, previous_kv, pos, cu_window
):
    """Reuse through blocks 0..30, then fully recompute block 31."""
    current_input = current_groups.reshape(-1, current_groups.shape[-1])
    hidden = torch.where(dynamic[:, None], current_input, previous_cache[0])
    cache = [hidden]
    kv_cache = []
    cu_full = torch.tensor([0, hidden.shape[0]], dtype=torch.int32, device=hidden.device)
    full_layers = set(model.fullatt_block_indexes)
    for layer_num, block in enumerate(model.blocks):
        cu = cu_full if layer_num in full_layers else cu_window
        if layer_num < 31:
            hidden, mixed_kv = partial_block_with_kv(
                block, hidden, dynamic, previous_cache[layer_num + 1],
                previous_kv[layer_num], pos, cu,
            )
            kv_cache.append(mixed_kv)
        else:
            hidden = block(hidden, cu_seqlens=cu, position_embeddings=pos)
            # Block 31 is always fully refreshed, so its prior KV is never read.
            kv_cache.append(previous_kv[layer_num])
        cache.append(hidden)
    return cache, kv_cache


def summarize_steps(steps):
    return {
        "mean_keep_ratio": float(np.mean([s["keep_ratio"] for s in steps])),
        "first_cosine": steps[0]["recursive_all_tokens"]["mean_cosine"],
        "fourth_cosine": steps[-1]["recursive_all_tokens"]["mean_cosine"],
        "fourth_relative_l2": steps[-1]["recursive_all_tokens"]["mean_relative_l2"],
        "cosine_drop_p1_to_p4": (
            steps[0]["recursive_all_tokens"]["mean_cosine"]
            - steps[-1]["recursive_all_tokens"]["mean_cosine"]
        ),
        "mean_recursive_cosine": float(np.mean([
            s["recursive_all_tokens"]["mean_cosine"] for s in steps
        ])),
        "mean_oracle_cosine": float(np.mean([
            s["oracle_one_step_all_tokens"]["mean_cosine"] for s in steps
        ])),
    }


def main():
    args = parse_args()
    if not 1 <= len(args.videos) <= 4:
        raise ValueError("Use one to four videos per run")
    clips = []
    for source in args.videos:
        clip = args.clip_dir / f"{source.stem}_f{args.source_start}_ipppp.mp4"
        ensure_ipppp_clip(source.resolve(), clip.resolve(), args.source_start)
        clips.append(clip)

    device = torch.device("cuda")
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True, use_fast=False)
    model = load_vision_tower(args.model, device)
    records = []
    torch.cuda.reset_peak_memory_stats()

    for source, clip in zip(args.videos, clips):
        images, vectors, types = decode_ipppp(clip)
        # Image preprocessing is CPU-side; only one frame is moved to CUDA at a time.
        prepared = []
        for image in images:
            batch = processor.image_processor(
                images=[image], min_pixels=224 * 224, max_pixels=224 * 224,
                return_tensors="pt",
            )
            prepared.append((batch["pixel_values"], batch["image_grid_thw"]))

        steps = []
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            raw0, grid0_cpu = prepared[0]
            grid = grid0_cpu.to(device)
            groups0, rotary, window_index, cu_window = prepare_layout(model, raw0.to(device), grid)
            pos = position_embeddings(rotary)
            anchor_cache = native_cache(model, groups0, rotary, cu_window)
            anchor_kv = build_previous_kv(model, anchor_cache, pos)
            recursive_cache, recursive_kv = anchor_cache, anchor_kv
            native_previous_cache, native_previous_kv = anchor_cache, anchor_kv

            for frame_index in range(1, 5):
                raw, frame_grid_cpu = prepared[frame_index]
                if not torch.equal(frame_grid_cpu, grid0_cpu):
                    raise RuntimeError("Frame grids changed inside a chain")
                groups, _, _, _ = prepare_layout(model, raw.to(device), grid)
                baseline_cache = native_cache(model, groups, rotary, cu_window)
                baseline = model.merger(baseline_cache[-1])[torch.argsort(window_index)]
                motion = mv_patch_map(
                    vectors[frame_index], images[frame_index].size,
                    (int(grid[0, 1]), int(grid[0, 2])),
                )
                selected = group_mask(motion, args.threshold).to(device)
                dynamic = patch_dynamic_mask(selected, window_index, model.spatial_merge_unit)

                oracle_cache, _ = run_block31_chain_step(
                    model, groups, dynamic, native_previous_cache,
                    native_previous_kv, pos, cu_window,
                )
                recursive_result, next_recursive_kv = run_block31_chain_step(
                    model, groups, dynamic, recursive_cache,
                    recursive_kv, pos, cu_window,
                )
                oracle = model.merger(oracle_cache[-1])[torch.argsort(window_index)]
                recursive = model.merger(recursive_result[-1])[torch.argsort(window_index)]

                compact, compact_ids = run_variant(
                    model, groups, rotary, window_index, cu_window, selected, "compact"
                )
                order = torch.argsort(compact_ids)
                compact, compact_ids = compact[order], compact_ids[order]
                selected_ids = torch.nonzero(selected, as_tuple=False).flatten()
                if not torch.equal(compact_ids, selected_ids):
                    raise RuntimeError("Compact output ordering mismatch")

                timing = None
                if not args.skip_timing:
                    full_timing = benchmark(
                        lambda: run_variant(
                            model, groups, rotary, window_index, cu_window, selected, "full"
                        ),
                        device, args.warmup, args.repeats,
                    )
                    compact_timing = benchmark(
                        lambda: run_variant(
                            model, groups, rotary, window_index, cu_window, selected, "compact"
                        ),
                        device, args.warmup, args.repeats,
                    )
                    reuse_timing = benchmark(
                        lambda: model.merger(run_block31_chain_step(
                            model, groups, dynamic, recursive_cache,
                            recursive_kv, pos, cu_window,
                        )[0][-1]),
                        device, args.warmup, args.repeats,
                    )
                    timing = {
                        "full_vit_ms": full_timing["median_ms"],
                        "codecsight_ms": compact_timing["median_ms"],
                        "codecsight_speedup": full_timing["median_ms"] / compact_timing["median_ms"],
                        "block31_prototype_ms": reuse_timing["median_ms"],
                        "block31_prototype_speedup": full_timing["median_ms"] / reuse_timing["median_ms"],
                    }

                steps.append({
                    "p_frame": frame_index,
                    "picture_type": types[frame_index],
                    "selected_groups": int(selected.sum()),
                    "total_groups": int(selected.numel()),
                    "keep_ratio": float(selected.float().mean()),
                    "oracle_one_step_all_tokens": compare(baseline, oracle),
                    "recursive_all_tokens": compare(baseline, recursive),
                    "recursive_dynamic_tokens": compare(baseline[selected_ids], recursive[selected_ids]),
                    "codecsight_dynamic_tokens": compare(baseline[selected_ids], compact),
                    "timing": timing,
                })
                recursive_cache, recursive_kv = recursive_result, next_recursive_kv
                native_previous_cache = baseline_cache
                native_previous_kv = build_previous_kv(model, baseline_cache, pos)

        records.append({
            "name": source.stem,
            "source": str(source.resolve()),
            "derived_clip": str(clip.resolve()),
            "codec_structure": types,
            "grid_thw": grid[0].tolist(),
            "steps": steps,
            "summary": summarize_steps(steps),
        })

    all_steps = [step for record in records for step in record["steps"]]
    timed = [step["timing"] for step in all_steps if step["timing"] is not None]
    aggregate = {
        "mean_keep_ratio": float(np.mean([step["keep_ratio"] for step in all_steps])),
        "mean_recursive_cosine_by_p": {
            f"P{i}": float(np.mean([
                record["steps"][i - 1]["recursive_all_tokens"]["mean_cosine"]
                for record in records
            ])) for i in range(1, 5)
        },
        "mean_oracle_cosine_by_p": {
            f"P{i}": float(np.mean([
                record["steps"][i - 1]["oracle_one_step_all_tokens"]["mean_cosine"]
                for record in records
            ])) for i in range(1, 5)
        },
        "recursive_penalty_vs_oracle_by_p": {
            f"P{i}": float(np.mean([
                record["steps"][i - 1]["oracle_one_step_all_tokens"]["mean_cosine"]
                - record["steps"][i - 1]["recursive_all_tokens"]["mean_cosine"]
                for record in records
            ])) for i in range(1, 5)
        },
        "mean_recursive_dynamic_cosine_by_p": {
            f"P{i}": float(np.mean([
                record["steps"][i - 1]["recursive_dynamic_tokens"]["mean_cosine"]
                for record in records
            ])) for i in range(1, 5)
        },
        "mean_codecsight_dynamic_cosine_by_p": {
            f"P{i}": float(np.mean([
                record["steps"][i - 1]["codecsight_dynamic_tokens"]["mean_cosine"]
                for record in records
            ])) for i in range(1, 5)
        },
    }
    if timed:
        aggregate["vision_only_timing"] = {
            key: float(np.mean([item[key] for item in timed]))
            for key in timed[0]
        }
    result = {
        "model": args.model,
        "gpu": torch.cuda.get_device_name(device),
        "threshold_pixels": args.threshold,
        "source_start_frame": args.source_start,
        "num_chains": len(records),
        "p_frames_per_chain": 4,
        "peak_cuda_gib": torch.cuda.max_memory_allocated() / 2**30,
        "records": records,
        "aggregate": aggregate,
        "timing_scope": (
            "Vision trunk only: all paths start after patch embedding and include 32 blocks plus merger. "
            "CodecSight uses the existing dense compact path. Block31 includes the current "
            "Python partial-query implementation and produces hidden/KV caches for the next P frame."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
