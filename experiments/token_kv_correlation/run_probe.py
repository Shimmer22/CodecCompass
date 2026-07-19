"""Measure whether full ViT token changes predict per-token LLM K/V changes.

The probe deliberately uses the full-output ViT path.  Every frame therefore
has the same stable 6x9 visual-token grid, allowing same-position temporal
differences to be compared with the language tower's per-layer visual KV.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoProcessor


HERE = Path(__file__).resolve().parent
CODECSIGHT = HERE.parents[1]
SCRIPTS = CODECSIGHT / "scripts"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(HERE))

from analysis_core import pearson, safe_group_mean, spearman, topk_overlap  # noqa: E402
from probe_llm_kv_compression import (  # noqa: E402
    DEFAULT_CLIPS,
    MODEL_ID,
    decode_chain,
    encode_visual_frames,
    extract_frame_kv,
)
from run_end_to_end_ab import load_text_model  # noqa: E402
from run_vit_probe import mv_patch_map  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--clips", type=Path, default=DEFAULT_CLIPS)
    parser.add_argument("--max-clips", type=int, default=4)
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--vision-device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--llm-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--thresholds", default="0.25,1.0,2.0")
    parser.add_argument("--main-threshold", type=float, default=2.0)
    parser.add_argument("--topk", default="0.25,0.5")
    parser.add_argument("--output", type=Path, default=HERE / "outputs/token_kv_correlation.json")
    return parser.parse_args()


def relative_token_change(current: torch.Tensor, previous: torch.Tensor) -> torch.Tensor:
    current = current.float()
    previous = previous.float()
    return (current - previous).norm(dim=-1) / current.norm(dim=-1).clamp_min(1e-8)


def kv_changes(current, previous) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = relative_token_change(current.keys.permute(0, 2, 1, 3).flatten(2), previous.keys.permute(0, 2, 1, 3).flatten(2))
    value = relative_token_change(current.values.permute(0, 2, 1, 3).flatten(2), previous.values.permute(0, 2, 1, 3).flatten(2))
    current_both = torch.cat((current.keys, current.values), dim=1).permute(0, 2, 1, 3).flatten(2)
    previous_both = torch.cat((previous.keys, previous.values), dim=1).permute(0, 2, 1, 3).flatten(2)
    combined = relative_token_change(current_both, previous_both)
    return key, value, combined


def finite(values: list[float]) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    return array[np.isfinite(array)]


def summarize(records: list[dict], thresholds: list[float], topk: list[float]) -> dict:
    layers = len(records[0]["kv_change"])
    layer_stats = []
    for layer in range(layers):
        visual_all = np.concatenate([np.asarray(item["visual_change"]) for item in records])
        motion_all = np.concatenate([np.asarray(item["motion_score"]) for item in records])
        kv_all = np.concatenate([np.asarray(item["kv_change"])[layer] for item in records])
        key_all = np.concatenate([np.asarray(item["key_change"])[layer] for item in records])
        value_all = np.concatenate([np.asarray(item["value_change"])[layer] for item in records])
        transition_corr = [spearman(item["visual_change"], np.asarray(item["kv_change"])[layer]) for item in records]
        transition_motion_corr = [spearman(item["motion_score"], np.asarray(item["kv_change"])[layer]) for item in records]
        transition_corr_finite = finite(transition_corr)
        transition_motion_finite = finite(transition_motion_corr)
        entry = {
            "layer": layer,
            "visual_to_kv": {
                "spearman_pooled": spearman(visual_all, kv_all),
                "pearson_pooled": pearson(visual_all, kv_all),
                "spearman_transition_mean": float(transition_corr_finite.mean()),
                "spearman_transition_median": float(np.median(transition_corr_finite)),
                "spearman_transition_std": float(transition_corr_finite.std()),
            },
            "motion_to_kv": {
                "spearman_pooled": spearman(motion_all, kv_all),
                "spearman_transition_mean": float(transition_motion_finite.mean()),
                "spearman_transition_median": float(np.median(transition_motion_finite)),
            },
            "visual_to_key_spearman_pooled": spearman(visual_all, key_all),
            "visual_to_value_spearman_pooled": spearman(visual_all, value_all),
            "topk": {},
            "groups": {},
        }
        for fraction in topk:
            overlaps = [topk_overlap(item["visual_change"], np.asarray(item["kv_change"])[layer], fraction) for item in records]
            motion_overlaps = [topk_overlap(item["motion_score"], np.asarray(item["kv_change"])[layer], fraction) for item in records]
            entry["topk"][str(fraction)] = {
                "visual_overlap_mean": float(np.mean(overlaps)),
                "visual_overlap_std": float(np.std(overlaps)),
                "motion_overlap_mean": float(np.mean(motion_overlaps)),
                "random_expected": fraction,
            }
        for threshold in thresholds:
            dynamic = motion_all > threshold
            static = ~dynamic
            dynamic_mean = safe_group_mean(kv_all, dynamic)
            static_mean = safe_group_mean(kv_all, static)
            entry["groups"][str(threshold)] = {
                "dynamic_tokens": int(dynamic.sum()),
                "static_tokens": int(static.sum()),
                "kv_dynamic_mean": dynamic_mean,
                "kv_static_mean": static_mean,
                "kv_dynamic_static_ratio": dynamic_mean / static_mean if static_mean > 0 else float("nan"),
                "visual_dynamic_mean": safe_group_mean(visual_all, dynamic),
                "visual_static_mean": safe_group_mean(visual_all, static),
            }
        layer_stats.append(entry)
    best = max(layer_stats, key=lambda item: item["visual_to_kv"]["spearman_transition_mean"])
    return {
        "transitions": len(records),
        "token_observations": int(sum(len(item["visual_change"]) for item in records)),
        "layers": layer_stats,
        "best_layer": best["layer"],
        "best_transition_mean_spearman": best["visual_to_kv"]["spearman_transition_mean"],
    }


def main() -> None:
    args = parse_args()
    thresholds = [float(value) for value in args.thresholds.split(",")]
    topk = [float(value) for value in args.topk.split(",")]
    if args.main_threshold not in thresholds:
        thresholds.append(args.main_threshold)
    vision_device = torch.device(args.vision_device)
    if vision_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested for the vision tower but is unavailable")

    clip_paths = sorted(args.clips.glob("*.mp4"))[: args.max_clips]
    if not clip_paths:
        raise FileNotFoundError(f"No clips found under {args.clips}")
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True, use_fast=False)

    decoded_batches = []
    for clip_path in clip_paths:
        images, vectors, picture_types = decode_chain(clip_path, args.frames)
        visuals, grid_thw = encode_visual_frames(args.model, processor, images, vision_device)
        decoded_batches.append((clip_path, images, vectors, picture_types, visuals, grid_thw))

    text_model, config = load_text_model(args.model)
    llm_device = torch.device(args.llm_device)
    text_model.to(llm_device)
    records = []
    for clip_path, images, vectors, picture_types, visuals, grid_thw in decoded_batches:
        frames = [extract_frame_kv(text_model, processor, config, image, visual, llm_device)[0] for image, visual in zip(images, visuals)]
        token_grid = (int(grid_thw[1]) // 2, int(grid_thw[2]) // 2)
        for frame_index in range(1, len(frames)):
            vector = vectors[frame_index]
            if vector is None:
                motion = np.zeros(token_grid, dtype=np.float32)
            else:
                patch_motion = mv_patch_map(vector, images[frame_index].size, (int(grid_thw[1]), int(grid_thw[2])))
                motion = patch_motion.reshape(token_grid[0], 2, token_grid[1], 2).max(axis=(1, 3))
            visual_change = relative_token_change(visuals[frame_index], visuals[frame_index - 1])
            key_change, value_change, combined_change = kv_changes(frames[frame_index], frames[frame_index - 1])
            records.append(
                {
                    "clip": clip_path.stem,
                    "frame_index": frame_index,
                    "picture_type": picture_types[frame_index],
                    "grid_hw": list(token_grid),
                    "motion_score": motion.reshape(-1).astype(float).tolist(),
                    "visual_change": visual_change.tolist(),
                    "key_change": key_change.tolist(),
                    "value_change": value_change.tolist(),
                    "kv_change": combined_change.tolist(),
                    "dynamic_masks": {str(value): (motion.reshape(-1) > value).tolist() for value in thresholds},
                }
            )
        del frames
        gc.collect()

    result = {
        "experiment": "full ViT token change as a predictor of per-token language KV change",
        "model": args.model,
        "clips": [str(path.resolve()) for path in clip_paths],
        "frames_per_clip": args.frames,
        "thresholds_px": thresholds,
        "main_threshold_px": args.main_threshold,
        "topk_fractions": topk,
        "coordinate_system": "same 6x9 full-output visual-token grid; each frame uses identical canonical single-frame M-RoPE positions",
        "change_metric": "per-token relative L2: ||current - previous|| / ||current||",
        "records": records,
        "summary": summarize(records, thresholds, topk),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "summary": result["summary"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
