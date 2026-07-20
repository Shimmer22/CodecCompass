"""Run TempCompass Full baseline versus the complete CodecCompass quality path."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoConfig, AutoProcessor


HERE = Path(__file__).resolve().parent
BENCHMARK = HERE.parent
ROOT = BENCHMARK.parents[1]
SCRIPTS = ROOT / "scripts"
CORRELATION = ROOT / "experiments" / "token_kv_correlation"
DELTA = ROOT / "experiments" / "delta_prefill_reuse"
sys.path[:0] = [str(SCRIPTS), str(CORRELATION), str(DELTA), str(HERE)]

from benchmark_optimized_reuse import make_block_mask, run_optimized_step  # noqa: E402
from adaptive_selector import adaptive_refresh_mask  # noqa: E402
from benchmark_partial_reuse import build_previous_kv  # noqa: E402
from memory_reduce_core import FrameKV  # noqa: E402
from multiframe_core import (  # noqa: E402
    adjacent_frame_partial_prefill,
    distribution_metrics,
    embeddings_with_visuals,
    extract_choice,
    full_prefill,
    greedy_generate,
    make_prompt_inputs,
    replace_visual_kv,
    split_image_positions,
)
from partial_prefill_core import topk_mask  # noqa: E402
from probe_layer_reuse import native_cache, patch_dynamic_mask, position_embeddings  # noqa: E402
from codec_sampling import sample_original_ip  # noqa: E402
from run_end_to_end_ab import get_image_token_id, load_text_model  # noqa: E402
from run_memory_policy import Policy, encode_step, relative_token_change  # noqa: E402
from run_vit_probe import group_mask, load_vision_tower, mv_patch_map, prepare_layout  # noqa: E402


MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
MEMORY_POLICY = Policy("vit_int4_high75_reuse_low", "vit", 4, 0.75, None)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=BENCHMARK / "manifests" / "smoke_8.json")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-samples", type=int, default=8)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--threshold", type=float, default=2.0)
    parser.add_argument("--refresh-policy", choices=("adaptive", "fixed"), default="adaptive")
    parser.add_argument("--refresh-ratio", type=float, default=0.25)
    parser.add_argument("--refresh-min-ratio", type=float, default=0.25)
    parser.add_argument("--refresh-max-ratio", type=float, default=0.75)
    parser.add_argument("--target-score-mass", type=float, default=0.90)
    parser.add_argument("--delta-magnitude-scale", type=float, default=0.25)
    parser.add_argument("--max-reuse-age", type=int, default=8)
    parser.add_argument("--min-pixels", type=int, default=224 * 224)
    parser.add_argument("--max-pixels", type=int, default=224 * 224)
    parser.add_argument("--max-new-tokens", type=int, default=4)
    parser.add_argument("--sample-interval-s", type=float, default=0.5)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--output", type=Path, default=BENCHMARK / "outputs" / "smoke_8.json")
    return parser.parse_args()


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


@torch.inference_mode()
def extract_visual_case(args, processor, sample, vision):
    source = BENCHMARK / "data" / "raw" / sample["video_file"]
    sampled = sample_original_ip(source, args.sample_interval_s)
    images = [item.image for item in sampled]
    picture_types = [item.picture_type for item in sampled]
    prepared = [
        processor.image_processor(
            images=[image],
            min_pixels=args.min_pixels,
            max_pixels=args.max_pixels,
            return_tensors="pt",
        )
        for image in images
    ]
    grid_cpu = prepared[0]["image_grid_thw"]
    if not all(torch.equal(grid_cpu, item["image_grid_thw"]) for item in prepared):
        raise RuntimeError(f"Visual grid changes within {sample['video_id']}")
    grid = grid_cpu.to("cuda")
    with torch.autocast("cuda", dtype=torch.float16):
        groups0, rotary, window_index, cu_window = prepare_layout(
            vision, prepared[0]["pixel_values"].to("cuda"), grid
        )
        pos = position_embeddings(rotary)
        previous_hidden = native_cache(vision, groups0, rotary, cu_window)
        previous_kv = build_previous_kv(vision, previous_hidden, pos)
        first_visual = vision.merger(previous_hidden[-1])[torch.argsort(window_index)].cpu()
        full_visuals = [first_visual]
        reuse_visuals = [first_visual]
        dynamic_ratios = [1.0]
        motion_fallbacks = [False]
        vit_ms = []
        for frame_index in range(1, len(images)):
            groups, _, _, _ = prepare_layout(
                vision, prepared[frame_index]["pixel_values"].to("cuda"), grid
            )
            is_anchor = sampled[frame_index].full_anchor
            motion_chain = sampled[frame_index].p_motion_chain
            if is_anchor or motion_chain is None:
                selected = torch.ones(
                    int((grid[0, 1] * grid[0, 2] // vision.spatial_merge_unit).item()),
                    dtype=torch.bool,
                    device="cuda",
                )
                motion_fallbacks.append(not is_anchor)
            else:
                motion = np.maximum.reduce([
                    mv_patch_map(
                        vectors,
                        images[frame_index].size,
                        (int(grid[0, 1]), int(grid[0, 2])),
                    )
                    for vectors in motion_chain
                ])
                selected = group_mask(motion, args.threshold).to("cuda")
                motion_fallbacks.append(False)
            dynamic = patch_dynamic_mask(selected, window_index, vision.spatial_merge_unit)
            window_mask = make_block_mask(dynamic, cu_window)
            begin = time.perf_counter()
            full_hidden = native_cache(vision, groups, rotary, cu_window)
            full_ms = (time.perf_counter() - begin) * 1000
            full_visual = vision.merger(full_hidden[-1])[torch.argsort(window_index)].cpu()
            if is_anchor:
                # A real I picture starts a new prediction chain. Do not carry
                # recursive ViT state across the GOP boundary.
                current_hidden = full_hidden
                current_kv = build_previous_kv(vision, current_hidden, pos)
                reuse_ms = full_ms
            else:
                begin = time.perf_counter()
                current_hidden, current_kv = run_optimized_step(
                    vision, groups, dynamic, previous_hidden, previous_kv, pos, window_mask
                )
                reuse_ms = (time.perf_counter() - begin) * 1000
            reuse_visual = vision.merger(current_hidden[-1])[torch.argsort(window_index)].cpu()
            full_visuals.append(full_visual)
            reuse_visuals.append(reuse_visual)
            dynamic_ratios.append(float(selected.float().mean()))
            vit_ms.append({"full": full_ms, "full_on": reuse_ms, "picture_type": picture_types[frame_index]})
            previous_hidden, previous_kv = current_hidden, current_kv
    return {
        "images": images,
        "picture_types": picture_types,
        "grid_thw": grid_cpu.tolist(),
        "full_visuals": full_visuals,
        "reuse_visuals": reuse_visuals,
        "dynamic_ratios": dynamic_ratios,
        "motion_fallbacks": motion_fallbacks,
        "vit_ms": vit_ms,
        "source_video": str(source),
        "timestamps_s": [item.timestamp_s for item in sampled],
        "source_indices": [item.source_index for item in sampled],
        "gop_indices": [item.gop_index for item in sampled],
        "full_anchors": [item.full_anchor for item in sampled],
    }


def frame_kv(prefill, positions) -> FrameKV:
    keys = torch.stack([key[0].index_select(1, positions).cpu() for key, _ in prefill.layers])
    values = torch.stack([value[0].index_select(1, positions).cpu() for _, value in prefill.layers])
    return FrameKV(keys, values)


def compress_visual_history(prefill, scores, full_anchors):
    dense_frames = [frame_kv(prefill, positions) for positions in prefill.frame_positions]
    reconstructed = [dense_frames[0]]
    stored_bytes = dense_frames[0].dense_bytes
    groups = []
    for index in range(1, len(dense_frames)):
        if full_anchors[index]:
            reconstructed.append(dense_frames[index])
            stored_bytes += dense_frames[index].dense_bytes
            groups.append({"anchor": True, "high_tokens": dense_frames[index].tokens, "low_tokens": 0})
            continue
        decoded, step_bytes, group = encode_step(
            dense_frames[index], reconstructed[-1], scores[index], MEMORY_POLICY
        )
        reconstructed.append(decoded)
        stored_bytes += step_bytes
        groups.append(group)
    dense_bytes = sum(frame.dense_bytes for frame in dense_frames)
    return reconstructed, dense_bytes, stored_bytes, groups


def delta_score_diagnostics(scores, picture_types, full_anchors):
    """Describe selector concentration independently of the chosen refresh ratio."""
    frames = []
    for index, (score, kind, anchor) in enumerate(zip(scores, picture_types, full_anchors)):
        values = score.float().flatten()
        total = float(values.sum())
        energy = {}
        for ratio in (0.25, 0.5, 0.75):
            count = max(1, int(np.ceil(values.numel() * ratio)))
            selected = torch.topk(values, k=count, sorted=False).values
            energy[f"top{int(ratio * 100)}_score_mass"] = float(selected.sum()) / max(total, 1e-12)
        quantiles = torch.quantile(values, torch.tensor([0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0]))
        frames.append({
            "frame_index": index,
            "picture_type": kind,
            "full_anchor": bool(anchor),
            "tokens": values.numel(),
            "score_mean": float(values.mean()),
            "score_quantiles": {
                name: float(value) for name, value in zip(
                    ("q0", "q25", "q50", "q75", "q90", "q95", "q100"), quantiles
                )
            },
            **energy,
        })
    reusable = [item for item in frames if not item["full_anchor"]]
    return {
        "frames": frames,
        "reusable_frames": len(reusable),
        "mean_top25_score_mass_reusable": (
            float(np.mean([item["top25_score_mass"] for item in reusable])) if reusable else None
        ),
        "min_top25_score_mass_reusable": (
            float(np.min([item["top25_score_mass"] for item in reusable])) if reusable else None
        ),
        "mean_top50_score_mass_reusable": (
            float(np.mean([item["top50_score_mass"] for item in reusable])) if reusable else None
        ),
        "mean_top75_score_mass_reusable": (
            float(np.mean([item["top75_score_mass"] for item in reusable])) if reusable else None
        ),
    }


def summarize(records):
    by_dimension = {}
    for dimension in sorted({record["dimension"] for record in records}):
        rows = [record for record in records if record["dimension"] == dimension]
        by_dimension[dimension] = {
            "samples": len(rows),
            "baseline_accuracy": float(np.mean([row["baseline_correct"] for row in rows])),
            "full_on_accuracy": float(np.mean([row["full_on_correct"] for row in rows])),
        }
        by_dimension[dimension]["drop_points"] = 100 * (
            by_dimension[dimension]["full_on_accuracy"] - by_dimension[dimension]["baseline_accuracy"]
        )
    baseline_accuracy = float(np.mean([record["baseline_correct"] for record in records]))
    full_on_accuracy = float(np.mean([record["full_on_correct"] for record in records]))
    baseline_correct_rows = [record for record in records if record["baseline_correct"]]
    return {
        "samples": len(records),
        "baseline_accuracy": baseline_accuracy,
        "full_on_accuracy": full_on_accuracy,
        "drop_points": 100 * (full_on_accuracy - baseline_accuracy),
        "answer_agreement": float(np.mean([record["baseline_choice"] == record["full_on_choice"] for record in records])),
        "baseline_correct_retention": (
            float(np.mean([record["full_on_correct"] for record in baseline_correct_rows]))
            if baseline_correct_rows else None
        ),
        "mean_first_token_kl": float(np.mean([record["first_token_metrics"]["kl"] for record in records])),
        "max_first_token_kl": float(np.max([record["first_token_metrics"]["kl"] for record in records])),
        "mean_dynamic_ratio_p_frames": float(np.mean([record["mean_dynamic_ratio_p_frames"] for record in records])),
        "mean_motion_fallback_rate_p_frames": float(np.mean([record["motion_fallback_rate_p_frames"] for record in records])),
        "mean_visual_refresh_ratio": float(np.mean([record["mean_visual_refresh_ratio"] for record in records])),
        "mean_visual_kv_compression_ratio": float(np.mean([record["visual_kv_compression_ratio"] for record in records])),
        "by_dimension": by_dimension,
        "prediction_parse_failures": dict(Counter(
            variant for record in records for variant, choice in (
                ("baseline", record["baseline_choice"]), ("full_on", record["full_on_choice"])
            ) if choice is None
        )),
    }


def main() -> None:
    args = parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    if not torch.cuda.is_available():
        raise RuntimeError("CodecCompass ViT requires CUDA")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    samples = manifest["samples"][args.start_index : args.start_index + args.max_samples]
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True, use_fast=False)
    model_config = AutoConfig.from_pretrained(args.model, local_files_only=True)

    vision = load_vision_tower(args.model, torch.device("cuda"))
    visual_cases = []
    for index, sample in enumerate(samples, 1):
        print(f"[vision {index}/{len(samples)}] {sample['sample_id']}", flush=True)
        visual_cases.append(extract_visual_case(args, processor, sample, vision))
    del vision
    gc.collect()
    torch.cuda.empty_cache()

    text_model, _ = load_text_model(args.model)
    text_model.to("cpu")
    records = []
    equivalence = None
    for index, (sample, case) in enumerate(zip(samples, visual_cases), 1):
        print(f"[language {index}/{len(samples)}] {sample['sample_id']}", flush=True)
        encoded, position_ids = make_prompt_inputs(
            processor, case["images"], sample, model_config, args.min_pixels, args.max_pixels
        )
        frame_positions = split_image_positions(
            encoded["input_ids"], get_image_token_id(processor), encoded["image_grid_thw"]
        )
        full_embeddings = embeddings_with_visuals(
            text_model, encoded["input_ids"], frame_positions, case["full_visuals"]
        )
        reuse_embeddings = embeddings_with_visuals(
            text_model, encoded["input_ids"], frame_positions, case["reuse_visuals"]
        )
        baseline = full_prefill(
            text_model, full_embeddings, encoded["attention_mask"], position_ids, frame_positions
        )
        scores = [torch.ones_like(relative_token_change(case["reuse_visuals"][0], case["reuse_visuals"][0]))]
        refresh_masks = [torch.ones_like(scores[0], dtype=torch.bool)]
        reuse_age = torch.zeros_like(scores[0], dtype=torch.int64)
        selector_diagnostics = [{
            "frame_index": 0,
            "policy": "anchor",
            "realized_refresh_ratio": 1.0,
            "stale_forced_tokens": 0,
        }]
        for frame_index in range(1, len(case["images"])):
            score = relative_token_change(case["reuse_visuals"][frame_index], case["reuse_visuals"][frame_index - 1])
            scores.append(score)
            if case["full_anchors"][frame_index]:
                mask = torch.ones_like(score, dtype=torch.bool)
                reuse_age.zero_()
                selector_diagnostics.append({
                    "frame_index": frame_index,
                    "policy": "anchor",
                    "realized_refresh_ratio": 1.0,
                    "stale_forced_tokens": 0,
                })
            elif args.refresh_policy == "adaptive":
                selection = adaptive_refresh_mask(
                    score,
                    reuse_age,
                    target_score_mass=args.target_score_mass,
                    min_ratio=args.refresh_min_ratio,
                    max_ratio=args.refresh_max_ratio,
                    magnitude_scale=args.delta_magnitude_scale,
                    max_reuse_age=args.max_reuse_age,
                )
                mask = selection.mask
                reuse_age = selection.next_reuse_age
                selector_diagnostics.append({
                    "frame_index": frame_index,
                    "policy": "adaptive",
                    **selection.diagnostics,
                })
            else:
                mask = topk_mask(score, args.refresh_ratio)
                reuse_age = torch.where(mask, torch.zeros_like(reuse_age), reuse_age + 1)
                selector_diagnostics.append({
                    "frame_index": frame_index,
                    "policy": "fixed",
                    "realized_refresh_ratio": float(mask.float().mean()),
                    "stale_forced_tokens": 0,
                })
            refresh_masks.append(mask)

        if equivalence is None:
            reuse_full = full_prefill(
                text_model, reuse_embeddings, encoded["attention_mask"], position_ids, frame_positions
            )
            refresh_all = tuple(torch.ones_like(mask) for mask in refresh_masks)
            partial_all = adjacent_frame_partial_prefill(
                text_model, reuse_embeddings, position_ids, frame_positions, refresh_all
            )
            top_id = int(reuse_full.first_log_probs.argmax())
            equivalence = distribution_metrics(reuse_full.first_log_probs, partial_all.first_log_probs, top_id)
            if not equivalence["top1_match"] or equivalence["kl"] > 0.01:
                raise RuntimeError(f"100% refresh equivalence gate failed: {equivalence}")

        full_on = adjacent_frame_partial_prefill(
            text_model, reuse_embeddings, position_ids, frame_positions, tuple(refresh_masks)
        )
        reconstructed, dense_bytes, stored_bytes, memory_groups = compress_visual_history(
            full_on, scores, case["full_anchors"]
        )
        replaced_layers = replace_visual_kv(full_on.layers, frame_positions, reconstructed)
        baseline_text = greedy_generate(
            text_model, processor.tokenizer, baseline, position_ids, args.max_new_tokens
        )
        full_on_text = greedy_generate(
            text_model, processor.tokenizer, full_on, position_ids, args.max_new_tokens, replaced_layers
        )
        baseline_choice = extract_choice(baseline_text)
        full_on_choice = extract_choice(full_on_text)
        answer_id_tokens = processor.tokenizer.encode(sample["answer"], add_special_tokens=False)
        if len(answer_id_tokens) != 1:
            raise RuntimeError(f"Answer letter is not one token: {sample['answer']} -> {answer_id_tokens}")
        record = {
            "sample_id": sample["sample_id"],
            "video_id": sample["video_id"],
            "dimension": sample["dimension"],
            "question": sample["question"],
            "options": sample["options"],
            "answer": sample["answer"],
            "baseline_text": baseline_text,
            "full_on_text": full_on_text,
            "baseline_choice": baseline_choice,
            "full_on_choice": full_on_choice,
            "baseline_correct": baseline_choice == sample["answer"],
            "full_on_correct": full_on_choice == sample["answer"],
            "first_token_metrics": distribution_metrics(
                baseline.first_log_probs, full_on.first_log_probs, answer_id_tokens[0]
            ),
            "mean_dynamic_ratio_p_frames": float(np.mean([
                ratio for ratio, kind in zip(case["dynamic_ratios"][1:], case["picture_types"][1:]) if kind == "P"
            ])),
            "motion_fallback_rate_p_frames": float(np.mean([
                fallback for fallback, kind in zip(case["motion_fallbacks"][1:], case["picture_types"][1:]) if kind == "P"
            ])),
            "mean_visual_refresh_ratio": float(np.mean([
                mask.float().mean() for mask, kind in zip(refresh_masks[1:], case["picture_types"][1:]) if kind == "P"
            ])),
            "visual_kv_dense_bytes": dense_bytes,
            "visual_kv_stored_bytes": stored_bytes,
            "visual_kv_compression_ratio": dense_bytes / stored_bytes,
            "picture_types": case["picture_types"],
            "sampled_frame_count": len(case["images"]),
            "sampled_timestamps_s": case["timestamps_s"],
            "sampled_source_indices": case["source_indices"],
            "sampled_gop_indices": case["gop_indices"],
            "sampled_full_anchors": case["full_anchors"],
            "full_anchor_ratio": float(np.mean(case["full_anchors"])),
            "grid_thw": case["grid_thw"],
            "memory_groups": memory_groups,
            "post_vit_delta_scores": delta_score_diagnostics(
                scores, case["picture_types"], case["full_anchors"]
            ),
            "selector_diagnostics": selector_diagnostics,
            "timing_ms": {
                "baseline_prefill": baseline.latency_ms,
                "full_on_partial_prefill": full_on.latency_ms,
                "mean_full_vit_p_frame": float(np.mean([
                    item["full"] for item in case["vit_ms"] if item["picture_type"] == "P"
                ])),
                "mean_full_on_vit_p_frame": float(np.mean([
                    item["full_on"] for item in case["vit_ms"] if item["picture_type"] == "P"
                ])),
            },
        }
        records.append(record)
        payload = {
            "status": "running",
            "configuration": {
                "model": args.model,
                "sampling": "original_gop_i_plus_eligible_p",
                "minimum_sample_interval_s": args.sample_interval_s,
                "mv_threshold_px": args.threshold,
                "language_refresh_policy": args.refresh_policy,
                "fixed_language_refresh_ratio": args.refresh_ratio,
                "adaptive_language_refresh": {
                    "min_ratio": args.refresh_min_ratio,
                    "max_ratio": args.refresh_max_ratio,
                    "target_score_mass": args.target_score_mass,
                    "magnitude_scale": args.delta_magnitude_scale,
                    "max_reuse_age": args.max_reuse_age,
                },
                "memory_policy": MEMORY_POLICY.name,
                "pixel_budget": args.min_pixels,
                "manifest": str(args.manifest),
                "start_index": args.start_index,
            },
            "equivalence_gate": equivalence,
            "records": records,
            "summary": summarize(records),
        }
        write_json(args.output, payload)
        print(json.dumps({"baseline": baseline_text, "full_on": full_on_text}, ensure_ascii=False), flush=True)

    payload["status"] = "complete"
    write_json(args.output, payload)
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
