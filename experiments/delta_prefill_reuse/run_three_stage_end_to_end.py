"""Integrated Full vs two-stage vs three-stage CodecCompass A/B."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from transformers import AutoConfig, AutoProcessor


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SCRIPTS = ROOT / "scripts"
CORRELATION = ROOT / "experiments" / "token_kv_correlation"
sys.path[:0] = [str(SCRIPTS), str(CORRELATION), str(HERE)]

from benchmark_optimized_reuse import make_block_mask, run_optimized_step, transformer_mac_bound  # noqa: E402
from benchmark_partial_reuse import build_previous_kv  # noqa: E402
from memory_reduce_core import FrameKV  # noqa: E402
from partial_prefill_core import PrefillCache, capture_full_prefill, partial_prefill, topk_mask  # noqa: E402
from probe_layer_reuse import native_cache, patch_dynamic_mask, position_embeddings  # noqa: E402
from probe_llm_kv_compression import (  # noqa: E402
    DEFAULT_CLIPS,
    MODEL_ID,
    PromptCache,
    continuation_log_probs,
    decode_chain,
)
from run_combined_end_to_end import (  # noqa: E402
    EXPECTED_LABELS,
    QUESTIONS,
    distribution_metrics,
    extract_question_kv,
    forced_choice,
)
from run_end_to_end_ab import get_image_token_id, load_text_model, make_prompt_inputs  # noqa: E402
from run_memory_policy import Policy, encode_step, relative_token_change  # noqa: E402
from run_vit_probe import benchmark, group_mask, load_vision_tower, mv_patch_map, prepare_layout, run_variant  # noqa: E402


MEMORY_POLICY = Policy("vit_int4_high75_reuse_low", "vit", 4, 0.75, None)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--clips", type=Path, default=DEFAULT_CLIPS)
    parser.add_argument("--max-clips", type=int, default=2)
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=2.0)
    parser.add_argument("--refresh-ratio", type=float, default=0.25)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--min-pixels", type=int, default=320000)
    parser.add_argument("--max-pixels", type=int, default=320000)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--output", type=Path, default=HERE / "outputs/three_stage_end_to_end_1728.json")
    return parser.parse_args()


def tensor_bytes(tensor: torch.Tensor) -> int:
    return tensor.numel() * tensor.element_size()


def vision_cache_bytes(hidden_cache, kv_cache) -> int:
    hidden = sum(tensor_bytes(item) for item in hidden_cache)
    kv = sum(tensor_bytes(key) + tensor_bytes(value) for key, value in kv_cache)
    return hidden + kv


def frame_from_prefill(cache: PrefillCache) -> FrameKV:
    positions = cache.image_positions
    keys = torch.stack([key[0].index_select(1, positions) for key, _ in cache.layers])
    values = torch.stack([value[0].index_select(1, positions) for _, value in cache.layers])
    return FrameKV(keys, values)


def state_from_prefill(
    cache: PrefillCache,
    position_ids: torch.Tensor,
    sequence_length: int,
    continuation_token: int,
) -> PromptCache:
    return PromptCache(
        layers=cache.layers,
        image_positions=cache.image_positions,
        next_position_ids=position_ids[:, :, -1:] + 1,
        continuation_token=continuation_token,
        sequence_length=sequence_length,
    )


def partial_inputs(text_model, processor, config, image, visual, question, args):
    input_ids, attention_mask, position_ids = make_prompt_inputs(
        processor,
        image,
        question,
        config,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
    )
    image_positions = torch.nonzero(
        input_ids[0] == get_image_token_id(processor), as_tuple=False
    ).flatten()
    if image_positions.numel() != visual.shape[0]:
        raise RuntimeError(f"Image placeholder mismatch: {image_positions.numel()} vs {visual.shape[0]}")
    embeddings = text_model.embed_tokens(input_ids)
    embeddings[0, image_positions] = visual.to(dtype=embeddings.dtype)
    return embeddings, attention_mask, position_ids, image_positions


@torch.inference_mode()
def build_visual_batches(args, processor, clip_paths):
    vision = load_vision_tower(args.model, torch.device("cuda"))
    batches = []
    torch.cuda.reset_peak_memory_stats()
    for clip_path in clip_paths:
        images, vectors, picture_types = decode_chain(clip_path, args.frames)
        question = QUESTIONS.get(clip_path.stem, "Is the depicted activity taking place?")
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
            raise RuntimeError(f"Visual grids differ inside {clip_path.name}")
        grid = grid_cpu.to("cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            groups0, rotary, window_index, cu_window = prepare_layout(
                vision, prepared[0]["pixel_values"].to("cuda"), grid
            )
            pos = position_embeddings(rotary)
            previous_hidden = native_cache(vision, groups0, rotary, cu_window)
            previous_kv = build_previous_kv(vision, previous_hidden, pos)
            i_visual = vision.merger(previous_hidden[-1])[torch.argsort(window_index)].cpu()
            full_visuals = [i_visual]
            reuse_visuals = [i_visual]
            vision_steps = []
            for frame_index in range(1, len(images)):
                groups, _, _, _ = prepare_layout(
                    vision, prepared[frame_index]["pixel_values"].to("cuda"), grid
                )
                motion = mv_patch_map(
                    vectors[frame_index],
                    images[frame_index].size,
                    (int(grid[0, 1]), int(grid[0, 2])),
                )
                selected = group_mask(motion, args.threshold).to("cuda")
                dynamic = patch_dynamic_mask(selected, window_index, vision.spatial_merge_unit)
                window_mask = make_block_mask(dynamic, cu_window)
                full_timing = benchmark(
                    lambda: run_variant(
                        vision, groups, rotary, window_index, cu_window, selected, "full"
                    ),
                    torch.device("cuda"),
                    args.warmup,
                    args.repeats,
                )
                reuse_timing = benchmark(
                    lambda: vision.merger(
                        run_optimized_step(
                            vision,
                            groups,
                            dynamic,
                            previous_hidden,
                            previous_kv,
                            pos,
                            window_mask,
                        )[0][-1]
                    ),
                    torch.device("cuda"),
                    args.warmup,
                    args.repeats,
                )
                full_hidden = native_cache(vision, groups, rotary, cu_window)
                full_visual = vision.merger(full_hidden[-1])[torch.argsort(window_index)].cpu()
                current_hidden, current_kv = run_optimized_step(
                    vision,
                    groups,
                    dynamic,
                    previous_hidden,
                    previous_kv,
                    pos,
                    window_mask,
                )
                reuse_visual = vision.merger(current_hidden[-1])[torch.argsort(window_index)].cpu()
                vision_steps.append(
                    {
                        "frame_index": frame_index,
                        "dynamic_ratio": float(selected.float().mean()),
                        "full_ms": full_timing["median_ms"],
                        "reuse_ms": reuse_timing["median_ms"],
                        "mac_upper_bound": transformer_mac_bound(vision, dynamic, cu_window)[
                            "compute_upper_bound_speedup"
                        ],
                    }
                )
                full_visuals.append(full_visual)
                reuse_visuals.append(reuse_visual)
                previous_hidden, previous_kv = current_hidden, current_kv
            runtime_cache = vision_cache_bytes(previous_hidden, previous_kv)
        batches.append(
            {
                "clip_path": clip_path,
                "images": images,
                "picture_types": picture_types,
                "question": question,
                "full_visuals": full_visuals,
                "reuse_visuals": reuse_visuals,
                "vision_steps": vision_steps,
                "vision_runtime_cache_bytes": runtime_cache,
                "grid_thw": [int(value) for value in grid_cpu[0].tolist()],
            }
        )
    peak_gib = torch.cuda.max_memory_allocated() / 2**30
    del vision
    gc.collect()
    torch.cuda.empty_cache()
    return batches, peak_gib


def summarize(records: list[dict], gops: list[dict]) -> dict:
    def mean(path):
        return float(np.mean([path(item) for item in records]))

    baseline_total = sum(item["timing_ms"]["baseline_total"] for item in records)
    two_total = sum(item["timing_ms"]["two_stage_total"] for item in records)
    three_total = sum(item["timing_ms"]["three_stage_total"] for item in records)
    return {
        "p_frames": len(records),
        "mean_dynamic_ratio": mean(lambda item: item["dynamic_ratio"]),
        "mean_refresh_ratio": mean(lambda item: item["refresh_ratio"]),
        "mean_full_vit_ms": mean(lambda item: item["timing_ms"]["full_vit"]),
        "mean_reuse_vit_ms": mean(lambda item: item["timing_ms"]["reuse_vit"]),
        "vit_speedup": mean(lambda item: item["timing_ms"]["full_vit"])
        / mean(lambda item: item["timing_ms"]["reuse_vit"]),
        "mean_full_prefill_ms": mean(lambda item: item["timing_ms"]["full_prefill"]),
        "mean_two_stage_prefill_ms": mean(lambda item: item["timing_ms"]["two_stage_prefill"]),
        "mean_three_stage_prefill_ms": mean(lambda item: item["timing_ms"]["three_stage_prefill"]),
        "partial_prefill_speedup_vs_full": mean(lambda item: item["timing_ms"]["full_prefill"])
        / mean(lambda item: item["timing_ms"]["three_stage_prefill"]),
        "baseline_model_pipeline_ms": baseline_total / len(records),
        "two_stage_model_pipeline_ms": two_total / len(records),
        "three_stage_model_pipeline_ms": three_total / len(records),
        "two_stage_speedup": baseline_total / two_total,
        "three_stage_speedup": baseline_total / three_total,
        "three_vs_two_speedup": two_total / three_total,
        "three_stage_first_token_mean_kl": mean(lambda item: item["first_token"]["three_stage_vs_full"]["kl"]),
        "three_stage_second_token_mean_kl": mean(lambda item: item["second_token"]["three_stage_vs_full"]["kl"]),
        "three_stage_second_token_max_kl": max(
            item["second_token"]["three_stage_vs_full"]["kl"] for item in records
        ),
        "partial_incremental_second_token_mean_kl": mean(
            lambda item: item["second_token"]["partial_incremental"]["kl"]
        ),
        "memory_incremental_on_partial_mean_kl": mean(
            lambda item: item["second_token"]["memory_incremental_on_partial"]["kl"]
        ),
        "two_stage_second_token_mean_kl": mean(lambda item: item["second_token"]["two_stage_vs_full"]["kl"]),
        "three_stage_first_top1_match_rate": mean(
            lambda item: item["first_token"]["three_stage_vs_full"]["top1_match"]
        ),
        "three_stage_second_top1_match_rate": mean(
            lambda item: item["second_token"]["three_stage_vs_full"]["top1_match"]
        ),
        "three_stage_forced_choice_match_rate": mean(lambda item: item["forced_choice"]["three_matches_full"]),
        "expected_answer_accuracy_full": mean(lambda item: item["forced_choice"]["full_is_expected"]),
        "expected_answer_accuracy_two_stage": mean(lambda item: item["forced_choice"]["two_is_expected"]),
        "expected_answer_accuracy_three_stage": mean(lambda item: item["forced_choice"]["three_is_expected"]),
        "dense_visual_kv_bytes": int(sum(item["dense_visual_kv_bytes"] for item in gops)),
        "two_stage_visual_kv_bytes": int(sum(item["two_stage_visual_kv_bytes"] for item in gops)),
        "three_stage_visual_kv_bytes": int(sum(item["three_stage_visual_kv_bytes"] for item in gops)),
        "mean_vit_runtime_cache_bytes": float(
            np.mean([item["vision_runtime_cache_bytes"] for item in gops])
        ),
        "mean_partial_runtime_cache_bytes": float(
            np.mean([item["partial_runtime_cache_bytes"] for item in gops])
        ),
    }


def main() -> None:
    args = parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    if not torch.cuda.is_available():
        raise RuntimeError("The optimized ViT path requires CUDA")
    clip_paths = sorted(args.clips.glob("*.mp4"))[: args.max_clips]
    if not clip_paths:
        raise FileNotFoundError(f"No MP4 clips found under {args.clips.resolve()}")
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True, use_fast=False)
    config = AutoConfig.from_pretrained(args.model, local_files_only=True)
    visual_batches, vision_peak_gib = build_visual_batches(args, processor, clip_paths)

    text_model, _ = load_text_model(args.model)
    text_model.to("cpu")
    yes_id = processor.tokenizer.encode("Yes", add_special_tokens=False)[0]
    no_id = processor.tokenizer.encode("No", add_special_tokens=False)[0]
    records, gops = [], []
    for batch in visual_batches:
        clip_path = batch["clip_path"]
        images = batch["images"]
        question = batch["question"]
        full_visuals = batch["full_visuals"]
        reuse_visuals = batch["reuse_visuals"]

        anchor_inputs = partial_inputs(
            text_model, processor, config, images[0], reuse_visuals[0], question, args
        )
        active_cache = capture_full_prefill(text_model, *anchor_inputs[:3], anchor_inputs[3])
        anchor_frame = frame_from_prefill(active_cache)
        two_history = [anchor_frame]
        three_history = [anchor_frame]
        dense_bytes = anchor_frame.dense_bytes
        two_bytes = anchor_frame.dense_bytes
        three_bytes = anchor_frame.dense_bytes
        partial_runtime_bytes = active_cache.active_bytes()

        for frame_index in range(1, len(images)):
            full_frame, full_state, full_first, full_prefill_ms = extract_question_kv(
                text_model,
                processor,
                config,
                images[frame_index],
                full_visuals[frame_index],
                question,
                torch.device("cpu"),
                args.min_pixels,
                args.max_pixels,
            )
            reuse_frame, reuse_state, reuse_first, reuse_prefill_ms = extract_question_kv(
                text_model,
                processor,
                config,
                images[frame_index],
                reuse_visuals[frame_index],
                question,
                torch.device("cpu"),
                args.min_pixels,
                args.max_pixels,
            )
            current_inputs = partial_inputs(
                text_model,
                processor,
                config,
                images[frame_index],
                reuse_visuals[frame_index],
                question,
                args,
            )
            partial_begin = time.perf_counter()
            score = relative_token_change(reuse_visuals[frame_index], reuse_visuals[frame_index - 1])
            refresh_mask = topk_mask(score, args.refresh_ratio)
            current_active = partial_prefill(
                text_model,
                current_inputs[0],
                current_inputs[2],
                active_cache,
                refresh_mask,
            )
            partial_prefill_ms = (time.perf_counter() - partial_begin) * 1000
            partial_frame = frame_from_prefill(current_active)

            two_encode_begin = time.perf_counter()
            two_reconstructed, two_step_bytes, groups = encode_step(
                reuse_frame, two_history[-1], score, MEMORY_POLICY
            )
            two_encode_ms = (time.perf_counter() - two_encode_begin) * 1000
            three_encode_begin = time.perf_counter()
            three_reconstructed, three_step_bytes, _ = encode_step(
                partial_frame, three_history[-1], score, MEMORY_POLICY
            )
            three_encode_ms = (time.perf_counter() - three_encode_begin) * 1000
            two_history.append(two_reconstructed)
            three_history.append(three_reconstructed)
            dense_bytes += full_frame.dense_bytes
            two_bytes += two_step_bytes
            three_bytes += three_step_bytes

            common_token = int(full_first.argmax())
            full_state = replace(full_state, continuation_token=common_token)
            reuse_state = replace(reuse_state, continuation_token=common_token)
            partial_state = state_from_prefill(
                current_active,
                current_inputs[2],
                current_inputs[0].shape[1],
                common_token,
            )
            begin = time.perf_counter()
            full_second = continuation_log_probs(text_model, full_state, torch.device("cpu"))
            full_decode_ms = (time.perf_counter() - begin) * 1000
            begin = time.perf_counter()
            reuse_second = continuation_log_probs(text_model, reuse_state, torch.device("cpu"))
            reuse_decode_ms = (time.perf_counter() - begin) * 1000
            begin = time.perf_counter()
            two_second = continuation_log_probs(
                text_model, reuse_state, torch.device("cpu"), two_reconstructed
            )
            two_decode_ms = (time.perf_counter() - begin) * 1000
            begin = time.perf_counter()
            partial_second = continuation_log_probs(text_model, partial_state, torch.device("cpu"))
            partial_decode_ms = (time.perf_counter() - begin) * 1000
            begin = time.perf_counter()
            three_second = continuation_log_probs(
                text_model, partial_state, torch.device("cpu"), three_reconstructed
            )
            three_decode_ms = (time.perf_counter() - begin) * 1000

            vision_step = batch["vision_steps"][frame_index - 1]
            full_choice = forced_choice(full_first, yes_id, no_id)
            two_choice = forced_choice(reuse_first, yes_id, no_id)
            three_choice = forced_choice(current_active.first_log_probs, yes_id, no_id)
            expected = EXPECTED_LABELS.get(clip_path.stem)
            records.append(
                {
                    "clip": clip_path.stem,
                    "frame_index": frame_index,
                    "picture_type": batch["picture_types"][frame_index],
                    "question": question,
                    "expected_label": expected,
                    "dynamic_ratio": vision_step["dynamic_ratio"],
                    "refresh_ratio": float(refresh_mask.float().mean()),
                    "refreshed_tokens": int(refresh_mask.sum()),
                    "memory_groups": groups,
                    "first_token": {
                        "vit_only_vs_full": distribution_metrics(full_first, reuse_first, common_token),
                        "partial_incremental": distribution_metrics(
                            reuse_first, current_active.first_log_probs, int(reuse_first.argmax())
                        ),
                        "three_stage_vs_full": distribution_metrics(
                            full_first, current_active.first_log_probs, common_token
                        ),
                    },
                    "second_token": {
                        "vit_only_vs_full": distribution_metrics(
                            full_second, reuse_second, int(full_second.argmax())
                        ),
                        "two_stage_vs_full": distribution_metrics(
                            full_second, two_second, int(full_second.argmax())
                        ),
                        "partial_incremental": distribution_metrics(
                            reuse_second, partial_second, int(reuse_second.argmax())
                        ),
                        "partial_exact_vs_full": distribution_metrics(
                            full_second, partial_second, int(full_second.argmax())
                        ),
                        "memory_incremental_on_partial": distribution_metrics(
                            partial_second, three_second, int(partial_second.argmax())
                        ),
                        "three_stage_vs_full": distribution_metrics(
                            full_second, three_second, int(full_second.argmax())
                        ),
                    },
                    "forced_choice": {
                        "full": full_choice,
                        "two_stage": two_choice,
                        "three_stage": three_choice,
                        "two_matches_full": two_choice["choice"] == full_choice["choice"],
                        "three_matches_full": three_choice["choice"] == full_choice["choice"],
                        "full_is_expected": full_choice["choice"] == expected,
                        "two_is_expected": two_choice["choice"] == expected,
                        "three_is_expected": three_choice["choice"] == expected,
                    },
                    "timing_ms": {
                        "full_vit": vision_step["full_ms"],
                        "reuse_vit": vision_step["reuse_ms"],
                        "full_prefill": full_prefill_ms,
                        "two_stage_prefill": reuse_prefill_ms,
                        "three_stage_prefill": partial_prefill_ms,
                        "three_stage_core_prefill": current_active.latency_ms,
                        "two_stage_kv_encode": two_encode_ms,
                        "three_stage_kv_encode": three_encode_ms,
                        "full_decode": full_decode_ms,
                        "vit_only_decode": reuse_decode_ms,
                        "two_stage_decode": two_decode_ms,
                        "partial_decode": partial_decode_ms,
                        "three_stage_decode": three_decode_ms,
                        "baseline_total": vision_step["full_ms"] + full_prefill_ms + full_decode_ms,
                        "two_stage_total": vision_step["reuse_ms"]
                        + reuse_prefill_ms
                        + two_encode_ms
                        + two_decode_ms,
                        "three_stage_total": vision_step["reuse_ms"]
                        + partial_prefill_ms
                        + three_encode_ms
                        + three_decode_ms,
                    },
                }
            )
            active_cache = current_active
            partial_runtime_bytes = max(partial_runtime_bytes, current_active.active_bytes())

        gops.append(
            {
                "clip": clip_path.stem,
                "grid_thw": batch["grid_thw"],
                "vit_patches": int(np.prod(batch["grid_thw"])),
                "visual_tokens_per_frame": int(reuse_visuals[0].shape[0]),
                "dense_visual_kv_bytes": dense_bytes,
                "two_stage_visual_kv_bytes": two_bytes,
                "three_stage_visual_kv_bytes": three_bytes,
                "two_stage_compression_ratio": dense_bytes / two_bytes,
                "three_stage_compression_ratio": dense_bytes / three_bytes,
                "vision_runtime_cache_bytes": batch["vision_runtime_cache_bytes"],
                "partial_runtime_cache_bytes": partial_runtime_bytes,
            }
        )
        del two_history, three_history, active_cache
        gc.collect()

    result = {
        "model": args.model,
        "baseline": "full ViT + full language prefill + BF16 visual KV",
        "two_stage": "recursive Block31 ViT + full language prefill + ranked Memory Reduce",
        "three_stage": (
            f"recursive Block31 ViT + top-{args.refresh_ratio:.0%} ViT-delta partial prefill "
            "+ ranked Memory Reduce"
        ),
        "image_pixel_budget": {"min_pixels": args.min_pixels, "max_pixels": args.max_pixels},
        "timing_scope": (
            "ViT trunk after patch embedding + CPU language prefill + KV encode + one cache-read decode; "
            "three-stage prefill includes selector, RoPE/mask setup, 36 layers, and cache mixing. "
            "Video decode, image preprocessing, and prompt embedding are excluded."
        ),
        "vision_peak_cuda_gib": vision_peak_gib,
        "records": records,
        "gops": gops,
        "summary": summarize(records, gops),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "summary": result["summary"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
