"""Evaluate recursive ViT-delta-guided partial LLM prefill on a strict I+P chain."""

from __future__ import annotations

import argparse
import gc
import json
import sys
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

from benchmark_optimized_reuse import make_block_mask, run_optimized_step  # noqa: E402
from benchmark_partial_reuse import build_previous_kv  # noqa: E402
from partial_prefill_core import PrefillCache, capture_full_prefill, partial_prefill, topk_mask  # noqa: E402
from probe_layer_reuse import native_cache, patch_dynamic_mask, position_embeddings  # noqa: E402
from probe_llm_kv_compression import DEFAULT_CLIPS, PromptCache, continuation_log_probs, decode_chain  # noqa: E402
from run_combined_end_to_end import (  # noqa: E402
    EXPECTED_LABELS,
    QUESTIONS,
    distribution_metrics,
    forced_choice,
)
from run_end_to_end_ab import get_image_token_id, load_text_model, make_prompt_inputs  # noqa: E402
from run_memory_policy import relative_token_change  # noqa: E402
from run_vit_probe import group_mask, load_vision_tower, mv_patch_map, prepare_layout  # noqa: E402


DEFAULT_POLICIES = "reuse,delta25,delta50,random25,motion25,oracle25"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--clip", type=Path, default=DEFAULT_CLIPS / "01_applyeyemakeup_f10_ipppp.mp4")
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=2.0)
    parser.add_argument("--min-pixels", type=int, default=320000)
    parser.add_argument("--max-pixels", type=int, default=320000)
    parser.add_argument("--policies", default=DEFAULT_POLICIES)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--output", type=Path, default=HERE / "outputs/delta_prefill_probe_1728.json")
    return parser.parse_args()


def merger_motion_scores(patch_motion: np.ndarray, merge: int = 2) -> torch.Tensor:
    height, width = patch_motion.shape
    grouped = patch_motion.reshape(height // merge, merge, width // merge, merge).max(axis=(1, 3))
    return torch.from_numpy(grouped.reshape(-1).copy()).float()


@torch.inference_mode()
def build_visual_chain(args, processor):
    images, vectors, picture_types = decode_chain(args.clip, args.frames)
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
        raise RuntimeError("Visual grids differ inside the GOP")
    device = torch.device("cuda")
    vision = load_vision_tower(args.model, device)
    grid = grid_cpu.to(device)
    with torch.autocast("cuda", dtype=torch.float16):
        groups0, rotary, window_index, cu_window = prepare_layout(
            vision, prepared[0]["pixel_values"].to(device), grid
        )
        pos = position_embeddings(rotary)
        previous_hidden = native_cache(vision, groups0, rotary, cu_window)
        previous_kv = build_previous_kv(vision, previous_hidden, pos)
        visual0 = vision.merger(previous_hidden[-1])[torch.argsort(window_index)].cpu()
        visuals = [visual0]
        motion_scores = [torch.zeros(visual0.shape[0])]
        dynamic_ratios = [1.0]
        for frame_index in range(1, len(images)):
            groups, _, _, _ = prepare_layout(
                vision, prepared[frame_index]["pixel_values"].to(device), grid
            )
            motion = mv_patch_map(
                vectors[frame_index],
                images[frame_index].size,
                (int(grid[0, 1]), int(grid[0, 2])),
            )
            selected = group_mask(motion, args.threshold).to(device)
            dynamic = patch_dynamic_mask(selected, window_index, vision.spatial_merge_unit)
            window_mask = make_block_mask(dynamic, cu_window)
            current_hidden, current_kv = run_optimized_step(
                vision,
                groups,
                dynamic,
                previous_hidden,
                previous_kv,
                pos,
                window_mask,
            )
            visual = vision.merger(current_hidden[-1])[torch.argsort(window_index)].cpu()
            score = merger_motion_scores(motion)
            if score.numel() != visual.shape[0]:
                raise RuntimeError(f"Motion/visual token mismatch: {score.numel()} vs {visual.shape[0]}")
            visuals.append(visual)
            motion_scores.append(score)
            dynamic_ratios.append(float(selected.float().mean()))
            previous_hidden, previous_kv = current_hidden, current_kv
    grid_thw = [int(value) for value in grid_cpu[0].tolist()]
    del vision, previous_hidden, previous_kv
    gc.collect()
    torch.cuda.empty_cache()
    return images, picture_types, visuals, motion_scores, dynamic_ratios, grid_thw


def prompt_inputs(text_model, processor, config, image, visual, question, args):
    input_ids, attention_mask, position_ids = make_prompt_inputs(
        processor,
        image,
        question,
        config,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
    )
    image_id = get_image_token_id(processor)
    image_positions = torch.nonzero(input_ids[0] == image_id, as_tuple=False).flatten()
    if image_positions.numel() != visual.shape[0]:
        raise RuntimeError(f"Image placeholder mismatch: {image_positions.numel()} vs {visual.shape[0]}")
    embeddings = text_model.embed_tokens(input_ids)
    embeddings[0, image_positions] = visual.to(dtype=embeddings.dtype)
    return embeddings, attention_mask, position_ids, image_positions


def prompt_state(cache: PrefillCache, position_ids: torch.Tensor, sequence_length: int, token: int) -> PromptCache:
    return PromptCache(
        layers=cache.layers,
        image_positions=cache.image_positions,
        next_position_ids=position_ids[:, :, -1:] + 1,
        continuation_token=token,
        sequence_length=sequence_length,
    )


def oracle_scores(current: PrefillCache, previous: PrefillCache) -> torch.Tensor:
    positions = current.image_positions
    energy = torch.zeros(positions.numel(), dtype=torch.float32)
    for (current_key, current_value), (previous_key, previous_value) in zip(current.layers, previous.layers):
        key_delta = current_key[0].index_select(1, positions) - previous_key[0].index_select(1, positions)
        value_delta = current_value[0].index_select(1, positions) - previous_value[0].index_select(1, positions)
        energy += key_delta.float().square().mean(dim=(0, 2))
        energy += value_delta.float().square().mean(dim=(0, 2))
    return energy.sqrt()


def selector_mask(
    policy: str,
    frame_index: int,
    visuals: list[torch.Tensor],
    motion_scores: list[torch.Tensor],
    full: list[PrefillCache],
) -> torch.Tensor:
    tokens = visuals[frame_index].shape[0]
    if policy == "reuse":
        return torch.zeros(tokens, dtype=torch.bool)
    name, ratio_text = policy.rsplit("delta", 1) if policy.startswith("delta") else (None, None)
    if name is not None:
        return topk_mask(relative_token_change(visuals[frame_index], visuals[frame_index - 1]), int(ratio_text) / 100)
    if policy.startswith("random"):
        ratio = int(policy.removeprefix("random")) / 100
        generator = torch.Generator().manual_seed(20260720 + frame_index)
        return topk_mask(torch.rand(tokens, generator=generator), ratio)
    if policy.startswith("motion"):
        ratio = int(policy.removeprefix("motion")) / 100
        return topk_mask(motion_scores[frame_index], ratio)
    if policy.startswith("oracle"):
        ratio = int(policy.removeprefix("oracle")) / 100
        return topk_mask(oracle_scores(full[frame_index], full[frame_index - 1]), ratio)
    raise ValueError(f"Unknown policy: {policy}")


def summarize(records: list[dict]) -> dict:
    by_policy = {}
    for policy in sorted({item["policy"] for item in records}):
        rows = [item for item in records if item["policy"] == policy]
        by_policy[policy] = {
            "frames": len(rows),
            "mean_refresh_ratio": float(np.mean([row["refresh_ratio"] for row in rows])),
            "mean_partial_prefill_ms": float(np.mean([row["partial_prefill_ms"] for row in rows])),
            "mean_full_prefill_ms": float(np.mean([row["full_prefill_ms"] for row in rows])),
            "measured_prefill_speedup": float(
                np.mean([row["full_prefill_ms"] for row in rows])
                / np.mean([row["partial_prefill_ms"] for row in rows])
            ),
            "mean_first_token_kl": float(np.mean([row["first_token"]["kl"] for row in rows])),
            "max_first_token_kl": float(np.max([row["first_token"]["kl"] for row in rows])),
            "mean_second_token_kl": float(np.mean([row["second_token"]["kl"] for row in rows])),
            "max_second_token_kl": float(np.max([row["second_token"]["kl"] for row in rows])),
            "first_top1_match_rate": float(np.mean([row["first_token"]["top1_match"] for row in rows])),
            "second_top1_match_rate": float(np.mean([row["second_token"]["top1_match"] for row in rows])),
            "forced_choice_match_rate": float(np.mean([row["forced_choice_match"] for row in rows])),
        }
    return by_policy


def main() -> None:
    args = parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    if not torch.cuda.is_available():
        raise RuntimeError("The upstream optimized ViT path requires CUDA")
    if not args.clip.exists():
        raise FileNotFoundError(args.clip)
    policies = [item.strip() for item in args.policies.split(",") if item.strip()]
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True, use_fast=False)
    config = AutoConfig.from_pretrained(args.model, local_files_only=True)
    images, picture_types, visuals, motion_scores, dynamic_ratios, grid_thw = build_visual_chain(args, processor)

    text_model, _ = load_text_model(args.model)
    text_model.to("cpu")
    question = QUESTIONS.get(args.clip.stem, "Is the depicted activity taking place?")
    prepared = [
        prompt_inputs(text_model, processor, config, image, visual, question, args)
        for image, visual in zip(images, visuals)
    ]
    full = []
    for embeddings, attention_mask, position_ids, image_positions in prepared:
        full.append(capture_full_prefill(text_model, embeddings, attention_mask, position_ids, image_positions))

    yes_id = processor.tokenizer.encode("Yes", add_special_tokens=False)[0]
    no_id = processor.tokenizer.encode("No", add_special_tokens=False)[0]
    full_second = {}
    for frame_index in range(1, len(images)):
        common = int(full[frame_index].first_log_probs.argmax())
        state = prompt_state(full[frame_index], prepared[frame_index][2], prepared[frame_index][0].shape[1], common)
        full_second[frame_index] = continuation_log_probs(text_model, state, torch.device("cpu"))

    records = []
    for policy in policies:
        previous = full[0]
        for frame_index in range(1, len(images)):
            refresh = selector_mask(policy, frame_index, visuals, motion_scores, full)
            embeddings, _, position_ids, _ = prepared[frame_index]
            current = partial_prefill(text_model, embeddings, position_ids, previous, refresh)
            common = int(full[frame_index].first_log_probs.argmax())
            current_state = prompt_state(current, position_ids, embeddings.shape[1], common)
            current_second = continuation_log_probs(text_model, current_state, torch.device("cpu"))
            full_choice = forced_choice(full[frame_index].first_log_probs, yes_id, no_id)
            current_choice = forced_choice(current.first_log_probs, yes_id, no_id)
            records.append(
                {
                    "policy": policy,
                    "frame_index": frame_index,
                    "picture_type": picture_types[frame_index],
                    "codec_dynamic_ratio": dynamic_ratios[frame_index],
                    "refresh_ratio": float(refresh.float().mean()),
                    "refreshed_tokens": int(refresh.sum()),
                    "full_prefill_ms": full[frame_index].latency_ms,
                    "partial_prefill_ms": current.latency_ms,
                    "first_token": distribution_metrics(
                        full[frame_index].first_log_probs,
                        current.first_log_probs,
                        common,
                    ),
                    "second_token": distribution_metrics(
                        full_second[frame_index],
                        current_second,
                        int(full_second[frame_index].argmax()),
                    ),
                    "full_choice": full_choice,
                    "partial_choice": current_choice,
                    "forced_choice_match": current_choice["choice"] == full_choice["choice"],
                }
            )
            previous = current

    result = {
        "model": args.model,
        "clip": str(args.clip.resolve()),
        "question": question,
        "expected_label": EXPECTED_LABELS.get(args.clip.stem),
        "grid_thw": grid_thw,
        "vit_patches": int(np.prod(grid_thw)),
        "visual_tokens": int(visuals[0].shape[0]),
        "sequence_length": int(prepared[0][0].shape[1]),
        "policies": policies,
        "active_cache_bytes": full[0].active_bytes(),
        "timing_scope": (
            "CPU language tower; full capture includes native mask/RoPE setup and output_hidden_states. "
            "Partial timing includes 36 decoder layers and cache mixing, but excludes prompt embedding, "
            "selector scoring, and one-time RoPE/causal-mask construction."
        ),
        "records": records,
        "summary": summarize(records),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "summary": result["summary"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
