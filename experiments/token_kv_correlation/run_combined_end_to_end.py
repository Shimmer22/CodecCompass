"""End-to-end A/B for optimized Block31 ViT reuse plus ranked KV storage."""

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
import torch.nn.functional as F
from transformers import AutoConfig, AutoProcessor


HERE = Path(__file__).resolve().parent
CODECSIGHT = HERE.parents[1]
SCRIPTS = CODECSIGHT / "scripts"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(HERE))

from benchmark_optimized_reuse import make_block_mask, run_optimized_step, transformer_mac_bound  # noqa: E402
from benchmark_partial_reuse import build_previous_kv  # noqa: E402
from memory_reduce_core import FrameKV  # noqa: E402
from probe_layer_reuse import native_cache, patch_dynamic_mask, position_embeddings  # noqa: E402
from probe_llm_kv_compression import (  # noqa: E402
    DEFAULT_CLIPS,
    MODEL_ID,
    PromptCache,
    cache_layers,
    continuation_log_probs,
    decode_chain,
)
from run_end_to_end_ab import get_image_token_id, load_text_model, make_prompt_inputs  # noqa: E402
from run_memory_policy import Policy, encode_step, relative_token_change  # noqa: E402
from run_vit_probe import benchmark, group_mask, load_vision_tower, mv_patch_map, prepare_layout, run_variant  # noqa: E402


QUESTIONS = {
    "01_applyeyemakeup_f10_ipppp": "Is the person playing basketball?",
    "05_balancebeam_f10_ipppp": "Is a person performing on a balance beam?",
    "07_baseballpitch_f10_ipppp": "Is a person pitching or throwing a baseball?",
    "10_benchpress_f10_ipppp": "Is the person applying makeup?",
}
EXPECTED_LABELS = {
    "01_applyeyemakeup_f10_ipppp": "No",
    "05_balancebeam_f10_ipppp": "Yes",
    "07_baseballpitch_f10_ipppp": "Yes",
    "10_benchpress_f10_ipppp": "No",
}
MEMORY_POLICY = Policy("vit_int4_high75_reuse_low", "vit", 4, 0.75, None)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--clips", type=Path, default=DEFAULT_CLIPS)
    parser.add_argument("--max-clips", type=int, default=4)
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=2.0)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--llm-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--min-pixels", type=int, default=224 * 224)
    parser.add_argument("--max-pixels", type=int, default=224 * 224)
    parser.add_argument("--output", type=Path, default=HERE / "outputs/combined_end_to_end.json")
    return parser.parse_args()


def tensor_bytes(tensor: torch.Tensor) -> int:
    return tensor.numel() * tensor.element_size()


def cache_bytes(hidden_cache, kv_cache) -> int:
    hidden = sum(tensor_bytes(item) for item in hidden_cache)
    kv = sum(tensor_bytes(key) + tensor_bytes(value) for key, value in kv_cache)
    return hidden + kv


@torch.inference_mode()
def extract_question_kv(
    text_model,
    processor,
    config,
    image,
    visual,
    question,
    device,
    min_pixels,
    max_pixels,
):
    input_ids, attention_mask, position_ids = make_prompt_inputs(
        processor,
        image,
        question,
        config,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
    )
    image_id = get_image_token_id(processor)
    input_ids = input_ids.to(device)
    image_positions = torch.nonzero(input_ids[0] == image_id, as_tuple=False).flatten()
    if image_positions.numel() != visual.shape[0]:
        raise RuntimeError(f"placeholder mismatch: {image_positions.numel()} vs {visual.shape[0]}")
    embeds = text_model.embed_tokens(input_ids)
    embeds[0, image_positions] = visual.to(device=device, dtype=embeds.dtype)
    begin = time.perf_counter()
    output = text_model(
        inputs_embeds=embeds,
        attention_mask=attention_mask.to(device),
        position_ids=position_ids.to(device),
        use_cache=True,
        return_dict=True,
    )
    prefill_ms = (time.perf_counter() - begin) * 1000
    layers = cache_layers(output.past_key_values)
    keys = torch.stack([layer[0][0, :, image_positions, :].cpu() for layer in layers])
    values = torch.stack([layer[1][0, :, image_positions, :].cpu() for layer in layers])
    logits = F.linear(output.last_hidden_state[:, -1].float(), text_model.embed_tokens.weight.float())[0]
    log_probs = logits.log_softmax(dim=-1).cpu()
    state = PromptCache(
        layers=tuple((layer[0].cpu(), layer[1].cpu()) for layer in layers),
        image_positions=image_positions.cpu(),
        next_position_ids=(position_ids[:, :, -1:] + 1).cpu(),
        continuation_token=int(log_probs.argmax()),
        sequence_length=int(input_ids.shape[1]),
    )
    return FrameKV(keys, values), state, log_probs, prefill_ms


def distribution_metrics(reference: torch.Tensor, candidate: torch.Tensor, label_id: int) -> dict:
    return {
        "kl": float(F.kl_div(candidate, reference.exp(), reduction="sum", log_target=False)),
        "label_logprob_delta": float(candidate[label_id] - reference[label_id]),
        "top1_match": bool(candidate.argmax() == reference.argmax()),
    }


def forced_choice(log_probs: torch.Tensor, yes_id: int, no_id: int) -> dict:
    pair = torch.softmax(torch.tensor([float(log_probs[yes_id]), float(log_probs[no_id])]), dim=0)
    return {"choice": "Yes" if pair[0] >= pair[1] else "No", "p_yes": float(pair[0]), "p_no": float(pair[1])}


def summarize(records: list[dict], gops: list[dict]) -> dict:
    baseline_total = sum(item["timing_ms"]["baseline_total"] for item in records)
    combined_total = sum(item["timing_ms"]["combined_total"] for item in records)
    dense_bytes = int(sum(item["dense_visual_kv_bytes"] for item in gops))
    combined_bytes = int(sum(item["combined_visual_kv_bytes"] for item in gops))
    runtime_cache_bytes = float(np.mean([item["vit_reuse_runtime_cache_bytes"] for item in gops]))
    stored_frames = len(records) + len(gops)
    saved_per_frame = (dense_bytes - combined_bytes) / stored_frames
    return {
        "p_frames": len(records),
        "mean_dynamic_ratio": float(np.mean([item["dynamic_ratio"] for item in records])),
        "mean_full_vit_ms": float(np.mean([item["timing_ms"]["full_vit"] for item in records])),
        "mean_reuse_vit_ms": float(np.mean([item["timing_ms"]["reuse_vit"] for item in records])),
        "vit_speedup": float(sum(item["timing_ms"]["full_vit"] for item in records) / sum(item["timing_ms"]["reuse_vit"] for item in records)),
        "mean_vit_mac_upper_bound": float(np.mean([item["vit_mac_upper_bound"] for item in records])),
        "mean_baseline_prefill_ms": float(np.mean([item["timing_ms"]["baseline_prefill"] for item in records])),
        "mean_combined_prefill_ms": float(np.mean([item["timing_ms"]["combined_prefill"] for item in records])),
        "mean_kv_encode_ms": float(np.mean([item["timing_ms"]["kv_encode"] for item in records])),
        "model_pipeline_speedup": baseline_total / combined_total,
        "baseline_model_pipeline_ms": baseline_total / len(records),
        "combined_model_pipeline_ms": combined_total / len(records),
        "first_token_vit_only_mean_kl": float(np.mean([item["first_token"]["vit_only_vs_full"]["kl"] for item in records])),
        "first_token_vit_only_max_kl": float(np.max([item["first_token"]["vit_only_vs_full"]["kl"] for item in records])),
        "second_token_combined_mean_kl": float(np.mean([item["second_token"]["combined_vs_full"]["kl"] for item in records])),
        "second_token_combined_max_kl": float(np.max([item["second_token"]["combined_vs_full"]["kl"] for item in records])),
        "second_token_vit_only_mean_kl": float(np.mean([item["second_token"]["vit_only_vs_full"]["kl"] for item in records])),
        "memory_incremental_mean_kl": float(np.mean([item["second_token"]["memory_incremental"]["kl"] for item in records])),
        "memory_incremental_max_kl": float(np.max([item["second_token"]["memory_incremental"]["kl"] for item in records])),
        "baseline_choice_match_rate": float(np.mean([item["first_token"]["combined_choice_matches_full"] for item in records])),
        "expected_answer_accuracy_full": float(np.mean([item["first_token"]["full"]["choice"] == item["expected_label"] for item in records])),
        "expected_answer_accuracy_combined": float(np.mean([item["first_token"]["combined"]["choice"] == item["expected_label"] for item in records])),
        "dense_visual_kv_bytes": dense_bytes,
        "combined_visual_kv_bytes": combined_bytes,
        "visual_kv_compression_ratio": dense_bytes / combined_bytes,
        "mean_vit_reuse_runtime_cache_bytes": runtime_cache_bytes,
        "persistent_saving_bytes_per_stored_frame": saved_per_frame,
        "runtime_cache_break_even_stored_frames": runtime_cache_bytes / saved_per_frame,
    }


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("The optimized ViT path requires CUDA")
    clip_paths = sorted(args.clips.glob("*.mp4"))[: args.max_clips]
    if not clip_paths:
        raise FileNotFoundError(f"No MP4 clips found under {args.clips.resolve()}")
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True, use_fast=False)
    config = AutoConfig.from_pretrained(args.model, local_files_only=True)
    vision = load_vision_tower(args.model, torch.device("cuda"))
    visual_batches = []
    torch.cuda.reset_peak_memory_stats()
    for clip_path in clip_paths:
        images, vectors, picture_types = decode_chain(clip_path, args.frames)
        question = QUESTIONS.get(clip_path.stem, "Is the depicted activity taking place?")
        prepared = []
        for image in images:
            batch = processor.image_processor(
                images=[image],
                min_pixels=args.min_pixels,
                max_pixels=args.max_pixels,
                return_tensors="pt",
            )
            prepared.append((batch["pixel_values"], batch["image_grid_thw"]))
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            raw0, grid_cpu = prepared[0]
            grid = grid_cpu.to("cuda")
            groups0, rotary, window_index, cu_window = prepare_layout(vision, raw0.to("cuda"), grid)
            pos = position_embeddings(rotary)
            previous_cache = native_cache(vision, groups0, rotary, cu_window)
            previous_kv = build_previous_kv(vision, previous_cache, pos)
            i_visual = vision.merger(previous_cache[-1])[torch.argsort(window_index)].cpu()
            full_visuals = [i_visual]
            reuse_visuals = [i_visual]
            vision_steps = []
            for frame_index in range(1, len(images)):
                groups, _, _, _ = prepare_layout(vision, prepared[frame_index][0].to("cuda"), grid)
                motion = mv_patch_map(vectors[frame_index], images[frame_index].size, (int(grid[0, 1]), int(grid[0, 2])))
                selected = group_mask(motion, args.threshold).to("cuda")
                dynamic = patch_dynamic_mask(selected, window_index, vision.spatial_merge_unit)
                window_mask = make_block_mask(dynamic, cu_window)
                full_timing = benchmark(lambda: run_variant(vision, groups, rotary, window_index, cu_window, selected, "full"), torch.device("cuda"), args.warmup, args.repeats)
                reuse_timing = benchmark(lambda: vision.merger(run_optimized_step(vision, groups, dynamic, previous_cache, previous_kv, pos, window_mask)[0][-1]), torch.device("cuda"), args.warmup, args.repeats)
                full_cache = native_cache(vision, groups, rotary, cu_window)
                full_visual = vision.merger(full_cache[-1])[torch.argsort(window_index)].cpu()
                reuse_cache, reuse_kv = run_optimized_step(vision, groups, dynamic, previous_cache, previous_kv, pos, window_mask)
                reuse_visual = vision.merger(reuse_cache[-1])[torch.argsort(window_index)].cpu()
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
                previous_cache, previous_kv = reuse_cache, reuse_kv
            runtime_cache = cache_bytes(previous_cache, previous_kv)
        grid_thw = [int(value) for value in grid_cpu[0].tolist()]
        visual_batches.append(
            (
                clip_path,
                images,
                picture_types,
                question,
                full_visuals,
                reuse_visuals,
                vision_steps,
                runtime_cache,
                grid_thw,
            )
        )
    vision_peak_gib = torch.cuda.max_memory_allocated() / 2**30
    del vision
    gc.collect()
    torch.cuda.empty_cache()

    text_model, _ = load_text_model(args.model)
    llm_device = torch.device(args.llm_device)
    text_model.to(llm_device)
    yes_id = processor.tokenizer.encode("Yes", add_special_tokens=False)[0]
    no_id = processor.tokenizer.encode("No", add_special_tokens=False)[0]
    records, gops = [], []
    for (
        clip_path,
        images,
        picture_types,
        question,
        full_visuals,
        reuse_visuals,
        vision_steps,
        runtime_cache,
        grid_thw,
    ) in visual_batches:
        full_items = [
            extract_question_kv(
                text_model,
                processor,
                config,
                image,
                visual,
                question,
                llm_device,
                args.min_pixels,
                args.max_pixels,
            )
            for image, visual in zip(images, full_visuals)
        ]
        reuse_items = [
            extract_question_kv(
                text_model,
                processor,
                config,
                image,
                visual,
                question,
                llm_device,
                args.min_pixels,
                args.max_pixels,
            )
            for image, visual in zip(images, reuse_visuals)
        ]
        decoded_memory = [FrameKV(reuse_items[0][0].keys.float(), reuse_items[0][0].values.float())]
        combined_bytes = reuse_items[0][0].dense_bytes
        for frame_index in range(1, len(images)):
            full_frame, full_state, full_first, full_prefill = full_items[frame_index]
            reuse_frame, reuse_state, reuse_first, reuse_prefill = reuse_items[frame_index]
            score = relative_token_change(reuse_visuals[frame_index], reuse_visuals[frame_index - 1])
            encode_begin = time.perf_counter()
            reconstructed, step_bytes, groups = encode_step(reuse_frame, decoded_memory[-1], score, MEMORY_POLICY)
            encode_ms = (time.perf_counter() - encode_begin) * 1000
            combined_bytes += step_bytes
            decoded_memory.append(reconstructed)
            common_token = int(full_first.argmax())
            full_state = replace(full_state, continuation_token=common_token)
            reuse_state = replace(reuse_state, continuation_token=common_token)
            begin = time.perf_counter()
            full_second = continuation_log_probs(text_model, full_state, llm_device)
            baseline_decode_ms = (time.perf_counter() - begin) * 1000
            begin = time.perf_counter()
            reuse_second = continuation_log_probs(text_model, reuse_state, llm_device)
            vit_decode_ms = (time.perf_counter() - begin) * 1000
            begin = time.perf_counter()
            combined_second = continuation_log_probs(text_model, reuse_state, llm_device, reconstructed)
            combined_decode_ms = (time.perf_counter() - begin) * 1000
            vision_step = vision_steps[frame_index - 1]
            full_choice = forced_choice(full_first, yes_id, no_id)
            combined_choice = forced_choice(reuse_first, yes_id, no_id)
            records.append(
                {
                    "clip": clip_path.stem,
                    "frame_index": frame_index,
                    "picture_type": picture_types[frame_index],
                    "question": question,
                    "expected_label": EXPECTED_LABELS.get(clip_path.stem),
                    "dynamic_ratio": vision_step["dynamic_ratio"],
                    "vit_mac_upper_bound": vision_step["mac_upper_bound"],
                    "memory_groups": groups,
                    "first_token": {
                        "full": full_choice,
                        "combined": combined_choice,
                        "combined_choice_matches_full": combined_choice["choice"] == full_choice["choice"],
                        "vit_only_vs_full": distribution_metrics(full_first, reuse_first, common_token),
                    },
                    "second_token": {
                        "vit_only_vs_full": distribution_metrics(full_second, reuse_second, int(full_second.argmax())),
                        "combined_vs_full": distribution_metrics(full_second, combined_second, int(full_second.argmax())),
                        "memory_incremental": distribution_metrics(reuse_second, combined_second, int(reuse_second.argmax())),
                    },
                    "timing_ms": {
                        "full_vit": vision_step["full_ms"],
                        "reuse_vit": vision_step["reuse_ms"],
                        "baseline_prefill": full_prefill,
                        "combined_prefill": reuse_prefill,
                        "kv_encode": encode_ms,
                        "baseline_decode": baseline_decode_ms,
                        "vit_only_decode": vit_decode_ms,
                        "combined_decode": combined_decode_ms,
                        "baseline_total": vision_step["full_ms"] + full_prefill + baseline_decode_ms,
                        "combined_total": vision_step["reuse_ms"] + reuse_prefill + encode_ms + combined_decode_ms,
                    },
                }
            )
        dense_bytes = sum(item[0].dense_bytes for item in full_items)
        vit_patches = int(np.prod(grid_thw))
        gops.append(
            {
                "clip": clip_path.stem,
                "grid_thw": grid_thw,
                "vit_patches": vit_patches,
                "llm_visual_tokens_per_frame": len(full_visuals[0]),
                "dense_visual_kv_bytes": dense_bytes,
                "combined_visual_kv_bytes": combined_bytes,
                "compression_ratio": dense_bytes / combined_bytes,
                "vit_reuse_runtime_cache_bytes": runtime_cache,
            }
        )
        del full_items, reuse_items, decoded_memory
        gc.collect()
    result = {
        "model": args.model,
        "baseline": "full ViT + full BF16 visual KV",
        "combined": "optimized recursive Block31 full output + ViT-ranked top-75% INT4 residual / bottom-25% reuse",
        "image_pixel_budget": {"min_pixels": args.min_pixels, "max_pixels": args.max_pixels},
        "timing_scope": "model pipeline only: ViT trunk after patch embedding + CPU LLM prefill + KV encoding + one cache-read decode; video decode and preprocessing excluded",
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
