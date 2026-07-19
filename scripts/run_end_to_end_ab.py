"""End-to-end forced-choice A/B for full, CodecSight, copy, and block-31 refresh.

The script never sends more than four images to the VLM. Previous frames are
used only to construct visual caches. The vision tower and language tower are
placed on CUDA sequentially so they never occupy the 6 GiB GPU together.
"""

from __future__ import annotations

import argparse
import gc
import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoConfig, AutoProcessor
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    Qwen2_5_VLModel,
    Qwen2_5_VLTextModel,
)

from benchmark_partial_reuse import build_previous_kv
from probe_layer_reuse import native_cache, patch_dynamic_mask, position_embeddings
from probe_window_refresh_architectures import run_strategy
from run_vit_probe import (
    ROOT,
    decode_pair_and_mvs,
    group_mask,
    load_vision_tower,
    mv_patch_map,
    prepare_layout,
    run_variant,
)


MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
DATA_ROOT = ROOT.parent / "Codec/data/generalization_videos/ucf101_test10"


@dataclass(frozen=True)
class Sample:
    name: str
    video: Path
    frame_index: int
    question: str


SAMPLES = [
    Sample("apply_lipstick_negative", DATA_ROOT / "02_applylipstick.mp4", 11, "Is the person playing basketball?"),
    Sample("balance_beam_positive", DATA_ROOT / "05_balancebeam.mp4", 11, "Is a person performing on a balance beam?"),
    Sample("baseball_pitch_positive", DATA_ROOT / "07_baseballpitch.mp4", 11, "Is a person pitching or throwing a baseball?"),
    Sample("bench_press_negative", DATA_ROOT / "10_benchpress.mp4", 11, "Is the person applying makeup?"),
]


def get_image_token_id(processor) -> int:
    return int(processor.tokenizer.convert_tokens_to_ids("<|image_pad|>"))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--threshold", type=float, default=2.0)
    parser.add_argument("--max-samples", type=int, default=4, choices=range(1, 5))
    parser.add_argument("--llm-device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/end_to_end_ab.json")
    return parser.parse_args()


class RopeShim:
    def __init__(self, config):
        self.config = config


def load_text_model(model_id: str):
    full_config = AutoConfig.from_pretrained(model_id, local_files_only=True)
    dtype = torch.bfloat16
    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        model = Qwen2_5_VLTextModel(full_config.text_config)
    finally:
        torch.set_default_dtype(old_dtype)
    snapshot = Path(snapshot_download(model_id, local_files_only=True))
    index = json.loads((snapshot / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    shards = sorted({snapshot / shard for key, shard in index.items() if key.startswith("model.")})
    loaded = set()
    for shard in shards:
        part = {}
        with safe_open(shard, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                if key.startswith("model."):
                    short = key.removeprefix("model.")
                    part[short] = handle.get_tensor(key).to(dtype=dtype)
                    loaded.add(short)
        model.load_state_dict(part, strict=False)
        del part
        gc.collect()
    expected = set(model.state_dict())
    if loaded != expected:
        raise RuntimeError(f"Text checkpoint mismatch: missing={sorted(expected-loaded)[:5]}, extra={sorted(loaded-expected)[:5]}")
    return model.eval(), full_config


def choose_llm_device(model, requested: str):
    if requested == "cpu":
        return torch.device("cpu")
    parameter_bytes = sum(parameter.numel() * parameter.element_size() for parameter in model.parameters())
    total = torch.cuda.get_device_properties(0).total_memory
    safe = parameter_bytes + 700 * 2**20 < total
    if requested == "cuda" and not safe:
        raise RuntimeError(f"Language tower needs about {parameter_bytes / 2**30:.2f} GiB before workspaces")
    return torch.device("cuda" if safe else "cpu")


def make_prompt_inputs(
    processor,
    image,
    question,
    model_config,
    min_pixels: int = 224 * 224,
    max_pixels: int = 224 * 224,
):
    prompt = question + " Answer with exactly one word: Yes or No."
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    encoded = processor(
        text=[text],
        images=[image],
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        padding=True,
        return_tensors="pt",
    )
    shim = RopeShim(model_config)
    position_ids, _ = Qwen2_5_VLModel.get_rope_index(
        shim,
        input_ids=encoded["input_ids"],
        image_grid_thw=encoded["image_grid_thw"],
        attention_mask=encoded["attention_mask"],
    )
    return encoded["input_ids"], encoded["attention_mask"], position_ids


@torch.inference_mode()
def build_visual_cases(args, processor):
    device = torch.device("cuda")
    vision = load_vision_tower(args.model, device)
    results = []
    for sample in SAMPLES[: args.max_samples]:
        previous_image, current_image, mvs, picture_type = decode_pair_and_mvs(sample.video, sample.frame_index)
        batch = processor.image_processor(
            images=[previous_image, current_image],
            min_pixels=224 * 224,
            max_pixels=224 * 224,
            return_tensors="pt",
        )
        grid = batch["image_grid_thw"][0:1].to(device)
        count = int(grid.prod())
        raw_previous = batch["pixel_values"][:count].to(device)
        raw_current = batch["pixel_values"][count:].to(device)
        with torch.autocast("cuda", dtype=torch.float16):
            previous_groups, rotary, window_index, cu_window = prepare_layout(vision, raw_previous, grid)
            current_groups, _, _, _ = prepare_layout(vision, raw_current, grid)
            previous_cache = native_cache(vision, previous_groups, rotary, cu_window)
            current_cache = native_cache(vision, current_groups, rotary, cu_window)
            pos = position_embeddings(rotary)
            previous_kv = build_previous_kv(vision, previous_cache, pos)
            motion = mv_patch_map(mvs, current_image.size, (int(grid[0, 1]), int(grid[0, 2])))
            selected = group_mask(motion, args.threshold).to(device)
            patch_dynamic = patch_dynamic_mask(selected, window_index, vision.spatial_merge_unit)
            initial = torch.where(
                patch_dynamic[:, None],
                current_groups.reshape(-1, current_groups.shape[-1]),
                previous_cache[0],
            )
            baseline = vision.merger(current_cache[-1])[torch.argsort(window_index)]
            copied_hidden = run_strategy(
                vision, initial, patch_dynamic, patch_dynamic, previous_cache, previous_kv, pos, cu_window, "copy_full"
            )
            copied = vision.merger(copied_hidden)[torch.argsort(window_index)]
            block31_hidden = run_strategy(
                vision,
                initial,
                patch_dynamic,
                patch_dynamic,
                previous_cache,
                previous_kv,
                pos,
                cu_window,
                "patch_prefix_31",
            )
            block31 = vision.merger(block31_hidden)[torch.argsort(window_index)]
            compact, compact_ids = run_variant(
                vision, current_groups, rotary, window_index, cu_window, selected, "compact"
            )
            compact_order = torch.argsort(compact_ids)
            compact = compact[compact_order]

        input_ids, attention_mask, position_ids = make_prompt_inputs(processor, current_image, sample.question, AutoConfig.from_pretrained(args.model, local_files_only=True))
        image_tokens = int((input_ids == get_image_token_id(processor)).sum())
        if image_tokens != baseline.shape[0]:
            raise RuntimeError(f"Image placeholder mismatch for {sample.name}: {image_tokens} vs {baseline.shape[0]}")
        results.append(
            {
                "name": sample.name,
                "video": str(sample.video.resolve()),
                "frame_index": sample.frame_index,
                "picture_type": picture_type,
                "question": sample.question,
                "grid_thw": grid[0].cpu().tolist(),
                "selected_mask": selected.cpu(),
                "keep_ratio": float(selected.float().mean()),
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "position_ids": position_ids,
                "visual": {
                    "full": baseline.cpu(),
                    "copy_full": copied.cpu(),
                    "codecsight": compact.cpu(),
                    "block31_refresh": block31.cpu(),
                    "block31_selected": block31[selected].cpu(),
                },
            }
        )
    peak = torch.cuda.max_memory_allocated() / 2**30
    del vision
    gc.collect()
    torch.cuda.empty_cache()
    return results, peak


def compact_prompt(sample, image_token_id: int):
    ids = sample["input_ids"][0]
    mask = sample["attention_mask"][0]
    pos = sample["position_ids"][:, 0]
    selected = sample["selected_mask"]
    image_positions = torch.nonzero(ids == image_token_id, as_tuple=False).flatten()
    keep = torch.ones_like(ids, dtype=torch.bool)
    keep[image_positions[~selected]] = False
    return ids[keep].unsqueeze(0), mask[keep].unsqueeze(0), pos[:, keep].unsqueeze(1)


@torch.inference_mode()
def score_case(text_model, sample, variant, processor, device, yes_id, no_id):
    image_token_id = get_image_token_id(processor)
    if variant in ("codecsight", "block31_selected"):
        input_ids, attention_mask, position_ids = compact_prompt(sample, image_token_id)
    else:
        input_ids = sample["input_ids"]
        attention_mask = sample["attention_mask"]
        position_ids = sample["position_ids"]
    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)
    position_ids = position_ids.to(device)
    embeds = text_model.embed_tokens(input_ids)
    image_mask = input_ids == image_token_id
    visual = sample["visual"][variant].to(device=device, dtype=embeds.dtype)
    if int(image_mask.sum()) != visual.shape[0]:
        raise RuntimeError(f"{sample['name']} {variant}: {int(image_mask.sum())} placeholders vs {visual.shape[0]} features")
    embeds[image_mask] = visual
    output = text_model(
        inputs_embeds=embeds,
        attention_mask=attention_mask,
        position_ids=position_ids,
        use_cache=False,
        return_dict=True,
    )
    logits = F.linear(output.last_hidden_state[:, -1].float(), text_model.embed_tokens.weight.float())[0]
    log_probs = logits.log_softmax(dim=-1)
    yes_logp, no_logp = float(log_probs[yes_id]), float(log_probs[no_id])
    pair = torch.softmax(torch.tensor([yes_logp, no_logp]), dim=0)
    return {
        "choice": "Yes" if yes_logp >= no_logp else "No",
        "p_yes_normalized": float(pair[0]),
        "p_no_normalized": float(pair[1]),
        "yes_logprob": yes_logp,
        "no_logprob": no_logp,
        "full_log_probs": log_probs.cpu(),
        "input_tokens": int(input_ids.shape[1]),
        "visual_tokens": int(visual.shape[0]),
    }


def main():
    args = parse_args()
    if args.max_samples > 4:
        raise ValueError("At most four images are permitted")
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True, use_fast=False)
    visual_cases, vision_peak = build_visual_cases(args, processor)
    text_model, model_config = load_text_model(args.model)
    device = choose_llm_device(text_model, args.llm_device)
    text_model.to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    yes_tokens = processor.tokenizer.encode("Yes", add_special_tokens=False)
    no_tokens = processor.tokenizer.encode("No", add_special_tokens=False)
    if len(yes_tokens) != 1 or len(no_tokens) != 1:
        raise RuntimeError(f"Expected one-token labels, got Yes={yes_tokens}, No={no_tokens}")
    variants = ("full", "codecsight", "block31_selected", "block31_refresh", "copy_full")
    records = []
    for sample in visual_cases:
        scored = {}
        for variant in variants:
            scored[variant] = score_case(
                text_model, sample, variant, processor, device, yes_tokens[0], no_tokens[0]
            )
        baseline_distribution = scored["full"].pop("full_log_probs")
        baseline_choice = scored["full"]["choice"]
        baseline_label_id = yes_tokens[0] if baseline_choice == "Yes" else no_tokens[0]
        for variant in variants[1:]:
            distribution = scored[variant].pop("full_log_probs")
            scored[variant]["kl_full_to_variant"] = float(
                F.kl_div(distribution, baseline_distribution.exp(), reduction="sum", log_target=False)
            )
            scored[variant]["baseline_choice_logprob_delta"] = float(
                distribution[baseline_label_id] - baseline_distribution[baseline_label_id]
            )
            scored[variant]["matches_baseline_choice"] = scored[variant]["choice"] == baseline_choice
        records.append(
            {
                "name": sample["name"],
                "video": sample["video"],
                "frame_index": sample["frame_index"],
                "picture_type": sample["picture_type"],
                "question": sample["question"],
                "keep_ratio": sample["keep_ratio"],
                "scores": scored,
            }
        )
    llm_peak = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0
    result = {
        "model": args.model,
        "threshold": args.threshold,
        "num_images": len(visual_cases),
        "llm_device": str(device),
        "vision_peak_cuda_gib": vision_peak,
        "llm_peak_cuda_gib": llm_peak,
        "forced_choice": ["Yes", "No"],
        "records": records,
        "caveat": (
            "This is end-to-end one-token forced-choice inference. CodecSight removes static visual tokens while preserving their "
            "original M-RoPE coordinates. It is more stable and memory-efficient than comparing sampled long-form generations."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
