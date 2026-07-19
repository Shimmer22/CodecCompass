"""Measure whether Qwen visual LLM KV is codec-predictable and compressible.

This is the Stage-A gate for Codec-guided Memory Reduce.  It processes strict
closed-GOP I+P chains, extracts the language tower's visual-token KV cache at
every layer, and evaluates identity/MV prediction with dense or token-sparse
residual quantization.  Frames are deliberately prefetched independently at a
canonical M-RoPE position; temporal relocation is a separate experiment.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoProcessor
from transformers import DynamicCache

from memory_reduce_core import (
    FrameKV,
    aggregate_storage,
    build_reference_token_map,
    encode_gop,
    frame_error,
)
from run_end_to_end_ab import get_image_token_id, load_text_model, make_prompt_inputs
from run_vit_probe import ROOT, load_vision_tower, mv_patch_map


MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
DEFAULT_CLIPS = ROOT / "outputs/ipppp_clips"


@dataclass
class PromptCache:
    layers: tuple
    image_positions: torch.Tensor
    next_position_ids: torch.Tensor
    continuation_token: int
    sequence_length: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--clips", type=Path, default=DEFAULT_CLIPS)
    parser.add_argument("--max-clips", type=int, default=1)
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--vision-device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--llm-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--bits", default="8,4")
    parser.add_argument("--keep-ratios", default="1.0,0.5,0.25")
    parser.add_argument("--micro-anchor-interval", type=int, default=8)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/llm_kv_compression_probe.json")
    return parser.parse_args()


def decode_chain(path: Path, limit: int) -> tuple[list, list[np.ndarray | None], list[str]]:
    container = av.open(str(path))
    stream = container.streams.video[0]
    stream.codec_context.options = {"flags2": "+export_mvs"}
    images, vectors, picture_types = [], [], []
    for frame in container.decode(stream):
        images.append(frame.to_image())
        side_data = frame.side_data.get("MOTION_VECTORS")
        vectors.append(None if side_data is None else side_data.to_ndarray().copy())
        picture_types.append(str(frame.pict_type))
        if len(images) == limit:
            break
    if len(images) < 2:
        raise RuntimeError(f"{path} contains fewer than two decodable frames")
    return images, vectors, picture_types


@torch.inference_mode()
def encode_visual_frames(model_id: str, processor, images: list, device: torch.device):
    batch = processor.image_processor(
        images=images,
        min_pixels=224 * 224,
        max_pixels=224 * 224,
        return_tensors="pt",
    )
    grids = batch["image_grid_thw"]
    if not all(torch.equal(grids[0], grid) for grid in grids):
        raise RuntimeError(f"visual grids differ inside GOP: {grids.tolist()}")
    vision = load_vision_tower(model_id, device)
    pixels = batch["pixel_values"].to(device)
    grids_device = grids.to(device)
    autocast = torch.autocast("cuda", dtype=torch.float16) if device.type == "cuda" else torch.no_grad()
    with autocast:
        merged = vision(pixels, grid_thw=grids_device)
    tokens_per_frame = int(grids[0, 1] * grids[0, 2] // 4)
    outputs = [part.cpu() for part in merged.split(tokens_per_frame)]
    del merged, pixels, vision
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return outputs, grids[0].tolist()


def cache_layers(past_key_values):
    if hasattr(past_key_values, "to_legacy_cache"):
        return past_key_values.to_legacy_cache()
    if isinstance(past_key_values, (tuple, list)):
        return past_key_values
    if hasattr(past_key_values, "layers"):
        return [(layer.keys, layer.values) for layer in past_key_values.layers]
    raise TypeError(f"Unsupported cache type: {type(past_key_values)!r}")


@torch.inference_mode()
def extract_frame_kv(text_model, processor, config, image, visual, device: torch.device) -> tuple[FrameKV, PromptCache]:
    input_ids, attention_mask, position_ids = make_prompt_inputs(processor, image, "Describe the image briefly.", config)
    image_id = get_image_token_id(processor)
    input_ids = input_ids.to(device)
    image_positions = torch.nonzero(input_ids[0] == image_id, as_tuple=False).flatten()
    if image_positions.numel() != visual.shape[0]:
        raise RuntimeError(f"placeholder mismatch: {image_positions.numel()} vs {visual.shape[0]}")
    embeds = text_model.embed_tokens(input_ids)
    embeds[0, image_positions] = visual.to(device=device, dtype=embeds.dtype)
    output = text_model(
        inputs_embeds=embeds,
        attention_mask=attention_mask.to(device),
        position_ids=position_ids.to(device),
        use_cache=True,
        return_dict=True,
    )
    layers = cache_layers(output.past_key_values)
    keys = torch.stack([layer[0][0, :, image_positions, :].cpu() for layer in layers])
    values = torch.stack([layer[1][0, :, image_positions, :].cpu() for layer in layers])
    logits = F.linear(output.last_hidden_state[:, -1].float(), text_model.embed_tokens.weight.float())
    state = PromptCache(
        layers=tuple((layer[0].cpu(), layer[1].cpu()) for layer in layers),
        image_positions=image_positions.cpu(),
        next_position_ids=(position_ids[:, :, -1:] + 1).cpu(),
        continuation_token=int(logits.argmax(dim=-1)),
        sequence_length=int(input_ids.shape[1]),
    )
    return FrameKV(keys, values), state


@torch.inference_mode()
def continuation_log_probs(text_model, state: PromptCache, device: torch.device, replacement: FrameKV | None = None):
    layers = []
    for layer_index, (keys, values) in enumerate(state.layers):
        keys = keys.to(device).clone()
        values = values.to(device).clone()
        if replacement is not None:
            positions = state.image_positions.to(device)
            keys[0, :, positions, :] = replacement.keys[layer_index].to(device=device, dtype=keys.dtype)
            values[0, :, positions, :] = replacement.values[layer_index].to(device=device, dtype=values.dtype)
        layers.append((keys, values))
    cache = DynamicCache.from_legacy_cache(tuple(layers))
    output = text_model(
        input_ids=torch.tensor([[state.continuation_token]], dtype=torch.long, device=device),
        attention_mask=torch.ones((1, state.sequence_length + 1), dtype=torch.long, device=device),
        position_ids=state.next_position_ids.to(device),
        cache_position=torch.tensor([state.sequence_length], dtype=torch.long, device=device),
        past_key_values=cache,
        use_cache=True,
        return_dict=True,
    )
    logits = F.linear(output.last_hidden_state[:, -1].float(), text_model.embed_tokens.weight.float())[0]
    return logits.log_softmax(dim=-1).cpu()


def evaluate_decode_kl(text_model, frames, states, maps, motion_scores, device, micro_anchor_interval):
    candidates = (
        ("int4_dense", 4, 1.0, None),
        ("int8_oracle_50", 8, 0.5, None),
        ("int8_codec_motion_50", 8, 0.5, motion_scores),
    )
    baselines = [continuation_log_probs(text_model, state, device) for state in states]
    records = []
    for name, bits, keep_ratio, scores in candidates:
        _, decoded = encode_gop(
            frames,
            maps,
            bits=bits,
            keep_ratio=keep_ratio,
            micro_anchor_interval=micro_anchor_interval,
            token_scores=scores,
        )
        frame_records = []
        for index in range(1, len(frames)):
            variant = continuation_log_probs(text_model, states[index], device, decoded[index])
            baseline = baselines[index]
            frame_records.append(
                {
                    "frame": index,
                    "kl_full_to_reconstructed": float(
                        F.kl_div(variant, baseline.exp(), reduction="sum", log_target=False)
                    ),
                    "top1_agreement": bool(variant.argmax() == baseline.argmax()),
                    "baseline_top1_logprob_delta": float(variant[baseline.argmax()] - baseline.max()),
                }
            )
        records.append(
            {
                "candidate": name,
                "frames": frame_records,
                "mean_kl": float(np.mean([record["kl_full_to_reconstructed"] for record in frame_records])),
                "top1_agreement_rate": float(np.mean([record["top1_agreement"] for record in frame_records])),
            }
        )
    return records


def compose_maps(maps: list[torch.Tensor]) -> list[torch.Tensor]:
    composed, current = [], torch.arange(maps[0].numel())
    for mapping in maps:
        current = current.index_select(0, mapping.to(torch.long))
        composed.append(current.clone())
    return composed


def prediction_stats(frames: list[FrameKV], maps: list[torch.Tensor]) -> dict:
    identity = torch.arange(frames[0].tokens)
    composed = compose_maps(maps)
    result = {"previous_identity": [], "previous_mv": [], "iframe_identity": [], "iframe_mv": []}
    for index, current in enumerate(frames[1:], start=1):
        candidates = {
            "previous_identity": frames[index - 1].index_tokens(identity),
            "previous_mv": frames[index - 1].index_tokens(maps[index - 1]),
            "iframe_identity": frames[0].index_tokens(identity),
            "iframe_mv": frames[0].index_tokens(composed[index - 1]),
        }
        for name, predicted in candidates.items():
            result[name].append(frame_error(current, predicted))
    return result


def residual_structure(frames: list[FrameKV], maps: list[torch.Tensor]) -> dict:
    """Layer-wise sparsity and low-rank diagnostics for previous-frame prediction."""
    variants = {
        "identity": [torch.arange(frames[0].tokens) for _ in maps],
        "codec_mv": maps,
    }
    output = {}
    for name, selected_maps in variants.items():
        layer_accumulator = [[] for _ in range(frames[0].keys.shape[0])]
        changed_maps = []
        for index, mapping in enumerate(selected_maps, start=1):
            changed_maps.append(float((mapping != torch.arange(mapping.numel())).float().mean()))
            predicted = frames[index - 1].index_tokens(mapping)
            for layer in range(frames[0].keys.shape[0]):
                residual = torch.cat(
                    (
                        frames[index].keys[layer].float() - predicted.keys[layer].float(),
                        frames[index].values[layer].float() - predicted.values[layer].float(),
                    ),
                    dim=-1,
                )
                layer_accumulator[layer].append(residual)
        layers = []
        for layer, chunks in enumerate(layer_accumulator):
            residual = torch.cat(chunks, dim=1)
            matrix = residual.permute(1, 0, 2).reshape(residual.shape[1], -1)
            singular = torch.linalg.svdvals(matrix)
            energy = singular.square()
            total = energy.sum().clamp_min(1e-12)
            rms = matrix.square().mean().sqrt().clamp_min(1e-12)
            layers.append(
                {
                    "layer": layer,
                    "rms": float(rms),
                    "near_zero_fraction_0.1_rms": float((matrix.abs() < 0.1 * rms).float().mean()),
                    "top1_low_rank_energy": float(energy[:1].sum() / total),
                    "top4_low_rank_energy": float(energy[:4].sum() / total),
                    "top8_low_rank_energy": float(energy[:8].sum() / total),
                }
            )
        output[name] = {"changed_token_fraction": changed_maps, "layers": layers}
    return output


def evaluate_codecs(frames, maps, motion_scores, bits_values, keep_ratios, micro_anchor_interval):
    records = []
    dense_per_frame = frames[0].dense_bytes
    identity_maps = [torch.arange(frames[0].tokens) for _ in maps]
    for map_name, selected_maps in (("identity", identity_maps), ("codec_mv", maps)):
        for selection, external_scores in (("oracle_kv_residual", None), ("codec_motion", motion_scores)):
            for bits in bits_values:
                for keep_ratio in keep_ratios:
                    if keep_ratio == 1.0 and selection == "codec_motion":
                        continue
                    start = time.perf_counter()
                    encoded, decoded = encode_gop(
                        frames,
                        selected_maps,
                        bits=bits,
                        keep_ratio=keep_ratio,
                        micro_anchor_interval=micro_anchor_interval,
                        token_scores=external_scores,
                    )
                    errors = [frame_error(reference, candidate) for reference, candidate in zip(frames, decoded)]
                    records.append(
                        {
                            "prediction": map_name,
                            "selection": "dense" if keep_ratio == 1.0 else selection,
                            "bits": bits,
                            "keep_ratio": keep_ratio,
                            **aggregate_storage(encoded, dense_per_frame),
                            "mean_cosine": float(np.mean([item["cosine"] for item in errors])),
                            "mean_relative_l2": float(np.mean([item["relative_l2"] for item in errors])),
                            "worst_relative_l2": float(max(item["relative_l2"] for item in errors)),
                            "encode_reconstruct_ms": (time.perf_counter() - start) * 1000,
                            "anchors": [item.frame_index for item in encoded if item.anchor is not None],
                        }
                    )
    return records


def main() -> None:
    args = parse_args()
    clip_paths = sorted(args.clips.glob("*.mp4"))[: args.max_clips]
    if not clip_paths:
        raise FileNotFoundError(f"No clips found under {args.clips}")
    if args.vision_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested for the vision tower but is unavailable")

    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True, use_fast=False)
    decoded = [(path, *decode_chain(path, args.frames)) for path in clip_paths]
    visual_batches = []
    for path, images, vectors, picture_types in decoded:
        visuals, grid_thw = encode_visual_frames(args.model, processor, images, torch.device(args.vision_device))
        visual_batches.append((path, images, vectors, picture_types, visuals, grid_thw))

    text_model, config = load_text_model(args.model)
    llm_device = torch.device(args.llm_device)
    text_model.to(llm_device)
    bits_values = [int(value) for value in args.bits.split(",")]
    keep_ratios = [float(value) for value in args.keep_ratios.split(",")]
    records = []
    for path, images, vectors, picture_types, visuals, grid_thw in visual_batches:
        extracted = [extract_frame_kv(text_model, processor, config, image, visual, llm_device) for image, visual in zip(images, visuals)]
        frames = [item[0] for item in extracted]
        states = [item[1] for item in extracted]
        token_grid = (int(grid_thw[1]) // 2, int(grid_thw[2]) // 2)
        maps, mv_coverage, motion_scores = [], [], []
        for image, vector in zip(images[1:], vectors[1:]):
            if vector is None:
                maps.append(torch.arange(frames[0].tokens))
                mv_coverage.append(0.0)
                motion_scores.append(torch.zeros(frames[0].tokens))
            else:
                mapping, confidence = build_reference_token_map(vector, image.size, token_grid)
                maps.append(mapping)
                mv_coverage.append(float(confidence.mean()))
                patch_motion = mv_patch_map(vector, image.size, (int(grid_thw[1]), int(grid_thw[2])))
                merged_motion = patch_motion.reshape(token_grid[0], 2, token_grid[1], 2).max(axis=(1, 3))
                motion_scores.append(torch.from_numpy(merged_motion.reshape(-1).copy()))
        records.append(
            {
                "clip": str(path.resolve()),
                "picture_types": picture_types,
                "grid_thw": grid_thw,
                "kv_shape": list(frames[0].keys.shape),
                "dense_bytes_per_frame": frames[0].dense_bytes,
                "mv_token_coverage": mv_coverage,
                "prediction_only": prediction_stats(frames, maps),
                "residual_structure": residual_structure(frames, maps),
                "compression": evaluate_codecs(
                    frames, maps, motion_scores, bits_values, keep_ratios, args.micro_anchor_interval
                ),
                "continuation_decode": evaluate_decode_kl(
                    text_model, frames, states, maps, motion_scores, llm_device, args.micro_anchor_interval
                ),
            }
        )

    result = {
        "model": args.model,
        "cache_coordinate_system": "canonical single-frame M-RoPE positions (post-RoPE keys)",
        "reference_policy": "previous decoded frame with periodic micro-anchors",
        "clips": records,
        "gate": {
            "target_compression_ratio": 2.0,
            "note": "One-step continuation KL is included. Forced-choice and benchmark VideoQA remain required for the final quality gate.",
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
