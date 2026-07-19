"""Evaluate ViT-change-guided mixed-precision visual-KV residual storage."""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoProcessor


HERE = Path(__file__).resolve().parent
CODECSIGHT = HERE.parents[1]
SCRIPTS = CODECSIGHT / "scripts"
sys.path.insert(0, str(SCRIPTS))

from memory_reduce_core import FrameKV, frame_error  # noqa: E402
from probe_llm_kv_compression import (  # noqa: E402
    DEFAULT_CLIPS,
    MODEL_ID,
    continuation_log_probs,
    decode_chain,
    encode_visual_frames,
    extract_frame_kv,
)
from run_end_to_end_ab import load_text_model  # noqa: E402
from run_vit_probe import mv_patch_map  # noqa: E402


@dataclass(frozen=True)
class Policy:
    name: str
    selector: str
    high_bits: int
    high_fraction: float
    low_bits: int | None

    @property
    def average_payload_bits(self) -> float:
        low = 0 if self.low_bits is None else self.low_bits
        return self.high_bits * self.high_fraction + low * (1.0 - self.high_fraction)


POLICIES = (
    Policy("int8_dense", "none", 8, 1.0, None),
    Policy("int4_dense", "none", 4, 1.0, None),
    Policy("int2_dense", "none", 2, 1.0, None),
    Policy("vit_int8_high33_int2_low", "vit", 8, 1 / 3, 2),
    Policy("oracle_int8_high33_int2_low", "oracle", 8, 1 / 3, 2),
    Policy("motion_int8_high33_int2_low", "motion", 8, 1 / 3, 2),
    Policy("vit_int4_high50_int2_low", "vit", 4, 0.5, 2),
    Policy("vit_int4_high75_reuse_low", "vit", 4, 0.75, None),
    Policy("vit_int8_high50_reuse_low", "vit", 8, 0.5, None),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--clips", type=Path, default=DEFAULT_CLIPS)
    parser.add_argument("--max-clips", type=int, default=4)
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--vision-device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--llm-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, default=HERE / "outputs/memory_policy_probe.json")
    return parser.parse_args()


def relative_token_change(current: torch.Tensor, previous: torch.Tensor) -> torch.Tensor:
    current = current.float()
    previous = previous.float()
    return (current - previous).norm(dim=-1) / current.norm(dim=-1).clamp_min(1e-8)


def oracle_scores(current: FrameKV, reference: FrameKV) -> torch.Tensor:
    key = current.keys.float() - reference.keys.float()
    value = current.values.float() - reference.values.float()
    return torch.cat((key, value), dim=1).square().mean(dim=(0, 1, 3)).sqrt()


def quantize_selected(tensor: torch.Tensor, token_index: torch.Tensor, bits: int) -> tuple[torch.Tensor, int]:
    """Quantize one token group with per-layer/head FP16 scales.

    Returns a dense residual contribution and its physical payload+scale bytes.
    Token indices are accounted once by the caller because K and V share them.
    """
    selected = tensor.index_select(2, token_index)
    qmax = (1 << (bits - 1)) - 1
    scales = selected.abs().amax(dim=(2, 3), keepdim=True).clamp_min(1e-8) / qmax
    stored_scales = scales.to(torch.float16).float()
    restored = torch.round(selected / stored_scales).clamp(-qmax, qmax) * stored_scales
    dense = torch.zeros_like(tensor)
    dense.index_copy_(2, token_index, restored)
    payload_bytes = math.ceil(selected.numel() * bits / 8)
    scale_bytes = scales.numel() * 2
    return dense, payload_bytes + scale_bytes


def encode_step(current: FrameKV, reference: FrameKV, scores: torch.Tensor, policy: Policy) -> tuple[FrameKV, int, dict]:
    key_residual = current.keys.float() - reference.keys.float()
    value_residual = current.values.float() - reference.values.float()
    tokens = current.tokens
    high_count = tokens if policy.high_fraction >= 1 else max(1, int(math.ceil(tokens * policy.high_fraction)))
    high_index = torch.topk(scores.float(), k=high_count, sorted=False).indices.sort().values
    high_mask = torch.zeros(tokens, dtype=torch.bool)
    high_mask[high_index] = True
    low_index = torch.nonzero(~high_mask, as_tuple=False).flatten()

    key_patch, key_bytes = quantize_selected(key_residual, high_index, policy.high_bits)
    value_patch, value_bytes = quantize_selected(value_residual, high_index, policy.high_bits)
    group_bytes = 0 if high_count == tokens else high_count * 4
    if policy.low_bits is not None and low_index.numel():
        low_key, low_key_bytes = quantize_selected(key_residual, low_index, policy.low_bits)
        low_value, low_value_bytes = quantize_selected(value_residual, low_index, policy.low_bits)
        key_patch += low_key
        value_patch += low_value
        key_bytes += low_key_bytes
        value_bytes += low_value_bytes
    reconstructed = FrameKV(reference.keys.float() + key_patch, reference.values.float() + value_patch)
    stored_bytes = key_bytes + value_bytes + group_bytes + 4  # reference frame index
    return reconstructed, stored_bytes, {"high_tokens": high_count, "low_tokens": tokens - high_count}


def policy_scores(policy: Policy, visual_score: torch.Tensor, motion_score: torch.Tensor, current: FrameKV, reference: FrameKV) -> torch.Tensor:
    if policy.selector == "vit":
        return visual_score
    if policy.selector == "motion":
        return motion_score
    if policy.selector == "oracle":
        return oracle_scores(current, reference)
    return torch.zeros(current.tokens)


def evaluate_policy(policy: Policy, frames, states, baseline_log_probs, visuals, motions, text_model, llm_device) -> dict:
    decoded = [FrameKV(frames[0].keys.float(), frames[0].values.float())]
    stored_bytes = frames[0].dense_bytes
    frame_results = []
    for index in range(1, len(frames)):
        visual_score = relative_token_change(visuals[index], visuals[index - 1])
        scores = policy_scores(policy, visual_score, motions[index - 1], frames[index], decoded[-1])
        reconstructed, step_bytes, groups = encode_step(frames[index], decoded[-1], scores, policy)
        stored_bytes += step_bytes
        error = frame_error(frames[index], reconstructed)
        baseline = baseline_log_probs[index - 1]
        candidate = continuation_log_probs(text_model, states[index], llm_device, reconstructed)
        probability = baseline.exp()
        kl = float((probability * (baseline - candidate)).sum())
        top1 = int(baseline.argmax())
        frame_results.append(
            {
                "frame_index": index,
                **groups,
                **error,
                "continuation_kl": kl,
                "baseline_top1_logprob_delta": float(candidate[top1] - baseline[top1]),
                "top1_match": bool(candidate.argmax() == baseline.argmax()),
            }
        )
        decoded.append(reconstructed)
    dense_bytes = sum(frame.dense_bytes for frame in frames)
    return {
        "name": policy.name,
        "selector": policy.selector,
        "high_bits": policy.high_bits,
        "high_fraction": policy.high_fraction,
        "low_bits": policy.low_bits,
        "nominal_average_payload_bits": policy.average_payload_bits,
        "dense_bytes": dense_bytes,
        "stored_bytes": stored_bytes,
        "compression_ratio": dense_bytes / stored_bytes,
        "mean_cosine": float(np.mean([item["cosine"] for item in frame_results])),
        "mean_relative_l2": float(np.mean([item["relative_l2"] for item in frame_results])),
        "worst_relative_l2": float(np.max([item["relative_l2"] for item in frame_results])),
        "mean_continuation_kl": float(np.mean([item["continuation_kl"] for item in frame_results])),
        "max_continuation_kl": float(np.max([item["continuation_kl"] for item in frame_results])),
        "top1_match_rate": float(np.mean([item["top1_match"] for item in frame_results])),
        "frames": frame_results,
    }


def aggregate(clips: list[dict]) -> list[dict]:
    names = [item["name"] for item in clips[0]["policies"]]
    output = []
    for name in names:
        rows = [next(item for item in clip["policies"] if item["name"] == name) for clip in clips]
        output.append(
            {
                "name": name,
                "selector": rows[0]["selector"],
                "nominal_average_payload_bits": rows[0]["nominal_average_payload_bits"],
                "compression_ratio": float(sum(row["dense_bytes"] for row in rows) / sum(row["stored_bytes"] for row in rows)),
                "mean_cosine": float(np.mean([row["mean_cosine"] for row in rows])),
                "mean_relative_l2": float(np.mean([row["mean_relative_l2"] for row in rows])),
                "worst_relative_l2": float(np.max([row["worst_relative_l2"] for row in rows])),
                "mean_continuation_kl": float(np.mean([row["mean_continuation_kl"] for row in rows])),
                "max_continuation_kl": float(np.max([row["max_continuation_kl"] for row in rows])),
                "top1_match_rate": float(np.mean([row["top1_match_rate"] for row in rows])),
            }
        )
    return output


def main() -> None:
    args = parse_args()
    vision_device = torch.device(args.vision_device)
    if vision_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested for the vision tower but is unavailable")
    clip_paths = sorted(args.clips.glob("*.mp4"))[: args.max_clips]
    if not clip_paths:
        raise FileNotFoundError(f"No clips found under {args.clips}")
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True, use_fast=False)
    batches = []
    for clip_path in clip_paths:
        images, vectors, picture_types = decode_chain(clip_path, args.frames)
        visuals, grid_thw = encode_visual_frames(args.model, processor, images, vision_device)
        batches.append((clip_path, images, vectors, picture_types, visuals, grid_thw))

    text_model, config = load_text_model(args.model)
    llm_device = torch.device(args.llm_device)
    text_model.to(llm_device)
    clip_results = []
    for clip_path, images, vectors, picture_types, visuals, grid_thw in batches:
        extracted = [extract_frame_kv(text_model, processor, config, image, visual, llm_device) for image, visual in zip(images, visuals)]
        frames = [item[0] for item in extracted]
        states = [item[1] for item in extracted]
        token_grid = (int(grid_thw[1]) // 2, int(grid_thw[2]) // 2)
        motions = []
        for index in range(1, len(images)):
            vector = vectors[index]
            if vector is None:
                motion = np.zeros(token_grid, dtype=np.float32)
            else:
                patch_motion = mv_patch_map(vector, images[index].size, (int(grid_thw[1]), int(grid_thw[2])))
                motion = patch_motion.reshape(token_grid[0], 2, token_grid[1], 2).max(axis=(1, 3))
            motions.append(torch.from_numpy(motion.reshape(-1).copy()))
        baseline_log_probs = [continuation_log_probs(text_model, states[index], llm_device) for index in range(1, len(states))]
        policies = [
            evaluate_policy(policy, frames, states, baseline_log_probs, visuals, motions, text_model, llm_device)
            for policy in POLICIES
        ]
        clip_results.append({"clip": clip_path.stem, "picture_types": picture_types, "policies": policies})
        del extracted, frames, states
        gc.collect()

    result = {
        "experiment": "ViT-change-guided mixed-precision visual-KV residual storage",
        "model": args.model,
        "reference_policy": "previous reconstructed frame, same token position",
        "coordinate_system": "stable full-output token grid with identical canonical single-frame M-RoPE positions",
        "storage_accounting": "packed residual payload + FP16 per-layer/head scales + INT32 high-token indices + reference index; BF16 anchor",
        "clips": clip_results,
        "summary": aggregate(clip_results),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "summary": result["summary"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
