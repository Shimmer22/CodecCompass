"""Probe CodecSight-style pre-ViT pruning on the cached Qwen2.5-VL vision tower."""

from __future__ import annotations

import argparse
import json
import math
import time
from contextlib import nullcontext
from pathlib import Path

import av
import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoConfig, AutoProcessor
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    Qwen2_5_VisionTransformerPretrainedModel,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VIDEO = ROOT.parent / "Codec/data/generalization_videos/ucf101_test10/04_babycrawling.mp4"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--frame-index", type=int, default=1)
    parser.add_argument("--thresholds", default="0.25,1.0,2.0,4.0")
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--min-pixels", type=int, default=224 * 224)
    parser.add_argument("--max-pixels", type=int, default=224 * 224)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/vit_probe.json")
    return parser.parse_args()


def decode_pair_and_mvs(path: Path, frame_index: int):
    container = av.open(str(path))
    stream = container.streams.video[0]
    stream.codec_context.options = {"flags2": "+export_mvs"}
    frames = []
    target_mvs = None
    target_type = None
    for index, frame in enumerate(container.decode(stream)):
        if index in (frame_index - 1, frame_index):
            frames.append(frame.to_image())
        if index == frame_index:
            side_data = frame.side_data.get("MOTION_VECTORS")
            if side_data is not None:
                target_mvs = side_data.to_ndarray().copy()
            target_type = str(frame.pict_type)
            break
    if len(frames) != 2:
        raise RuntimeError(f"Could not decode frames {frame_index - 1} and {frame_index}")
    if target_mvs is None:
        raise RuntimeError("Target frame has no exported motion vectors; choose a P/B frame")
    return frames[0], frames[1], target_mvs, target_type


def load_vision_tower(model_id: str, device: torch.device):
    config = AutoConfig.from_pretrained(model_id, local_files_only=True).vision_config
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        model = Qwen2_5_VisionTransformerPretrainedModel(config)
    finally:
        torch.set_default_dtype(old_dtype)

    snapshot = Path(snapshot_download(model_id, local_files_only=True))
    index_path = snapshot / "model.safetensors.index.json"
    if index_path.exists():
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        shards = sorted({snapshot / shard for key, shard in weight_map.items() if key.startswith("visual.")})
    else:
        shards = [snapshot / "model.safetensors"]

    loaded = set()
    for shard in shards:
        part = {}
        with safe_open(shard, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                if key.startswith("visual."):
                    short_key = key.removeprefix("visual.")
                    part[short_key] = handle.get_tensor(key).to(dtype=dtype)
                    loaded.add(short_key)
        model.load_state_dict(part, strict=False)
        del part
    expected = set(model.state_dict())
    if loaded != expected:
        raise RuntimeError(f"Vision checkpoint mismatch: missing={sorted(expected-loaded)[:5]}, extra={sorted(loaded-expected)[:5]}")
    return model.eval().to(device)


def mv_patch_map(mvs: np.ndarray, frame_size: tuple[int, int], grid_hw: tuple[int, int]) -> np.ndarray:
    frame_w, frame_h = frame_size
    grid_h, grid_w = grid_hw
    result = np.zeros((grid_h, grid_w), dtype=np.float32)
    for mv in mvs:
        scale = max(int(mv["motion_scale"]), 1)
        magnitude = math.hypot(float(mv["motion_x"]) / scale, float(mv["motion_y"]) / scale)
        x0 = max(0, int(math.floor((float(mv["dst_x"]) - float(mv["w"]) / 2) / frame_w * grid_w)))
        x1 = min(grid_w, int(math.ceil((float(mv["dst_x"]) + float(mv["w"]) / 2) / frame_w * grid_w)))
        y0 = max(0, int(math.floor((float(mv["dst_y"]) - float(mv["h"]) / 2) / frame_h * grid_h)))
        y1 = min(grid_h, int(math.ceil((float(mv["dst_y"]) + float(mv["h"]) / 2) / frame_h * grid_h)))
        if x1 > x0 and y1 > y0:
            result[y0:y1, x0:x1] = np.maximum(result[y0:y1, x0:x1], magnitude)
    return result


def group_mask(patch_motion: np.ndarray, threshold: float, merge: int = 2) -> torch.Tensor:
    h, w = patch_motion.shape
    mask = patch_motion > threshold
    grouped = mask.reshape(h // merge, merge, w // merge, merge).any(axis=(1, 3))
    if not grouped.any():
        grouped.flat[np.argmax(patch_motion.reshape(h // merge, merge, w // merge, merge).max(axis=(1, 3)))] = True
    return torch.from_numpy(grouped.reshape(-1))


def prepare_layout(model, raw_patches: torch.Tensor, grid_thw: torch.Tensor):
    hidden_raster = model.patch_embed(raw_patches)
    rotary_raster = model.rot_pos_emb(grid_thw)
    window_index, cu_window = model.get_window_index(grid_thw)
    window_index = window_index.to(hidden_raster.device)
    unit = model.spatial_merge_unit
    groups = hidden_raster.reshape(-1, unit, hidden_raster.shape[-1])[window_index]
    rotary = rotary_raster.reshape(-1, unit, rotary_raster.shape[-1])[window_index]
    cu_window = torch.tensor(cu_window, dtype=torch.int32, device=hidden_raster.device).unique_consecutive()
    return groups, rotary, window_index, cu_window


def compact_window_cu(cu_window: torch.Tensor, selected_groups: torch.Tensor, unit: int) -> torch.Tensor:
    group_bounds = (cu_window // unit).tolist()
    counts = []
    for start, end in zip(group_bounds[:-1], group_bounds[1:]):
        count = int(selected_groups[start:end].sum()) * unit
        if count:
            counts.append(count)
    return torch.tensor([0] + list(np.cumsum(counts)), dtype=torch.int32, device=selected_groups.device)


@torch.inference_mode()
def run_variant(model, groups, rotary, window_index, cu_window, selected_raster, mode: str, previous_groups=None):
    unit = model.spatial_merge_unit
    selected_raster = selected_raster.to(groups.device)
    selected_window = selected_raster[window_index]
    if mode == "compact":
        work_groups = groups[selected_window]
        work_rotary = rotary[selected_window]
        work_window_index = window_index[selected_window]
        work_cu_window = compact_window_cu(cu_window, selected_window, unit)
    else:
        work_groups = groups.clone()
        work_rotary = rotary
        work_window_index = window_index
        work_cu_window = cu_window
        if mode == "zero":
            work_groups[~selected_window] = 0
        elif mode == "copy":
            if previous_groups is None:
                raise ValueError("copy mode needs previous_groups")
            work_groups[~selected_window] = previous_groups[~selected_window]
        elif mode != "full":
            raise ValueError(mode)

    hidden = work_groups.reshape(-1, groups.shape[-1])
    pos = work_rotary.reshape(-1, rotary.shape[-1])
    emb = torch.cat((pos, pos), dim=-1)
    position_embeddings = (emb.cos(), emb.sin())
    cu_full = torch.tensor([0, hidden.shape[0]], dtype=torch.int32, device=hidden.device)
    for layer_num, block in enumerate(model.blocks):
        cu = cu_full if layer_num in model.fullatt_block_indexes else work_cu_window
        hidden = block(hidden, cu_seqlens=cu, position_embeddings=position_embeddings)
    output = model.merger(hidden)
    if mode == "compact":
        return output, work_window_index
    reverse = torch.argsort(work_window_index)
    return output[reverse], torch.arange(output.shape[0], device=output.device)


def compare(reference: torch.Tensor, candidate: torch.Tensor) -> dict[str, float]:
    ref = reference.float()
    cand = candidate.float()
    cosine = F.cosine_similarity(ref, cand, dim=-1)
    relative_l2 = (cand - ref).norm(dim=-1) / ref.norm(dim=-1).clamp_min(1e-8)
    return {
        "mean_cosine": float(cosine.mean()),
        "p05_cosine": float(torch.quantile(cosine, 0.05)),
        "mean_relative_l2": float(relative_l2.mean()),
        "p95_relative_l2": float(torch.quantile(relative_l2, 0.95)),
    }


def benchmark(fn, device: torch.device, warmup: int, repeats: int) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    if device.type == "cuda":
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        values = []
        for _ in range(repeats):
            start.record()
            fn()
            end.record()
            torch.cuda.synchronize()
            values.append(start.elapsed_time(end))
    else:
        values = []
        for _ in range(repeats):
            begin = time.perf_counter()
            fn()
            values.append((time.perf_counter() - begin) * 1000)
    return {"median_ms": float(np.median(values)), "mean_ms": float(np.mean(values)), "min_ms": float(np.min(values))}


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    previous_image, current_image, mvs, picture_type = decode_pair_and_mvs(args.video, args.frame_index)
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True, use_fast=False)
    batch = processor.image_processor(
        images=[previous_image, current_image],
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
        return_tensors="pt",
    )
    grids = batch["image_grid_thw"]
    if not torch.equal(grids[0], grids[1]):
        raise RuntimeError(f"Frame grids differ: {grids.tolist()}")
    patches_per_frame = int(grids[0].prod())
    raw_previous = batch["pixel_values"][:patches_per_frame].to(device)
    raw_current = batch["pixel_values"][patches_per_frame:].to(device)
    grid = grids[0:1].to(device)

    model = load_vision_tower(args.model, device)
    autocast = torch.autocast(device_type="cuda", dtype=torch.float16) if device.type == "cuda" else nullcontext()
    with torch.inference_mode(), autocast:
        current_groups, rotary, window_index, cu_window = prepare_layout(model, raw_current, grid)
        previous_groups, _, _, _ = prepare_layout(model, raw_previous, grid)
        full_mask = torch.ones(current_groups.shape[0], dtype=torch.bool, device=device)
        full_output, _ = run_variant(model, current_groups, rotary, window_index, cu_window, full_mask, "full")

        grid_h, grid_w = int(grid[0, 1]), int(grid[0, 2])
        patch_motion = mv_patch_map(mvs, current_image.size, (grid_h, grid_w))
        records = []
        full_timing = benchmark(
            lambda: run_variant(model, current_groups, rotary, window_index, cu_window, full_mask, "full"),
            device,
            args.warmup,
            args.repeats,
        )
        for threshold in [float(item) for item in args.thresholds.split(",")]:
            selected = group_mask(patch_motion, threshold).to(device)
            selected_ids = torch.nonzero(selected, as_tuple=False).flatten()
            variants = {}
            for mode in ("compact", "zero", "copy"):
                output, ids = run_variant(
                    model,
                    current_groups,
                    rotary,
                    window_index,
                    cu_window,
                    selected,
                    mode,
                    previous_groups=previous_groups,
                )
                if mode == "compact":
                    order = torch.argsort(ids)
                    candidate = output[order]
                else:
                    candidate = output[selected_ids]
                variants[mode] = compare(full_output[selected_ids], candidate)
            compact_timing = benchmark(
                lambda: run_variant(model, current_groups, rotary, window_index, cu_window, selected, "compact"),
                device,
                args.warmup,
                args.repeats,
            )
            compact_timing["speedup_vs_full"] = full_timing["median_ms"] / compact_timing["median_ms"]
            records.append(
                {
                    "mv_threshold_pixels": threshold,
                    "selected_groups": int(selected.sum()),
                    "total_groups": int(selected.numel()),
                    "keep_ratio": float(selected.float().mean()),
                    "variants": variants,
                    "compact_timing": compact_timing,
                }
            )

    result = {
        "paper_identity": {
            "arxiv": "2604.06036",
            "early_title": "CodecSight: Leveraging Video Codec Signals for Efficient Streaming VLM Inference",
            "current_title": "CoStream: Codec-Guided Resource-Efficient System for Video Streaming Analytics",
        },
        "model": args.model,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "video": str(args.video.resolve()),
        "frame_index": args.frame_index,
        "picture_type": picture_type,
        "grid_thw": grids[0].tolist(),
        "full_attention_blocks": list(model.fullatt_block_indexes),
        "motion_vectors": int(len(mvs)),
        "full_timing": full_timing,
        "threshold_results": records,
        "timing_scope": "ViT transformer blocks plus native patch merger; excludes decode, preprocessing, patch embedding, and LLM",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
