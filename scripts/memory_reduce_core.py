"""Core primitives for codec-guided predictive KV memory experiments.

The module is intentionally model-independent.  Tensors use the canonical
layout ``[layers, kv_heads, tokens, head_dim]`` so the compression and
retrieval logic can be unit-tested without loading Qwen.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class FrameKV:
    keys: torch.Tensor
    values: torch.Tensor

    def __post_init__(self) -> None:
        if self.keys.shape != self.values.shape or self.keys.ndim != 4:
            raise ValueError("keys and values must share [layers, heads, tokens, dim]")

    @property
    def tokens(self) -> int:
        return int(self.keys.shape[2])

    @property
    def dense_bytes(self) -> int:
        return self.keys.numel() * self.keys.element_size() * 2

    def index_tokens(self, index: torch.Tensor) -> "FrameKV":
        return FrameKV(self.keys.index_select(2, index), self.values.index_select(2, index))


@dataclass(frozen=True)
class QuantizedTensor:
    """Per-[layer, head] symmetric quantization with optional token sparsity."""

    payload: torch.Tensor
    shape: tuple[int, int, int, int]
    scales: torch.Tensor
    token_index: torch.Tensor
    total_tokens: int
    bits: int

    @property
    def logical_bytes(self) -> int:
        return self.payload.numel() + self.scales.numel() * self.scales.element_size() + self.token_index.numel() * 4

    def dequantize(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        layers, heads, _, dim = self.shape
        dense = torch.zeros((layers, heads, self.total_tokens, dim), dtype=dtype, device=self.payload.device)
        restored = _unpack_codes(self.payload, self.shape, self.bits).to(dtype) * self.scales.to(dtype)
        dense.index_copy_(2, self.token_index.to(device=dense.device, dtype=torch.long), restored)
        return dense


@dataclass(frozen=True)
class EncodedFrame:
    frame_index: int
    reference_index: int | None
    reference_map: torch.Tensor
    key_residual: QuantizedTensor | None
    value_residual: QuantizedTensor | None
    anchor: FrameKV | None
    residual_energy: float

    @property
    def stored_bytes(self) -> int:
        if self.anchor is not None:
            return self.anchor.dense_bytes
        assert self.key_residual is not None and self.value_residual is not None
        return self.key_residual.logical_bytes + self.value_residual.logical_bytes + self.reference_map.numel() * 4


@dataclass(frozen=True)
class GOPRecord:
    gop_id: int
    start_time: float
    end_time: float
    descriptor: torch.Tensor
    gist: FrameKV
    residual_energy: float


@dataclass(frozen=True)
class RetrievalResult:
    detailed_gops: tuple[int, ...]
    timeline_gops: tuple[int, ...]
    scores: tuple[float, ...]


def rotate_half(tensor: torch.Tensor) -> torch.Tensor:
    first, second = tensor.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def apply_rope(tensor: torch.Tensor, cosine: torch.Tensor, sine: torch.Tensor) -> torch.Tensor:
    return tensor * cosine + rotate_half(tensor) * sine


def remove_rope(tensor: torch.Tensor, cosine: torch.Tensor, sine: torch.Tensor) -> torch.Tensor:
    """Return position-normalized keys for standard split-half RoPE."""
    return tensor * cosine - rotate_half(tensor) * sine


def relocate_rope(
    tensor: torch.Tensor,
    source_cosine: torch.Tensor,
    source_sine: torch.Tensor,
    target_cosine: torch.Tensor,
    target_sine: torch.Tensor,
) -> torch.Tensor:
    canonical = remove_rope(tensor, source_cosine, source_sine)
    return apply_rope(canonical, target_cosine, target_sine)


def _pack_codes(codes: torch.Tensor, bits: int) -> torch.Tensor:
    flat = codes.reshape(-1).to(torch.uint8)
    per_byte = 8 // bits
    padding = (-flat.numel()) % per_byte
    if padding:
        flat = F.pad(flat, (0, padding))
    grouped = flat.reshape(-1, per_byte).to(torch.int16)
    packed = torch.zeros(grouped.shape[0], dtype=torch.int16, device=grouped.device)
    for offset in range(per_byte):
        packed |= grouped[:, offset] << (offset * bits)
    return packed.to(torch.uint8)


def _unpack_codes(payload: torch.Tensor, shape: tuple[int, ...], bits: int) -> torch.Tensor:
    per_byte = 8 // bits
    mask = (1 << bits) - 1
    packed = payload.to(torch.int16)
    values = [((packed >> (offset * bits)) & mask).to(torch.int16) for offset in range(per_byte)]
    codes = torch.stack(values, dim=1).reshape(-1)[: int(np.prod(shape))]
    qmax = (1 << (bits - 1)) - 1
    return (codes - qmax).to(torch.int8).reshape(shape)


def quantize_tensor(
    tensor: torch.Tensor,
    bits: int = 4,
    keep_ratio: float = 1.0,
    token_scores: torch.Tensor | None = None,
) -> QuantizedTensor:
    if tensor.ndim != 4:
        raise ValueError("tensor must be [layers, heads, tokens, dim]")
    if bits not in (2, 4, 8):
        raise ValueError("packed storage supports 2, 4, or 8 bits")
    if not 0 < keep_ratio <= 1:
        raise ValueError("keep_ratio must be in (0, 1]")

    token_score = tensor.float().square().mean(dim=(0, 1, 3)) if token_scores is None else token_scores.float()
    if token_score.shape != (tensor.shape[2],):
        raise ValueError("token_scores must contain one score per token")
    keep = max(1, int(np.ceil(tensor.shape[2] * keep_ratio)))
    token_index = torch.topk(token_score, k=keep, sorted=True).indices.sort().values
    selected = tensor.index_select(2, token_index)
    qmax = (1 << (bits - 1)) - 1
    scales = selected.float().abs().amax(dim=(2, 3), keepdim=True).clamp_min(1e-8) / qmax
    quantized = torch.round(selected.float() / scales).clamp(-qmax, qmax).to(torch.int8)
    payload = _pack_codes((quantized.to(torch.int16) + qmax).to(torch.uint8), bits)
    return QuantizedTensor(payload, tuple(quantized.shape), scales.to(torch.float16), token_index.to(torch.int32), tensor.shape[2], bits)


def warp_frame(frame: FrameKV, reference_map: torch.Tensor) -> FrameKV:
    index = reference_map.to(device=frame.keys.device, dtype=torch.long)
    if index.numel() == 0 or int(index.min()) < 0 or int(index.max()) >= frame.tokens:
        raise ValueError("reference_map contains invalid token indices")
    return frame.index_tokens(index)


def encode_residual(
    current: FrameKV,
    reference: FrameKV,
    reference_map: torch.Tensor,
    *,
    frame_index: int,
    reference_index: int,
    bits: int = 4,
    keep_ratio: float = 1.0,
    token_scores: torch.Tensor | None = None,
) -> EncodedFrame:
    predicted = warp_frame(reference, reference_map)
    key_residual = current.keys.float() - predicted.keys.float()
    value_residual = current.values.float() - predicted.values.float()
    energy = torch.cat((key_residual.flatten(), value_residual.flatten())).square().mean().sqrt()
    return EncodedFrame(
        frame_index=frame_index,
        reference_index=reference_index,
        reference_map=reference_map.to(torch.int32),
        key_residual=quantize_tensor(key_residual, bits, keep_ratio, token_scores),
        value_residual=quantize_tensor(value_residual, bits, keep_ratio, token_scores),
        anchor=None,
        residual_energy=float(energy),
    )


def encode_anchor(frame: FrameKV, frame_index: int) -> EncodedFrame:
    return EncodedFrame(
        frame_index=frame_index,
        reference_index=None,
        reference_map=torch.arange(frame.tokens, dtype=torch.int32),
        key_residual=None,
        value_residual=None,
        anchor=FrameKV(frame.keys.detach().clone(), frame.values.detach().clone()),
        residual_energy=0.0,
    )


def reconstruct_frame(encoded: EncodedFrame, reference: FrameKV | None = None, dtype: torch.dtype = torch.float32) -> FrameKV:
    if encoded.anchor is not None:
        return FrameKV(encoded.anchor.keys.to(dtype), encoded.anchor.values.to(dtype))
    if reference is None:
        raise ValueError("residual frame needs its decoded reference")
    assert encoded.key_residual is not None and encoded.value_residual is not None
    predicted = warp_frame(reference, encoded.reference_map)
    keys = predicted.keys.to(dtype) + encoded.key_residual.dequantize(dtype)
    values = predicted.values.to(dtype) + encoded.value_residual.dequantize(dtype)
    return FrameKV(keys, values)


def encode_gop(
    frames: Sequence[FrameKV],
    reference_maps: Sequence[torch.Tensor],
    *,
    bits: int = 4,
    keep_ratio: float = 1.0,
    micro_anchor_interval: int = 8,
    energy_anchor_threshold: float = float("inf"),
    token_scores: Sequence[torch.Tensor] | None = None,
) -> tuple[list[EncodedFrame], list[FrameKV]]:
    if not frames:
        raise ValueError("GOP cannot be empty")
    if len(reference_maps) != len(frames) - 1:
        raise ValueError("one reference map is required for each P frame")
    if token_scores is not None and len(token_scores) != len(frames) - 1:
        raise ValueError("token_scores must match the number of P frames")

    encoded = [encode_anchor(frames[0], 0)]
    decoded = [reconstruct_frame(encoded[0])]
    for index, current in enumerate(frames[1:], start=1):
        candidate = encode_residual(
            current,
            decoded[-1],
            reference_maps[index - 1],
            frame_index=index,
            reference_index=index - 1,
            bits=bits,
            keep_ratio=keep_ratio,
            token_scores=None if token_scores is None else token_scores[index - 1],
        )
        force_anchor = index % micro_anchor_interval == 0 or candidate.residual_energy > energy_anchor_threshold
        item = encode_anchor(current, index) if force_anchor else candidate
        encoded.append(item)
        decoded.append(reconstruct_frame(item, None if item.anchor is not None else decoded[-1]))
    return encoded, decoded


def frame_error(reference: FrameKV, candidate: FrameKV) -> dict[str, float]:
    ref = torch.cat((reference.keys.float().flatten(), reference.values.float().flatten()))
    cand = torch.cat((candidate.keys.float().flatten(), candidate.values.float().flatten()))
    return {
        "cosine": float(F.cosine_similarity(ref, cand, dim=0).clamp(-1.0, 1.0)),
        "relative_l2": float((cand - ref).norm() / ref.norm().clamp_min(1e-8)),
        "max_abs": float((cand - ref).abs().max()),
    }

def make_gist(frames: Sequence[FrameKV], tokens: int = 2) -> FrameKV:
    """Temporal-bin mean pooling; creates cache-compatible per-layer gist K/V."""
    if not frames or tokens < 1:
        raise ValueError("frames and a positive gist budget are required")
    keys = torch.cat([frame.keys for frame in frames], dim=2)
    values = torch.cat([frame.values for frame in frames], dim=2)
    bounds = torch.linspace(0, keys.shape[2], tokens + 1).round().to(torch.long)
    gist_k, gist_v = [], []
    for start, end in zip(bounds[:-1], bounds[1:]):
        end = max(int(end), int(start) + 1)
        gist_k.append(keys[:, :, int(start):end].mean(dim=2, keepdim=True))
        gist_v.append(values[:, :, int(start):end].mean(dim=2, keepdim=True))
    return FrameKV(torch.cat(gist_k, dim=2), torch.cat(gist_v, dim=2))


def concatenate_kv(parts: Sequence[FrameKV]) -> FrameKV:
    if not parts:
        raise ValueError("at least one KV part is required")
    return FrameKV(torch.cat([part.keys for part in parts], dim=2), torch.cat([part.values for part in parts], dim=2))


def assemble_active_memory(
    records: Sequence[GOPRecord],
    detailed: Mapping[int, Sequence[FrameKV]],
    retrieval: RetrievalResult,
) -> FrameKV:
    """Assemble detailed hit caches plus gist-only misses in timeline order."""
    hit_ids = set(retrieval.detailed_gops)
    parts = []
    for record in records:
        if record.gop_id in hit_ids:
            if record.gop_id not in detailed:
                raise KeyError(f"missing reconstructed cache for GOP {record.gop_id}")
            parts.extend(detailed[record.gop_id])
        else:
            parts.append(record.gist)
    return concatenate_kv(parts)


def save_encoded_gop(path: Path, encoded: Sequence[EncodedFrame]) -> int:
    """Persist physically bit-packed residual tensors and return file bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(list(encoded), path)
    return path.stat().st_size


def load_encoded_gop(path: Path) -> list[EncodedFrame]:
    return torch.load(path, map_location="cpu", weights_only=False)


def retrieve_gops(
    query: torch.Tensor,
    records: Sequence[GOPRecord],
    *,
    top_k: int = 2,
    neighbor_radius: int = 1,
    include_recent: int = 1,
    include_high_energy: int = 1,
) -> RetrievalResult:
    if not records:
        return RetrievalResult((), (), ())
    descriptors = torch.stack([record.descriptor.float() for record in records])
    scores = F.cosine_similarity(descriptors, query.float().reshape(1, -1), dim=-1)
    seed = set(torch.topk(scores, k=min(top_k, len(records))).indices.tolist())
    seed.update(range(max(0, len(records) - include_recent), len(records)))
    if include_high_energy:
        energy_order = sorted(range(len(records)), key=lambda i: records[i].residual_energy, reverse=True)
        seed.update(energy_order[:include_high_energy])
    detailed = set(seed)
    for index in tuple(seed):
        detailed.update(range(max(0, index - neighbor_radius), min(len(records), index + neighbor_radius + 1)))
    detailed_ids = tuple(records[index].gop_id for index in sorted(detailed))
    timeline_ids = tuple(record.gop_id for index, record in enumerate(records) if index not in detailed)
    return RetrievalResult(detailed_ids, timeline_ids, tuple(float(scores[index]) for index in sorted(detailed)))


def build_reference_token_map(
    motion_vectors: np.ndarray,
    frame_size: tuple[int, int],
    token_grid_hw: tuple[int, int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map each destination visual token to a source token using codec MV blocks.

    PyAV exposes source and destination block centers.  Using those coordinates
    avoids assumptions about motion-vector sign conventions.
    """
    frame_w, frame_h = frame_size
    grid_h, grid_w = token_grid_hw
    yy, xx = np.meshgrid(np.arange(grid_h), np.arange(grid_w), indexing="ij")
    source_y, source_x = yy.copy(), xx.copy()
    confidence = np.zeros((grid_h, grid_w), dtype=np.float32)
    for mv in motion_vectors:
        dx0 = max(0, int(np.floor((float(mv["dst_x"]) - float(mv["w"]) / 2) / frame_w * grid_w)))
        dx1 = min(grid_w, int(np.ceil((float(mv["dst_x"]) + float(mv["w"]) / 2) / frame_w * grid_w)))
        dy0 = max(0, int(np.floor((float(mv["dst_y"]) - float(mv["h"]) / 2) / frame_h * grid_h)))
        dy1 = min(grid_h, int(np.ceil((float(mv["dst_y"]) + float(mv["h"]) / 2) / frame_h * grid_h)))
        if dx1 <= dx0 or dy1 <= dy0:
            continue
        sx = int(np.clip(np.floor(float(mv["src_x"]) / frame_w * grid_w), 0, grid_w - 1))
        sy = int(np.clip(np.floor(float(mv["src_y"]) / frame_h * grid_h), 0, grid_h - 1))
        dcx = int(np.clip(np.floor(float(mv["dst_x"]) / frame_w * grid_w), 0, grid_w - 1))
        dcy = int(np.clip(np.floor(float(mv["dst_y"]) / frame_h * grid_h), 0, grid_h - 1))
        shift_x, shift_y = sx - dcx, sy - dcy
        source_x[dy0:dy1, dx0:dx1] = np.clip(xx[dy0:dy1, dx0:dx1] + shift_x, 0, grid_w - 1)
        source_y[dy0:dy1, dx0:dx1] = np.clip(yy[dy0:dy1, dx0:dx1] + shift_y, 0, grid_h - 1)
        confidence[dy0:dy1, dx0:dx1] = 1.0
    mapping = source_y * grid_w + source_x
    return torch.from_numpy(mapping.reshape(-1).astype(np.int64)), torch.from_numpy(confidence.reshape(-1))


def aggregate_storage(encoded: Iterable[EncodedFrame], dense_bytes_per_frame: int) -> dict[str, float]:
    items = list(encoded)
    stored = sum(item.stored_bytes for item in items)
    dense = dense_bytes_per_frame * len(items)
    return {
        "dense_bytes": int(dense),
        "stored_bytes": int(stored),
        "compression_ratio": float(dense / max(stored, 1)),
        "saving_fraction": float(1.0 - stored / max(dense, 1)),
    }
