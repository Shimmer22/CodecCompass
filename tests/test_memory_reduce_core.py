from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from memory_reduce_core import (  # noqa: E402
    FrameKV,
    GOPRecord,
    aggregate_storage,
    assemble_active_memory,
    build_reference_token_map,
    encode_gop,
    frame_error,
    make_gist,
    retrieve_gops,
    apply_rope,
    load_encoded_gop,
    relocate_rope,
    remove_rope,
    save_encoded_gop,
)


def synthetic_frame(seed: int, tokens: int = 6) -> FrameKV:
    generator = torch.Generator().manual_seed(seed)
    keys = torch.randn(2, 2, tokens, 4, generator=generator)
    values = torch.randn(2, 2, tokens, 4, generator=generator)
    return FrameKV(keys, values)


def test_dense_int8_residual_round_trip_is_near_exact() -> None:
    anchor = synthetic_frame(1)
    current = FrameKV(anchor.keys + 0.02, anchor.values - 0.03)
    mapping = torch.arange(anchor.tokens)
    encoded, decoded = encode_gop([anchor, current], [mapping], bits=8, keep_ratio=1.0)
    error = frame_error(current, decoded[-1])
    assert error["cosine"] > 0.99999
    assert error["relative_l2"] < 0.001
    assert encoded[1].reference_index == 0


def test_sparse_residual_reduces_logical_storage() -> None:
    anchor = synthetic_frame(2, tokens=16)
    current = FrameKV(anchor.keys.clone(), anchor.values.clone())
    current.keys[:, :, :2] += 1.0
    current.values[:, :, :2] -= 1.0
    mapping = torch.arange(anchor.tokens)
    encoded, _ = encode_gop([anchor, current], [mapping], bits=4, keep_ratio=0.25)
    storage = aggregate_storage(encoded, anchor.dense_bytes)
    assert storage["compression_ratio"] > 1.2


def test_micro_anchor_limits_dependency_depth() -> None:
    frames = [synthetic_frame(3)]
    for step in range(1, 6):
        previous = frames[-1]
        frames.append(FrameKV(previous.keys + step * 0.001, previous.values - step * 0.001))
    maps = [torch.arange(frames[0].tokens) for _ in frames[1:]]
    encoded, _ = encode_gop(frames, maps, bits=8, micro_anchor_interval=3)
    assert encoded[0].anchor is not None
    assert encoded[3].anchor is not None
    assert encoded[4].reference_index == 3


def test_gist_has_cache_layout_and_requested_budget() -> None:
    gist = make_gist([synthetic_frame(4), synthetic_frame(5)], tokens=3)
    assert gist.keys.shape == (2, 2, 3, 4)
    assert gist.values.shape == gist.keys.shape


def test_retrieval_adds_neighbors_recent_energy_and_timeline() -> None:
    gist = make_gist([synthetic_frame(6)], tokens=1)
    records = [
        GOPRecord(i, float(i), float(i + 1), torch.eye(5)[i], gist, 10.0 if i == 1 else 0.0)
        for i in range(5)
    ]
    result = retrieve_gops(torch.eye(5)[2], records, top_k=1, neighbor_radius=1, include_recent=1, include_high_energy=1)
    assert set(result.detailed_gops) == {0, 1, 2, 3, 4}
    assert result.timeline_gops == ()


def test_motion_map_uses_source_and_destination_centers() -> None:
    dtype = np.dtype(
        [("w", "i4"), ("h", "i4"), ("src_x", "i4"), ("src_y", "i4"), ("dst_x", "i4"), ("dst_y", "i4")]
    )
    vectors = np.zeros(1, dtype=dtype)
    vectors[0] = (25, 25, 37, 12, 62, 12)
    mapping, confidence = build_reference_token_map(vectors, (100, 100), (4, 4))
    assert mapping.shape == (16,)
    assert confidence.sum() > 0
    assert int(mapping[2]) == 1


def test_packed_gop_persists_and_active_memory_keeps_timeline_order() -> None:
    anchor = synthetic_frame(7, tokens=8)
    current = FrameKV(anchor.keys + 0.01, anchor.values - 0.01)
    encoded, decoded = encode_gop([anchor, current], [torch.arange(8)], bits=4)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "gop.pt"
        physical_bytes = save_encoded_gop(path, encoded)
        restored = load_encoded_gop(path)
        assert physical_bytes > 0
        assert restored[1].key_residual.payload.dtype == torch.uint8

    gist = make_gist([anchor], tokens=1)
    records = [
        GOPRecord(0, 0.0, 1.0, torch.tensor([1.0, 0.0]), gist, 0.0),
        GOPRecord(1, 1.0, 2.0, torch.tensor([0.0, 1.0]), gist, 0.0),
    ]
    retrieval = retrieve_gops(
        torch.tensor([1.0, 0.0]), records, top_k=1, neighbor_radius=0, include_recent=0, include_high_energy=0
    )
    active = assemble_active_memory(records, {0: decoded}, retrieval)
    assert active.tokens == anchor.tokens * 2 + 1


def test_rope_canonicalization_and_relocation() -> None:
    tensor = torch.randn(2, 3, 8)
    angle_a = torch.randn(2, 3, 4).repeat(1, 1, 2)
    angle_b = torch.randn(2, 3, 4).repeat(1, 1, 2)
    cos_a, sin_a = angle_a.cos(), angle_a.sin()
    cos_b, sin_b = angle_b.cos(), angle_b.sin()
    at_a = apply_rope(tensor, cos_a, sin_a)
    canonical = remove_rope(at_a, cos_a, sin_a)
    assert torch.allclose(canonical, tensor, atol=1e-5)
    assert torch.allclose(relocate_rope(at_a, cos_a, sin_a, cos_b, sin_b), apply_rope(tensor, cos_b, sin_b), atol=1e-5)


if __name__ == "__main__":
    tests = [value for name, value in globals().copy().items() if name.startswith("test_")]
    for test in tests:
        test()
    print(f"passed {len(tests)} tests")
