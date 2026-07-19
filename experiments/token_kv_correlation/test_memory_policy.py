from __future__ import annotations

import torch

from run_memory_policy import Policy, encode_step
from memory_reduce_core import FrameKV


def test_policy_codec() -> None:
    previous = FrameKV(torch.zeros(2, 1, 6, 4), torch.zeros(2, 1, 6, 4))
    current = FrameKV(torch.arange(48).reshape(2, 1, 6, 4).float(), torch.ones(2, 1, 6, 4))
    scores = torch.arange(6).float()
    mixed = Policy("test", "vit", 4, 0.5, 2)
    restored, stored_bytes, groups = encode_step(current, previous, scores, mixed)
    assert restored.keys.shape == current.keys.shape
    assert stored_bytes > 0
    assert groups == {"high_tokens": 3, "low_tokens": 3}
    assert torch.isfinite(restored.keys).all()
    reuse = Policy("reuse", "vit", 4, 0.5, None)
    reused, _, _ = encode_step(current, previous, scores, reuse)
    assert torch.count_nonzero(reused.keys[:, :, :3]) == 0


if __name__ == "__main__":
    test_policy_codec()
    print("memory policy tests passed")
