from __future__ import annotations

import numpy as np

from analysis_core import average_ranks, pearson, spearman, topk_overlap


def test_metrics() -> None:
    np.testing.assert_allclose(average_ranks(np.array([3, 1, 1, 2])), [3, 0.5, 0.5, 2])
    assert np.isclose(pearson(np.arange(5), np.arange(5)), 1.0)
    assert np.isclose(spearman(np.arange(5), np.arange(5)[::-1]), -1.0)
    assert np.isclose(topk_overlap(np.arange(4), np.array([0, 1, 3, 2]), 0.5), 1.0)


if __name__ == "__main__":
    test_metrics()
    print("token_kv_correlation metric tests passed")
