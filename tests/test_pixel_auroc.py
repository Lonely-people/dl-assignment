"""等价分块 pixel AUROC 的逐位一致性测试。

该实现替换了 worker 中直接调用 ``metrics.pixel_auroc`` 的做法，因此必须证明
与课程函数逐位相同（不是近似），否则会改变评分定义。
"""

from __future__ import annotations

import numpy as np
import pytest

from metrics import pixel_auroc
from stfpm.pixel_auroc import ScoreHistogram, mergeable_pixel_auroc


def _random_pairs(rng: np.random.Generator, n_pairs: int, *, ties: bool, allow_all_normal: bool = False):
    pairs = []
    for _ in range(n_pairs):
        h, w = int(rng.integers(2, 15)), int(rng.integers(2, 15))
        mask = np.zeros((h, w), dtype=bool)
        if mask.size:
            mask.flat[rng.integers(0, mask.size, max(1, mask.size // 3))] = True
        anomaly_map = rng.random((h, w)).astype(np.float32)
        if ties:
            anomaly_map = np.round(anomaly_map, 1)
        pairs.append((mask, anomaly_map))
    return pairs


@pytest.mark.parametrize("seed", range(12))
def test_mergeable_matches_course_metric_exactly(seed: int) -> None:
    rng = np.random.default_rng(seed)
    pairs = _random_pairs(rng, int(rng.integers(2, 7)), ties=(seed % 3 == 0))
    if not any(mask.any() for mask, _ in pairs):
        pytest.skip("随机样本缺少异常像素")
    expected = pixel_auroc([m for m, _ in pairs], [a for _, a in pairs])
    assert mergeable_pixel_auroc(pairs) == expected


@pytest.mark.parametrize("chunk_pixels", [1, 7, 64, 4096])
def test_chunking_does_not_change_result(chunk_pixels: int) -> None:
    rng = np.random.default_rng(99)
    pairs = _random_pairs(rng, 4, ties=True)
    expected = pixel_auroc([m for m, _ in pairs], [a for _, a in pairs])
    assert mergeable_pixel_auroc(pairs, chunk_pixels=chunk_pixels) == expected


def test_histogram_is_order_independent() -> None:
    rng = np.random.default_rng(5)
    pairs = _random_pairs(rng, 5, ties=False)
    forward = mergeable_pixel_auroc(pairs)
    reversed_order = mergeable_pixel_auroc(list(reversed(pairs)))
    assert forward == reversed_order


def test_rejects_single_class_pixels() -> None:
    mask = np.zeros((3, 3), dtype=bool)
    anomaly_map = np.arange(9, dtype=np.float32).reshape(3, 3)
    with pytest.raises(ValueError, match="正常与异常像素"):
        mergeable_pixel_auroc([(mask, anomaly_map)])


def test_rejects_non_finite_and_shape_mismatch() -> None:
    mask = np.ones((2, 2), dtype=bool)
    bad = np.zeros((2, 2), dtype=np.float32)
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        mergeable_pixel_auroc([(mask, bad)])
    with pytest.raises(ValueError, match="形状"):
        mergeable_pixel_auroc([(np.ones((2, 3), dtype=bool), np.zeros((2, 2), dtype=np.float32))])


def test_histogram_add_validates_lengths() -> None:
    hist = ScoreHistogram()
    with pytest.raises(ValueError, match="长度"):
        hist.add(np.zeros(3, dtype=np.float32), np.zeros(2, dtype=bool))
