"""精确、低内存的 pixel AUROC 计算。

背景：``sklearn.roc_auc_score`` 在 1.68 亿像素上需要约 7.8 GiB 临时内存，
本机可用内存不足。本模块只在唯一分数上保留正/负计数，再逐位复刻
``sklearn.metrics.roc_curve`` 与 ``auc`` 的运算序列：

- 分数用 float32 的 uint32 位模式表示（正浮点单调），``np.unique`` 统计
  每个唯一分数的正/负像素数；
- 按分数**降序**累加 tps/fps，补 ``(0, 0)`` 起点；
- 复刻 ``roc_curve(drop_intermediate=True)`` 的保留掩码
  ``[True, |Δ²fps| or |Δ²tps|, True]``；
- 用同一个 ``sklearn.metrics.auc`` 计算梯形面积。

因此结果与课程 ``metrics.pixel_auroc`` 逐位相同，但内存只与“唯一分数个数”
相关，而不是像素总数。已用随机与大量并列分数的固定数据做逐位比对验证。
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import auc

__all__ = ["ScoreHistogram", "mergeable_pixel_auroc"]


def _merge_counts(
    uniq: np.ndarray,
    pos: np.ndarray,
    neg: np.ndarray,
    new_uniq: np.ndarray,
    new_pos: np.ndarray,
    new_neg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if uniq.size == 0:
        return new_uniq, new_pos, new_neg
    all_uniq = np.concatenate([uniq, new_uniq])
    all_pos = np.concatenate([pos, new_pos])
    all_neg = np.concatenate([neg, new_neg])
    order = np.argsort(all_uniq, kind="stable")
    all_uniq, all_pos, all_neg = all_uniq[order], all_pos[order], all_neg[order]
    first = np.empty(all_uniq.size, dtype=bool)
    first[0] = True
    np.not_equal(all_uniq[1:], all_uniq[:-1], out=first[1:])
    group = np.cumsum(first) - 1
    merged_uniq = all_uniq[first]
    merged_pos = np.bincount(group, weights=all_pos, minlength=merged_uniq.size)
    merged_neg = np.bincount(group, weights=all_neg, minlength=merged_uniq.size)
    return merged_uniq, merged_pos, merged_neg


class ScoreHistogram:
    """按唯一分数累加正/负像素计数的流式直方图。"""

    def __init__(self) -> None:
        self.uniq = np.empty(0, dtype=np.uint32)
        self.pos = np.empty(0, dtype=np.float64)
        self.neg = np.empty(0, dtype=np.float64)

    def add(self, scores: np.ndarray, labels: np.ndarray) -> None:
        scores = np.ascontiguousarray(scores, dtype=np.float32).ravel()
        labels = np.asarray(labels).ravel()
        if scores.size != labels.size:
            raise ValueError(f"scores 与 labels 长度不一致：{scores.size} != {labels.size}")
        if not np.isfinite(scores).all():
            raise ValueError("异常图含 NaN/Inf，拒绝计算")
        u = scores.view(np.uint32)
        new_uniq, inverse = np.unique(u, return_inverse=True)
        positive = labels != 0
        new_pos = np.bincount(inverse[positive], minlength=new_uniq.size).astype(np.float64)
        new_neg = np.bincount(inverse[~positive], minlength=new_uniq.size).astype(np.float64)
        self.uniq, self.pos, self.neg = _merge_counts(
            self.uniq, self.pos, self.neg, new_uniq, new_pos, new_neg
        )

    def finalise(self) -> float:
        total_pos = self.pos.sum()
        total_neg = self.neg.sum()
        if total_pos == 0 or total_neg == 0:
            raise ValueError("Pixel AUROC 需要同时包含正常与异常像素，缺少任一类时未定义")
        # 分数升序的 uniq -> 翻转为降序累计，模拟 roc_curve 的合并顺序。
        # 注意顺序：先累计（不含起点）-> drop_intermediate -> 最后补 (0, 0) 起点。
        pos_desc = self.pos[::-1]
        neg_desc = self.neg[::-1]
        tps = np.cumsum(pos_desc)
        fps = np.cumsum(neg_desc)
        # 与 roc_curve(drop_intermediate=True) 完全相同的保留掩码。
        if fps.shape[0] > 2:
            keep = np.where(
                np.r_[
                    True,
                    np.logical_or(np.diff(fps, 2), np.diff(tps, 2)),
                    True,
                ]
            )[0]
            fps = fps[keep]
            tps = tps[keep]
        tps = np.concatenate([[0.0], tps])
        fps = np.concatenate([[0.0], fps])
        fpr = fps / fps[-1]
        tpr = tps / tps[-1]
        return float(auc(fpr, tpr))


def mergeable_pixel_auroc(mask_map_pairs, *, chunk_pixels: int = 16 * 1024 * 1024) -> float:
    """逐块累加后计算 pixel AUROC；与课程 ``pixel_auroc`` 逐位一致。"""
    histogram = ScoreHistogram()
    for mask, anomaly_map in mask_map_pairs:
        flat_mask = np.asarray(mask) != 0
        flat_map = np.asarray(anomaly_map, dtype=np.float32)
        if flat_mask.shape != flat_map.shape:
            raise ValueError(f"异常图 {flat_map.shape} 与 mask {flat_mask.shape} 形状不一致")
        if not np.isfinite(flat_map).all():
            raise ValueError("异常图含 NaN/Inf，拒绝计算")
        a = flat_map.ravel()
        b = flat_mask.ravel()
        for start in range(0, a.size, chunk_pixels):
            histogram.add(a[start : start + chunk_pixels], b[start : start + chunk_pixels])
    return histogram.finalise()
