"""异常图生成与评分（AGENTS.md §3.3）。

固定两步：

1. 每层差异图双线性插值到模型输入尺寸，再逐像素相乘融合；
2. 融合图再双线性插值到每张原图尺寸，图像分数取恢复后最大值。

两段插值顺序是项目定义，不能改成直接原尺寸插值、先归一化或加权平均。
基线不做 Gaussian 平滑、阈值、形态学处理或逐图归一化。
"""

from __future__ import annotations

from typing import Iterable, Mapping

import numpy as np
import torch
import torch.nn.functional as F

from .losses import feature_distance


def _check_hw(hw: tuple[int, int], name: str) -> tuple[int, int]:
    if (
        not isinstance(hw, (tuple, list))
        or len(hw) != 2
        or not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in hw)
    ):
        raise ValueError(f"{name} 必须是 (H, W) 两个正整数，收到 {hw!r}")
    return int(hw[0]), int(hw[1])


def _check_same_input_hw(maps: list[torch.Tensor], input_hw: tuple[int, int]) -> None:
    for index, item in enumerate(maps):
        if item.shape[-2:] != input_hw:
            raise ValueError(
                f"第 {index} 层差异图空间尺寸 {tuple(item.shape[-2:])} != 输入尺寸 {input_hw}"
            )


def fuse_anomaly_maps(
    t_features: Mapping[str, torch.Tensor],
    s_features: Mapping[str, torch.Tensor],
    layers: Iterable[str],
    input_hw: tuple[int, int],
    *,
    fusion: str = "product",
) -> torch.Tensor:
    """返回模型输入尺寸上的融合异常图 ``[B, 1, H, W]``。

    ``fusion="product"`` 为论文式 (4)；``"mean"`` 仅用于预登记的零训练消融。
    """
    names = tuple(layers)
    if not names:
        raise ValueError("layers 不能为空")
    if len(set(names)) != len(names):
        raise ValueError(f"layers 存在重复层名：{list(names)}")
    # 规范化成 tuple：调用方可能传 list（如 config.data["image_size"]），
    # 而 torch.Size 与 list 比较恒为 False。
    input_hw = _check_hw(input_hw, "input_hw")
    if fusion not in ("product", "mean"):
        raise ValueError(f"fusion 只支持 product/mean，收到 {fusion!r}")
    maps = []
    for name in names:
        if name not in t_features or name not in s_features:
            raise KeyError(f"特征中缺少层 {name!r}")
        maps.append(
            F.interpolate(
                feature_distance(t_features[name], s_features[name]),
                size=input_hw,
                mode="bilinear",
                align_corners=False,
            )
        )
    _check_same_input_hw(maps, input_hw)
    stacked = torch.stack(maps, dim=0)
    if fusion == "product":
        return stacked.prod(dim=0)
    return stacked.mean(dim=0)


def restore_and_score(
    one_map: torch.Tensor,
    orig_hw: tuple[int, int],
) -> tuple[np.ndarray, float]:
    """把单张融合图恢复到原尺寸，返回 ``(float32 (H,W) 数组, max 分数)``。"""
    if one_map.ndim != 4 or one_map.shape[:2] != (1, 1):
        raise ValueError(f"one_map 必须是 [1, 1, H, W]，收到 {tuple(one_map.shape)}")
    orig_hw = _check_hw(orig_hw, "orig_hw")
    if not torch.isfinite(one_map).all():
        raise ValueError("异常图包含 NaN/Inf，拒绝评分")
    restored = F.interpolate(
        one_map.float(),
        size=orig_hw,
        mode="bilinear",
        align_corners=False,
    )[0, 0]
    if not torch.isfinite(restored).all():
        raise ValueError("恢复后的异常图包含 NaN/Inf，拒绝评分")
    array = restored.cpu().numpy().astype(np.float32, copy=True)
    return array, float(array.max())
