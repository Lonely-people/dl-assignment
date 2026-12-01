"""STFPM 特征匹配损失（AGENTS.md §3.2）。

对每层特征沿通道维做 L2 归一化，取逐位置平方差的一半作为差异图；
再对 batch 与空间维取均值，三层等权求和。不使用全张量 MSE，因为那会
额外除以通道数、改变各层相对权重。
"""

from __future__ import annotations

from typing import Iterable, Mapping

import torch
import torch.nn.functional as F


def feature_distance(t: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """返回 ``[B, 1, H, W]`` 的逐位置差异 D_l。

    AMP 下强制在 FP32 计算归一化与差异，避免半精度下的不稳定。
    """
    if t.ndim != 4 or t.shape != s.shape:
        raise ValueError(f"特征必须是同形状 4 维张量，收到 {t.shape} 与 {s.shape}")
    t_norm = F.normalize(t.detach().float(), p=2, dim=1, eps=1e-12)
    s_norm = F.normalize(s.float(), p=2, dim=1, eps=1e-12)
    return 0.5 * (t_norm - s_norm).square().sum(dim=1, keepdim=True)


def stfpm_loss(
    t_features: Mapping[str, torch.Tensor],
    s_features: Mapping[str, torch.Tensor],
    layers: Iterable[str],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """返回 ``(总损失标量, {层名: 该层标量损失})``。

    分项与总损失使用同一 reduction（逐位置差异在 batch 与空间上取均值），
    因此逐层分项之和严格等于总损失。层权重固定为 1.0。
    """
    layer_names = tuple(layers)
    if not layer_names:
        raise ValueError("layers 不能为空")
    if len(set(layer_names)) != len(layer_names):
        raise ValueError(f"layers 存在重复层名：{list(layer_names)}")
    per_layer: dict[str, torch.Tensor] = {}
    for name in layer_names:
        if name not in t_features or name not in s_features:
            raise KeyError(f"特征中缺少层 {name!r}")
        per_layer[name] = feature_distance(t_features[name], s_features[name]).mean()
    total = torch.stack([per_layer[name] for name in layer_names]).sum()
    return total, per_layer
