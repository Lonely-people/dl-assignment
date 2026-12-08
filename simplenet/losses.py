"""SimpleNet 截断 L1 判别损失（Liu et al., CVPR 2023 Eq. 3-4）。

正常特征期望判别输出 >= th_plus（默认 +0.5），加噪伪异常特征期望 <= th_minus（默认 -0.5）。
在 FP32 下计算，保证 AMP 训练数值稳定且分项之和严格等于总损失。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def simplenet_loss(
    true_logits: torch.Tensor,
    fake_logits: torch.Tensor,
    *,
    th_plus: float = 0.5,
    th_minus: float = -0.5,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """返回 ``(总损失标量, {"true_loss": ..., "fake_loss": ...})``。"""
    if true_logits.shape != fake_logits.shape:
        raise ValueError(f"true_logits {tuple(true_logits.shape)} != fake_logits {tuple(fake_logits.shape)}")
    if true_logits.ndim != 2 or true_logits.shape[1] != 1 or true_logits.shape[0] == 0:
        raise ValueError(f"logits 形状必须为 [N, 1] (N>0)，收到 {tuple(true_logits.shape)}")
    if th_plus <= th_minus:
        raise ValueError(f"th_plus ({th_plus}) 必须大于 th_minus ({th_minus})")

    true_loss = F.relu(float(th_plus) - true_logits.float()).mean()
    fake_loss = F.relu(fake_logits.float() - float(th_minus)).mean()
    total = true_loss + fake_loss
    return total, {"true_loss": true_loss, "fake_loss": fake_loss}


def las_anomaly_loss(las_logits: torch.Tensor, *, th_minus: float = -0.5) -> torch.Tensor:
    """LAS 分支的截断 L1 损失（GLASS 式 7 的局部监督，只对 mask 内 patch 计算）。

    ``las_logits`` 已由调用方按异常 mask 筛选为 mask 内的 patch 输出 ``[M, 1]``；
    沿用 SimpleNet 同一截断形式，避免引入新的损失超参。
    """
    if las_logits.ndim != 2 or las_logits.shape[1] != 1 or las_logits.shape[0] == 0:
        raise ValueError(f"las_logits 形状必须为 [M, 1] (M>0)，收到 {tuple(las_logits.shape)}")
    return F.relu(las_logits.float() - float(th_minus)).mean()
