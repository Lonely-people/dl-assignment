"""SimpleNet 截断 L1 判别损失（Liu et al., CVPR 2023 Eq. 3-4）。

正常特征期望判别输出 >= th_plus（默认 +0.5），伪异常特征期望 <= th_minus（默认 -0.5）。
可选启用跨尺度错配伪异常损失（CSM-SimpleNet）：
L = L_normal + (1 - lambda) * L_noise + lambda * L_cross。
在 FP32 下计算，保证 AMP 训练数值稳定且分项关系严格成立。
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def simplenet_loss(
    true_logits: torch.Tensor,
    fake_logits: torch.Tensor,
    *,
    cross_logits: torch.Tensor | None = None,
    csm_lambda: float = 0.0,
    th_plus: float = 0.5,
    th_minus: float = -0.5,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """返回 ``(总损失标量, 分项损失字典)``。"""
    if true_logits.shape != fake_logits.shape:
        raise ValueError(f"true_logits {tuple(true_logits.shape)} != fake_logits {tuple(fake_logits.shape)}")
    if true_logits.ndim != 2 or true_logits.shape[1] != 1 or true_logits.shape[0] == 0:
        raise ValueError(f"logits 形状必须为 [N, 1] (N>0)，收到 {tuple(true_logits.shape)}")
    if th_plus <= th_minus:
        raise ValueError(f"th_plus ({th_plus}) 必须大于 th_minus ({th_minus})")
    if not math.isfinite(csm_lambda) or not 0.0 <= float(csm_lambda) <= 1.0:
        raise ValueError(f"csm_lambda 必须是 [0, 1] 内的有限数，收到 {csm_lambda!r}")

    lam = float(csm_lambda)
    true_loss = F.relu(float(th_plus) - true_logits.float()).mean()
    fake_loss = F.relu(fake_logits.float() - float(th_minus)).mean()
    if cross_logits is None:
        if lam != 0.0:
            raise ValueError("csm_lambda > 0 时必须提供 cross_logits")
        total = true_loss + fake_loss
        return total, {"true_loss": true_loss, "fake_loss": fake_loss}

    if cross_logits.shape != true_logits.shape:
        raise ValueError(
            f"cross_logits {tuple(cross_logits.shape)} != true_logits {tuple(true_logits.shape)}"
        )
    cross_loss = F.relu(cross_logits.float() - float(th_minus)).mean()
    total = true_loss + (1.0 - lam) * fake_loss + lam * cross_loss
    return total, {
        "true_loss": true_loss,
        "fake_loss": fake_loss,
        "cross_loss": cross_loss,
    }
