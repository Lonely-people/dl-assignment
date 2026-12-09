"""SimpleNet 截断 L1 判别损失（Liu et al., CVPR 2023 Eq. 3-4）。

正常特征期望判别输出 >= th_plus（默认 +0.5），加噪伪异常特征期望 <= th_minus（默认 -0.5）。
在 FP32 下计算，保证 AMP 训练数值稳定且分项之和严格等于总损失。

可选地启用在线困难正常样本挖掘（OHEM）：按逐特征截断损失选出 Top-K 困难正常特征，
其平均损失以 ``hard_mining_weight`` 融合进总损失：

.. math::
    \\mathcal{L} = (1-\\alpha)\\mathcal{L}_n
        + \\alpha\\mathcal{L}_{\\mathrm{hard}} + \\mathcal{L}_a,

其中 ``alpha = hard_mining_weight``、``K = max(1, ceil(ratio * N))``。
``alpha = 0``（默认）时与原始 SimpleNet 损失逐项相同。
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def simplenet_loss(
    true_logits: torch.Tensor,
    fake_logits: torch.Tensor,
    *,
    th_plus: float = 0.5,
    th_minus: float = -0.5,
    hard_mining_ratio: float = 0.0,
    hard_mining_weight: float = 0.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """返回 ``(总损失标量, {"true_loss", "hard_loss", "fake_loss"})``。

    ``true_loss`` 与 ``hard_loss`` 分别是已乘权重的正常样本项与困难样本项，
    三项之和严格等于总损失，便于训练日志逐项核对。
    ``hard_mining_weight == 0`` 时 ``hard_loss`` 恒为 0，总损失与原始实现一致。
    """
    if true_logits.shape != fake_logits.shape:
        raise ValueError(f"true_logits {tuple(true_logits.shape)} != fake_logits {tuple(fake_logits.shape)}")
    if true_logits.ndim != 2 or true_logits.shape[1] != 1 or true_logits.shape[0] == 0:
        raise ValueError(f"logits 形状必须为 [N, 1] (N>0)，收到 {tuple(true_logits.shape)}")
    if th_plus <= th_minus:
        raise ValueError(f"th_plus ({th_plus}) 必须大于 th_minus ({th_minus})")
    if not 0.0 <= float(hard_mining_weight) <= 1.0:
        raise ValueError(f"hard_mining_weight 必须在 [0, 1] 内，收到 {hard_mining_weight!r}")
    if not 0.0 <= float(hard_mining_ratio) <= 1.0:
        raise ValueError(f"hard_mining_ratio 必须在 [0, 1] 内，收到 {hard_mining_ratio!r}")
    if float(hard_mining_weight) > 0 and float(hard_mining_ratio) <= 0:
        raise ValueError("启用困难样本挖掘时 hard_mining_ratio 必须为正数")
    if float(hard_mining_weight) == 0 and float(hard_mining_ratio) != 0:
        raise ValueError("hard_mining_ratio 已设置但 hard_mining_weight 为 0，拒绝静默忽略")

    true_element = F.relu(float(th_plus) - true_logits.float())  # [N, 1]
    fake_element = F.relu(fake_logits.float() - float(th_minus))  # [N, 1]
    true_mean = true_element.mean()
    fake_loss = fake_element.mean()

    weight = float(hard_mining_weight)
    if weight > 0:
        n_features = true_element.shape[0]
        k = min(n_features, max(1, math.ceil(float(hard_mining_ratio) * n_features)))
        # Top-K 只决定参与均值的位置；被选中的项保留原始计算图，梯度正常回传。
        hard_mean = torch.topk(true_element.reshape(-1), k, largest=True).values.mean()
    else:
        hard_mean = true_mean.new_zeros(())

    weighted_true = (1.0 - weight) * true_mean
    weighted_hard = weight * hard_mean
    total = weighted_true + weighted_hard + fake_loss
    return total, {
        "true_loss": weighted_true,
        "hard_loss": weighted_hard,
        "fake_loss": fake_loss,
    }
