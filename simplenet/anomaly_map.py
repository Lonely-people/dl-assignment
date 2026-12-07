"""SimpleNet 异常图生成与原图尺寸恢复。

两阶段插值约定与项目统一评测保持一致：
1. 将 patch 级异常分数图 ``[B, 1, H_ref, W_ref]`` 双线性插值到模型输入尺寸 ``input_hw``
   （``align_corners=False``）；如锁定配置启用了 ``gaussian_sigma > 0``，在此阶段施加固定二维高斯平滑；
2. 复用 ``restore_and_score`` 双线性插值到每张测试图原始尺寸 ``orig_hw``
   （``align_corners=False``），输出 ``float32`` 连续图与 ``max_after_restore``。
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from stfpm.anomaly_map import _check_hw, restore_and_score

__all__ = ["gaussian_blur_2d", "restore_and_score", "upsample_anomaly_map"]


def gaussian_blur_2d(tensor: torch.Tensor, sigma: float) -> torch.Tensor:
    """纯 PyTorch 可分离二维高斯平滑（reflect padding，确定性，无需额外依赖）。"""
    if tensor.ndim != 4 or tensor.shape[1] != 1:
        raise ValueError(f"gaussian_blur_2d 期望 [B, 1, H, W]，收到 {tuple(tensor.shape)}")
    if sigma < 0 or not math.isfinite(sigma):
        raise ValueError(f"sigma 必须是非负有限数，收到 {sigma!r}")
    if sigma == 0.0:
        return tensor.float()

    radius = max(1, int(math.ceil(3.0 * sigma)))
    coords = torch.arange(-radius, radius + 1, device=tensor.device, dtype=torch.float32)
    kernel_1d = torch.exp(-0.5 * (coords / float(sigma)).square())
    kernel_1d = kernel_1d / kernel_1d.sum()

    kernel_x = kernel_1d.view(1, 1, 1, -1)
    kernel_y = kernel_1d.view(1, 1, -1, 1)

    x = tensor.float()
    pad_h = min(radius, max(0, x.shape[-2] - 1))
    pad_w = min(radius, max(0, x.shape[-1] - 1))
    # 若特征图极小（小于 radius），对边界使用 replicate 避免 reflect padding 越界报错
    mode_w = "reflect" if pad_w == radius and x.shape[-1] > radius else "replicate"
    mode_h = "reflect" if pad_h == radius and x.shape[-2] > radius else "replicate"
    x = F.pad(x, (radius, radius, 0, 0), mode=mode_w)
    x = F.conv2d(x, kernel_x)
    x = F.pad(x, (0, 0, radius, radius), mode=mode_h)
    x = F.conv2d(x, kernel_y)
    return x


def upsample_anomaly_map(
    patch_scores: torch.Tensor,
    input_hw: tuple[int, int],
    *,
    gaussian_sigma: float = 0.0,
) -> torch.Tensor:
    """将 ``[B, 1, H_ref, W_ref]`` patch 分数双线性上采样到 ``input_hw``。"""
    if patch_scores.ndim != 4 or patch_scores.shape[1] != 1:
        raise ValueError(f"patch_scores 必须是 [B, 1, H, W]，收到 {tuple(patch_scores.shape)}")
    if not torch.isfinite(patch_scores).all():
        raise ValueError("patch_scores 含 NaN/Inf，拒绝上采样")
    target_hw = _check_hw(input_hw, "input_hw")
    upsampled = F.interpolate(
        patch_scores.float(),
        size=target_hw,
        mode="bilinear",
        align_corners=False,
    )
    if gaussian_sigma > 0.0:
        upsampled = gaussian_blur_2d(upsampled, float(gaussian_sigma))
    return upsampled
