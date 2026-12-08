"""图像空间局部异常合成（LAS，借鉴 GLASS，Chen et al., ECCV 2024 §3.3）。

GLASS 的 LAS 使用 Perlin 噪声生成局部 mask，再从外部纹理数据集（DTD）随机取纹理，
按透明度系数 ``beta`` 叠加到正常图上。课程项目不允许未经批准引入外部数据集，
因此这里做两点受控适配，并在 ``docs/SOURCES.md`` 记录：

1. mask 仍由**带限噪声**（低分辨率随机场双线性上采样后平滑）生成，再按目标面积分位数
   二值化；交集/并集规则与论文式 (3) 一致（``alpha = 0.5``）。
2. 纹理来源固定为**同一训练 batch 内的另一张正常训练图**（不使用任何测试图、缺陷图或
   外部数据）；``beta`` 同样取正态分布并截断，公式与论文式 (4) 一致
   （mask 内 = ``beta * 原图 + (1 - beta) * 纹理``）。

所有随机量都来自 torch 全局 RNG，训练器在每个 epoch 边界保存/恢复 RNG 状态，因此
同一 seed 下可复现。该模块只在训练时使用，推理路径不受影响。
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from stfpm.constants import IMAGENET_MEAN, IMAGENET_STD

__all__ = ["build_local_anomaly_batch", "otsu_foreground_mask"]

_EPS = 1e-8


def _imagenet_tensors(device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    mean = torch.tensor(IMAGENET_MEAN, device=device, dtype=dtype).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device, dtype=dtype).view(1, 3, 1, 1)
    return mean, std


def otsu_foreground_mask(images: torch.Tensor) -> torch.Tensor:
    """由归一化图像估计前景二值 mask ``[B, 1, H, W]``（逐图 256-bin Otsu）。

    前景面积比例落在 ``[5%, 95%]`` 之外时视为阈值退化（例如纯背景或纯前景），
    退回全图 mask，避免在低对比度纹理上错误地限制叠加区域。
    """
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError(f"images 必须是 [B, 3, H, W]，收到 {tuple(images.shape)}")
    mean, std = _imagenet_tensors(images.device, torch.float32)
    gray = ((images.float() * std + mean).clamp(0.0, 1.0)).mean(dim=1, keepdim=False)
    batch, height, width = gray.shape
    if height * width == 0:
        raise ValueError("图像尺寸不能为 0")

    bins = 256
    flat = gray.reshape(batch, -1)
    total = flat.shape[1]
    index = (flat * (bins - 1)).round().long().clamp_(0, bins - 1)
    hist = torch.zeros(batch, bins, device=flat.device, dtype=torch.float32)
    hist.scatter_add_(1, index, torch.ones_like(flat))
    prob = hist / float(total)
    centers = torch.arange(bins, device=flat.device, dtype=torch.float32).view(1, bins)
    omega = prob.cumsum(dim=1)
    mu = (prob * centers).cumsum(dim=1)
    mu_total = mu[:, -1:]
    denom = omega * (1.0 - omega)
    between = (mu_total * omega - mu).square() / denom.clamp_min(_EPS)
    between = torch.where(denom > _EPS, between, torch.zeros_like(between))
    threshold_bin = between.argmax(dim=1)  # [B]
    threshold = threshold_bin.float() / (bins - 1)
    mask = flat > threshold.view(batch, 1)
    fraction = mask.float().mean(dim=1, keepdim=True)
    degenerate = (fraction < 0.05) | (fraction > 0.95)
    mask = torch.where(degenerate, torch.ones_like(mask), mask)
    return mask.reshape(batch, 1, height, width)


def _band_limited_noise(
    batch: int,
    height: int,
    width: int,
    *,
    device: torch.device,
    coarse: int,
) -> torch.Tensor:
    """低分辨率随机场双线性上采样 + 均值平滑，返回逐图归一化到 [0,1] 的噪声 ``[B,1,H,W]``。"""
    grid = torch.randn(batch, 1, coarse, coarse, device=device, dtype=torch.float32)
    noise = F.interpolate(grid, size=(height, width), mode="bilinear", align_corners=False)
    kernel = max(3, (min(height, width) // 40) * 2 + 1)
    noise = F.avg_pool2d(noise, kernel_size=kernel, stride=1, padding=kernel // 2)
    flat = noise.flatten(1)
    low = flat.amin(dim=1).view(batch, 1, 1, 1)
    high = flat.amax(dim=1).view(batch, 1, 1, 1)
    return (noise - low) / (high - low).clamp_min(_EPS)


def _threshold_fraction(noise: torch.Tensor, fraction: torch.Tensor) -> torch.Tensor:
    """按逐样本目标面积比例取噪声的最大分位，返回 bool mask ``[B,1,H,W]``。"""
    batch, _, height, width = noise.shape
    total = height * width
    flat = noise.flatten(1)
    order = flat.argsort(dim=1, descending=True)
    rank = order.argsort(dim=1)
    keep = (fraction.view(batch, 1) * total).ceil().long().clamp_(1, total)
    return (rank < keep).reshape(batch, 1, height, width)


def _ensure_nonempty(mask: torch.Tensor, fallback: torch.Tensor) -> torch.Tensor:
    """逐样本保证 mask 至少有一个像素；为空时退回 ``fallback``。"""
    empty = mask.flatten(1).sum(dim=1) == 0
    if empty.any():
        mask = torch.where(empty.view(-1, 1, 1, 1), fallback, mask)
    return mask


def build_local_anomaly_batch(
    images: torch.Tensor,
    *,
    area_min: float,
    area_max: float,
    beta_mean: float,
    beta_std: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """从正常训练图生成 LAS 合成图与异常 mask。

    参数
    ----
    images:
        已按 ImageNet 均值/标准差归一化的正常图像 ``[B, 3, H, W]``。
    area_min / area_max:
        Perlin 型噪声 mask 的目标面积比例范围。
    beta_mean / beta_std:
        透明度系数 ``beta ~ N(beta_mean, beta_std^2)``，截断到 ``[0.1, 0.9]``。

    返回
    ----
    ``(x_las, mask)``：合成图 ``[B,3,H,W]`` 与 bool mask ``[B,1,H,W]``。
    """
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError(f"images 必须是 [B, 3, H, W]，收到 {tuple(images.shape)}")
    batch, _, height, width = images.shape
    if batch == 0:
        raise ValueError("batch 不能为空")
    if not 0.0 < area_min <= area_max < 1.0:
        raise ValueError(f"面积范围非法：{area_min!r} ~ {area_max!r}")
    if not 0.0 <= beta_mean <= 1.0 or beta_std <= 0:
        raise ValueError(f"beta 参数非法：mean={beta_mean!r}, std={beta_std!r}")

    device = images.device
    coarse = max(2, min(8, max(height, width) // 40))
    noise_a = _band_limited_noise(batch, height, width, device=device, coarse=coarse)
    noise_b = _band_limited_noise(batch, height, width, device=device, coarse=coarse)

    low = torch.full((batch,), float(area_min), device=device)
    high = torch.full((batch,), float(area_max), device=device)
    area_a = low + (high - low) * torch.rand(batch, device=device)
    area_b = low + (high - low) * torch.rand(batch, device=device)
    mask_a = _threshold_fraction(noise_a, area_a)
    mask_b = _threshold_fraction(noise_b, area_b)

    # 论文式 (3)：alpha = 0.5，p_m ~ U(0,1)；p<0.5 取交集，否则取并集。
    choose_union = torch.rand(batch, 1, 1, 1, device=device) >= 0.5
    combined = torch.where(choose_union, mask_a | mask_b, mask_a & mask_b)

    foreground = otsu_foreground_mask(images)
    combined = combined & foreground
    combined = _ensure_nonempty(combined, fallback=mask_a)

    mean, std = _imagenet_tensors(device, torch.float32)
    pixels = images.float() * std + mean
    if batch > 1:
        texture = pixels.roll(shifts=1, dims=0)
    else:  # 单样本 batch：退化为空间平移的同一图像纹理，仍保证 mask 内有变化
        texture = pixels.roll(shifts=max(1, width // 3), dims=-1)

    beta = (torch.randn(batch, device=device, dtype=torch.float32) * float(beta_std) + float(beta_mean))
    beta = beta.clamp(0.1, 0.9).view(batch, 1, 1, 1)
    mask_f = combined.to(torch.float32)
    blended = pixels * (1.0 - mask_f) + mask_f * (beta * pixels + (1.0 - beta) * texture)
    synthetic = (blended - mean) / std
    return synthetic, combined
