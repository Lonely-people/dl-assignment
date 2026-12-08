"""LAS 图像空间局部异常合成单元测试（GLASS 式 3/式 4 的课程适配）。"""

from __future__ import annotations

import torch

from simplenet.las import build_local_anomaly_batch, otsu_foreground_mask
from stfpm.constants import IMAGENET_MEAN, IMAGENET_STD


def _normalized_images(batch: int, hw: tuple[int, int], seed: int, value: float = 0.5) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    base = torch.rand(batch, 3, *hw, generator=gen) * 0.2 + value
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (base - mean) / std


def test_las_returns_correct_shapes_and_modified_region() -> None:
    images = _normalized_images(4, (64, 64), seed=1)
    synthetic, mask = build_local_anomaly_batch(
        images, area_min=0.02, area_max=0.15, beta_mean=0.5, beta_std=0.1
    )
    assert synthetic.shape == images.shape
    assert mask.shape == (4, 1, 64, 64)
    assert mask.dtype == torch.bool
    # 每个样本至少有一个 mask 像素
    assert (mask.flatten(1).sum(dim=1) > 0).all()
    # mask 外像素保持原样，mask 内被纹理叠加改变
    outside = (~mask).expand_as(images)
    assert torch.allclose(synthetic[outside], images[outside], atol=1e-5)
    changed = (synthetic - images).abs()[mask.expand_as(images)]
    assert changed.numel() > 0 and changed.mean().item() > 1e-4


def test_las_area_stays_within_requested_bounds_roughly() -> None:
    images = _normalized_images(8, (96, 96), seed=2)
    _, mask = build_local_anomaly_batch(
        images, area_min=0.05, area_max=0.10, beta_mean=0.5, beta_std=0.1
    )
    fractions = mask.float().flatten(1).mean(dim=1)
    # Otsu 前景约束可能进一步缩小面积，因此只校验不超过上界并大于 0
    assert (fractions <= 0.10 + 1e-3).all()
    assert (fractions > 0).all()


def test_las_is_reproducible_under_fixed_seed() -> None:
    images = _normalized_images(3, (48, 48), seed=3)
    torch.manual_seed(999)
    syn_a, mask_a = build_local_anomaly_batch(images, area_min=0.02, area_max=0.2, beta_mean=0.5, beta_std=0.1)
    torch.manual_seed(999)
    syn_b, mask_b = build_local_anomaly_batch(images, area_min=0.02, area_max=0.2, beta_mean=0.5, beta_std=0.1)
    assert torch.equal(mask_a, mask_b)
    assert torch.equal(syn_a, syn_b)


def test_las_single_image_batch_still_modifies_mask() -> None:
    images = _normalized_images(1, (40, 60), seed=4)
    synthetic, mask = build_local_anomaly_batch(images, area_min=0.05, area_max=0.3, beta_mean=0.5, beta_std=0.1)
    assert mask.any()
    inside = mask.expand_as(images)
    assert (synthetic - images).abs()[inside].mean().item() > 1e-4


def test_otsu_mask_is_binary_and_full_for_uniform_image() -> None:
    uniform = torch.zeros(2, 3, 32, 32)
    mask = otsu_foreground_mask(uniform)
    assert mask.dtype == torch.bool
    # 退化阈值（全前景/全背景）应退回全图 mask
    assert mask.all()

    grad = _normalized_images(1, (32, 32), seed=5, value=0.3)
    mask2 = otsu_foreground_mask(grad)
    assert mask2.dtype == torch.bool
    assert mask2.shape == (1, 1, 32, 32)


def test_las_rejects_invalid_parameters() -> None:
    images = _normalized_images(2, (32, 32), seed=6)
    import pytest

    with pytest.raises(ValueError):
        build_local_anomaly_batch(images, area_min=0.5, area_max=0.1, beta_mean=0.5, beta_std=0.1)
    with pytest.raises(ValueError):
        build_local_anomaly_batch(images, area_min=0.1, area_max=0.2, beta_mean=0.5, beta_std=0.0)
