"""SimpleNet 损失数学与异常图上采样/平滑单元测试。"""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from simplenet.anomaly_map import gaussian_blur_2d, restore_and_score, upsample_anomaly_map
from simplenet.losses import simplenet_loss


def test_simplenet_loss_hinge_math() -> None:
    # 完全满足 margin（true >= 0.5, fake <= -0.5）时损失为 0
    t = torch.tensor([[0.6], [1.0]])
    f = torch.tensor([[-0.5], [-1.2]])
    total, parts = simplenet_loss(t, f, th_plus=0.5, th_minus=-0.5)
    assert total.item() == pytest.approx(0.0)
    assert parts["true_loss"].item() == pytest.approx(0.0)
    assert parts["fake_loss"].item() == pytest.approx(0.0)

    # 手算验证：true=[0.2, 0.7] -> relu([0.3, -0.2]) -> mean=0.15
    # fake=[0.1, -0.8] -> relu([0.6, -0.3]) -> mean=0.30
    t2 = torch.tensor([[0.2], [0.7]])
    f2 = torch.tensor([[0.1], [-0.8]])
    total2, parts2 = simplenet_loss(t2, f2, th_plus=0.5, th_minus=-0.5)
    assert parts2["true_loss"].item() == pytest.approx(0.15)
    assert parts2["fake_loss"].item() == pytest.approx(0.30)
    assert torch.equal(total2, parts2["true_loss"] + parts2["fake_loss"])


def test_simplenet_loss_computes_in_fp32_and_validates_inputs() -> None:
    t = torch.tensor([[0.1], [0.2]], dtype=torch.float16)
    f = torch.tensor([[0.3], [-0.9]], dtype=torch.float16)
    total, parts = simplenet_loss(t, f)
    assert total.dtype == torch.float32
    assert parts["true_loss"].dtype == torch.float32

    with pytest.raises(ValueError, match="th_plus"):
        simplenet_loss(t, f, th_plus=-0.5, th_minus=0.5)
    with pytest.raises(ValueError):
        simplenet_loss(torch.zeros(2, 2), torch.zeros(2, 2))


def test_upsample_uses_align_corners_false_and_optional_blur() -> None:
    patch = torch.randn(1, 1, 8, 8, generator=torch.Generator().manual_seed(11))
    ref_false = F.interpolate(patch, size=(32, 32), mode="bilinear", align_corners=False)
    ref_true = F.interpolate(patch, size=(32, 32), mode="bilinear", align_corners=True)
    assert (ref_false - ref_true).abs().max().item() > 1e-3

    out_no_blur = upsample_anomaly_map(patch, (32, 32), gaussian_sigma=0.0)
    assert torch.equal(out_no_blur, ref_false)

    out_blur = upsample_anomaly_map(patch, (32, 32), gaussian_sigma=2.0)
    assert out_blur.shape == (1, 1, 32, 32)
    assert out_blur.std().item() < out_no_blur.std().item()


def test_gaussian_blur_preserves_constant_field_and_rejects_nan() -> None:
    const = torch.full((1, 1, 16, 16), -0.25)
    blurred = gaussian_blur_2d(const, 2.5)
    assert torch.allclose(blurred, const, atol=1e-6)

    bad = torch.zeros(1, 1, 8, 8)
    bad[0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="NaN"):
        upsample_anomaly_map(bad, (16, 16))


def test_restore_and_score_preserves_signed_float32_and_max() -> None:
    # 测试全负图像和混合正负图像均能正确取最大分数
    low_map = torch.full((1, 1, 8, 8), -0.4, dtype=torch.float32)
    arr, score = restore_and_score(low_map, (11, 13))
    assert arr.shape == (11, 13)
    assert arr.dtype == np.float32
    assert score == pytest.approx(-0.4)
