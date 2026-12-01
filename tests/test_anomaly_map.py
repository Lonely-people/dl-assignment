"""异常图单元测试：插值、融合、原尺寸恢复与评分。"""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from stfpm.anomaly_map import fuse_anomaly_maps, restore_and_score
from stfpm.losses import feature_distance


def _constant_features(value: float, shape=(1, 1, 1, 1)) -> dict[str, torch.Tensor]:
    t = {name: torch.zeros(shape) for name in ("layer1", "layer2", "layer3")}
    s = {name: torch.ones(shape) for name in ("layer1", "layer2", "layer3")}
    # 让差异图恒等于某个已知值，便于手算。
    s = {name: torch.zeros(shape) + value for name in s}
    return t, s


def test_product_fusion_of_constant_maps() -> None:
    # 构造差异图恒为 2 的层：每层 (t-s) 归一化后差平方和一半。
    t = {"layer1": torch.zeros(1, 2, 4, 4)}
    s = {"layer1": torch.tensor([1.0, 0.0]).view(1, 2, 1, 1).expand(1, 2, 4, 4)}
    # 归一化后 t 全为 0（eps），s 为 [1,0]：差异 = 0.5 * (0-1)^2 = 0.5。
    d1 = feature_distance(t["layer1"], s["layer1"])
    assert torch.allclose(d1, torch.full_like(d1, 0.5))

    fused = fuse_anomaly_maps(t, s, ["layer1"], input_hw=(4, 4))
    assert fused.shape == (1, 1, 4, 4)
    assert torch.allclose(fused, d1)


def test_product_of_three_layers_matches_manual_product() -> None:
    generator = torch.Generator().manual_seed(0)
    layers = ("layer1", "layer2", "layer3")
    t = {name: torch.randn(2, 4, 8, 8, generator=generator) for name in layers}
    s = {name: torch.randn(2, 4, 8, 8, generator=generator) for name in layers}
    fused = fuse_anomaly_maps(t, s, layers, input_hw=(8, 8))
    manual = torch.stack(
        [feature_distance(t[name], s[name]) for name in layers], dim=0
    ).prod(dim=0)
    assert torch.allclose(fused, manual)


def test_layer_order_does_not_change_product() -> None:
    generator = torch.Generator().manual_seed(1)
    layers = ("layer1", "layer2", "layer3")
    t = {name: torch.randn(1, 3, 4, 4, generator=generator) for name in layers}
    s = {name: torch.randn(1, 3, 4, 4, generator=generator) for name in layers}
    a = fuse_anomaly_maps(t, s, ["layer1", "layer2", "layer3"], input_hw=(4, 4))
    b = fuse_anomaly_maps(t, s, ["layer3", "layer1", "layer2"], input_hw=(4, 4))
    assert torch.allclose(a, b)


def test_mean_fusion_is_arithmetic_mean() -> None:
    generator = torch.Generator().manual_seed(2)
    layers = ("layer1", "layer2")
    t = {name: torch.randn(1, 2, 4, 4, generator=generator) for name in layers}
    s = {name: torch.randn(1, 2, 4, 4, generator=generator) for name in layers}
    fused = fuse_anomaly_maps(t, s, layers, input_hw=(4, 4), fusion="mean")
    manual = torch.stack([feature_distance(t[n], s[n]) for n in layers], 0).mean(0)
    assert torch.allclose(fused, manual)


def test_maps_are_interpolated_to_input_size() -> None:
    t = {"layer3": torch.zeros(1, 2, 20, 20)}
    s = {"layer3": torch.ones(1, 2, 20, 20)}
    fused = fuse_anomaly_maps(t, s, ["layer3"], input_hw=(320, 320))
    assert fused.shape == (1, 1, 320, 320)


def test_fusion_rejects_unknown_mode_and_missing_layers() -> None:
    t = {"layer1": torch.zeros(1, 2, 2, 2)}
    s = {"layer1": torch.ones(1, 2, 2, 2)}
    with pytest.raises(ValueError, match="product/mean"):
        fuse_anomaly_maps(t, s, ["layer1"], input_hw=(2, 2), fusion="max")
    with pytest.raises(KeyError, match="layer2"):
        fuse_anomaly_maps(t, s, ["layer2"], input_hw=(2, 2))


def test_restore_returns_float32_original_size_and_max_score() -> None:
    generator = torch.Generator().manual_seed(3)
    one_map = torch.rand(1, 1, 20, 20, generator=generator)
    array, score = restore_and_score(one_map, (1024, 768))
    assert array.shape == (1024, 768) and array.dtype == np.float32
    assert score == pytest.approx(float(array.max()))
    # 评分必须取原尺寸 max，而非插值前的 max。
    assert not np.isclose(score, float(one_map.max()))


def test_restore_uses_align_corners_false() -> None:
    one_map = torch.arange(16, dtype=torch.float32).view(1, 1, 4, 4)
    array, _ = restore_and_score(one_map, (8, 8))
    expected = F.interpolate(one_map, size=(8, 8), mode="bilinear", align_corners=False)[0, 0].numpy()
    np.testing.assert_allclose(array, expected)


def test_restore_is_not_min_max_normalised() -> None:
    one_map = torch.full((1, 1, 4, 4), 0.25)
    array, score = restore_and_score(one_map, (8, 8))
    assert score == pytest.approx(0.25)
    assert np.allclose(array, 0.25)


def test_restore_rejects_wrong_shape_and_non_finite() -> None:
    with pytest.raises(ValueError, match=r"\[1, 1, H, W\]"):
        restore_and_score(torch.zeros(1, 2, 4, 4), (8, 8))
    bad = torch.zeros(1, 1, 4, 4)
    bad[0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="NaN"):
        restore_and_score(bad, (8, 8))


def test_restore_does_not_mutate_input() -> None:
    one_map = torch.rand(1, 1, 4, 4, generator=torch.Generator().manual_seed(4))
    before = one_map.clone()
    restore_and_score(one_map, (16, 16))
    assert torch.equal(one_map, before)


def test_two_stage_resize_is_exactly_the_two_step_definition() -> None:
    # 记录当前实现的真实行为：先插值到 320x320、再插值到原尺寸。
    # 在 PyTorch 的 bilinear 实现下，20x20 -> 320x320 -> 64x64 与一步 20x20 -> 64x64
    # 数值相同（实测差 0.0），因此这里无法用数值差异来区分两种顺序；测试只固定
    # 两段式实现本身，防止被替换成先归一化、加和或加权平均等定义。
    generator = torch.Generator().manual_seed(5)
    t = {"layer3": torch.zeros(1, 1, 20, 20)}
    s = {"layer3": torch.randn(1, 1, 20, 20, generator=generator)}
    fused = fuse_anomaly_maps(t, s, ["layer3"], input_hw=(320, 320))
    array, _ = restore_and_score(fused, (64, 64))
    explicit = F.interpolate(fused, size=(64, 64), mode="bilinear", align_corners=False)[0, 0].numpy()
    np.testing.assert_allclose(array, explicit, atol=1e-7)
    # 评分不随展示用归一化改变：最大值即原始 float32 值。
    assert _ == pytest.approx(float(array.max()))
