"""异常图单元测试：插值、融合、原尺寸恢复与评分。"""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from stfpm.anomaly_map import fuse_anomaly_maps, restore_and_score
from stfpm.losses import feature_distance


def test_product_fusion_of_constant_maps() -> None:
    # 单层：t 全零、s=[1,0] 归一化后差异恒为 0.5。
    t = {"layer1": torch.zeros(1, 2, 4, 4)}
    s = {"layer1": torch.tensor([1.0, 0.0]).view(1, 2, 1, 1).expand(1, 2, 4, 4)}
    d1 = feature_distance(t["layer1"], s["layer1"])
    assert torch.allclose(d1, torch.full_like(d1, 0.5))

    fused = fuse_anomaly_maps(t, s, ["layer1"], input_hw=(4, 4))
    assert fused.shape == (1, 1, 4, 4)
    assert torch.allclose(fused, d1)


def _orthogonal_pair(value: float) -> tuple[torch.Tensor, torch.Tensor]:
    """两个单位向量按角度取值，差异图恒为 ``value``（value = 1 - cosθ）。"""
    # t = [1, 0]，s = [cosθ, sinθ] => 半平方差 = 1 - cosθ。
    cos_theta = 1.0 - value
    sin_theta = float(np.sqrt(max(0.0, 1.0 - cos_theta**2)))
    t = torch.tensor([1.0, 0.0]).view(1, 2, 1, 1).expand(1, 2, 3, 3)
    s = torch.tensor([cos_theta, sin_theta]).view(1, 2, 1, 1).expand(1, 2, 3, 3)
    return t, s


def test_product_of_constant_maps_from_different_layers() -> None:
    layers = ("layer1", "layer2", "layer3")
    values = ("0.5", "0.25", "0.75")
    t, s = {}, {}
    for name, value in zip(layers, values):
        t[name], s[name] = _orthogonal_pair(float(value))
    fused = fuse_anomaly_maps(t, s, layers, input_hw=(3, 3))
    expected = float(values[0]) * float(values[1]) * float(values[2])
    assert torch.allclose(fused, torch.full_like(fused, expected), atol=1e-6)
    mean_fused = fuse_anomaly_maps(t, s, layers, input_hw=(3, 3), fusion="mean")
    expected_mean = sum(float(v) for v in values) / 3
    assert torch.allclose(mean_fused, torch.full_like(mean_fused, expected_mean), atol=1e-6)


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
    inf = torch.zeros(1, 1, 4, 4)
    inf[0, 0, 0, 0] = float("inf")
    with pytest.raises(ValueError, match="NaN"):
        restore_and_score(inf, (8, 8))
    with pytest.raises(ValueError, match="orig_hw"):
        restore_and_score(torch.zeros(1, 1, 4, 4), (0, 8))


def test_fusion_rejects_duplicate_layers_and_bad_hw() -> None:
    t = {"layer1": torch.zeros(1, 2, 2, 2)}
    s = {"layer1": torch.ones(1, 2, 2, 2)}
    with pytest.raises(ValueError, match="重复"):
        fuse_anomaly_maps(t, s, ["layer1", "layer1"], input_hw=(2, 2))
    with pytest.raises(ValueError, match="input_hw"):
        fuse_anomaly_maps(t, s, ["layer1"], input_hw=(2,))


def test_fusion_accepts_list_input_hw() -> None:
    # config.data["image_size"] 是 list；不能因 tuple/list 类型差异误报尺寸不符。
    t = {"layer3": torch.zeros(1, 2, 20, 20)}
    s = {"layer3": torch.ones(1, 2, 20, 20)}
    fused = fuse_anomaly_maps(t, s, ["layer3"], input_hw=[320, 320])
    assert fused.shape == (1, 1, 320, 320)


def test_restore_does_not_mutate_input() -> None:
    one_map = torch.rand(1, 1, 4, 4, generator=torch.Generator().manual_seed(4))
    before = one_map.clone()
    restore_and_score(one_map, (16, 16))
    assert torch.equal(one_map, before)


def test_two_stage_resize_differs_from_single_stage_on_real_sizes() -> None:
    # 真实场景（原图 > 320）下，先融合再恢复与“各层直接插到原尺寸再融合”不等价。
    # 用多通道、非零 t 的三层特征，避免常数图掩盖差异。
    generator = torch.Generator().manual_seed(5)
    layers = ("layer1", "layer2", "layer3")
    t = {name: torch.randn(1, 4, 20, 20, generator=generator) for name in layers}
    s = {name: torch.randn(1, 4, 20, 20, generator=generator) for name in layers}
    orig_hw = (900, 900)

    # 两段式：20x20 -> 320x320 融合 -> 900x900。
    fused = fuse_anomaly_maps(t, s, layers, input_hw=(320, 320))
    fused_array, _ = restore_and_score(fused, orig_hw)

    # 一步式（项目禁止）：每层直接插值到原尺寸后再乘积。
    direct = torch.stack(
        [
            F.interpolate(
                feature_distance(t[name], s[name]),
                size=orig_hw,
                mode="bilinear",
                align_corners=False,
            )
            for name in layers
        ],
        dim=0,
    ).prod(dim=0)

    max_diff = float(np.abs(fused_array - direct[0, 0].numpy()).max())
    assert max_diff > 1e-3, "两段式与一步式在真实原尺寸下应可区分"

    # 两段式结果必须严格等于参考的两步实现。
    reference = F.interpolate(
        fused, size=orig_hw, mode="bilinear", align_corners=False
    )[0, 0].numpy()
    np.testing.assert_allclose(fused_array, reference, atol=1e-7)


def test_two_stage_resize_reference_on_constant_map() -> None:
    # 常数图在两段式下结果不变，便于手算；仅作为实现路径的固定回归。
    one_map = torch.full((1, 1, 20, 20), 0.25)
    array, score = restore_and_score(one_map, (320, 320))
    assert np.allclose(array, 0.25)
    assert score == pytest.approx(0.25)


def test_first_stage_interpolation_uses_align_corners_false() -> None:
    # 第一阶段（各层 -> 模型输入尺寸）也必须 align_corners=False。
    # 用真实金字塔尺寸 80/40/20 -> 320 的多通道随机特征：True/False 差异显著。
    generator = torch.Generator().manual_seed(6)
    layers = ("layer1", "layer2", "layer3")
    shapes = {"layer1": 80, "layer2": 40, "layer3": 20}
    t = {name: torch.randn(1, 4, shapes[name], shapes[name], generator=generator) for name in layers}
    s = {name: torch.randn(1, 4, shapes[name], shapes[name], generator=generator) for name in layers}

    def manual(align_corners: bool) -> torch.Tensor:
        return torch.stack(
            [
                F.interpolate(
                    feature_distance(t[name], s[name]),
                    size=(320, 320),
                    mode="bilinear",
                    align_corners=align_corners,
                )
                for name in layers
            ],
            dim=0,
        ).prod(dim=0)

    reference_false = manual(False)
    reference_true = manual(True)
    assert float((reference_false - reference_true).abs().max()) > 1e-3

    fused = fuse_anomaly_maps(t, s, layers, input_hw=(320, 320))
    assert torch.allclose(fused, reference_false, atol=1e-7)
    assert not torch.allclose(fused, reference_true, atol=1e-7)
