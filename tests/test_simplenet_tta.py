"""Residual TTA Stability Scoring 单元测试（纯张量，无需数据或预训练权重）。"""

from __future__ import annotations

import pytest
import torch

from simplenet.tta import (
    TTASpec,
    build_views,
    predict_with_tta,
    residual_tta_fuse,
)

GEN = torch.Generator().manual_seed(7)
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def _images() -> torch.Tensor:
    """已归一化且反归一化后位于 [0,1] 的 RGB 张量。"""
    rgb = torch.rand(2, 3, 8, 8, generator=GEN)
    return (rgb - MEAN) / STD


def _denorm(images: torch.Tensor) -> torch.Tensor:
    return images * STD + MEAN


def _mean_map(view: torch.Tensor) -> torch.Tensor:
    """fake predict：把 [B,3,H,W] 视图压成 [B,1,H,W] 分数图。"""
    return view.mean(dim=1, keepdim=True)


def test_spec_validation_and_view_count() -> None:
    assert TTASpec().n_views == 3
    assert TTASpec(horizontal_flip=True, vertical_flip=True).n_views == 5
    assert TTASpec(brightness_factors=()).n_views == 1

    for bad in (
        {"alpha": -0.1},
        {"alpha": 1.1},
        {"penalty": -0.5},
        {"penalty": float("nan")},
        {"brightness_factors": (0.0,)},
    ):
        with pytest.raises(ValueError):
            TTASpec(**bad)

    with pytest.raises(TypeError):
        predict_with_tta(_mean_map, _images(), {"alpha": 0.5})

    assert TTASpec.from_config({"alpha": 0.25, "penalty": 1.0}).alpha == pytest.approx(0.25)
    assert TTASpec.from_config({}).brightness_factors == (0.95, 1.05)


def test_brightness_views_stay_in_rgb_range_and_reapply_normalization() -> None:
    images = _images()
    views = build_views(images, TTASpec(brightness_factors=(0.95, 1.05)))
    assert len(views) == 3
    assert torch.equal(views[0][0], images)
    for view, factor in zip((views[1][0], views[2][0]), (0.95, 1.05)):
        rgb = _denorm(view)
        assert rgb.min().item() >= -1e-5 and rgb.max().item() <= 1.0 + 1e-5
        expected = (_denorm(images).clamp(0, 1) * factor).clamp(0, 1)
        assert torch.allclose(rgb, expected, atol=1e-5)


def test_flip_views_are_inverse_mapped_back() -> None:
    """翻转视图的分数图逆映射后应与原图一致（非对称内容才能暴露漏翻转）。"""
    images = _images()
    spec = TTASpec(alpha=0.0, penalty=1.0, brightness_factors=(), horizontal_flip=True)
    assert spec.n_views == 2

    views = build_views(images, spec)
    assert torch.equal(views[1][0], torch.flip(images, dims=[-1]))

    fused = predict_with_tta(_mean_map, images, spec)
    # 原图与逆映射后的翻转视图完全相同 -> sigma = 0 -> 融合等于原图分数
    assert torch.allclose(fused, _mean_map(images), atol=1e-6)


def test_residual_fusion_math_is_hand_computable() -> None:
    maps = torch.full((3, 1, 1, 1, 1), 0.0)
    maps[0] = 1.0
    maps[1] = 2.0
    maps[2] = 3.0
    # mu=2, sigma=sqrt(2/3)
    sigma = (2.0 / 3.0) ** 0.5
    out = residual_tta_fuse(maps, alpha=0.5, penalty=0.5)
    assert out.item() == pytest.approx(0.5 * 1.0 + 0.5 * (2.0 - 0.5 * sigma), rel=1e-6)

    # alpha=0 / penalty=0 -> 纯均值；alpha=0 / penalty=1 -> mu - sigma
    assert residual_tta_fuse(maps, alpha=0.0, penalty=0.0).item() == pytest.approx(2.0)
    assert residual_tta_fuse(maps, alpha=0.0, penalty=1.0).item() == pytest.approx(2.0 - sigma)


def test_alpha_one_and_k_one_reduce_to_original_map() -> None:
    images = _images()
    out_alpha_one = predict_with_tta(_mean_map, images, TTASpec(alpha=1.0, penalty=0.5))
    assert torch.equal(out_alpha_one, _mean_map(images))

    spec_k_one = TTASpec(alpha=0.3, penalty=2.0, brightness_factors=())
    assert spec_k_one.n_views == 1
    out_single = predict_with_tta(_mean_map, images, spec_k_one)
    assert torch.equal(out_single, _mean_map(images))


def test_stable_high_response_survives_unstable_peak_is_penalized() -> None:
    """稳定高响应保留、仅单视图出现的孤立峰值被惩罚。"""
    base = torch.zeros(1, 1, 4, 4)
    stable = base.clone()
    stable[0, 0, 0, 0] = 10.0          # 三视图都高
    unstable = base.clone()
    unstable[0, 0, 3, 3] = 10.0        # 只有某视图高（这里用第 0 视图）
    # 构造：[K=3] 视图：原图、稳定高、视图1；孤立峰值只出现在原图
    maps = torch.stack(
        [
            base.clone(),
            stable,
            stable,
        ],
        dim=0,
    )
    fused = residual_tta_fuse(maps, alpha=0.0, penalty=0.5)
    assert fused[0, 0, 0, 0] > 4.0

    maps_peak = torch.stack([unstable, base, base], dim=0)
    fused_peak = residual_tta_fuse(maps_peak, alpha=0.0, penalty=0.5)
    # 峰值 10 在 3 个视图中只出现一次：mu=10/3, sigma≈4.71 -> 融合 < 原始 10
    assert fused_peak[0, 0, 3, 3] < 10.0
    assert fused_peak[0, 0, 3, 3] < fused[0, 0, 0, 0]


def test_fuse_view_order_and_error_paths() -> None:
    maps = torch.randn(3, 2, 1, 4, 4, generator=GEN)
    first = residual_tta_fuse(maps, alpha=0.5, penalty=0.5)
    permuted = residual_tta_fuse(maps[[0, 2, 1]], alpha=0.5, penalty=0.5)
    # 均值/标准差与视图顺序无关，alpha 项固定使用第 0 视图
    assert torch.allclose(first - 0.5 * maps[0], permuted - 0.5 * maps[0], atol=1e-6)

    bad = maps.clone()
    bad[0, 0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="NaN"):
        residual_tta_fuse(bad, alpha=0.5, penalty=0.5)
    with pytest.raises(ValueError, match="alpha"):
        residual_tta_fuse(maps, alpha=2.0, penalty=0.5)
    with pytest.raises(ValueError, match=r"\[K, B, 1, H, W\]"):
        residual_tta_fuse(maps[0], alpha=0.5, penalty=0.5)


def test_predict_with_tta_checks_output_shape_and_returns_fp32() -> None:
    images = _images()

    def bad_predict(view: torch.Tensor) -> torch.Tensor:
        return view  # [B, 3, H, W] 不是 [B, 1, H, W]

    with pytest.raises(ValueError, match=r"\[B, 1, H, W\]"):
        predict_with_tta(bad_predict, images, TTASpec())

    def half_predict(view: torch.Tensor) -> torch.Tensor:
        return _mean_map(view).half()

    out = predict_with_tta(half_predict, images, TTASpec())
    assert out.dtype == torch.float32
    assert out.shape == (2, 1, 8, 8)


def test_all_three_transform_views_align_and_compose() -> None:
    """亮度 + 水平翻转 + 垂直翻转共 5 视图；非对称内容下逆映射必须逐像素对齐。"""
    # 非对称内容：用坐标渐变而不是随机噪声，翻转若漏做会立刻显形。
    ramp = torch.arange(8, dtype=torch.float32).view(1, 1, 1, 8)
    column = torch.arange(8, dtype=torch.float32).view(1, 1, 8, 1)
    rgb = (ramp + column).expand(1, 3, 8, 8).clone() / 14.0
    rgb = rgb.clamp(0.0, 1.0)
    images = (rgb - MEAN) / STD

    spec = TTASpec(
        alpha=0.0,
        penalty=0.0,
        brightness_factors=(0.95, 1.05),
        horizontal_flip=True,
        vertical_flip=True,
    )
    assert spec.n_views == 5
    views = build_views(images, spec)
    assert len(views) == 5
    assert torch.equal(views[0][0], images)
    assert torch.equal(views[3][0], torch.flip(images, dims=[-1]))
    assert torch.equal(views[4][0], torch.flip(images, dims=[-2]))
    # 翻转视图基于原图，而不是亮度视图
    assert torch.equal(views[4][0], torch.flip(views[0][0], dims=[-2]))

    # 融合结果必须等于"逐视图推理 -> 翻转逆映射 -> 视图维均值"的手算结果。
    def view_score(view: torch.Tensor) -> torch.Tensor:
        return view.mean(dim=1, keepdim=True)

    fused = predict_with_tta(view_score, images, spec)
    expected = []
    for view, horizontal, vertical in views:
        score = view_score(view)
        if horizontal:
            score = torch.flip(score, dims=[-1])
        if vertical:
            score = torch.flip(score, dims=[-2])
        expected.append(score)
    aligned = torch.stack(expected, dim=0)
    assert torch.allclose(fused, aligned.mean(dim=0), atol=1e-6)

    # 开启标准差惩罚时同样必须与手算结果一致（逐位置总体标准差）。
    spec_penalized = TTASpec(
        alpha=0.0,
        penalty=0.5,
        brightness_factors=(0.95, 1.05),
        horizontal_flip=True,
        vertical_flip=True,
    )
    fused_penalized = predict_with_tta(view_score, images, spec_penalized)
    hand = aligned.mean(dim=0) - 0.5 * aligned.std(dim=0, unbiased=False)
    assert torch.allclose(fused_penalized, hand, atol=1e-6)

    # 内容不对称：仅第 0 列亮。翻转视图中的亮列会移到最后一列，逆映射必须把它
    # 搬回第 0 列，否则逐位置均值会把响应摊到两列。
    dark = torch.zeros(1, 3, 8, 8)
    dark[:, :, :, 0] = 1.0
    dark_images = (dark - MEAN) / STD

    def intensity_score(view: torch.Tensor) -> torch.Tensor:
        return view.mean(dim=1, keepdim=True)

    hflip_only = TTASpec(
        alpha=0.0, penalty=0.0, brightness_factors=(), horizontal_flip=True
    )
    assert hflip_only.n_views == 2
    fused_edge = predict_with_tta(intensity_score, dark_images, hflip_only)
    original_edge = intensity_score(dark_images)
    # 逆映射正确：两视图对齐后均值等于原图分数；漏做逆映射时第 0 列只剩 0.5。
    assert torch.allclose(fused_edge, original_edge, atol=1e-6)
    assert fused_edge[0, 0, 4, 0].item() == pytest.approx(original_edge[0, 0, 4, 0].item())
