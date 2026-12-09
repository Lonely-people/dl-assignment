"""Residual TTA Stability Scoring：推理阶段的多视图异常评分融合。

本模块只改变推理端的评分方式，不修改网络结构、训练损失或 checkpoint：

1. 以原图 ``x_0`` 为基础构造若干测试时增强视图（亮度缩放，可选水平/垂直翻转）；
2. 每个视图经同一个 SimpleNet 得到原始 patch 级分数图，并把翻转视图的分数图翻转回原坐标系；
3. 沿视图维计算逐位置均值 ``mu`` 与总体标准差 ``sigma``，得到稳定性分数
   ``mu - penalty * sigma``；
4. 残差融合保留原始视图的异常证据：

   ``S_final = alpha * S_0 + (1 - alpha) * (mu - penalty * sigma)``。

``alpha = 1``、``penalty = 0`` 或视图数 ``K = 1`` 时，融合结果严格等于原始分数图；
TTA 关闭时不进入本模块，推理结果与原始 SimpleNet 完全一致。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping

import torch

from stfpm.constants import IMAGENET_MEAN, IMAGENET_STD

__all__ = [
    "DEFAULT_TTA_ALPHA",
    "DEFAULT_TTA_PENALTY",
    "TTASpec",
    "build_views",
    "predict_with_tta",
    "residual_tta_fuse",
]

DEFAULT_TTA_ALPHA = 0.5
DEFAULT_TTA_PENALTY = 0.5
DEFAULT_BRIGHTNESS_FACTORS = (0.95, 1.05)

_MEAN = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
_STD = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)

PredictFn = Callable[[torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class TTASpec:
    """一次 TTA 推理的有效参数（已校验）。"""

    alpha: float = DEFAULT_TTA_ALPHA
    penalty: float = DEFAULT_TTA_PENALTY
    brightness_factors: tuple[float, ...] = DEFAULT_BRIGHTNESS_FACTORS
    horizontal_flip: bool = False
    vertical_flip: bool = False

    def __post_init__(self) -> None:
        if not math.isfinite(self.alpha) or not 0.0 <= self.alpha <= 1.0:
            raise ValueError(f"alpha 必须在 [0,1] 内，收到 {self.alpha!r}")
        if not math.isfinite(self.penalty) or self.penalty < 0.0:
            raise ValueError(f"penalty 必须是非负有限数，收到 {self.penalty!r}")
        if not isinstance(self.brightness_factors, tuple):
            object.__setattr__(self, "brightness_factors", tuple(self.brightness_factors))
        for factor in self.brightness_factors:
            if not isinstance(factor, (int, float)) or isinstance(factor, bool):
                raise ValueError(f"brightness_factors 只能包含数字，收到 {factor!r}")
            if not math.isfinite(float(factor)) or float(factor) <= 0.0:
                raise ValueError(f"brightness_factors 必须为正的有限数，收到 {factor!r}")
        for name in ("horizontal_flip", "vertical_flip"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} 必须是布尔值，收到 {getattr(self, name)!r}")

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> "TTASpec":
        """由校验后的 ``eval.tta`` 配置构造；缺省字段使用模块默认值。"""
        if not isinstance(cfg, Mapping):
            raise ValueError(f"TTA 配置必须是映射，收到 {type(cfg).__name__}")
        return cls(
            alpha=float(cfg.get("alpha", DEFAULT_TTA_ALPHA)),
            penalty=float(cfg.get("penalty", DEFAULT_TTA_PENALTY)),
            brightness_factors=tuple(
                float(item)
                for item in cfg.get("brightness_factors", DEFAULT_BRIGHTNESS_FACTORS)
            ),
            horizontal_flip=bool(cfg.get("horizontal_flip", False)),
            vertical_flip=bool(cfg.get("vertical_flip", False)),
        )

    @property
    def n_views(self) -> int:
        """视图数 K：原图 + 亮度视图 + 翻转视图。"""
        return (
            1
            + len(self.brightness_factors)
            + int(self.horizontal_flip)
            + int(self.vertical_flip)
        )

    def as_config(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "alpha": self.alpha,
            "penalty": self.penalty,
            "brightness_factors": list(self.brightness_factors),
            "horizontal_flip": self.horizontal_flip,
            "vertical_flip": self.vertical_flip,
        }


def _brightness_view(images: torch.Tensor, factor: float) -> torch.Tensor:
    """在 RGB [0,1] 空间缩放亮度，再重新应用 ImageNet 归一化。

    输入必须是已归一化的张量。先反归一化并夹紧到 [0,1]，乘亮度系数后再次
    夹紧，避免产生训练分布外的越界像素值。
    """
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError(f"images 必须是 [B, 3, H, W]，收到 {tuple(images.shape)}")
    mean = _MEAN.to(device=images.device, dtype=torch.float32)
    std = _STD.to(device=images.device, dtype=torch.float32)
    rgb = (images.float() * std + mean).clamp(0.0, 1.0)
    rgb = (rgb * float(factor)).clamp(0.0, 1.0)
    return (rgb - mean) / std


def build_views(images: torch.Tensor, spec: TTASpec) -> list[tuple[torch.Tensor, bool, bool]]:
    """构造 TTA 视图，返回 ``(视图张量, 水平翻转, 垂直翻转)`` 列表。

    第 0 项恒为原图；随后依次为亮度视图、水平翻转视图、垂直翻转视图。
    翻转视图基于原图而非亮度视图，与工作计划中的 3 / 5 视图约定一致。
    """
    views: list[tuple[torch.Tensor, bool, bool]] = [(images, False, False)]
    for factor in spec.brightness_factors:
        views.append((_brightness_view(images, factor), False, False))
    if spec.horizontal_flip:
        views.append((torch.flip(images, dims=[-1]), True, False))
    if spec.vertical_flip:
        views.append((torch.flip(images, dims=[-2]), False, True))
    return views


def _inverse_view_map(score_map: torch.Tensor, horizontal: bool, vertical: bool) -> torch.Tensor:
    if horizontal:
        score_map = torch.flip(score_map, dims=[-1])
    if vertical:
        score_map = torch.flip(score_map, dims=[-2])
    return score_map


def residual_tta_fuse(maps: torch.Tensor, alpha: float, penalty: float) -> torch.Tensor:
    """对 ``[K, B, 1, H, W]`` 的逐视图分数图做稳定性融合。

    返回 ``[B, 1, H, W]``。``K = 1`` 时 sigma 恒为 0，结果等于原图分数；
    ``alpha = 1`` 时直接返回原图分数。
    """
    if maps.ndim != 5 or maps.shape[2] != 1:
        raise ValueError(f"maps 必须是 [K, B, 1, H, W]，收到 {tuple(maps.shape)}")
    if maps.shape[0] < 1:
        raise ValueError("maps 至少需要一个视图")
    if not math.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha 必须在 [0,1] 内，收到 {alpha!r}")
    if not math.isfinite(penalty) or penalty < 0.0:
        raise ValueError(f"penalty 必须是非负有限数，收到 {penalty!r}")
    if not torch.isfinite(maps).all():
        raise ValueError("maps 含 NaN/Inf，拒绝融合")
    base = maps[0]
    if maps.shape[0] == 1:
        return base.clone()
    mean = maps.mean(dim=0)
    # 总体标准差（ddof=0），与工作计划中的定义一致。
    std = maps.std(dim=0, unbiased=False)
    stability = mean - float(penalty) * std
    fused = float(alpha) * base + (1.0 - float(alpha)) * stability
    if not torch.isfinite(fused).all():
        raise ValueError("TTA 融合结果含 NaN/Inf")
    return fused


def predict_with_tta(
    predict_patch_scores: PredictFn,
    images: torch.Tensor,
    spec: TTASpec,
) -> torch.Tensor:
    """对同一 batch 执行 TTA 推理并返回融合后的 ``[B, 1, H, W]`` patch 分数。

    ``predict_patch_scores`` 必须是模型的原始推理函数（不含上采样、平滑、
    图像级池化或逐图归一化），例如 ``SimpleNet.predict_patch_scores``。
    """
    if not isinstance(spec, TTASpec):
        raise TypeError(f"spec 必须是 TTASpec，收到 {type(spec).__name__}")
    if images.ndim != 4:
        raise ValueError(f"images 必须是 [B, C, H, W]，收到 {tuple(images.shape)}")

    maps: list[torch.Tensor] = []
    expected_shape: torch.Size | None = None
    with torch.inference_mode():
        for view, horizontal, vertical in build_views(images, spec):
            score_map = predict_patch_scores(view)
            if score_map.ndim != 4 or score_map.shape[1] != 1:
                raise ValueError(
                    f"predict_patch_scores 必须返回 [B, 1, H, W]，收到 {tuple(score_map.shape)}"
                )
            if expected_shape is None:
                expected_shape = score_map.shape
            elif score_map.shape != expected_shape:
                raise ValueError(
                    f"不同视图的分数图形状不一致：{tuple(score_map.shape)} != {tuple(expected_shape)}"
                )
            maps.append(_inverse_view_map(score_map.float(), horizontal, vertical))
        stacked = torch.stack(maps, dim=0)
        return residual_tta_fuse(stacked, spec.alpha, spec.penalty)
