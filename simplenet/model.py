"""SimpleNet 网络结构：冻结预训练骨干、局部邻域聚合、Adapter 与 Discriminator。

结构依据 Liu et al., CVPR 2023 (SimpleNet)：
1. 冻结 ImageNet 预训练骨干（默认 ``wide_resnet50_2``），提取多层局部特征并保持 ``eval()``；
2. 对每层做 ``patch_size × patch_size`` 邻域平均池化，双线性插值对齐到最浅层空间尺寸并拼接；
3. 仅训练轻量的 ``FeatureAdapter``（线性特征投影）和 ``Discriminator``（2 层 MLP）；
4. 训练时在 Adapter 输出空间加高斯噪声 :math:`\\epsilon \\sim \\mathcal{N}(0, \\sigma^2 I)` 生成伪异常特征；
5. 推理时不加噪声，输出逐 patch 连续异常分数 ``-discriminator(adapter(features))``（越大越异常）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision.models import (
    ResNet18_Weights,
    ResNet50_Weights,
    Wide_ResNet50_2_Weights,
)

from stfpm.constants import LAYERS

RANDOM_BACKBONE_SOURCE = "random/unit-test-only"
FEATURE_MODES: tuple[str, ...] = (
    "avg_pool",
    "local_residual_concat",
    "local_residual_abs_concat",
    "local_residual_add",
)


@dataclass(frozen=True)
class BackboneSpec:
    builder: Callable[..., nn.Module]
    weights: Any
    weight_id: str
    channels: Mapping[str, int]


BACKBONE_SPECS: dict[str, BackboneSpec] = {
    "wide_resnet50_2": BackboneSpec(
        builder=torchvision.models.wide_resnet50_2,
        weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1,
        weight_id="torchvision/wide_resnet50_2/Wide_ResNet50_2_Weights.IMAGENET1K_V1",
        channels={"layer1": 256, "layer2": 512, "layer3": 1024},
    ),
    "resnet50": BackboneSpec(
        builder=torchvision.models.resnet50,
        weights=ResNet50_Weights.IMAGENET1K_V1,
        weight_id="torchvision/resnet50/ResNet50_Weights.IMAGENET1K_V1",
        channels={"layer1": 256, "layer2": 512, "layer3": 1024},
    ),
    "resnet18": BackboneSpec(
        builder=torchvision.models.resnet18,
        weights=ResNet18_Weights.IMAGENET1K_V1,
        weight_id="torchvision/resnet18/ResNet18_Weights.IMAGENET1K_V1",
        channels={"layer1": 64, "layer2": 128, "layer3": 256},
    ),
}


def _check_backbone_and_layers(backbone: str, layers: Iterable[str]) -> tuple[BackboneSpec, tuple[str, ...]]:
    if backbone not in BACKBONE_SPECS:
        raise ValueError(f"不支持的骨干网络 {backbone!r}；可选 {sorted(BACKBONE_SPECS)}")
    layer_tuple = tuple(layers)
    if not layer_tuple:
        raise ValueError("layers 不能为空")
    if len(set(layer_tuple)) != len(layer_tuple):
        raise ValueError(f"layers 存在重复层名：{list(layer_tuple)}")
    unknown = set(layer_tuple) - set(LAYERS)
    if unknown:
        raise ValueError(f"未知层名 {sorted(unknown)}；可选 {list(LAYERS)}")
    return BACKBONE_SPECS[backbone], layer_tuple


class ResNetTrunk(nn.Module):
    """截断的 ResNet / WideResNet 骨干，仅保留至 layer3。"""

    def __init__(self, backbone_name: str = "wide_resnet50_2") -> None:
        super().__init__()
        if backbone_name not in BACKBONE_SPECS:
            raise ValueError(f"不支持的骨干网络 {backbone_name!r}")
        spec = BACKBONE_SPECS[backbone_name]
        model = spec.builder(weights=None)
        self.backbone_name = backbone_name
        self.conv1 = model.conv1
        self.bn1 = model.bn1
        self.relu = model.relu
        self.maxpool = model.maxpool
        self.layer1 = model.layer1
        self.layer2 = model.layer2
        self.layer3 = model.layer3

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        features: dict[str, torch.Tensor] = {}
        x = self.layer1(x)
        features["layer1"] = x
        x = self.layer2(x)
        features["layer2"] = x
        x = self.layer3(x)
        features["layer3"] = x
        return features


class BackboneExtractor(nn.Module):
    """永久冻结的预训练特征提取器，始终保持 eval() 并记录权重来源。"""

    def __init__(self, trunk: ResNetTrunk, *, source: str) -> None:
        super().__init__()
        self.trunk = trunk
        self.backbone_name = trunk.backbone_name
        self.source = source
        self.requires_grad_(False)
        self.eval()

    @classmethod
    def pretrained(cls, backbone_name: str = "wide_resnet50_2") -> "BackboneExtractor":
        if backbone_name not in BACKBONE_SPECS:
            raise ValueError(f"不支持的骨干网络 {backbone_name!r}")
        spec = BACKBONE_SPECS[backbone_name]
        trunk = ResNetTrunk(backbone_name)
        state = spec.weights.get_state_dict(progress=False, check_hash=True, weights_only=True)
        required = {key for key in trunk.state_dict() if not key.endswith(".num_batches_tracked")}
        missing = sorted(required - set(state))
        if missing:
            raise RuntimeError(f"ImageNet 权重缺少 trunk 参数：{missing}")
        selected = {key: state[key] for key in required}
        trunk.load_state_dict(selected, strict=True)
        return cls(trunk, source=spec.weight_id)

    @classmethod
    def random_for_test(cls, backbone_name: str = "wide_resnet50_2") -> "BackboneExtractor":
        """仅供单元测试使用的随机权重骨干；禁止用于正式训练或评测。"""
        return cls(ResNetTrunk(backbone_name), source=RANDOM_BACKBONE_SOURCE)

    def train(self, mode: bool = True) -> "BackboneExtractor":
        super().train(False)
        return self

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        if any(module.training for module in self.modules()):
            raise RuntimeError("BackboneExtractor 必须处于 eval()，拒绝带 BN 统计量更新的前向")
        with torch.no_grad():
            return self.trunk(x)


def local_residual_features(
    features: torch.Tensor,
    *,
    patch_size: int = 3,
    mode: str = "local_residual_concat",
    alpha: float = 2.0,
) -> torch.Tensor:
    """计算局部上下文与局部残差特征，消除边缘零填充对残差的伪影。

    - ``local_residual_concat``: ``Concat(C, F - C)``，通道翻倍；
    - ``local_residual_abs_concat``: ``Concat(C, |F - C|)``，通道翻倍；
    - ``local_residual_add``: ``C + alpha * (F - C)``，保持原通道数（``alpha=1`` 时退化为原特征）。
    """
    if features.ndim != 4:
        raise ValueError(f"local_residual_features 期望 [B, C, H, W]，收到 {tuple(features.shape)}")
    if patch_size < 3 or patch_size % 2 == 0:
        raise ValueError(f"局部残差特征需要 >= 3 的正奇数 patch_size，收到 {patch_size!r}")
    if mode not in ("local_residual_concat", "local_residual_abs_concat", "local_residual_add"):
        raise ValueError(f"不支持的局部残差模式 {mode!r}")
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError(f"residual_alpha 必须是正有限数，收到 {alpha!r}")

    pad = patch_size // 2
    context = F.avg_pool2d(
        features,
        kernel_size=patch_size,
        stride=1,
        padding=pad,
        count_include_pad=False,
    )
    residual = features - context
    if mode == "local_residual_abs_concat":
        residual = residual.abs()
        return torch.cat([context, residual], dim=1)
    if mode == "local_residual_concat":
        return torch.cat([context, residual], dim=1)
    return context + float(alpha) * residual


class PatchAggregator(nn.Module):
    """局部邻域聚合（均值池化或局部上下文残差）+ 多尺度双线性对齐拼接（无参数）。"""

    def __init__(
        self,
        layers: Iterable[str],
        patch_size: int = 3,
        *,
        feature_mode: str = "avg_pool",
        residual_alpha: float = 2.0,
        count_include_pad: bool | None = None,
    ) -> None:
        super().__init__()
        layer_tuple = tuple(layers)
        if not layer_tuple:
            raise ValueError("layers 不能为空")
        if patch_size <= 0 or patch_size % 2 == 0:
            raise ValueError(f"patch_size 必须是正奇数，收到 {patch_size!r}")
        if feature_mode not in FEATURE_MODES:
            raise ValueError(f"不支持的 feature_mode {feature_mode!r}；可选 {list(FEATURE_MODES)}")
        if feature_mode != "avg_pool" and patch_size < 3:
            raise ValueError(f"feature_mode={feature_mode!r} 需要 patch_size >= 3，收到 {patch_size!r}")
        if not math.isfinite(residual_alpha) or residual_alpha <= 0:
            raise ValueError(f"residual_alpha 必须是正有限数，收到 {residual_alpha!r}")
        if count_include_pad is None:
            resolved_count_include_pad = feature_mode == "avg_pool"
        else:
            if not isinstance(count_include_pad, bool):
                raise ValueError(f"count_include_pad 必须是布尔值，收到 {count_include_pad!r}")
            if feature_mode != "avg_pool" and count_include_pad:
                raise ValueError(f"feature_mode={feature_mode!r} 要求 count_include_pad=False")
            resolved_count_include_pad = count_include_pad
        self.layers = layer_tuple
        self.patch_size = int(patch_size)
        self.feature_mode = feature_mode
        self.residual_alpha = float(residual_alpha)
        self.count_include_pad = resolved_count_include_pad
        self.channel_multiplier = (
            2 if feature_mode in ("local_residual_concat", "local_residual_abs_concat") else 1
        )

    def forward(self, features: Mapping[str, torch.Tensor]) -> torch.Tensor:
        pooled: list[torch.Tensor] = []
        pad = self.patch_size // 2
        for name in self.layers:
            if name not in features:
                raise KeyError(f"特征中缺少层 {name!r}")
            feat = features[name]
            if self.feature_mode == "avg_pool":
                if self.patch_size > 1:
                    feat = F.avg_pool2d(
                        feat,
                        kernel_size=self.patch_size,
                        stride=1,
                        padding=pad,
                        count_include_pad=self.count_include_pad,
                    )
            else:
                feat = local_residual_features(
                    feat,
                    patch_size=self.patch_size,
                    mode=self.feature_mode,
                    alpha=self.residual_alpha,
                )
            pooled.append(feat)
        # 对齐到所选层中最高空间分辨率（即最浅层尺寸）
        ref_h = max(item.shape[-2] for item in pooled)
        ref_w = max(item.shape[-1] for item in pooled)
        aligned = [
            item
            if item.shape[-2:] == (ref_h, ref_w)
            else F.interpolate(item, size=(ref_h, ref_w), mode="bilinear", align_corners=False)
            for item in pooled
        ]
        return torch.cat(aligned, dim=1)


class FeatureAdapter(nn.Module):
    """轻量线性适配器 G_phi：将局部聚合特征投影到判别空间。"""

    def __init__(self, in_dim: int, out_dim: int, *, bias: bool = False) -> None:
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim, bias=bias)
        nn.init.xavier_normal_(self.proj.weight)
        if self.proj.bias is not None:
            nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class Discriminator(nn.Module):
    """轻量 2 层 MLP 判别器 D_psi：区分正常特征与高斯噪声伪异常特征。"""

    def __init__(self, in_dim: int, hidden_dim: int = 1024, *, norm_type: str = "batchnorm") -> None:
        super().__init__()
        if norm_type not in ("batchnorm", "layernorm"):
            raise ValueError(f"不支持的判别器归一化类型 {norm_type!r}；可选 ['batchnorm', 'layernorm']")
        self.norm_type = norm_type
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        if norm_type == "batchnorm":
            # 保留属性名 bn，确保与既有 BatchNorm1d checkpoint 完全兼容。
            self.bn: nn.Module = nn.BatchNorm1d(hidden_dim)
        else:
            self.norm: nn.Module = nn.LayerNorm(hidden_dim)
        self.act = nn.LeakyReLU(0.2, inplace=True)
        self.fc2 = nn.Linear(hidden_dim, 1, bias=False)
        nn.init.xavier_normal_(self.fc1.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.xavier_normal_(self.fc2.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm_layer = self.bn if self.norm_type == "batchnorm" else self.norm
        x = self.act(norm_layer(self.fc1(x)))
        return self.fc2(x)


class SimpleNet(nn.Module):
    """SimpleNet 完整模型：冻结预训练骨干 + 可训练 Adapter 与 Discriminator。"""

    def __init__(
        self,
        backbone: BackboneExtractor,
        *,
        layers: Iterable[str] = ("layer2", "layer3"),
        patch_size: int = 3,
        feature_mode: str = "avg_pool",
        residual_alpha: float = 2.0,
        count_include_pad: bool | None = None,
        adapter_dim: int | None = None,
        adapter_bias: bool = False,
        discriminator_hidden_dim: int = 1024,
        discriminator_norm: str = "batchnorm",
        noise_std: float = 0.015,
        mix_noise: int = 1,
    ) -> None:
        super().__init__()
        spec, layer_tuple = _check_backbone_and_layers(backbone.backbone_name, layers)
        if noise_std <= 0:
            raise ValueError(f"noise_std 必须为正数，收到 {noise_std!r}")
        if mix_noise <= 0:
            raise ValueError(f"mix_noise 必须是正整数，收到 {mix_noise!r}")

        self.backbone = backbone
        self.aggregator = PatchAggregator(
            layer_tuple,
            patch_size=patch_size,
            feature_mode=feature_mode,
            residual_alpha=residual_alpha,
            count_include_pad=count_include_pad,
        )
        raw_dim = sum(spec.channels[name] for name in layer_tuple)
        in_dim = raw_dim * self.aggregator.channel_multiplier
        out_dim = in_dim if adapter_dim is None else int(adapter_dim)

        self.adapter = FeatureAdapter(in_dim, out_dim, bias=adapter_bias)
        self.discriminator = Discriminator(
            out_dim, hidden_dim=discriminator_hidden_dim, norm_type=discriminator_norm
        )
        self.layers = layer_tuple
        self.raw_dim = raw_dim
        self.in_dim = in_dim
        self.adapter_dim = out_dim
        self.feature_mode = self.aggregator.feature_mode
        self.residual_alpha = self.aggregator.residual_alpha
        self.count_include_pad = self.aggregator.count_include_pad
        self.discriminator_norm = self.discriminator.norm_type
        self.noise_std = float(noise_std)
        self.mix_noise = int(mix_noise)

        # 构造后再次确保骨干处于 eval 且不参与梯度。
        self.backbone.requires_grad_(False)
        self.backbone.eval()

    def train(self, mode: bool = True) -> "SimpleNet":
        super().train(mode)
        # 无论父模块切到 train 还是 eval，骨干永远冻结在 eval()。
        self.backbone.eval()
        return self

    def extract_features(self, images: torch.Tensor) -> torch.Tensor:
        """提取冻结骨干的局部邻域聚合特征 ``[B, D_in, H_ref, W_ref]``。"""
        with torch.no_grad():
            raw = self.backbone(images)
            return self.aggregator(raw)

    def _sample_noise(self, features: torch.Tensor) -> torch.Tensor:
        if self.mix_noise == 1:
            return torch.randn_like(features) * self.noise_std
        # 多尺度噪声混合：为每个 patch 随机选择不同标准差倍数的各向同性高斯噪声
        scales = torch.tensor(
            [self.noise_std * (1.1**k) for k in range(self.mix_noise)],
            device=features.device,
            dtype=features.dtype,
        )
        indices = torch.randint(0, self.mix_noise, (features.shape[0],), device=features.device)
        chosen = scales[indices].unsqueeze(1)
        return torch.randn_like(features) * chosen

    def forward_train(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """训练前向：返回 ``(true_logits, fake_logits)``，形状均为 ``[N, 1]``。"""
        if any(module.training for module in self.backbone.modules()):
            raise RuntimeError("BackboneExtractor 在训练前向中意外处于 train 模式")
        aggregated = self.extract_features(images)
        batch, channels, height, width = aggregated.shape
        flat = aggregated.permute(0, 2, 3, 1).reshape(batch * height * width, channels)
        true_feats = self.adapter(flat)
        fake_feats = true_feats + self._sample_noise(true_feats)
        combined = torch.cat([true_feats, fake_feats], dim=0)
        logits = self.discriminator(combined)
        true_logits, fake_logits = logits.chunk(2, dim=0)
        return true_logits, fake_logits

    @torch.inference_mode()
    def predict_patch_scores(self, images: torch.Tensor) -> torch.Tensor:
        """推理前向：不加噪声，返回 ``[B, 1, H_ref, W_ref]`` 连续异常分数（越大越异常）。"""
        self.eval()
        aggregated = self.extract_features(images)
        batch, channels, height, width = aggregated.shape
        flat = aggregated.permute(0, 2, 3, 1).reshape(batch * height * width, channels)
        adapted = self.adapter(flat)
        logits = self.discriminator(adapted)
        # 训练目标为正常特征输出 >= +0.5、异常特征 <= -0.5，因此取 -logits 作为异常度
        scores = -logits.float().reshape(batch, height, width, 1).permute(0, 3, 1, 2).contiguous()
        return scores


def count_trainable_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def build_simplenet(
    *,
    backbone_name: str = "wide_resnet50_2",
    layers: Iterable[str] = ("layer2", "layer3"),
    patch_size: int = 3,
    feature_mode: str = "avg_pool",
    residual_alpha: float = 2.0,
    count_include_pad: bool | None = None,
    adapter_dim: int | None = None,
    adapter_bias: bool = False,
    discriminator_hidden_dim: int = 1024,
    discriminator_norm: str = "batchnorm",
    noise_std: float = 0.015,
    mix_noise: int = 1,
    backbone: BackboneExtractor | None = None,
) -> SimpleNet:
    extractor = backbone if backbone is not None else BackboneExtractor.pretrained(backbone_name)
    return SimpleNet(
        extractor,
        layers=layers,
        patch_size=patch_size,
        feature_mode=feature_mode,
        residual_alpha=residual_alpha,
        count_include_pad=count_include_pad,
        adapter_dim=adapter_dim,
        adapter_bias=adapter_bias,
        discriminator_hidden_dim=discriminator_hidden_dim,
        discriminator_norm=discriminator_norm,
        noise_std=noise_std,
        mix_noise=mix_noise,
    )


def backbone_from_checkpoint(checkpoint: dict) -> BackboneExtractor:
    """按 checkpoint 记录的骨干名称与来源重建冻结特征提取器。"""
    meta = checkpoint.get("backbone", {})
    name = meta.get("name")
    source = meta.get("source")
    if name not in BACKBONE_SPECS:
        raise ValueError(f"无法识别的骨干网络：{name!r}")
    if source == RANDOM_BACKBONE_SOURCE:
        return BackboneExtractor.random_for_test(name)
    expected = BACKBONE_SPECS[name].weight_id
    if source != expected:
        raise ValueError(f"无法识别的骨干权重来源：{source!r}（预期 {expected!r}）")
    return BackboneExtractor.pretrained(name)
