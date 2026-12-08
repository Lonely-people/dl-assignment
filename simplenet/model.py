"""SimpleNet 网络结构：冻结预训练骨干、局部邻域聚合、Adapter 与 Discriminator。

基线结构依据 Liu et al., CVPR 2023 (SimpleNet)：
1. 冻结 ImageNet 预训练骨干（默认 ``wide_resnet50_2``），提取多层局部特征并保持 ``eval()``；
2. 对每层做 ``patch_size × patch_size`` 邻域平均池化，双线性插值对齐到最浅层空间尺寸并拼接；
3. 仅训练轻量的 ``FeatureAdapter``（线性特征投影）和 ``Discriminator``（2 层 MLP）；
4. 训练时生成伪异常特征并最小化截断 L1 判别损失；
5. 推理时不加噪声，输出逐 patch 连续异常分数 ``-discriminator(adapter(features))``（越大越异常）。

``synthesis_mode="glass"`` 时把伪异常来源替换为 GLASS（Chen et al., ECCV 2024）的
两路协同合成，判别器、损失与推理路径都保持不变：

- **GAS（特征空间，§3.2）**：先对适配后的正常特征加高斯噪声，再沿“判别器把合成特征
  判为正常”的上升方向做若干步归一化梯度上升，最后把扰动范数截断到以正常特征为中心的
  环形壳层 ``[r1, r2] * r_ref``，使合成异常紧贴正常流形外缘，强化微弱缺陷；
- **LAS（图像空间，§3.3）**：用带限噪声 mask 与同批正常图纹理叠加，生成强异常图像，
  再经同一骨干/Adapter 得到局部异常特征。

两路伪异常一起参与原截断 L1 损失；推理仍然只走正常分支。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Iterable, Mapping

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

from .las import build_local_anomaly_batch

RANDOM_BACKBONE_SOURCE = "random/unit-test-only"

SYNTHESIS_MODES = ("gaussian", "glass")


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


class PatchAggregator(nn.Module):
    """局部邻域平均聚合 + 多尺度双线性对齐拼接（无参数）。"""

    def __init__(self, layers: Iterable[str], patch_size: int = 3) -> None:
        super().__init__()
        layer_tuple = tuple(layers)
        if not layer_tuple:
            raise ValueError("layers 不能为空")
        if patch_size <= 0 or patch_size % 2 == 0:
            raise ValueError(f"patch_size 必须是正奇数，收到 {patch_size!r}")
        self.layers = layer_tuple
        self.patch_size = int(patch_size)

    def forward(self, features: Mapping[str, torch.Tensor]) -> torch.Tensor:
        pooled: list[torch.Tensor] = []
        pad = self.patch_size // 2
        for name in self.layers:
            if name not in features:
                raise KeyError(f"特征中缺少层 {name!r}")
            feat = features[name]
            if self.patch_size > 1:
                feat = F.avg_pool2d(
                    feat,
                    kernel_size=self.patch_size,
                    stride=1,
                    padding=pad,
                    count_include_pad=True,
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


def _is_int_like(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


class SimpleNet(nn.Module):
    """SimpleNet 完整模型：冻结预训练骨干 + 可训练 Adapter 与 Discriminator。

    ``synthesis_mode`` 决定训练时伪异常的来源：

    - ``"gaussian"``：SimpleNet 原始的各向同性高斯噪声（基线，行为与改动前逐位一致）；
    - ``"glass"``：GAS 梯度引导 + 截断投影的伪异常特征，并叠加 LAS 图像合成分支。
    """

    def __init__(
        self,
        backbone: BackboneExtractor,
        *,
        layers: Iterable[str] = ("layer2", "layer3"),
        patch_size: int = 3,
        adapter_dim: int | None = None,
        adapter_bias: bool = False,
        discriminator_hidden_dim: int = 1024,
        discriminator_norm: str = "batchnorm",
        noise_std: float = 0.015,
        mix_noise: int = 1,
        synthesis_mode: str = "gaussian",
        gas_steps: int = 3,
        gas_step_scale: float = 1.0,
        gas_proj_min: float = 0.5,
        gas_proj_max: float = 1.0,
        las_enabled: bool = False,
        las_area_min: float = 0.02,
        las_area_max: float = 0.15,
        las_beta_mean: float = 0.5,
        las_beta_std: float = 0.1,
    ) -> None:
        super().__init__()
        spec, layer_tuple = _check_backbone_and_layers(backbone.backbone_name, layers)
        if noise_std <= 0:
            raise ValueError(f"noise_std 必须为正数，收到 {noise_std!r}")
        if mix_noise <= 0:
            raise ValueError(f"mix_noise 必须是正整数，收到 {mix_noise!r}")
        if synthesis_mode not in SYNTHESIS_MODES:
            raise ValueError(f"synthesis_mode 必须是 {SYNTHESIS_MODES} 之一，收到 {synthesis_mode!r}")
        if synthesis_mode == "glass" and mix_noise != 1:
            raise ValueError("synthesis_mode='glass' 仅支持 mix_noise=1（GAS 使用固定 noise_std）")
        if not _is_int_like(gas_steps) or gas_steps < 1:
            raise ValueError(f"gas_steps 必须是正整数，收到 {gas_steps!r}")
        if not math.isfinite(gas_step_scale) or gas_step_scale <= 0:
            raise ValueError(f"gas_step_scale 必须为正数，收到 {gas_step_scale!r}")
        if not 0.0 < gas_proj_min <= gas_proj_max:
            raise ValueError(f"截断范围非法：0 < gas_proj_min ({gas_proj_min}) <= gas_proj_max ({gas_proj_max})")
        if not 0.0 < las_area_min <= las_area_max < 1.0:
            raise ValueError(f"LAS 面积范围非法：{las_area_min} ~ {las_area_max}")
        if las_beta_std <= 0:
            raise ValueError(f"las_beta_std 必须为正数，收到 {las_beta_std!r}")

        in_dim = sum(spec.channels[name] for name in layer_tuple)
        out_dim = in_dim if adapter_dim is None else int(adapter_dim)

        self.backbone = backbone
        self.aggregator = PatchAggregator(layer_tuple, patch_size=patch_size)
        self.adapter = FeatureAdapter(in_dim, out_dim, bias=adapter_bias)
        self.discriminator = Discriminator(
            out_dim, hidden_dim=discriminator_hidden_dim, norm_type=discriminator_norm
        )
        self.layers = layer_tuple
        self.in_dim = in_dim
        self.adapter_dim = out_dim
        self.discriminator_norm = self.discriminator.norm_type
        self.noise_std = float(noise_std)
        self.mix_noise = int(mix_noise)
        self.synthesis_mode = synthesis_mode
        self.gas_steps = int(gas_steps)
        self.gas_step_scale = float(gas_step_scale)
        self.gas_proj_min = float(gas_proj_min)
        self.gas_proj_max = float(gas_proj_max)
        self.las_enabled = bool(las_enabled)
        self.las_area_min = float(las_area_min)
        self.las_area_max = float(las_area_max)
        self.las_beta_mean = float(las_beta_mean)
        self.las_beta_std = float(las_beta_std)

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

    def adapt_features(self, aggregated: torch.Tensor) -> torch.Tensor:
        """把聚合特征 ``[B, D_in, H, W]`` 展平并经 Adapter 映射为 ``[B*H*W, D_out]``。"""
        batch, channels, height, width = aggregated.shape
        flat = aggregated.permute(0, 2, 3, 1).reshape(batch * height * width, channels)
        return self.adapter(flat)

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

    def _truncate_norm(self, delta: torch.Tensor) -> torch.Tensor:
        """把逐样本扰动范数截断到 ``[gas_proj_min, gas_proj_max] * r_ref``（GLASS 式 2）。"""
        r_ref = self.noise_std * math.sqrt(self.adapter_dim)
        r_min = self.gas_proj_min * r_ref
        r_max = self.gas_proj_max * r_ref
        norms = delta.norm(dim=1, keepdim=True)
        tiny = norms < 1e-12
        if bool(tiny.any()):
            fallback = F.normalize(torch.randn_like(delta), p=2, dim=1)
            delta = torch.where(tiny, fallback * r_min, delta)
            norms = delta.norm(dim=1, keepdim=True)
        target = norms.clamp(min=r_min, max=r_max)
        return delta * (target / norms.clamp_min(1e-12))

    def _gas_synthesize(self, true_feats: torch.Tensor) -> torch.Tensor:
        """GAS：高斯噪声 → 归一化梯度上升 → 截断投影（GLASS §3.2 / 算法 1）。

        符号约定：GLASS 的判别器输出“异常置信度”，梯度上升使其更异常；本实现沿用
        SimpleNet 的判别器输出“正常度”（``-logit`` 为异常分），因此等价方向是**下降** logit。
        先沿该方向步进，再把扰动范数截断到 ``[gas_proj_min, gas_proj_max] * r_ref`` 的壳层，
        使合成异常落在正常流形外缘的困难区域，而不是被推到无穷远。
        """
        base = true_feats.detach().float()
        delta = self._truncate_norm(self._sample_noise(base))
        r_ref = self.noise_std * math.sqrt(self.adapter_dim)

        # 合成阶段判别器只做前向、不更新统计量，避免中间对抗特征污染 BN/运行统计。
        was_training = self.discriminator.training
        self.discriminator.eval()
        try:
            with torch.enable_grad():
                for _ in range(self.gas_steps):
                    z = (base + delta).detach().requires_grad_(True)
                    logits = self.discriminator(z).float()
                    grad = torch.autograd.grad(logits.mean(), z, only_inputs=True)[0]
                    # 梯度指向“更正常”；取负号以推向异常侧（等价于 GLASS 式 1 的梯度上升）。
                    direction = F.normalize(-grad, p=2, dim=1)
                    delta = self._truncate_norm(delta + self.gas_step_scale * r_ref * direction)
        finally:
            self.discriminator.train(was_training)
        return true_feats + delta.detach().to(true_feats.dtype)

    def forward_train_details(self, images: torch.Tensor) -> dict[str, torch.Tensor | None]:
        """训练前向，返回正常/GAS/LAS 三路的 logits。

        ``true_logits``、``fake_logits``（GAS 或高斯伪异常）形状为 ``[N, 1]``；
        ``las_logits`` 为仅 mask 内 patch 的 LAS 判别输出 ``[M, 1]``，非 LAS 模式为 ``None``。
        """
        if any(module.training for module in self.backbone.modules()):
            raise RuntimeError("BackboneExtractor 在训练前向中意外处于 train 模式")

        true_feats = self.adapt_features(self.extract_features(images))
        las_logits: torch.Tensor | None = None

        if self.synthesis_mode == "gaussian":
            fake_feats = true_feats + self._sample_noise(true_feats)
            fake_logits = self.discriminator(fake_feats)
        else:  # glass
            fake_logits = self.discriminator(self._gas_synthesize(true_feats))
            if self.las_enabled:
                synthetic, mask = build_local_anomaly_batch(
                    images.detach(),
                    area_min=self.las_area_min,
                    area_max=self.las_area_max,
                    beta_mean=self.las_beta_mean,
                    beta_std=self.las_beta_std,
                )
                las_feats = self.adapt_features(self.extract_features(synthetic))
                # mask 是原图分辨率；特征图为 H_ref×W_ref，需下采样到同一网格后再筛选 patch。
                height = width = int(round(math.sqrt(las_feats.shape[0] / images.shape[0])))
                mask_feat = F.interpolate(mask.float(), size=(height, width), mode="area") >= 0.5
                mask_flat = mask_feat.reshape(-1)
                if not bool(mask_flat.any()):
                    mask_flat = torch.ones_like(mask_flat)
                las_logits = self.discriminator(las_feats)[mask_flat]

        true_logits = self.discriminator(true_feats)
        return {
            "true_logits": true_logits,
            "fake_logits": fake_logits,
            "las_logits": las_logits,
        }

    def forward_train(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """训练前向：返回 ``(true_logits, fake_logits)``。

        基线（gaussian）与改动前完全一致；GLASS 模式下 ``fake_logits`` 为 GAS 分支，
        LAS 分支需通过 :meth:`forward_train_details` 获取并单独计损。
        """
        details = self.forward_train_details(images)
        return details["true_logits"], details["fake_logits"]  # type: ignore[return-value]

    @torch.inference_mode()
    def predict_patch_scores(self, images: torch.Tensor) -> torch.Tensor:
        """推理前向：不加噪声，返回 ``[B, 1, H_ref, W_ref]`` 连续异常分数（越大越异常）。"""
        self.eval()
        aggregated = self.extract_features(images)
        batch, _, height, width = aggregated.shape
        adapted = self.adapt_features(aggregated)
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
    adapter_dim: int | None = None,
    adapter_bias: bool = False,
    discriminator_hidden_dim: int = 1024,
    discriminator_norm: str = "batchnorm",
    noise_std: float = 0.015,
    mix_noise: int = 1,
    synthesis_mode: str = "gaussian",
    gas_steps: int = 3,
    gas_step_scale: float = 1.0,
    gas_proj_min: float = 0.5,
    gas_proj_max: float = 1.0,
    las_enabled: bool = False,
    las_area_min: float = 0.02,
    las_area_max: float = 0.15,
    las_beta_mean: float = 0.5,
    las_beta_std: float = 0.1,
    backbone: BackboneExtractor | None = None,
) -> SimpleNet:
    extractor = backbone if backbone is not None else BackboneExtractor.pretrained(backbone_name)
    return SimpleNet(
        extractor,
        layers=layers,
        patch_size=patch_size,
        adapter_dim=adapter_dim,
        adapter_bias=adapter_bias,
        discriminator_hidden_dim=discriminator_hidden_dim,
        discriminator_norm=discriminator_norm,
        noise_std=noise_std,
        mix_noise=mix_noise,
        synthesis_mode=synthesis_mode,
        gas_steps=gas_steps,
        gas_step_scale=gas_step_scale,
        gas_proj_min=gas_proj_min,
        gas_proj_max=gas_proj_max,
        las_enabled=las_enabled,
        las_area_min=las_area_min,
        las_area_max=las_area_max,
        las_beta_mean=las_beta_mean,
        las_beta_std=las_beta_std,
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
