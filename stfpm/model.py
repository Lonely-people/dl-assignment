"""STFPM 的 ResNet18 特征金字塔与 Teacher/Student 封装。

依据 AGENTS.md §3.1：

- 只保留 ``conv1 -> bn1 -> relu -> maxpool -> layer1 -> layer2 -> layer3``；
  不需要 layer4/avgpool/fc。
- Teacher 使用显式 ImageNet 权重、永远冻结且处于 ``eval()``；
  Student 使用随机初始化，每类独立。
- 用显式 forward 返回有序的层名到 Tensor 映射，不用难以维护的 hook。
"""

from __future__ import annotations

from typing import Iterable

import torch
import torch.nn as nn
import torchvision
from torchvision.models import ResNet18_Weights

from .constants import DEFAULT_IMAGE_SIZE, LAYERS, LAYER_INPUT_SHAPES

# 与权重标识一起记录到 checkpoint，便于追溯教师来源。
TEACHER_WEIGHT_ID = "torchvision/resnet18/ResNet18_Weights.IMAGENET1K_V1"
TEACHER_WEIGHT_URL = ResNet18_Weights.IMAGENET1K_V1.url
RANDOM_TEACHER_SOURCE = "random/unit-test-only"


class ResNet18Trunk(nn.Module):
    """截断的 ResNet18，前向返回 ``{层名: 特征}``。"""

    def __init__(self) -> None:
        super().__init__()
        backbone = torchvision.models.resnet18(weights=None)
        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3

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


class Teacher(nn.Module):
    """冻结的 Teacher；``source`` 记录权重来源。"""

    def __init__(self, trunk: ResNet18Trunk, *, source: str) -> None:
        super().__init__()
        self.trunk = trunk
        self.source = source
        self.requires_grad_(False)
        self.eval()  # 必须放到最后：nn.Module.train() 会递归切换子模块

    @classmethod
    def pretrained(cls) -> "Teacher":
        """加载 ImageNet 预训练权重；下载失败直接抛错，不退回随机权重。"""
        trunk = ResNet18Trunk()
        state = ResNet18_Weights.IMAGENET1K_V1.get_state_dict(
            progress=False, check_hash=True, weights_only=True
        )
        # 完整 ResNet18 的权重包含 layer4/avgpool/fc（截断 trunk 不需要），
        # torchvision 的权重文件也不含 num_batches_tracked（不参与前向）。
        # 除这两类外，trunk 的每个参数/缓冲都必须由预训练权重提供，否则报错，
        # 不能悄悄保留随机初始化值。
        required = {
            key for key in trunk.state_dict() if not key.endswith(".num_batches_tracked")
        }
        missing = sorted(required - set(state))
        if missing:
            raise RuntimeError(f"ImageNet 权重缺少 trunk 参数：{missing}")
        selected = {key: state[key] for key in required}
        trunk.load_state_dict(selected, strict=True)
        return cls(trunk, source=TEACHER_WEIGHT_ID)

    @classmethod
    def random_for_test(cls) -> "Teacher":
        """仅供单元测试的随机权重 Teacher；不得用于训练或正式评测。"""
        return cls(ResNet18Trunk(), source=RANDOM_TEACHER_SOURCE)

    # 覆盖 train()：父模块 train() 不得把 Teacher 切回训练模式。
    def train(self, mode: bool = True) -> "Teacher":
        super().train(False)
        return self

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        # no_grad 不会阻止 BatchNorm 在 training 模式下更新 running 统计量。
        # 只查 trunk.training 不够：直接对子模块调用 train() 不会改变父模块状态，
        # 因此遍历所有子模块确认都处于 eval。
        if any(module.training for module in self.modules()):
            raise RuntimeError("Teacher 必须处于 eval()，拒绝带 BN 统计量更新的前向")
        with torch.no_grad():
            return self.trunk(x)


class Student(nn.Module):
    """随机初始化的 Student，结构相同、可训练。"""

    def __init__(self) -> None:
        super().__init__()
        self.trunk = ResNet18Trunk()

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.trunk(x)


def check_feature_shapes(
    features: dict[str, torch.Tensor],
    input_hw: tuple[int, int],
    batch_size: int,
    layers: Iterable[str] | None = None,
) -> None:
    """校验特征层名、batch 与空间尺寸符合 ResNet18 契约。

    ``layers`` 可以是 ``model.layers`` 的子集（例如只训练 layer1/2）；默认校验
    trunk 实际返回的全部三层。迭代器会被先物化为 tuple，避免被多次消耗。
    """
    checked = tuple(LAYERS if layers is None else layers)
    if not checked:
        raise ValueError("layers 不能为空")
    if len(set(checked)) != len(checked):
        raise ValueError(f"layers 存在重复层名：{list(checked)}")
    unknown = set(checked) - set(LAYER_INPUT_SHAPES)
    if unknown:
        raise ValueError(f"未知层名 {sorted(unknown)}；可选 {list(LAYERS)}")
    if tuple(input_hw) != DEFAULT_IMAGE_SIZE:
        raise ValueError(
            f"形状契约只在 {DEFAULT_IMAGE_SIZE[0]}x{DEFAULT_IMAGE_SIZE[1]} 输入下定义，收到 {input_hw}"
        )
    missing = [name for name in checked if name not in features]
    if missing:
        raise ValueError(f"特征中缺少层 {missing}；实际提供 {sorted(features)}")
    for name in checked:
        feature = features[name]
        if feature.ndim != 4:
            raise ValueError(f"{name} 必须是 4 维张量，收到 {tuple(feature.shape)}")
        channels, height, width = LAYER_INPUT_SHAPES[name]
        if feature.shape != (batch_size, channels, height, width):
            raise ValueError(
                f"{name} 形状 {tuple(feature.shape)} != "
                f"{(batch_size, channels, height, width)}"
            )


def count_trainable_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def build_teacher_and_student() -> tuple[Teacher, Student]:
    """构造一组 Teacher/Student；Teacher 加载并冻结 ImageNet 权重，Student 随机初始化。"""
    return Teacher.pretrained(), Student()


def teacher_from_checkpoint(checkpoint: dict) -> Teacher:
    """按 checkpoint 记录的来源重建 Teacher。

    只有明确标记 ``random/unit-test-only`` 的 checkpoint 才重建随机 Teacher；
    其他来源一律加载 ImageNet 预训练权重，避免评测时 Teacher 与训练不一致。
    """
    source = checkpoint.get("teacher", {}).get("source")
    if source == RANDOM_TEACHER_SOURCE:
        return Teacher.random_for_test()
    if source != TEACHER_WEIGHT_ID:
        raise ValueError(f"无法识别的 Teacher 来源：{source!r}")
    return Teacher.pretrained()
