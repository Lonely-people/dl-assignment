"""模型单元测试：形状契约、Teacher 冻结、Student 可训练。

Teacher 权重首次会通过 ``ResNet18_Weights`` 下载并缓存。本机离线时，预训练
相关测试标记为 skip；其余测试使用显式的随机 Teacher fixture（仅测试用）。
"""

from __future__ import annotations

import pytest
import torch
import torchvision
from torchvision.models import ResNet18_Weights

from stfpm.constants import LAYERS
from stfpm.model import (
    RANDOM_TEACHER_SOURCE,
    TEACHER_WEIGHT_ID,
    ResNet18Trunk,
    Student,
    Teacher,
    build_teacher_and_student,
    check_feature_shapes,
    count_trainable_parameters,
)

BATCH = 2
INPUT_HW = (320, 320)


@pytest.fixture(scope="module")
def pretrained_teacher() -> Teacher:
    try:
        return Teacher.pretrained()
    except Exception as exc:  # 网络不可用时不伪造权重
        pytest.skip(f"无法获取 ImageNet 预训练权重：{exc}")


@pytest.fixture()
def teacher() -> Teacher:
    return Teacher.random_for_test()


@pytest.fixture()
def random_input() -> torch.Tensor:
    generator = torch.Generator().manual_seed(0)
    return torch.randn(BATCH, 3, *INPUT_HW, generator=generator)


def test_trunk_shapes_match_contract(random_input: torch.Tensor) -> None:
    trunk = ResNet18Trunk().eval()
    with torch.no_grad():
        features = trunk(random_input)
    assert tuple(features) == LAYERS
    check_feature_shapes(features, INPUT_HW, BATCH)


def test_trunk_has_no_layer4_avgpool_or_fc() -> None:
    trunk = ResNet18Trunk()
    for name in ("layer4", "avgpool", "fc"):
        assert not hasattr(trunk, name), f"截断 trunk 不应包含 {name}"
    assert hasattr(trunk, "conv1") and hasattr(trunk, "maxpool")


def test_teacher_is_frozen_and_has_no_trainable_params(teacher: Teacher) -> None:
    assert not any(p.requires_grad for p in teacher.parameters())
    assert count_trainable_parameters(teacher) == 0


def test_teacher_stays_in_eval_mode_after_parent_train(teacher: Teacher) -> None:
    teacher.train()
    assert not teacher.training
    assert not teacher.trunk.training
    for module in teacher.modules():
        assert not module.training


def test_teacher_forward_does_not_build_graph(teacher: Teacher, random_input: torch.Tensor) -> None:
    features = teacher(random_input)
    assert all(not f.requires_grad and f.grad_fn is None for f in features.values())
    assert teacher.trunk.conv1.weight.grad is None


def test_student_is_randomly_initialised_and_trainable() -> None:
    student = Student()
    assert any(p.requires_grad for p in student.parameters())
    # 随机初始化：两次构造不应产生相同 conv1 权重。
    other = Student()
    assert not torch.equal(student.trunk.conv1.weight, other.trunk.conv1.weight)
    assert student.training


def test_random_teacher_source_is_marked_for_tests_only(teacher: Teacher) -> None:
    assert teacher.source == RANDOM_TEACHER_SOURCE
    assert "unit-test" in teacher.source


def test_pretrained_teacher_weights_match_imagenet(pretrained_teacher: Teacher) -> None:
    assert pretrained_teacher.source == TEACHER_WEIGHT_ID
    reference = torchvision.models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    assert torch.equal(pretrained_teacher.trunk.conv1.weight, reference.conv1.weight)
    assert torch.equal(pretrained_teacher.trunk.layer3[0].conv1.weight, reference.layer3[0].conv1.weight)
    # 预训练 Teacher 必须冻结且处于 eval。
    assert count_trainable_parameters(pretrained_teacher) == 0
    assert not pretrained_teacher.training


def test_pretrained_teacher_ignores_layer4_and_fc_weights(pretrained_teacher: Teacher) -> None:
    # 完整 ResNet18 权重里的 layer4/fc 不应被截断 trunk 接收。
    assert not hasattr(pretrained_teacher.trunk, "layer4")
    assert not hasattr(pretrained_teacher.trunk, "fc")


def test_build_pair_freezes_teacher_and_keeps_student_trainable(pretrained_teacher: Teacher) -> None:
    built_teacher, student = build_teacher_and_student()
    assert isinstance(built_teacher, Teacher) and isinstance(student, Student)
    assert count_trainable_parameters(built_teacher) == 0
    assert count_trainable_parameters(student) > 0
    # Student 参数量应小于完整 ResNet18（不含 layer4/fc）。
    full = torchvision.models.resnet18(weights=None)
    full_params = sum(p.numel() for p in full.parameters())
    assert count_trainable_parameters(student) < full_params


def test_check_feature_shapes_rejects_wrong_layer_set(random_input: torch.Tensor) -> None:
    trunk = ResNet18Trunk().eval()
    with torch.no_grad():
        features = trunk(random_input)
    with pytest.raises(ValueError, match="特征层不符"):
        check_feature_shapes(features, INPUT_HW, BATCH, layers=["layer1", "layer2"])
    with pytest.raises(ValueError, match="320x320"):
        check_feature_shapes(features, (256, 256), BATCH)
