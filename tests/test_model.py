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


def test_check_feature_shapes_accepts_layer_subset(random_input: torch.Tensor) -> None:
    # config 允许 model.layers 为子集；trunk 始终返回三层，校验不应因此报错。
    trunk = ResNet18Trunk().eval()
    with torch.no_grad():
        features = trunk(random_input)
    check_feature_shapes(features, INPUT_HW, BATCH, layers=["layer1", "layer2"])
    check_feature_shapes(features, INPUT_HW, BATCH, layers=iter(["layer3"]))


def test_check_feature_shapes_rejects_bad_inputs(random_input: torch.Tensor) -> None:
    trunk = ResNet18Trunk().eval()
    with torch.no_grad():
        features = trunk(random_input)
    with pytest.raises(ValueError, match="未知层名"):
        check_feature_shapes(features, INPUT_HW, BATCH, layers=["layer4"])
    with pytest.raises(ValueError, match="重复"):
        check_feature_shapes(features, INPUT_HW, BATCH, layers=["layer1", "layer1"])
    with pytest.raises(ValueError, match="320x320"):
        check_feature_shapes(features, (256, 256), BATCH)
    with pytest.raises(ValueError, match="缺少层"):
        check_feature_shapes({"layer1": features["layer1"]}, INPUT_HW, BATCH, layers=["layer2"])


def test_pretrained_teacher_rejects_incomplete_state_dict(monkeypatch: pytest.MonkeyPatch) -> None:
    # 只给一个键的“权重”必须被拒绝，不能悄悄保留随机初始化值。
    # 伪造张量，不触发真实权重下载，离线也能运行。
    import stfpm.model as model_module

    seen: dict = {}

    def fake_get_state_dict(self, *args, **kwargs):
        seen.update(kwargs)
        return {"conv1.weight": torch.zeros(64, 3, 7, 7)}

    monkeypatch.setattr(
        model_module.ResNet18_Weights.IMAGENET1K_V1.__class__,
        "get_state_dict",
        fake_get_state_dict,
    )
    with pytest.raises(RuntimeError, match="缺少 trunk 参数"):
        Teacher.pretrained()
    # 加载必须校验文件哈希并以 weights_only 读取。
    assert seen.get("check_hash") is True
    assert seen.get("weights_only") is True


def test_student_backward_step_changes_weights() -> None:
    # AGENTS.md §10“Student 更新”：真实前向/反向/一步优化器后权重变化。
    from stfpm.losses import stfpm_loss

    teacher = Teacher.random_for_test()
    student = Student()
    optimizer = torch.optim.AdamW(student.parameters(), lr=1e-3)
    x = torch.randn(2, 3, *INPUT_HW, generator=torch.Generator().manual_seed(7))

    teacher_before = {name: buf.clone() for name, buf in teacher.trunk.named_buffers()}
    student_before = {name: p.detach().clone() for name, p in student.named_parameters()}

    t_features = teacher(x)
    s_features = student(x)
    # Teacher 与 Student 层名和形状必须完全一致。
    assert tuple(t_features) == tuple(s_features) == LAYERS
    for name in LAYERS:
        assert t_features[name].shape == s_features[name].shape

    total, per_layer = stfpm_loss(t_features, s_features, LAYERS)
    assert torch.isfinite(total)
    optimizer.zero_grad(set_to_none=True)
    total.backward()
    for name, parameter in student.named_parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
    optimizer.step()

    changed = [name for name, p in student.named_parameters() if not torch.equal(p, student_before[name])]
    assert changed, "一步优化后 Student 至少应有一组参数发生变化"
    # Teacher 参数与 BN buffer 在整轮更新前后完全不变。
    assert all(torch.equal(buf, teacher_before[name]) for name, buf in teacher.trunk.named_buffers())
    assert all(p.grad is None for p in teacher.parameters())


def test_batch16_feature_shapes_match_contract() -> None:
    # AGENTS.md §10 要求 batch=16 时形状不变。
    generator = torch.Generator().manual_seed(1)
    x = torch.randn(16, 3, *INPUT_HW, generator=generator)
    trunk = ResNet18Trunk().eval()
    with torch.no_grad():
        features = trunk(x)
    check_feature_shapes(features, INPUT_HW, 16)


def test_parent_module_train_does_not_flip_teacher(teacher: Teacher) -> None:
    # 真实的父子模块结构：父模块 train() 递归切换子模块，Teacher 必须挡住。
    class Wrapper(torch.nn.Module):
        def __init__(self, wrapped: Teacher) -> None:
            super().__init__()
            self.teacher = wrapped

    wrapper = Wrapper(teacher)
    wrapper.train()
    assert not teacher.training and not teacher.trunk.training
    # Teacher 内所有子模块都必须是 eval。
    assert all(not m.training for m in teacher.modules())


def test_teacher_bn_buffers_do_not_change_after_forward(teacher: Teacher) -> None:
    before = {name: buffer.clone() for name, buffer in teacher.trunk.named_buffers()}
    teacher(torch.randn(2, 3, 320, 320, generator=torch.Generator().manual_seed(2)))
    after = dict(teacher.trunk.named_buffers())
    assert all(torch.equal(before[name], after[name]) for name in before)


def test_teacher_forward_rejects_training_mode_trunk(teacher: Teacher) -> None:
    # no_grad 不阻止 BN 更新；训练模式下的 Teacher 前向必须被拒绝。
    teacher.trunk.train()
    with pytest.raises(RuntimeError, match="eval"):
        teacher(torch.randn(1, 3, *INPUT_HW))


def test_teacher_forward_rejects_training_mode_submodule(teacher: Teacher) -> None:
    # 直接对子模块调用 train() 不会改变 trunk.training，也必须被拦截。
    teacher.trunk.bn1.train()
    assert teacher.trunk.training is False
    with pytest.raises(RuntimeError, match="eval"):
        teacher(torch.randn(1, 3, *INPUT_HW))
