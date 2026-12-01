"""损失函数单元测试：数学定义、reduction 契约、数值稳定性。"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from stfpm.losses import feature_distance, stfpm_loss


def _rand(*shape: int, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=generator)


def test_identical_features_have_zero_distance() -> None:
    t = _rand(2, 8, 5, 5)
    distance = feature_distance(t, t.clone())
    assert distance.shape == (2, 1, 5, 5)
    assert torch.count_nonzero(distance) == 0


def test_identical_but_zero_vectors_do_not_produce_nan() -> None:
    zeros = torch.zeros(1, 4, 3, 3)
    distance = feature_distance(zeros, zeros.clone())
    assert torch.isfinite(distance).all()
    assert distance.abs().sum() == 0


def test_orthogonal_unit_vectors_differ_by_one() -> None:
    # 两个位置各有一对正交单位向量：归一化后差平方和的一半 = 1。
    t = torch.tensor([[[[1.0]], [[0.0]]]])  # [1, 2, 1, 1]
    s = torch.tensor([[[[0.0]], [[1.0]]]])
    distance = feature_distance(t, s)
    assert torch.allclose(distance, torch.ones_like(distance))


def test_distance_matches_manual_normalised_computation() -> None:
    t = _rand(1, 6, 2, 2, seed=1)
    s = _rand(1, 6, 2, 2, seed=2)
    t_hat = t / t.norm(dim=1, keepdim=True)
    s_hat = s / s.norm(dim=1, keepdim=True)
    expected = 0.5 * (t_hat - s_hat).square().sum(dim=1, keepdim=True)
    assert torch.allclose(feature_distance(t, s), expected, atol=1e-6)


def test_channel_sum_is_not_divided_by_channels() -> None:
    # AGENTS.md §3.2 警告：用 0.5 * MSELoss(reduction="mean") 代替逐位置差异，
    # 会额外除以通道数 C，使结果缩小 C 倍。正确实现必须与它不同。
    torch.manual_seed(0)
    t = torch.randn(2, 6, 4, 4)
    s = torch.randn(2, 6, 4, 4)
    channels = t.shape[1]
    t_hat = F.normalize(t, p=2, dim=1, eps=1e-12)
    s_hat = F.normalize(s, p=2, dim=1, eps=1e-12)

    ours = feature_distance(t, s).mean()
    # 错误口径：先对通道求均值（等价于再除以 C）。
    wrong = 0.5 * F.mse_loss(t_hat, s_hat)

    assert torch.isclose(ours, channels * wrong, atol=1e-5)
    assert not torch.isclose(ours, wrong, atol=1e-5)


def test_stfpm_loss_sums_layers_equally_and_reports_breakdown() -> None:
    t = {"layer1": _rand(2, 4, 4, 4, seed=3), "layer2": _rand(2, 8, 2, 2, seed=4)}
    s = {"layer1": _rand(2, 4, 4, 4, seed=5), "layer2": _rand(2, 8, 2, 2, seed=6)}
    total, per_layer = stfpm_loss(t, s, ["layer1", "layer2"])
    assert set(per_layer) == {"layer1", "layer2"}
    assert torch.isclose(total, per_layer["layer1"] + per_layer["layer2"])
    for name in per_layer:
        assert torch.isclose(per_layer[name], feature_distance(t[name], s[name]).mean())


def test_stfpm_loss_is_insensitive_to_layer_order() -> None:
    t = {"layer1": _rand(1, 4, 3, 3, seed=7), "layer2": _rand(1, 8, 2, 2, seed=8)}
    s = {"layer1": _rand(1, 4, 3, 3, seed=9), "layer2": _rand(1, 8, 2, 2, seed=10)}
    forward, _ = stfpm_loss(t, s, ["layer1", "layer2"])
    backward, _ = stfpm_loss(t, s, ["layer2", "layer1"])
    assert torch.allclose(forward, backward, atol=1e-7)


def test_stfpm_loss_gradient_reaches_student_only() -> None:
    # t 也要求梯度：若 feature_distance 漏掉 t.detach()，这里会暴露。
    t = {"layer1": _rand(1, 4, 3, 3, seed=11).requires_grad_(True)}
    s = {"layer1": _rand(1, 4, 3, 3, seed=12).requires_grad_(True)}
    total, _ = stfpm_loss(t, s, ["layer1"])
    total.backward()
    assert s["layer1"].grad is not None and torch.isfinite(s["layer1"].grad).all()
    assert t["layer1"].grad is None


def test_stfpm_loss_uses_fp32_under_half_inputs() -> None:
    t = {"layer1": _rand(1, 4, 2, 2, seed=13).half()}
    s = {"layer1": _rand(1, 4, 2, 2, seed=14).half()}
    total, per_layer = stfpm_loss(t, s, ["layer1"])
    assert total.dtype == torch.float32
    assert per_layer["layer1"].dtype == torch.float32
    assert torch.isfinite(total)


def test_missing_layer_raises() -> None:
    with pytest.raises(KeyError, match="layer2"):
        stfpm_loss({"layer1": _rand(1, 4, 2, 2)}, {"layer1": _rand(1, 4, 2, 2)}, ["layer1", "layer2"])


def test_shape_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="同形状"):
        feature_distance(_rand(1, 4, 2, 2), _rand(1, 4, 3, 3))


def test_empty_layers_raise() -> None:
    with pytest.raises(ValueError, match="不能为空"):
        stfpm_loss({}, {}, [])


def test_duplicate_layers_raise() -> None:
    t = {"layer1": _rand(1, 4, 2, 2)}
    s = {"layer1": _rand(1, 4, 2, 2, seed=1)}
    with pytest.raises(ValueError, match="重复"):
        stfpm_loss(t, s, ["layer1", "layer1"])
