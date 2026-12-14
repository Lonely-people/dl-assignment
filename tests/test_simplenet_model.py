"""SimpleNet 模型结构、骨干冻结、邻域聚合与参数更新单元测试。"""

from __future__ import annotations

import pytest
import torch

from simplenet.losses import simplenet_loss
from simplenet.model import (
    RANDOM_BACKBONE_SOURCE,
    BackboneExtractor,
    PatchAggregator,
    ResNetTrunk,
    SimpleNet,
    build_simplenet,
    compute_adaptive_noise_std,
    count_trainable_parameters,
)

INPUT_HW = (320, 320)


def test_wide_resnet50_2_trunk_and_aggregator_shapes() -> None:
    trunk = ResNetTrunk("wide_resnet50_2").eval()
    for forbidden in ("layer4", "avgpool", "fc"):
        assert not hasattr(trunk, forbidden)
    x = torch.randn(2, 3, *INPUT_HW, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        feats = trunk(x)
    assert feats["layer1"].shape == (2, 256, 80, 80)
    assert feats["layer2"].shape == (2, 512, 40, 40)
    assert feats["layer3"].shape == (2, 1024, 20, 20)

    agg = PatchAggregator(("layer2", "layer3"), patch_size=3)
    out = agg(feats)
    assert out.shape == (2, 1536, 40, 40)


def test_wide_resnet50_2_trunk_and_aggregator_shapes_384() -> None:
    trunk = ResNetTrunk("wide_resnet50_2").eval()
    x = torch.randn(2, 3, 384, 384, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        feats = trunk(x)
    assert feats["layer1"].shape == (2, 256, 96, 96)
    assert feats["layer2"].shape == (2, 512, 48, 48)
    assert feats["layer3"].shape == (2, 1024, 24, 24)

    agg = PatchAggregator(("layer2", "layer3"), patch_size=3)
    out = agg(feats)
    assert out.shape == (2, 1536, 48, 48)


def test_backbone_is_frozen_and_stays_eval_under_parent_train() -> None:
    backbone = BackboneExtractor.random_for_test("resnet18")
    model = build_simplenet(
        backbone_name="resnet18",
        layers=("layer2", "layer3"),
        discriminator_hidden_dim=64,
        backbone=backbone,
    )
    assert count_trainable_parameters(model.backbone) == 0
    assert count_trainable_parameters(model) > 0
    assert model.backbone.source == RANDOM_BACKBONE_SOURCE

    model.train()
    assert model.adapter.training is True
    assert model.discriminator.training is True
    assert not model.backbone.training
    assert all(not m.training for m in model.backbone.modules())


def test_backbone_rejects_training_mode_submodule() -> None:
    backbone = BackboneExtractor.random_for_test("resnet18")
    backbone.trunk.bn1.train()
    with pytest.raises(RuntimeError, match="eval"):
        backbone(torch.randn(1, 3, 64, 64))


def test_pretrained_backbone_checks_hash_and_rejects_incomplete_dict(monkeypatch: pytest.MonkeyPatch) -> None:
    import simplenet.model as model_module

    seen: dict = {}

    def fake_get_state_dict(self, *args, **kwargs):
        seen.update(kwargs)
        return {"conv1.weight": torch.zeros(64, 3, 7, 7)}

    monkeypatch.setattr(
        model_module.BACKBONE_SPECS["wide_resnet50_2"].weights.__class__,
        "get_state_dict",
        fake_get_state_dict,
    )
    with pytest.raises(RuntimeError, match="缺少 trunk 参数"):
        BackboneExtractor.pretrained("wide_resnet50_2")
    assert seen.get("check_hash") is True
    assert seen.get("weights_only") is True


def test_wide_resnet50_2_trainable_parameter_count() -> None:
    backbone = BackboneExtractor.random_for_test("wide_resnet50_2")
    model = SimpleNet(
        backbone,
        layers=("layer2", "layer3"),
        patch_size=3,
        adapter_dim=1536,
        adapter_bias=False,
        discriminator_hidden_dim=1024,
    )
    # Adapter: 1536*1536 = 2,359,296
    # Discriminator: 1536*1024 + 1024(bias) + 2*1024(BN) + 1024*1 = 1,576,960
    assert count_trainable_parameters(model.adapter) == 2_359_296
    assert count_trainable_parameters(model.discriminator) == 1_576_960
    assert count_trainable_parameters(model) == 3_936_256


def test_backward_updates_adapter_and_discriminator_only() -> None:
    backbone = BackboneExtractor.random_for_test("resnet18")
    model = build_simplenet(
        backbone_name="resnet18",
        layers=("layer2", "layer3"),
        discriminator_hidden_dim=64,
        backbone=backbone,
    )
    bn_before = {k: v.clone() for k, v in model.backbone.trunk.named_buffers()}
    bb_params_before = {k: v.clone() for k, v in model.backbone.trunk.named_parameters()}
    adapter_before = {k: v.detach().clone() for k, v in model.adapter.named_parameters()}
    disc_before = {k: v.detach().clone() for k, v in model.discriminator.named_parameters()}

    optimizer = torch.optim.AdamW(
        [*model.adapter.parameters(), *model.discriminator.parameters()], lr=1e-2
    )
    x = torch.randn(2, 3, 64, 64, generator=torch.Generator().manual_seed(3))
    model.train()
    true_logits, fake_logits = model.forward_train(x)
    loss, _ = simplenet_loss(true_logits, fake_logits)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    for param in [*model.adapter.parameters(), *model.discriminator.parameters()]:
        assert param.grad is not None and torch.isfinite(param.grad).all()
    optimizer.step()

    assert any(not torch.equal(p, adapter_before[k]) for k, p in model.adapter.named_parameters())
    assert any(not torch.equal(p, disc_before[k]) for k, p in model.discriminator.named_parameters())
    assert all(torch.equal(v, bn_before[k]) for k, v in model.backbone.trunk.named_buffers())
    assert all(torch.equal(v, bb_params_before[k]) for k, v in model.backbone.trunk.named_parameters())


def test_predict_patch_scores_is_deterministic() -> None:
    backbone = BackboneExtractor.random_for_test("resnet18")
    model = build_simplenet(
        backbone_name="resnet18",
        layers=("layer2", "layer3"),
        discriminator_hidden_dim=64,
        backbone=backbone,
    )
    x = torch.randn(2, 3, 64, 64, generator=torch.Generator().manual_seed(5))
    s1 = model.predict_patch_scores(x)
    s2 = model.predict_patch_scores(x)
    assert s1.shape == (2, 1, 8, 8)
    assert s1.dtype == torch.float32
    assert torch.equal(s1, s2)


def test_compute_adaptive_noise_std_matches_formula_and_conserves_energy() -> None:
    # 构造均值 0、通道总体标准差严格为 [0.01, 0.05, 0.20] 的特征矩阵
    stds = torch.tensor([0.01, 0.05, 0.20], dtype=torch.float32)
    feats = torch.stack([-stds, stds], dim=0).requires_grad_(True)
    sigma = compute_adaptive_noise_std(
        feats, noise_std=0.015, alpha=0.5, clip_min=0.5, clip_max=2.0, eps=1e-12
    )
    assert sigma.shape == (1, 3)
    assert sigma.dtype == torch.float32
    assert not sigma.requires_grad

    # 手算验证：r=[0.01, 0.05, 0.20] / (0.26/3) -> clip=[0.5, 15/26, 2.0] -> w=0.5+0.5*clip
    s_bar = (0.01 + 0.05 + 0.20) / 3.0
    r = stds / (s_bar + 1e-12)
    w = 0.5 + 0.5 * r.clamp(0.5, 2.0)
    expected = 0.015 * w / torch.sqrt(w.square().mean())
    assert torch.allclose(sigma.squeeze(0), expected, atol=1e-7)
    # 总体噪声能量与基线一致：mean(sigma^2) == 0.015^2
    assert sigma.square().mean().item() == pytest.approx(0.015**2, rel=1e-6)

    # alpha=0 退化为均匀噪声；常数特征与 N=1 安全退化且无 NaN
    sigma_uniform = compute_adaptive_noise_std(feats, noise_std=0.015, alpha=0.0)
    assert torch.allclose(sigma_uniform, torch.full((1, 3), 0.015))

    const_feats = torch.ones((4, 3), dtype=torch.float16)
    sigma_const = compute_adaptive_noise_std(const_feats, noise_std=0.015, alpha=0.5)
    assert sigma_const.dtype == torch.float32
    assert torch.allclose(sigma_const, torch.full((1, 3), 0.015))

    single_feat = torch.randn(1, 4)
    sigma_single = compute_adaptive_noise_std(single_feat, noise_std=0.015, alpha=0.5)
    assert torch.allclose(sigma_single, torch.full((1, 4), 0.015))

    # 非有限裁剪边界或参数必须被拒绝
    for bad_min, bad_max in ((float("nan"), 2.0), (0.5, float("nan")), (0.5, float("inf"))):
        with pytest.raises(ValueError, match="clip_range"):
            compute_adaptive_noise_std(feats, noise_std=0.015, clip_min=bad_min, clip_max=bad_max)
        with pytest.raises(ValueError, match="clip_range"):
            build_simplenet(
                backbone_name="resnet18",
                noise_mode="adaptive",
                noise_clip_range=(bad_min, bad_max),
                backbone=BackboneExtractor.random_for_test("resnet18"),
            )


def test_adaptive_noise_forward_train_and_backward_updates_adapter_and_disc() -> None:
    backbone = BackboneExtractor.random_for_test("resnet18")
    model = build_simplenet(
        backbone_name="resnet18",
        layers=("layer2", "layer3"),
        discriminator_hidden_dim=64,
        noise_mode="adaptive",
        noise_alpha=0.5,
        noise_clip_range=(0.5, 2.0),
        backbone=backbone,
    )
    adapter_before = {k: v.detach().clone() for k, v in model.adapter.named_parameters()}
    disc_before = {k: v.detach().clone() for k, v in model.discriminator.named_parameters()}
    optimizer = torch.optim.AdamW(
        [*model.adapter.parameters(), *model.discriminator.parameters()], lr=1e-2
    )
    x = torch.randn(2, 3, 64, 64, generator=torch.Generator().manual_seed(7))
    model.train()
    true_logits, fake_logits = model.forward_train(x)
    loss, _ = simplenet_loss(true_logits, fake_logits)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    for param in [*model.adapter.parameters(), *model.discriminator.parameters()]:
        assert param.grad is not None and torch.isfinite(param.grad).all()
    optimizer.step()
    assert any(not torch.equal(p, adapter_before[k]) for k, p in model.adapter.named_parameters())
    assert any(not torch.equal(p, disc_before[k]) for k, p in model.discriminator.named_parameters())
