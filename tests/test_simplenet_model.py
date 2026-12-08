"""SimpleNet 模型结构、骨干冻结、邻域聚合与参数更新单元测试。"""

from __future__ import annotations

import math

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


# ---------------------------------------------------------------------------
# GLASS（feat/simplenet-glass）：GAS 梯度引导合成 + LAS 图像合成
# ---------------------------------------------------------------------------


def _glass_model(*, las_enabled: bool = False, gas_steps: int = 3) -> SimpleNet:
    backbone = BackboneExtractor.random_for_test("resnet18")
    return build_simplenet(
        backbone_name="resnet18",
        layers=("layer2", "layer3"),
        adapter_dim=256,
        discriminator_hidden_dim=64,
        noise_std=0.015,
        synthesis_mode="glass",
        gas_steps=gas_steps,
        gas_step_scale=1.0,
        gas_proj_min=0.5,
        gas_proj_max=1.0,
        las_enabled=las_enabled,
        backbone=backbone,
    )


def test_gas_perturbation_lies_in_truncation_shell() -> None:
    torch.manual_seed(23)
    model = _glass_model()
    model.train()
    x = torch.randn(2, 3, 64, 64, generator=torch.Generator().manual_seed(3))
    true_feats = model.adapt_features(model.extract_features(x))
    fake = model._gas_synthesize(true_feats)
    delta = (fake - true_feats.detach())
    r_ref = model.noise_std * math.sqrt(model.adapter_dim)
    norms = delta.norm(dim=1)
    assert (norms >= 0.5 * r_ref - 1e-4).all()
    assert (norms <= 1.0 * r_ref + 1e-4).all()
    # 与正常特征存在实际差异（不是零扰动）
    assert norms.min().item() > 0.0


def test_gas_direction_moves_features_toward_anomalous_side() -> None:
    """SimpleNet 判别器输出“正常度”，GAS 应降低 logit（推向异常侧）。"""
    torch.manual_seed(29)
    model = _glass_model()
    model.train()
    x = torch.randn(2, 3, 64, 64, generator=torch.Generator().manual_seed(4))
    true_feats = model.adapt_features(model.extract_features(x))
    fake = model._gas_synthesize(true_feats)
    model.eval()
    with torch.no_grad():
        true_logit = model.discriminator(true_feats).mean().item()
        fake_logit = model.discriminator(fake).mean().item()
    assert fake_logit < true_logit


def test_gas_synthesis_does_not_pollute_discriminator_bn_stats() -> None:
    torch.manual_seed(31)
    model = _glass_model()
    model.train()
    assert model.discriminator.bn.running_mean is not None
    bn_mean_before = model.discriminator.bn.running_mean.clone()
    bn_var_before = model.discriminator.bn.running_var.clone()
    x = torch.randn(2, 3, 64, 64, generator=torch.Generator().manual_seed(5))
    true_feats = model.adapt_features(model.extract_features(x))
    _ = model._gas_synthesize(true_feats)
    assert torch.equal(model.discriminator.bn.running_mean, bn_mean_before)
    assert torch.equal(model.discriminator.bn.running_var, bn_var_before)
    assert model.discriminator.training is True


def test_glass_forward_returns_normal_and_fake_logits_and_updates_params() -> None:
    torch.manual_seed(37)
    model = _glass_model(las_enabled=True)
    params = [*model.adapter.parameters(), *model.discriminator.parameters()]
    before = {id(p): p.detach().clone() for p in params}
    optimizer = torch.optim.AdamW(params, lr=1e-2)
    x = torch.randn(3, 3, 64, 64, generator=torch.Generator().manual_seed(6))
    model.train()
    details = model.forward_train_details(x)
    assert set(details) == {"true_logits", "fake_logits", "las_logits"}
    assert details["true_logits"].shape[0] == 3 * 8 * 8
    assert details["fake_logits"].shape[0] == 3 * 8 * 8
    assert details["las_logits"] is not None and details["las_logits"].shape[0] > 0
    loss = details["true_logits"].mean() + details["fake_logits"].mean() + details["las_logits"].mean()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    for p in params:
        assert p.grad is not None and torch.isfinite(p.grad).all()
    optimizer.step()
    assert any(not torch.equal(p, before[id(p)]) for p in model.adapter.parameters())


def test_glass_las_disabled_has_no_las_branch() -> None:
    torch.manual_seed(41)
    model = _glass_model(las_enabled=False)
    model.train()
    x = torch.randn(2, 3, 64, 64, generator=torch.Generator().manual_seed(7))
    details = model.forward_train_details(x)
    assert details["las_logits"] is None
    assert details["fake_logits"].shape[0] == 2 * 8 * 8


def test_gaussian_mode_unchanged_by_glass_fields() -> None:
    """gaussian 模式下 forward_train 与派生的 details 的 fake_logits 完全一致。"""
    torch.manual_seed(43)
    backbone = BackboneExtractor.random_for_test("resnet18")
    model = build_simplenet(
        backbone_name="resnet18",
        layers=("layer2", "layer3"),
        adapter_dim=256,
        discriminator_hidden_dim=64,
        synthesis_mode="gaussian",
        backbone=backbone,
    )
    model.train()
    x = torch.randn(2, 3, 64, 64, generator=torch.Generator().manual_seed(8))
    torch.manual_seed(101)
    direct_true, direct_fake = model.forward_train(x)
    torch.manual_seed(101)
    details = model.forward_train_details(x)
    assert torch.equal(direct_fake, details["fake_logits"])
    assert torch.equal(direct_true, details["true_logits"])
    assert details["las_logits"] is None


def test_invalid_glass_construction_rejected() -> None:
    backbone = BackboneExtractor.random_for_test("resnet18")
    with pytest.raises(ValueError, match="mix_noise"):
        build_simplenet(backbone_name="resnet18", mix_noise=2, synthesis_mode="glass", backbone=backbone)
    with pytest.raises(ValueError, match="gas_steps"):
        build_simplenet(backbone_name="resnet18", synthesis_mode="glass", gas_steps=0, backbone=backbone)
    with pytest.raises(ValueError, match="gas_proj"):
        build_simplenet(
            backbone_name="resnet18", synthesis_mode="glass", gas_proj_min=2.0, gas_proj_max=1.0, backbone=backbone
        )
