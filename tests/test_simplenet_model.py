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
    count_trainable_parameters,
    local_residual_features,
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


def test_local_residual_features_math_and_borders() -> None:
    # 常数特征图在边缘也应保持零残差（count_include_pad=False）
    const = torch.full((1, 2, 5, 5), 3.0)
    out_const = local_residual_features(const, patch_size=3, mode="local_residual_concat")
    assert out_const.shape == (1, 4, 5, 5)
    assert torch.allclose(out_const[:, :2], torch.full((1, 2, 5, 5), 3.0))
    assert torch.allclose(out_const[:, 2:], torch.zeros((1, 2, 5, 5)))

    # 3x3 中心突变样本：[1,1,1; 1,5,1; 1,1,1]
    spike = torch.ones((1, 1, 3, 3))
    spike[0, 0, 1, 1] = 5.0
    out_signed = local_residual_features(spike, patch_size=3, mode="local_residual_concat")
    assert out_signed[0, 0, 1, 1].item() == pytest.approx(13.0 / 9.0, abs=1e-6)
    assert out_signed[0, 1, 1, 1].item() == pytest.approx(32.0 / 9.0, abs=1e-6)
    # 邻域像素相对含中心 5.0 的局部均值呈现负残差，abs 版本取幅值后为正
    assert out_signed[0, 1, 0, 1].item() < 0.0
    out_abs = local_residual_features(spike, patch_size=3, mode="local_residual_abs_concat")
    assert torch.allclose(out_abs[:, 1:], out_signed[:, 1:].abs())

    # alpha=1.0 退化为原始特征；alpha=2.0 增强中心突变
    out_alpha1 = local_residual_features(spike, patch_size=3, mode="local_residual_add", alpha=1.0)
    assert torch.allclose(out_alpha1, spike, atol=1e-6)
    out_alpha2 = local_residual_features(spike, patch_size=3, mode="local_residual_add", alpha=2.0)
    assert out_alpha2.shape == spike.shape
    assert out_alpha2[0, 0, 1, 1].item() == pytest.approx(13.0 / 9.0 + 2.0 * (32.0 / 9.0), abs=1e-6)


def test_local_residual_aggregator_shapes_and_validation() -> None:
    trunk = ResNetTrunk("wide_resnet50_2").eval()
    x = torch.randn(2, 3, *INPUT_HW, generator=torch.Generator().manual_seed(7))
    with torch.no_grad():
        feats = trunk(x)

    for mode in ("local_residual_concat", "local_residual_abs_concat"):
        agg = PatchAggregator(("layer2", "layer3"), patch_size=3, feature_mode=mode)
        out = agg(feats)
        assert out.shape == (2, 3072, 40, 40)

    agg_add = PatchAggregator(("layer2", "layer3"), patch_size=3, feature_mode="local_residual_add", residual_alpha=2.0)
    assert agg_add(feats).shape == (2, 1536, 40, 40)

    # 边界池化对比：全 1 特征图左上角在 count_include_pad=True 时为 4/9，在 False 时为 1.0
    ones = {"layer2": torch.ones(1, 1, 5, 5)}
    agg_pad = PatchAggregator(("layer2",), patch_size=3, feature_mode="avg_pool", count_include_pad=True)
    agg_nopad = PatchAggregator(("layer2",), patch_size=3, feature_mode="avg_pool", count_include_pad=False)
    assert agg_pad(ones)[0, 0, 0, 0].item() == pytest.approx(4.0 / 9.0, abs=1e-6)
    assert agg_nopad(ones)[0, 0, 0, 0].item() == pytest.approx(1.0, abs=1e-6)
    assert agg_nopad(ones).shape == (1, 1, 5, 5)

    with pytest.raises(ValueError, match="patch_size >= 3"):
        PatchAggregator(("layer2", "layer3"), patch_size=1, feature_mode="local_residual_concat")
    with pytest.raises(ValueError, match="feature_mode"):
        PatchAggregator(("layer2", "layer3"), patch_size=3, feature_mode="unknown_mode")
    with pytest.raises(ValueError, match="count_include_pad=False"):
        PatchAggregator(("layer2", "layer3"), patch_size=3, feature_mode="local_residual_concat", count_include_pad=True)


def test_local_residual_parameter_counts_and_matched_control() -> None:
    baseline = SimpleNet(
        BackboneExtractor.random_for_test("wide_resnet50_2"),
        layers=("layer2", "layer3"),
        patch_size=3,
        adapter_dim=1536,
        adapter_bias=False,
        discriminator_hidden_dim=1024,
    )
    concat_model = SimpleNet(
        BackboneExtractor.random_for_test("wide_resnet50_2"),
        layers=("layer2", "layer3"),
        patch_size=3,
        feature_mode="local_residual_concat",
        adapter_dim=1536,
        adapter_bias=False,
        discriminator_hidden_dim=1024,
    )
    matched_model = SimpleNet(
        BackboneExtractor.random_for_test("wide_resnet50_2"),
        layers=("layer2", "layer3"),
        patch_size=3,
        feature_mode="local_residual_concat",
        adapter_dim=960,
        adapter_bias=False,
        discriminator_hidden_dim=1024,
    )
    add_model = SimpleNet(
        BackboneExtractor.random_for_test("wide_resnet50_2"),
        layers=("layer2", "layer3"),
        patch_size=3,
        feature_mode="local_residual_add",
        residual_alpha=2.0,
        adapter_dim=1536,
        adapter_bias=False,
        discriminator_hidden_dim=1024,
    )
    assert count_trainable_parameters(concat_model) == 6_295_552
    assert count_trainable_parameters(matched_model) == count_trainable_parameters(baseline) == 3_936_256
    assert count_trainable_parameters(add_model) == count_trainable_parameters(baseline) == 3_936_256

    # 验证 local_residual_concat 前向与反向仅更新 Adapter 和 Discriminator
    backbone = BackboneExtractor.random_for_test("resnet18")
    small = build_simplenet(
        backbone_name="resnet18",
        layers=("layer2", "layer3"),
        patch_size=3,
        feature_mode="local_residual_concat",
        adapter_dim=256,
        discriminator_hidden_dim=64,
        backbone=backbone,
    )
    assert small.in_dim == 768
    x = torch.randn(2, 3, 64, 64, generator=torch.Generator().manual_seed(9))
    small.train()
    t_logits, f_logits = small.forward_train(x)
    loss, _ = simplenet_loss(t_logits, f_logits)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in small.adapter.parameters())
    assert count_trainable_parameters(small.backbone) == 0
    scores = small.predict_patch_scores(x)
    assert scores.shape == (2, 1, 8, 8)
