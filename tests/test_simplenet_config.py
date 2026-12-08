"""SimpleNet 配置解析、校验与哈希单元测试。"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from simplenet.config import ConfigError, apply_overrides, load_config, validate_config

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "simplenet.yaml"
CONFIG_384_PATH = Path(__file__).resolve().parents[1] / "configs" / "simplenet_384.yaml"
CONFIG_LN_PATH = Path(__file__).resolve().parents[1] / "configs" / "simplenet_layernorm.yaml"
CONFIG_LN_384_PATH = Path(__file__).resolve().parents[1] / "configs" / "simplenet_layernorm_384.yaml"
CONFIG_GLASS_PATH = Path(__file__).resolve().parents[1] / "configs" / "simplenet_glass.yaml"


def _raw() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def test_shipped_config_is_valid_and_hashes_are_stable() -> None:
    config = load_config(str(CONFIG_PATH))
    again = load_config(str(CONFIG_PATH))
    assert config.training_config_sha256 == again.training_config_sha256
    assert len(config.training_config_sha256) == 64
    assert config.name == "simplenet_base"
    assert config.seed == 42
    assert config.image_size == (320, 320)
    assert config.layers == ("layer2", "layer3")
    assert config.model["backbone"] == "wide_resnet50_2"
    assert config.model["noise_std"] == pytest.approx(0.015)


def test_training_hash_ignores_eval_and_ablation() -> None:
    raw = _raw()
    baseline = validate_config(raw).training_config_sha256

    changed_eval = _raw()
    changed_eval["eval"]["gaussian_sigma"] = 4.0
    assert validate_config(changed_eval).training_config_sha256 == baseline

    changed_ablation = _raw()
    changed_ablation["ablation"][0]["categories"] = ["bottle"]
    assert validate_config(changed_ablation).training_config_sha256 == baseline
    assert validate_config(changed_ablation).ablation_config_sha256("gaussian_smoothing") != (
        validate_config(raw).ablation_config_sha256("gaussian_smoothing")
    )


def test_training_hash_changes_with_noise_std_and_train_fields() -> None:
    baseline = validate_config(_raw()).training_config_sha256

    raw = _raw()
    raw["model"]["noise_std"] = 0.02
    assert validate_config(raw).training_config_sha256 != baseline

    raw = _raw()
    raw["train"]["epochs"] = 20
    assert validate_config(raw).training_config_sha256 != baseline


def test_invalid_model_and_train_fields_are_rejected() -> None:
    raw = _raw()
    raw["model"]["patch_size"] = 2
    with pytest.raises(ConfigError, match="patch_size"):
        validate_config(raw)

    raw = _raw()
    raw["model"]["noise_std"] = 0.0
    with pytest.raises(ConfigError, match="noise_std"):
        validate_config(raw)

    raw = _raw()
    raw["train"]["th_plus"] = -0.5
    with pytest.raises(ConfigError, match="th_plus"):
        validate_config(raw)

    raw = _raw()
    raw["train"]["min_lr"] = 1.0
    with pytest.raises(ConfigError, match="min_lr"):
        validate_config(raw)

    raw = _raw()
    raw["eval"]["align_corners"] = True
    with pytest.raises(ConfigError, match="align_corners"):
        validate_config(raw)


def test_unknown_fields_and_overrides_are_validated() -> None:
    raw = _raw()
    raw["extra"] = {}
    with pytest.raises(ConfigError, match="顶层"):
        validate_config(raw)

    raw = _raw()
    raw["model"]["unknown_key"] = 1
    with pytest.raises(ConfigError, match="未知字段"):
        validate_config(raw)

    cfg = load_config(str(CONFIG_PATH), ["model.noise_std=0.025"])
    assert cfg.model["noise_std"] == pytest.approx(0.025)
    assert cfg.training_config_sha256 != load_config(str(CONFIG_PATH)).training_config_sha256

    with pytest.raises(ConfigError, match="不存在"):
        load_config(str(CONFIG_PATH), ["model.nonexistent=1"])


def test_config_is_immutable_and_effective_has_dual_lrs() -> None:
    cfg = load_config(str(CONFIG_PATH))
    before = cfg.training_config_sha256
    cfg.train["epochs"] = 999
    assert cfg.train["epochs"] == 40
    assert cfg.training_config_sha256 == before
    eff = cfg.effective()
    assert eff["effective"]["optimizer"]["adapter_lr"] == pytest.approx(1e-4)
    assert eff["effective"]["optimizer"]["discriminator_lr"] == pytest.approx(2e-4)
    assert eff["effective"]["scheduler"]["T_max"] == 40


def test_res384_config_is_valid_and_distinct_from_base() -> None:
    base_cfg = load_config(str(CONFIG_PATH))
    res384_cfg = load_config(str(CONFIG_384_PATH))
    assert res384_cfg.name == "simplenet_res384"
    assert res384_cfg.image_size == (384, 384)
    assert res384_cfg.training_config_sha256 != base_cfg.training_config_sha256


def test_layernorm_configs_are_valid_and_distinct() -> None:
    base_cfg = load_config(str(CONFIG_PATH))
    res384_cfg = load_config(str(CONFIG_384_PATH))
    ln_cfg = load_config(str(CONFIG_LN_PATH))
    ln_384_cfg = load_config(str(CONFIG_LN_384_PATH))
    assert ln_cfg.name == "simplenet_layernorm"
    assert ln_cfg.image_size == (320, 320)
    assert ln_cfg.training_config_sha256 == base_cfg.training_config_sha256
    assert ln_384_cfg.name == "simplenet_layernorm_384"
    assert ln_384_cfg.image_size == (384, 384)
    assert ln_384_cfg.training_config_sha256 == res384_cfg.training_config_sha256
    assert ln_cfg.training_config_sha256 != ln_384_cfg.training_config_sha256


def test_glass_config_is_valid_and_distinct_from_base() -> None:
    base_cfg = load_config(str(CONFIG_PATH))
    glass_cfg = load_config(str(CONFIG_GLASS_PATH))
    assert glass_cfg.name == "simplenet_glass"
    assert glass_cfg.synthesis["mode"] == "glass"
    assert glass_cfg.synthesis["las_enabled"] is True
    assert glass_cfg.training_config_sha256 != base_cfg.training_config_sha256
    # 基线的有效合成参数仍是纯高斯，且哈希与改动前逐位一致
    assert base_cfg.synthesis["mode"] == "gaussian"
    assert base_cfg.synthesis["las_enabled"] is False


def test_synthesis_hash_only_changes_when_enabled() -> None:
    raw = _raw()
    baseline = validate_config(raw).training_config_sha256

    # 写入显式 gaussian 段（与默认等价）不得改变基线哈希
    explicit_gaussian = _raw()
    explicit_gaussian["model"]["synthesis"] = {"mode": "gaussian"}
    assert validate_config(explicit_gaussian).training_config_sha256 == baseline

    # 启用 glass 必须改变训练哈希（影响训练结果的字段）
    glass = _raw()
    glass["model"]["synthesis"] = {"mode": "glass", "las_enabled": True}
    assert validate_config(glass).training_config_sha256 != baseline

    # 同一 glass 段的小改动（如 gas_steps）也应改变哈希
    glass2 = _raw()
    glass2["model"]["synthesis"] = {"mode": "glass", "las_enabled": True, "gas_steps": 4}
    cfg1 = validate_config(glass)
    cfg2 = validate_config(glass2)
    assert cfg1.training_config_sha256 != cfg2.training_config_sha256


def test_synthesis_invalid_fields_rejected() -> None:
    raw = _raw()
    raw["model"]["synthesis"] = {"mode": "bogus"}
    with pytest.raises(ConfigError, match="mode"):
        validate_config(raw)

    raw = _raw()
    raw["model"]["synthesis"] = {"mode": "glass", "unknown": 1}
    with pytest.raises(ConfigError, match="未知字段"):
        validate_config(raw)

    raw = _raw()
    raw["model"]["synthesis"] = {"mode": "glass", "gas_proj_min": 2.0, "gas_proj_max": 1.0}
    with pytest.raises(ConfigError, match="gas_proj"):
        validate_config(raw)

    raw = _raw()
    raw["model"]["synthesis"] = {"mode": "glass", "las_area_min": 0.4, "las_area_max": 0.2}
    with pytest.raises(ConfigError, match="面积"):
        validate_config(raw)

    raw = _raw()
    raw["model"]["synthesis"] = {"mode": "gaussian", "las_enabled": True}
    with pytest.raises(ConfigError, match="gaussian"):
        validate_config(raw)
