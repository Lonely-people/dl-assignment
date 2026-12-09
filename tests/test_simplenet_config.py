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
CONFIG_MULTINOISE_PATH = Path(__file__).resolve().parents[1] / "configs" / "simplenet_multinoise.yaml"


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


def test_multinoise_changes_only_experiment_name_noise_count_and_map_storage() -> None:
    raw = yaml.safe_load(CONFIG_MULTINOISE_PATH.read_text(encoding="utf-8"))
    baseline = _raw()
    assert raw["experiment"]["name"] == "simplenet_multinoise"
    assert raw["model"]["mix_noise"] == 3
    # 除实验名、噪声数量和“不保留原始异常图”的存储决策外，其余字段与基线一致。
    assert baseline["eval"]["save_raw_maps"] is True
    assert raw["eval"]["save_raw_maps"] is False
    variant = validate_config(raw)
    assert variant.training_config_sha256 != validate_config(baseline).training_config_sha256
    raw["experiment"]["name"] = baseline["experiment"]["name"]
    raw["model"]["mix_noise"] = baseline["model"]["mix_noise"]
    raw["eval"]["save_raw_maps"] = baseline["eval"]["save_raw_maps"]
    assert raw == baseline


def test_dataset_field_defaults_to_mvtec_and_keeps_hash() -> None:
    baseline = validate_config(_raw())
    explicit = _raw()
    explicit["dataset"] = "mvtec"
    assert baseline.dataset == "mvtec"
    assert validate_config(explicit).training_config_sha256 == baseline.training_config_sha256

    unknown = _raw()
    unknown["dataset"] = "mvtec_ad_2"
    with pytest.raises(ConfigError, match="dataset"):
        validate_config(unknown)


def test_visa_configs_are_valid_and_keep_single_factor() -> None:
    config_dir = CONFIG_PATH.parent
    base = load_config(str(config_dir / "simplenet_visa_base.yaml"))
    variant = load_config(str(config_dir / "simplenet_visa_multinoise.yaml"))
    assert base.dataset == "visa" and variant.dataset == "visa"
    assert len(base.categories) == 12 and "candle" in base.categories
    assert base.model["mix_noise"] == 1
    assert variant.model["mix_noise"] == 3
    # 数据集身份写入训练哈希：VisA 与 MVTec 不可共用锁定/checkpoint。
    assert base.training_config_sha256 != variant.training_config_sha256
    assert base.training_config_sha256 != load_config(str(CONFIG_PATH)).training_config_sha256
    raw_base = yaml.safe_load((config_dir / "simplenet_visa_base.yaml").read_text())
    raw_variant = yaml.safe_load((config_dir / "simplenet_visa_multinoise.yaml").read_text())
    raw_variant["experiment"]["name"] = raw_base["experiment"]["name"]
    raw_variant["model"]["mix_noise"] = raw_base["model"]["mix_noise"]
    assert raw_variant == raw_base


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
