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
CONFIG_RESIDUAL_PATH = Path(__file__).resolve().parents[1] / "configs" / "simplenet_local_residual.yaml"
CONFIG_RESIDUAL_MATCHED_PATH = (
    Path(__file__).resolve().parents[1] / "configs" / "simplenet_local_residual_matched.yaml"
)
CONFIG_RESIDUAL_ABS_PATH = Path(__file__).resolve().parents[1] / "configs" / "simplenet_local_residual_abs.yaml"
CONFIG_RESIDUAL_ADD_PATH = Path(__file__).resolve().parents[1] / "configs" / "simplenet_local_residual_add.yaml"
CONFIG_AVGPOOL_NOPAD_PATH = Path(__file__).resolve().parents[1] / "configs" / "simplenet_avgpool_no_pad.yaml"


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


def test_local_residual_configs_and_validation() -> None:
    base_cfg = load_config(str(CONFIG_PATH))
    nopad_cfg = load_config(str(CONFIG_AVGPOOL_NOPAD_PATH))
    res_cfg = load_config(str(CONFIG_RESIDUAL_PATH))
    matched_cfg = load_config(str(CONFIG_RESIDUAL_MATCHED_PATH))
    abs_cfg = load_config(str(CONFIG_RESIDUAL_ABS_PATH))
    add_cfg = load_config(str(CONFIG_RESIDUAL_ADD_PATH))

    assert base_cfg.feature_mode == "avg_pool"
    assert base_cfg.count_include_pad is True
    assert nopad_cfg.feature_mode == "avg_pool"
    assert nopad_cfg.count_include_pad is False
    assert res_cfg.feature_mode == "local_residual_concat"
    assert res_cfg.count_include_pad is False
    assert res_cfg.model["adapter_dim"] == 1536
    assert matched_cfg.feature_mode == "local_residual_concat"
    assert matched_cfg.model["adapter_dim"] == 960
    assert abs_cfg.feature_mode == "local_residual_abs_concat"
    assert add_cfg.feature_mode == "local_residual_add"
    assert add_cfg.residual_alpha == pytest.approx(2.0)

    hashes = {
        base_cfg.training_config_sha256,
        nopad_cfg.training_config_sha256,
        res_cfg.training_config_sha256,
        matched_cfg.training_config_sha256,
        abs_cfg.training_config_sha256,
        add_cfg.training_config_sha256,
    }
    assert len(hashes) == 6

    # 默认 avg_pool / count_include_pad=true 显式声明应保持与 simplenet_base 相同哈希
    raw = _raw()
    raw["model"]["feature_mode"] = "avg_pool"
    raw["model"]["count_include_pad"] = True
    assert validate_config(raw).training_config_sha256 == base_cfg.training_config_sha256

    # 局部残差显式写 count_include_pad=false 应保持与省略相同哈希
    raw_res = yaml.safe_load(CONFIG_RESIDUAL_PATH.read_text(encoding="utf-8"))
    raw_res["model"]["count_include_pad"] = False
    assert validate_config(raw_res).training_config_sha256 == res_cfg.training_config_sha256

    # 非法组合校验
    raw = _raw()
    raw["model"]["feature_mode"] = "local_residual_concat"
    raw["model"]["patch_size"] = 1
    with pytest.raises(ConfigError, match="patch_size >= 3"):
        validate_config(raw)

    raw = _raw()
    raw["model"]["feature_mode"] = "local_residual_concat"
    raw["model"]["count_include_pad"] = True
    with pytest.raises(ConfigError, match="count_include_pad=false"):
        validate_config(raw)

    raw = _raw()
    raw["model"]["count_include_pad"] = "false"
    with pytest.raises(ConfigError, match="布尔值"):
        validate_config(raw)

    raw = _raw()
    raw["model"]["residual_alpha"] = 2.0
    with pytest.raises(ConfigError, match="residual_alpha"):
        validate_config(raw)

    raw = _raw()
    raw["model"]["feature_mode"] = "local_residual_add"
    raw["model"]["residual_alpha"] = 0.0
    with pytest.raises(ConfigError, match="residual_alpha"):
        validate_config(raw)

    raw = _raw()
    raw["model"]["feature_mode"] = "invalid_mode"
    with pytest.raises(ConfigError, match="feature_mode"):
        validate_config(raw)
