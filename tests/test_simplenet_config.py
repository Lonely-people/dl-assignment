"""SimpleNet 配置解析、校验与哈希单元测试。"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from stfpm.constants import CATEGORIES

from simplenet.config import ConfigError, apply_overrides, load_config, validate_config
from simplenet.tta import TTASpec

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "simplenet.yaml"
CONFIG_384_PATH = Path(__file__).resolve().parents[1] / "configs" / "simplenet_384.yaml"
CONFIG_LN_PATH = Path(__file__).resolve().parents[1] / "configs" / "simplenet_layernorm.yaml"
CONFIG_LN_384_PATH = Path(__file__).resolve().parents[1] / "configs" / "simplenet_layernorm_384.yaml"
CONFIG_TTA_PATH = Path(__file__).resolve().parents[1] / "configs" / "simplenet_tta.yaml"
CONFIG_TTA_ALL15_PATH = (
    Path(__file__).resolve().parents[1] / "configs" / "simplenet_tta_all15.yaml"
)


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


def test_tta_config_reuses_baseline_training_hash() -> None:
    base_cfg = load_config(str(CONFIG_PATH))
    tta_cfg = load_config(str(CONFIG_TTA_PATH))
    # 仅推理实验：训练配置必须与已锁定的 simplenet_base 一致
    assert tta_cfg.training_config_sha256 == base_cfg.training_config_sha256
    assert tta_cfg.name == "simplenet_tta"
    assert tta_cfg.baseline == {
        "experiment_id": "simplenet_base",
        "categories": ["bottle", "carpet", "screw"],
    }
    assert tta_cfg.tta is not None
    assert tta_cfg.tta["alpha"] == pytest.approx(0.5)
    assert tta_cfg.tta["penalty"] == pytest.approx(0.5)
    assert tta_cfg.tta["brightness_factors"] == [0.95, 1.05]
    assert [entry["name"] for entry in tta_cfg.ablations] == [
        "tta_mean",
        "tta_std",
        "tta_residual",
    ]
    assert all(entry["categories"] == tta_cfg.baseline["categories"] for entry in tta_cfg.ablations)


def test_tta_changes_eval_and_ablation_hashes_not_training_hash() -> None:
    base_cfg = load_config(str(CONFIG_PATH))
    tta_cfg = load_config(str(CONFIG_TTA_PATH))
    assert "tta" not in base_cfg.eval
    assert tta_cfg.eval["tta"]["enabled"] is True
    # 未声明 baseline 的既有配置，消融哈希不因新字段改变
    assert base_cfg.ablation_config_sha256("gaussian_smoothing") == validate_config(_raw()).ablation_config_sha256(
        "gaussian_smoothing"
    )
    hashes = {entry["name"]: tta_cfg.ablation_config_sha256(entry["name"]) for entry in tta_cfg.ablations}
    assert len(set(hashes.values())) == 3


def test_tta_validation_rejects_bad_values() -> None:
    raw = yaml.safe_load(CONFIG_TTA_PATH.read_text(encoding="utf-8"))

    bad = yaml.safe_load(yaml.safe_dump(raw))
    bad["eval"]["tta"]["alpha"] = 1.5
    with pytest.raises(ConfigError, match="alpha"):
        validate_config(bad)

    bad = yaml.safe_load(yaml.safe_dump(raw))
    bad["eval"]["tta"]["enabled"] = False
    with pytest.raises(ConfigError, match="不允许设置其他字段"):
        validate_config(bad)

    bad = yaml.safe_load(yaml.safe_dump(raw))
    del bad["eval"]["tta"]["enabled"]
    with pytest.raises(ConfigError, match="enabled"):
        validate_config(bad)

    bad = yaml.safe_load(yaml.safe_dump(raw))
    bad["eval"]["tta"]["unknown"] = 1
    with pytest.raises(ConfigError, match="未知字段"):
        validate_config(bad)

    bad = yaml.safe_load(yaml.safe_dump(raw))
    bad["eval"]["tta"]["brightness_factors"] = []
    with pytest.raises(ConfigError, match="brightness_factors"):
        validate_config(bad)


def test_tta_ablation_requires_baseline_and_matching_categories() -> None:
    raw = yaml.safe_load(CONFIG_TTA_PATH.read_text(encoding="utf-8"))

    bad = yaml.safe_load(yaml.safe_dump(raw))
    del bad["baseline"]
    with pytest.raises(ConfigError, match="baseline"):
        validate_config(bad)

    bad = yaml.safe_load(yaml.safe_dump(raw))
    bad["baseline"]["experiment_id"] = "simplenet_tta"
    with pytest.raises(ConfigError, match="不能等于本实验名"):
        validate_config(bad)

    bad = yaml.safe_load(yaml.safe_dump(raw))
    bad["ablation"][0]["categories"] = ["bottle"]
    with pytest.raises(ConfigError, match="baseline.categories"):
        validate_config(bad)

    bad = yaml.safe_load(yaml.safe_dump(raw))
    bad["baseline"]["categories"] = ["bottle", "grid"]
    with pytest.raises(ConfigError, match="未知类别|baseline.categories"):
        validate_config(bad)


def test_tta_ablation_override_must_enable_tta() -> None:
    raw = yaml.safe_load(CONFIG_TTA_PATH.read_text(encoding="utf-8"))
    raw["ablation"][0]["tta"]["enabled"] = False
    with pytest.raises(ConfigError, match="enabled"):
        validate_config(raw)


def test_tta_all15_config_registers_three_transforms_and_full_scope() -> None:
    base_cfg = load_config(str(CONFIG_PATH))
    all_cfg = load_config(str(CONFIG_TTA_ALL15_PATH))
    assert all_cfg.name == "simplenet_tta_all15"
    assert all_cfg.training_config_sha256 == base_cfg.training_config_sha256
    # 15 类全量：baseline 与每项消融都覆盖全部类别，产物可标为宏平均。
    assert all_cfg.baseline is not None
    assert sorted(all_cfg.baseline["categories"]) == sorted(CATEGORIES)
    assert all(entry["categories"] == all_cfg.baseline["categories"] for entry in all_cfg.ablations)
    # 三种变换全部开启 -> 5 视图（原图 + 2 亮度 + 水平翻转 + 垂直翻转）。
    tta = TTASpec.from_config(all_cfg.tta)
    assert tta.n_views == 5
    assert tta.horizontal_flip is True and tta.vertical_flip is True
    assert tta.brightness_factors == (0.95, 1.05)
    # alpha/penalty 沿用已锁定的 3 视图实验，不因新增翻转而改动。
    assert tta.alpha == pytest.approx(0.5)
    assert tta.penalty == pytest.approx(0.5)
    assert [entry["name"] for entry in all_cfg.ablations] == [
        "tta_mean",
        "tta_std",
        "tta_residual",
        "brightness_only",
        "brightness_hflip",
        "brightness_vflip",
    ]
    # 变换贡献消融：视图集合依次为 3 / 4 / 4。
    views = {
        entry["name"]: TTASpec.from_config(entry["tta"]).n_views
        for entry in all_cfg.ablations
    }
    assert views["brightness_only"] == 3
    assert views["brightness_hflip"] == 4
    assert views["brightness_vflip"] == 4
    hashes = {all_cfg.ablation_config_sha256(entry["name"]) for entry in all_cfg.ablations}
    assert len(hashes) == len(all_cfg.ablations)
