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
CONFIG_MEM_PATH = Path(__file__).resolve().parents[1] / "configs" / "simplenet_memory.yaml"
CONFIG_MEM_REUSE_PATH = Path(__file__).resolve().parents[1] / "configs" / "simplenet_memory_reuse.yaml"
CONFIG_CONSISTENT_PATH = (
    Path(__file__).resolve().parents[1] / "configs" / "simplenet_consistent_scoring.yaml"
)
CONFIG_CONSISTENT_REUSE_PATH = (
    Path(__file__).resolve().parents[1] / "configs" / "simplenet_consistent_scoring_reuse.yaml"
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


def test_memory_configs_preserve_baseline_training_hash_and_validate_ablations() -> None:
    base_cfg = load_config(str(CONFIG_PATH))
    mem_cfg = load_config(str(CONFIG_MEM_PATH))
    reuse_cfg = load_config(str(CONFIG_MEM_REUSE_PATH))

    assert mem_cfg.name == "simplenet_memory"
    assert mem_cfg.training_config_sha256 == base_cfg.training_config_sha256
    assert reuse_cfg.training_config_sha256 == base_cfg.training_config_sha256
    assert mem_cfg.baseline is None
    assert reuse_cfg.baseline is not None
    assert reuse_cfg.baseline["experiment_id"] == "simplenet_base"
    assert len(mem_cfg.ablations) == 6
    assert mem_cfg.ablation("coupled_fusion")["memory"] == {"decouple_image_score": False}

    # 非法 memory 参数、未知字段、以及未启用 eval.memory 时的消融 memory 覆盖必须报错
    bad_alpha = yaml.safe_load(CONFIG_MEM_PATH.read_text())
    bad_alpha["eval"]["memory"]["fusion_alpha"] = 1.5
    with pytest.raises(ConfigError, match="fusion_alpha"):
        validate_config(bad_alpha)

    bad_sampling = yaml.safe_load(CONFIG_MEM_PATH.read_text())
    bad_sampling["eval"]["memory"]["sampling"] = "kmeans"
    with pytest.raises(ConfigError, match="sampling"):
        validate_config(bad_sampling)

    bad_unknown = yaml.safe_load(CONFIG_MEM_PATH.read_text())
    bad_unknown["eval"]["memory"]["extra_flag"] = True
    with pytest.raises(ConfigError, match="未知字段"):
        validate_config(bad_unknown)

    raw_no_mem = _raw()
    raw_no_mem["ablation"][0]["memory"] = {"decouple_image_score": False}
    with pytest.raises(ConfigError, match="eval.memory"):
        validate_config(raw_no_mem)


def test_consistent_scoring_configs_preserve_training_hash_and_validate_rules() -> None:
    mem_cfg = load_config(str(CONFIG_MEM_PATH))
    cons_cfg = load_config(str(CONFIG_CONSISTENT_PATH))
    cons_reuse_cfg = load_config(str(CONFIG_CONSISTENT_REUSE_PATH))

    # 新配置不改变 simplenet_memory 的训练哈希，也不影响旧配置文件本身的消融哈希
    assert cons_cfg.training_config_sha256 == mem_cfg.training_config_sha256
    assert cons_reuse_cfg.training_config_sha256 == mem_cfg.training_config_sha256
    assert "image_score_mode" not in mem_cfg.eval["memory"]
    assert cons_cfg.eval["memory"]["image_score_mode"] == "consistent_peak_region"
    assert cons_cfg.eval["memory"]["peak_weight"] == pytest.approx(0.5)
    assert cons_cfg.eval["memory"]["region_topk_ratio"] == pytest.approx(0.01)
    assert cons_cfg.eval["memory"]["pixel_fusion"] == "average"
    assert cons_reuse_cfg.baseline is not None
    assert cons_reuse_cfg.baseline["experiment_id"] == "simplenet_memory"
    assert len(cons_cfg.ablations) == 6

    # 互斥配置（consistent_peak_region + decouple_image_score=true）与非法参数必须报错
    bad_conflict = yaml.safe_load(CONFIG_CONSISTENT_PATH.read_text())
    bad_conflict["eval"]["memory"]["decouple_image_score"] = True
    with pytest.raises(ConfigError, match="decouple_image_score=true"):
        validate_config(bad_conflict)

    bad_peak = yaml.safe_load(CONFIG_CONSISTENT_PATH.read_text())
    bad_peak["eval"]["memory"]["peak_weight"] = 1.2
    with pytest.raises(ConfigError, match="peak_weight"):
        validate_config(bad_peak)

    bad_ratio = yaml.safe_load(CONFIG_CONSISTENT_PATH.read_text())
    bad_ratio["eval"]["memory"]["region_topk_ratio"] = 0.0
    with pytest.raises(ConfigError, match="region_topk_ratio"):
        validate_config(bad_ratio)

    bad_pixel = yaml.safe_load(CONFIG_CONSISTENT_PATH.read_text())
    bad_pixel["eval"]["memory"]["pixel_fusion"] = "max"
    with pytest.raises(ConfigError, match="pixel_fusion"):
        validate_config(bad_pixel)
