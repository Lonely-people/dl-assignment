"""配置解析、校验与哈希的单元测试。"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from stfpm.config import (
    ConfigError,
    apply_overrides,
    load_config,
    validate_config,
)

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "stfpm.yaml"


def _raw() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def test_shipped_config_is_valid_and_hashes_are_stable() -> None:
    config = load_config(str(CONFIG_PATH))
    again = load_config(str(CONFIG_PATH))
    assert config.training_config_sha256 == again.training_config_sha256
    assert len(config.training_config_sha256) == 64
    assert config.name == "stfpm_base" and config.seed == 42
    assert config.image_size == (320, 320)
    assert config.layers == ("layer1", "layer2", "layer3")


def test_training_hash_ignores_ablation_and_eval_sections() -> None:
    raw = _raw()
    baseline = validate_config(raw).training_config_sha256

    changed_ablation = _raw()
    changed_ablation["ablation"][0]["categories"] = ["bottle"]
    assert validate_config(changed_ablation).training_config_sha256 == baseline

    changed_eval = _raw()
    changed_eval["eval"]["fusion"] = "mean"
    assert validate_config(changed_eval).training_config_sha256 == baseline

    changed_ablation_hash = validate_config(changed_ablation).ablation_config_sha256(
        "single_scale_inference"
    )
    original_ablation_hash = validate_config(raw).ablation_config_sha256(
        "single_scale_inference"
    )
    assert changed_ablation_hash != original_ablation_hash


def test_training_hash_changes_with_training_fields() -> None:
    baseline = validate_config(_raw()).training_config_sha256
    raw = _raw()
    raw["train"]["batch_size"] = 32
    assert validate_config(raw).training_config_sha256 != baseline

    raw = _raw()
    raw["experiment"]["seed"] = 7
    assert validate_config(raw).training_config_sha256 != baseline

    raw = _raw()
    raw["model"]["layers"] = ["layer1", "layer2"]
    assert validate_config(raw).training_config_sha256 != baseline


@pytest.mark.parametrize("field", ["layer_weights", "gaussian_sigma"])
def test_removed_fields_are_rejected(field: str) -> None:
    raw = _raw()
    raw["model"][field] = 1.0  # 即使放在错误段落，也必须因未知字段报错
    with pytest.raises(ConfigError, match="未知字段"):
        validate_config(raw)
    raw = _raw()
    raw["train"][field] = 0.5
    with pytest.raises(ConfigError, match="未知字段"):
        validate_config(raw)


def test_unknown_top_level_and_section_fields_are_rejected() -> None:
    raw = _raw()
    raw["extra"] = {}
    with pytest.raises(ConfigError, match="顶层"):
        validate_config(raw)
    raw = _raw()
    raw["train"]["momentum"] = 0.9
    with pytest.raises(ConfigError, match="未知字段"):
        validate_config(raw)


def test_student_weights_must_be_null() -> None:
    raw = _raw()
    raw["model"]["student_weights"] = "IMAGENET1K_V1"
    with pytest.raises(ConfigError, match="student_weights"):
        validate_config(raw)


def test_non_imagenet_normalisation_is_rejected() -> None:
    raw = _raw()
    raw["data"]["mean"] = [0.5, 0.5, 0.5]
    with pytest.raises(ConfigError, match="ImageNet"):
        validate_config(raw)


def test_align_corners_true_is_rejected() -> None:
    raw = _raw()
    raw["eval"]["align_corners"] = True
    with pytest.raises(ConfigError, match="align_corners"):
        validate_config(raw)


def test_ablation_layer_must_be_trained() -> None:
    raw = _raw()
    raw["ablation"][0]["inference_layers"] = ["layer4"]
    with pytest.raises(ConfigError, match="未知层名"):
        validate_config(raw)


def test_ablation_categories_must_be_valid() -> None:
    raw = _raw()
    raw["ablation"][0]["categories"] = ["bottle", "unicorn"]
    with pytest.raises(ConfigError, match="未知类别"):
        validate_config(raw)


def test_ablation_cannot_retrain() -> None:
    raw = _raw()
    raw["ablation"][0]["reuse_baseline_checkpoint"] = False
    with pytest.raises(ConfigError, match="reuse_baseline_checkpoint"):
        validate_config(raw)


def test_duplicate_ablation_names_are_rejected() -> None:
    raw = _raw()
    raw["ablation"] = [raw["ablation"][0], dict(raw["ablation"][0])]
    with pytest.raises(ConfigError, match="重复"):
        validate_config(raw)


def test_single_ablation_mapping_is_accepted() -> None:
    raw = _raw()
    raw["ablation"] = raw["ablation"][0]
    config = validate_config(raw)
    assert [entry["name"] for entry in config.ablations] == ["single_scale_inference"]
    assert config.ablation_config_sha256("single_scale_inference") == validate_config(
        _raw()
    ).ablation_config_sha256("single_scale_inference")


def test_override_is_resolved_before_hashing() -> None:
    config = load_config(str(CONFIG_PATH), ["train.batch_size=32"])
    assert config.train["batch_size"] == 32
    assert config.training_config_sha256 != load_config(str(CONFIG_PATH)).training_config_sha256


def test_override_rejects_unknown_path() -> None:
    with pytest.raises(ConfigError, match="不存在"):
        load_config(str(CONFIG_PATH), ["train.momentum=0.9"])
    with pytest.raises(ConfigError, match="顶层段"):
        load_config(str(CONFIG_PATH), ["unknown.field=1"])


def test_override_bad_syntax_is_rejected() -> None:
    with pytest.raises(ConfigError, match="a.b.c=value"):
        load_config(str(CONFIG_PATH), ["train.batch_size"])


def test_overrides_do_not_mutate_input() -> None:
    raw = _raw()
    before = yaml.safe_dump(raw, sort_keys=True)
    apply_overrides(raw, ["train.epochs=1"])
    assert yaml.safe_dump(raw, sort_keys=True) == before


def test_effective_config_contains_framework_defaults() -> None:
    effective = load_config(str(CONFIG_PATH)).effective()
    assert effective["effective"]["optimizer"]["eps"] == 1e-8
    assert effective["effective"]["scheduler"]["T_max"] == 50
    assert effective["hashes"]["training_config_sha256"]


def test_empty_config_file_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "empty.yaml"
    path.write_text("")
    with pytest.raises(ConfigError, match="为空"):
        load_config(str(path))


# ---------------------------------------------------------------- 评审补充

def test_ablation_layer_must_be_a_trained_layer() -> None:
    raw = _raw()
    raw["model"]["layers"] = ["layer1", "layer2"]
    raw["ablation"][0]["inference_layers"] = ["layer3"]
    with pytest.raises(ConfigError, match="不在训练层"):
        validate_config(raw)


def test_ablation_override_of_omitted_default_field() -> None:
    raw = _raw()
    del raw["ablation"][0]["fusion"]  # 按 AGENTS.md 示例省略可选字段
    merged = apply_overrides(raw, ["ablation.0.fusion=mean"])
    config = validate_config(merged)
    assert config.ablation("single_scale_inference")["fusion"] == "mean"


def test_seed_must_be_uint32() -> None:
    for bad in (-1, 2**32, 1.5, "42"):
        raw = _raw()
        raw["experiment"]["seed"] = bad
        with pytest.raises(ConfigError, match="seed"):
            validate_config(raw)
    raw = _raw()
    raw["experiment"]["seed"] = 2**32 - 1
    assert validate_config(raw).seed == 2**32 - 1


def test_min_lr_cannot_exceed_learning_rate() -> None:
    raw = _raw()
    raw["train"]["min_lr"] = 1.0
    with pytest.raises(ConfigError, match="min_lr"):
        validate_config(raw)


def test_cross_layer_max_fusion_is_not_accepted() -> None:
    raw = _raw()
    raw["eval"]["fusion"] = "max"
    with pytest.raises(ConfigError, match="fusion"):
        validate_config(raw)
    raw = _raw()
    raw["ablation"][0]["fusion"] = "max"
    with pytest.raises(ConfigError, match="fusion"):
        validate_config(raw)


def test_non_ascii_list_index_is_a_config_error() -> None:
    with pytest.raises(ConfigError, match="下标"):
        load_config(str(CONFIG_PATH), ["ablation.².fusion=mean"])


def test_config_is_immutable_through_returned_objects() -> None:
    config = load_config(str(CONFIG_PATH))
    before = config.training_config_sha256
    config.train["batch_size"] = 999
    config.ablation("single_scale_inference")["categories"].append("grid")
    assert config.train["batch_size"] == 16
    assert "grid" not in config.ablation("single_scale_inference")["categories"]
    assert config.training_config_sha256 == before
    # effective() 的返回值也是独立副本。
    effective = config.effective()
    effective["train"]["epochs"] = 1
    assert config.train["epochs"] == 50
