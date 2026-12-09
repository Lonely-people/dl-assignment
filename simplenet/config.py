"""SimpleNet 配置解析、校验与哈希。

遵循与 STFPM 相同的可复现性与防泄漏约定：
- 未知字段、已移除或非法字段一律报错，不静默忽略。
- ``training_config_sha256`` 仅覆盖影响训练结果的字段（seed、data、model、train），
  不受 ``eval``、``ablation`` 与 ``baseline`` 影响。
- ``ablation_config_sha256`` 覆盖 ``eval`` 推理规则（含可选的 ``eval.tta``）与消融
  条目定义，保证同一基线 checkpoint 下的推理消融可独立追溯。
- 可选的 ``baseline`` 段声明本实验复用哪个已锁定实验的 checkpoint；它不参与训练
  哈希，但会写入锁定文件并参与锁定校验。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping

import yaml

from stfpm.constants import CATEGORIES, IMAGENET_MEAN, IMAGENET_STD, LAYERS

_EXPERIMENT_KEYS = {"name", "seed"}
_DATA_KEYS = {
    "image_size",
    "train_split",
    "validation",
    "train_augmentation",
    "mean",
    "std",
    "interpolation",
}
_MODEL_KEYS = {
    "backbone",
    "backbone_weights",
    "layers",
    "patch_size",
    "adapter_dim",
    "adapter_bias",
    "discriminator_hidden_dim",
    "discriminator_norm",
    "noise_std",
    "mix_noise",
}
_OPTIONAL_MODEL_KEYS = {"discriminator_norm"}
_NORM_TYPES = ("batchnorm", "layernorm")
_TRAIN_KEYS = {
    "epochs",
    "batch_size",
    "drop_last",
    "optimizer",
    "learning_rate",
    "discriminator_lr_mult",
    "weight_decay",
    "betas",
    "scheduler",
    "min_lr",
    "th_plus",
    "th_minus",
    "amp",
    "num_workers",
    "checkpoint_rule",
    "save_every",
}
_EVAL_KEYS = {
    "batch_size",
    "amp",
    "interpolation",
    "align_corners",
    "gaussian_sigma",
    "image_score",
    "save_raw_maps",
    "tta",
}
_ABLATION_KEYS = {
    "name",
    "categories",
    "gaussian_sigma",
    "reuse_baseline_checkpoint",
    "tta",
}
_BASELINE_KEYS = {"experiment_id", "categories"}
_TTA_KEYS = {
    "enabled",
    "alpha",
    "penalty",
    "brightness_factors",
    "horizontal_flip",
    "vertical_flip",
}
_TTA_OPTIONAL_KEYS = {"alpha", "penalty", "brightness_factors", "horizontal_flip", "vertical_flip"}

_BACKBONES = ("wide_resnet50_2", "resnet50", "resnet18")


class ConfigError(ValueError):
    """配置内容不符合 SimpleNet 项目契约。"""


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _require_section(
    raw: Mapping[str, Any],
    name: str,
    allowed: set[str],
    *,
    optional: set[str] = frozenset(),
) -> dict[str, Any]:
    section = raw.get(name)
    if not isinstance(section, dict):
        raise ConfigError(f"配置缺少 `{name}` 段，或它不是映射。")
    unknown = set(section) - allowed
    if unknown:
        raise ConfigError(f"`{name}` 段存在未知字段：{sorted(unknown)}")
    missing = (allowed - optional) - set(section)
    if missing:
        raise ConfigError(f"`{name}` 段缺少字段：{sorted(missing)}")
    return section


def _require_choice(value: Any, choices: tuple[Any, ...], where: str) -> Any:
    if value not in choices:
        raise ConfigError(f"{where} 必须是 {list(choices)} 之一，收到 {value!r}")
    return value


def _require_number(value: Any, where: str, *, positive: bool = False) -> float:
    if not _is_number(value) or not (value > 0 if positive else value >= 0):
        raise ConfigError(f"{where} 必须是{'正' if positive else '非负'}数，收到 {value!r}")
    return float(value)


def _freeze(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


def _thaw(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_thaw(item) for item in value]
    return value


def _with_defaults(entry: Mapping[str, Any]) -> dict[str, Any]:
    filled = dict(entry)
    filled.setdefault("reuse_baseline_checkpoint", True)
    return filled


def _require_layer_list(value: Any, where: str) -> list[str]:
    if not isinstance(value, list) or not value:
        raise ConfigError(f"{where} 必须是非空层名列表，收到 {value!r}")
    if len(set(value)) != len(value):
        raise ConfigError(f"{where} 存在重复层名：{value!r}")
    unknown = set(value) - set(LAYERS)
    if unknown:
        raise ConfigError(f"{where} 含未知层名 {sorted(unknown)}；可选 {list(LAYERS)}")
    return list(value)


def _validate_experiment(section: dict[str, Any]) -> dict[str, Any]:
    name = section["name"]
    if not isinstance(name, str) or not name or not all(c.isalnum() or c in "_-" for c in name):
        raise ConfigError(f"experiment.name 只能含字母、数字、`_`、`-`，收到 {name!r}")
    seed = section["seed"]
    if not _is_int(seed) or not 0 <= seed < 2**32:
        raise ConfigError(f"experiment.seed 必须是 [0, 2**32) 内的整数，收到 {seed!r}")
    return {"name": name, "seed": seed}


def _validate_data(section: dict[str, Any]) -> dict[str, Any]:
    size = section["image_size"]
    if not isinstance(size, list) or len(size) != 2 or not all(_is_int(v) and v > 0 for v in size):
        raise ConfigError(f"data.image_size 必须是 [H, W] 两个正整数，收到 {size!r}")
    for key in ("mean", "std"):
        value = section[key]
        if not isinstance(value, list) or len(value) != 3 or not all(_is_number(v) for v in value):
            raise ConfigError(f"data.{key} 必须是 3 个数字，收到 {value!r}")
    if [float(v) for v in section["mean"]] != list(IMAGENET_MEAN):
        raise ConfigError(f"data.mean 必须使用 ImageNet 均值 {list(IMAGENET_MEAN)}")
    if [float(v) for v in section["std"]] != list(IMAGENET_STD):
        raise ConfigError(f"data.std 必须使用 ImageNet 标准差 {list(IMAGENET_STD)}")
    _require_choice(section["train_split"], ("train/good",), "data.train_split")
    _require_choice(section["validation"], ("none",), "data.validation")
    _require_choice(section["train_augmentation"], ("none",), "data.train_augmentation")
    _require_choice(section["interpolation"], ("bilinear",), "data.interpolation")
    return {
        "image_size": [int(size[0]), int(size[1])],
        "train_split": section["train_split"],
        "validation": section["validation"],
        "train_augmentation": section["train_augmentation"],
        "mean": [float(v) for v in section["mean"]],
        "std": [float(v) for v in section["std"]],
        "interpolation": section["interpolation"],
    }


def _validate_model(section: dict[str, Any]) -> dict[str, Any]:
    backbone = _require_choice(section["backbone"], _BACKBONES, "model.backbone")
    _require_choice(section["backbone_weights"], ("IMAGENET1K_V1",), "model.backbone_weights")
    layers = _require_layer_list(section["layers"], "model.layers")
    patch_size = section["patch_size"]
    if not _is_int(patch_size) or patch_size <= 0 or patch_size % 2 == 0:
        raise ConfigError(f"model.patch_size 必须是正奇数（如 1 或 3），收到 {patch_size!r}")
    adapter_dim = section["adapter_dim"]
    if adapter_dim is not None and (not _is_int(adapter_dim) or adapter_dim <= 0):
        raise ConfigError(f"model.adapter_dim 必须是正整数或 null，收到 {adapter_dim!r}")
    if not isinstance(section["adapter_bias"], bool):
        raise ConfigError("model.adapter_bias 必须是布尔值。")
    hidden_dim = section["discriminator_hidden_dim"]
    if not _is_int(hidden_dim) or hidden_dim <= 0:
        raise ConfigError(f"model.discriminator_hidden_dim 必须是正整数，收到 {hidden_dim!r}")
    norm_type = _require_choice(
        section.get("discriminator_norm", "batchnorm"),
        _NORM_TYPES,
        "model.discriminator_norm",
    )
    noise_std = _require_number(section["noise_std"], "model.noise_std", positive=True)
    mix_noise = section["mix_noise"]
    if not _is_int(mix_noise) or mix_noise <= 0:
        raise ConfigError(f"model.mix_noise 必须是正整数，收到 {mix_noise!r}")
    validated: dict[str, Any] = {
        "backbone": backbone,
        "backbone_weights": section["backbone_weights"],
        "layers": layers,
        "patch_size": int(patch_size),
        "adapter_dim": int(adapter_dim) if adapter_dim is not None else None,
        "adapter_bias": section["adapter_bias"],
        "discriminator_hidden_dim": int(hidden_dim),
        "noise_std": noise_std,
        "mix_noise": int(mix_noise),
    }
    # 仅非默认归一化写入模型哈希，确保原有 batchnorm 配置的 training_config_sha256 不变。
    if norm_type != "batchnorm":
        validated["discriminator_norm"] = norm_type
    return validated


def _validate_train(section: dict[str, Any]) -> dict[str, Any]:
    epochs = section["epochs"]
    if not _is_int(epochs) or epochs <= 0:
        raise ConfigError(f"train.epochs 必须是正整数，收到 {epochs!r}")
    batch_size = section["batch_size"]
    if not _is_int(batch_size) or batch_size <= 0:
        raise ConfigError(f"train.batch_size 必须是正整数，收到 {batch_size!r}")
    if not isinstance(section["drop_last"], bool):
        raise ConfigError("train.drop_last 必须是布尔值。")
    _require_choice(section["optimizer"], ("adamw",), "train.optimizer")
    _require_choice(section["scheduler"], ("cosine",), "train.scheduler")
    _require_choice(section["checkpoint_rule"], ("last_epoch",), "train.checkpoint_rule")
    betas = section["betas"]
    if not isinstance(betas, list) or len(betas) != 2 or not all(_is_number(b) and 0 <= b < 1 for b in betas):
        raise ConfigError(f"train.betas 必须是两个 [0,1) 内的数，收到 {betas!r}")
    num_workers = section["num_workers"]
    if not _is_int(num_workers) or num_workers < 0:
        raise ConfigError(f"train.num_workers 必须是非负整数，收到 {num_workers!r}")
    save_every = section["save_every"]
    if not _is_int(save_every) or save_every <= 0:
        raise ConfigError(f"train.save_every 必须是正整数，收到 {save_every!r}")
    if not isinstance(section["amp"], bool):
        raise ConfigError("train.amp 必须是布尔值。")
    learning_rate = _require_number(section["learning_rate"], "train.learning_rate", positive=True)
    disc_lr_mult = _require_number(section["discriminator_lr_mult"], "train.discriminator_lr_mult", positive=True)
    min_lr = _require_number(section["min_lr"], "train.min_lr")
    if min_lr > learning_rate:
        raise ConfigError(
            f"train.min_lr ({min_lr}) 不能大于 train.learning_rate ({learning_rate})"
        )
    th_plus = section["th_plus"]
    th_minus = section["th_minus"]
    if not _is_number(th_plus) or not _is_number(th_minus):
        raise ConfigError("train.th_plus 与 train.th_minus 必须是数字")
    if float(th_plus) <= float(th_minus):
        raise ConfigError(f"train.th_plus ({th_plus}) 必须大于 train.th_minus ({th_minus})")
    return {
        "epochs": epochs,
        "batch_size": batch_size,
        "drop_last": section["drop_last"],
        "optimizer": section["optimizer"],
        "learning_rate": learning_rate,
        "discriminator_lr_mult": disc_lr_mult,
        "weight_decay": _require_number(section["weight_decay"], "train.weight_decay"),
        "betas": [float(betas[0]), float(betas[1])],
        "scheduler": section["scheduler"],
        "min_lr": min_lr,
        "th_plus": float(th_plus),
        "th_minus": float(th_minus),
        "amp": section["amp"],
        "num_workers": num_workers,
        "checkpoint_rule": section["checkpoint_rule"],
        "save_every": save_every,
    }


def _validate_tta(value: Any, where: str) -> dict[str, Any] | None:
    """校验 TTA 配置段（``eval.tta`` 与消融条目中的 ``tta`` 使用同一 schema）。

    ``enabled`` 必须显式声明；禁用时不允许附带其他字段。返回规范化字典，
    未声明该段时返回 ``None``。
    """
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ConfigError(f"{where} 必须是映射，收到 {type(value).__name__}")
    unknown = set(value) - _TTA_KEYS
    if unknown:
        raise ConfigError(f"{where} 存在未知字段：{sorted(unknown)}")
    if "enabled" not in value:
        raise ConfigError(f"{where} 缺少字段：['enabled']")
    if not isinstance(value["enabled"], bool):
        raise ConfigError(f"{where}.enabled 必须是布尔值")
    if not value["enabled"]:
        extras = set(value) - {"enabled"}
        if extras:
            raise ConfigError(f"{where}.enabled 为 false 时不允许设置其他字段：{sorted(extras)}")
        return {"enabled": False}
    alpha = value.get("alpha", 0.5)
    penalty = value.get("penalty", 0.5)
    if not _is_number(alpha) or not 0.0 <= float(alpha) <= 1.0:
        raise ConfigError(f"{where}.alpha 必须在 [0,1] 内，收到 {alpha!r}")
    if not _is_number(penalty) or float(penalty) < 0.0:
        raise ConfigError(f"{where}.penalty 必须是非负数，收到 {penalty!r}")
    factors = value.get("brightness_factors", [0.95, 1.05])
    if (
        not isinstance(factors, list)
        or not factors
        or not all(_is_number(item) and float(item) > 0.0 for item in factors)
    ):
        raise ConfigError(f"{where}.brightness_factors 必须是非空正数列表，收到 {factors!r}")
    for flag in ("horizontal_flip", "vertical_flip"):
        if not isinstance(value.get(flag, False), bool):
            raise ConfigError(f"{where}.{flag} 必须是布尔值")
    return {
        "enabled": True,
        "alpha": float(alpha),
        "penalty": float(penalty),
        "brightness_factors": [float(item) for item in factors],
        "horizontal_flip": bool(value.get("horizontal_flip", False)),
        "vertical_flip": bool(value.get("vertical_flip", False)),
    }


def _validate_baseline(raw: Any) -> dict[str, Any] | None:
    """校验可选的 ``baseline`` 段：声明复用哪个已锁定实验的 checkpoint。"""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ConfigError("`baseline` 段必须是映射。")
    unknown = set(raw) - _BASELINE_KEYS
    if unknown:
        raise ConfigError(f"`baseline` 段存在未知字段：{sorted(unknown)}")
    missing = _BASELINE_KEYS - set(raw)
    if missing:
        raise ConfigError(f"`baseline` 段缺少字段：{sorted(missing)}")
    experiment_id = raw["experiment_id"]
    if (
        not isinstance(experiment_id, str)
        or not experiment_id
        or not all(c.isalnum() or c in "_-." for c in experiment_id)
    ):
        raise ConfigError(
            f"baseline.experiment_id 只能含字母、数字、`_`、`-`、`.`，收到 {experiment_id!r}"
        )
    categories = raw["categories"]
    if not isinstance(categories, list) or not categories:
        raise ConfigError(f"baseline.categories 必须是非空类别列表，收到 {categories!r}")
    if len(set(categories)) != len(categories):
        raise ConfigError(f"baseline.categories 存在重复：{categories!r}")
    unknown_categories = set(categories) - set(CATEGORIES)
    if unknown_categories:
        raise ConfigError(f"baseline.categories 含未知类别 {sorted(unknown_categories)}")
    return {"experiment_id": experiment_id, "categories": list(categories)}


def _validate_eval(section: dict[str, Any]) -> dict[str, Any]:
    batch_size = section["batch_size"]
    if not _is_int(batch_size) or batch_size <= 0:
        raise ConfigError(f"eval.batch_size 必须是正整数，收到 {batch_size!r}")
    if not isinstance(section["amp"], bool):
        raise ConfigError("eval.amp 必须是布尔值。")
    _require_choice(section["interpolation"], ("bilinear",), "eval.interpolation")
    if section["align_corners"] is not False:
        raise ConfigError("eval.align_corners 必须为 false。")
    gaussian_sigma = _require_number(section["gaussian_sigma"], "eval.gaussian_sigma")
    _require_choice(section["image_score"], ("max_after_restore",), "eval.image_score")
    if not isinstance(section["save_raw_maps"], bool):
        raise ConfigError("eval.save_raw_maps 必须是布尔值。")
    tta = _validate_tta(section.get("tta"), "eval.tta")
    validated: dict[str, Any] = {
        "batch_size": batch_size,
        "amp": section["amp"],
        "interpolation": section["interpolation"],
        "align_corners": False,
        "gaussian_sigma": gaussian_sigma,
        "image_score": section["image_score"],
        "save_raw_maps": section["save_raw_maps"],
    }
    # 仅实际启用时写入哈希：既有无 TTA 配置的 eval 与消融哈希保持不变。
    if tta is not None and tta["enabled"]:
        validated["tta"] = tta
    return validated


def _validate_ablation_entry(entry: Any, index: int) -> dict[str, Any]:
    where = f"ablation[{index}]"
    if not isinstance(entry, dict):
        raise ConfigError(f"{where} 必须是映射。")
    unknown = set(entry) - _ABLATION_KEYS
    if unknown:
        raise ConfigError(f"{where} 存在未知字段：{sorted(unknown)}")
    missing = {"name", "categories", "gaussian_sigma"} - set(entry)
    if missing:
        raise ConfigError(f"{where} 缺少字段：{sorted(missing)}")
    name = entry["name"]
    if not isinstance(name, str) or not name or not all(c.isalnum() or c in "_-" for c in name):
        raise ConfigError(f"{where}.name 只能含字母、数字、`_`、`-`，收到 {name!r}")
    categories = entry["categories"]
    if not isinstance(categories, list) or not categories:
        raise ConfigError(f"{where}.categories 必须是非空类别列表，收到 {categories!r}")
    if len(set(categories)) != len(categories):
        raise ConfigError(f"{where}.categories 存在重复：{categories!r}")
    unknown_categories = set(categories) - set(CATEGORIES)
    if unknown_categories:
        raise ConfigError(f"{where}.categories 含未知类别 {sorted(unknown_categories)}")
    gaussian_sigma = _require_number(entry["gaussian_sigma"], f"{where}.gaussian_sigma")
    reuse = entry.get("reuse_baseline_checkpoint", True)
    if reuse is not True:
        raise ConfigError(f"{where}.reuse_baseline_checkpoint 必须为 true（本项目推理消融不重训）。")
    tta_override = _validate_tta(entry.get("tta"), f"{where}.tta")
    validated: dict[str, Any] = {
        "name": name,
        "categories": list(categories),
        "gaussian_sigma": gaussian_sigma,
        "reuse_baseline_checkpoint": True,
    }
    if tta_override is not None:
        if not tta_override["enabled"]:
            raise ConfigError(
                f"{where}.tta 不能写 enabled: false；消融只能开启 TTA，关闭应直接省略该段"
            )
        validated["tta"] = tta_override
    return validated


def _validate_ablations(raw: Any) -> list[dict[str, Any]]:
    if raw is None:
        return []
    entries = raw if isinstance(raw, list) else [raw]
    validated = [_validate_ablation_entry(entry, i) for i, entry in enumerate(entries)]
    names = [entry["name"] for entry in validated]
    if len(set(names)) != len(names):
        raise ConfigError(f"ablation 名称重复：{names}")
    return validated


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256(canonical: str) -> str:
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Config:
    """校验后的 SimpleNet 完整配置。"""

    _payload: Mapping[str, Any]
    training_config_sha256: str

    @property
    def experiment(self) -> dict[str, Any]:
        return _thaw(self._payload["experiment"])

    @property
    def data(self) -> dict[str, Any]:
        return _thaw(self._payload["data"])

    @property
    def model(self) -> dict[str, Any]:
        return _thaw(self._payload["model"])

    @property
    def train(self) -> dict[str, Any]:
        return _thaw(self._payload["train"])

    @property
    def eval(self) -> dict[str, Any]:
        return _thaw(self._payload["eval"])

    @property
    def ablations(self) -> tuple[dict[str, Any], ...]:
        return tuple(_thaw(entry) for entry in self._payload["ablations"])

    @property
    def baseline(self) -> dict[str, Any] | None:
        if "baseline" not in self._payload:
            return None
        return _thaw(self._payload["baseline"])

    @property
    def tta(self) -> dict[str, Any] | None:
        """返回启用时的完整 TTA 参数；未启用时为 ``None``。"""
        return self.eval.get("tta")

    @property
    def name(self) -> str:
        return self.experiment["name"]

    @property
    def seed(self) -> int:
        return self.experiment["seed"]

    @property
    def image_size(self) -> tuple[int, int]:
        h, w = self.data["image_size"]
        return h, w

    @property
    def layers(self) -> tuple[str, ...]:
        return tuple(self.model["layers"])

    @property
    def discriminator_norm(self) -> str:
        return str(self.model.get("discriminator_norm", "batchnorm"))

    def ablation(self, name: str) -> dict[str, Any]:
        for entry in self.ablations:
            if entry["name"] == name:
                return entry
        raise ConfigError(f"未登记的消融：{name!r}；已登记 {[a['name'] for a in self.ablations]}")

    def ablation_config_sha256(self, ablation_name: str) -> str:
        payload: dict[str, Any] = {"eval": self.eval, "ablation": self.ablation(ablation_name)}
        # 复用基线 checkpoint 时，基线身份也是消融定义的一部分；未声明 baseline
        # 的既有配置哈希保持不变。
        if self.baseline is not None:
            payload["baseline"] = self.baseline
        return _sha256(_canonical(payload))

    def effective(self) -> dict[str, Any]:
        lr = self.train["learning_rate"]
        disc_lr = lr * self.train["discriminator_lr_mult"]
        payload: dict[str, Any] = {
            "experiment": self.experiment,
            "data": self.data,
            "model": self.model,
            "train": self.train,
            "eval": self.eval,
            "ablations": list(self.ablations),
            "effective": {
                "optimizer": {
                    "name": self.train["optimizer"],
                    "adapter_lr": lr,
                    "discriminator_lr": disc_lr,
                    "betas": self.train["betas"],
                    "eps": 1e-8,
                    "weight_decay": self.train["weight_decay"],
                    "amsgrad": False,
                    "maximize": False,
                },
                "scheduler": {
                    "name": self.train["scheduler"],
                    "T_max": self.train["epochs"],
                    "eta_min": self.train["min_lr"],
                },
            },
            "hashes": {
                "training_config_sha256": self.training_config_sha256,
                "ablation_config_sha256": {
                    entry["name"]: self.ablation_config_sha256(entry["name"])
                    for entry in self.ablations
                },
            },
        }
        # 仅有声明时才写入 baseline，保持既有配置的 effective 输出不变。
        if self.baseline is not None:
            payload["baseline"] = self.baseline
        return payload


def validate_config(raw: Mapping[str, Any]) -> Config:
    if not isinstance(raw, Mapping):
        raise ConfigError("配置根节点必须是映射。")
    allowed_top = {"experiment", "data", "model", "train", "eval", "ablation", "baseline"}
    unknown = set(raw) - allowed_top
    if unknown:
        raise ConfigError(f"配置顶层存在未知段：{sorted(unknown)}")
    experiment = _validate_experiment(_require_section(raw, "experiment", _EXPERIMENT_KEYS))
    data = _validate_data(_require_section(raw, "data", _DATA_KEYS))
    model = _validate_model(_require_section(raw, "model", _MODEL_KEYS, optional=_OPTIONAL_MODEL_KEYS))
    train = _validate_train(_require_section(raw, "train", _TRAIN_KEYS))
    eval_section = _validate_eval(
        _require_section(raw, "eval", _EVAL_KEYS, optional={"tta"})
    )
    ablations = _validate_ablations(raw.get("ablation"))
    baseline = _validate_baseline(raw.get("baseline"))
    tta_ablations = [entry for entry in ablations if "tta" in entry]
    if tta_ablations and baseline is None:
        raise ConfigError(
            "消融条目声明了 tta 覆盖，但缺少 `baseline` 段；"
            "TTA 必须复用已锁定实验的 checkpoint，才能与同类别基线结果公平比较"
        )
    if baseline is not None:
        if baseline["experiment_id"] == experiment["name"]:
            raise ConfigError(
                f"baseline.experiment_id 不能等于本实验名 {experiment['name']!r}；"
                "复用基线时必须使用独立 experiment-id，避免覆盖已锁定产物"
            )
        expected_categories = baseline["categories"]
        for entry in ablations:
            if entry["categories"] != expected_categories:
                raise ConfigError(
                    f"消融 {entry['name']!r} 的 categories 必须与 baseline.categories 一致，"
                    "以保证同一 checkpoint 集合上的公平比较"
                )
    training_hash = _sha256(
        _canonical({"seed": experiment["seed"], "data": data, "model": model, "train": train})
    )
    payload: dict[str, Any] = {
        "experiment": experiment,
        "data": data,
        "model": model,
        "train": train,
        "eval": eval_section,
        "ablations": ablations,
    }
    if baseline is not None:
        payload["baseline"] = baseline
    return Config(
        _payload=_freeze(payload),
        training_config_sha256=training_hash,
    )


_ALLOWED_OVERRIDE_ROOTS = {"experiment", "data", "model", "train", "eval", "ablation", "baseline"}


def _parse_override(override: str) -> tuple[list[str], Any]:
    if "=" not in override:
        raise ConfigError(f"override 必须形如 `a.b.c=value`，收到 {override!r}")
    path, raw_value = override.split("=", 1)
    keys = path.strip().split(".")
    if not keys or any(not key for key in keys):
        raise ConfigError(f"override 路径非法：{override!r}")
    if keys[0] not in _ALLOWED_OVERRIDE_ROOTS:
        raise ConfigError(f"override 顶层段 {keys[0]!r} 不在 {sorted(_ALLOWED_OVERRIDE_ROOTS)} 中")
    try:
        value = yaml.safe_load(raw_value)
    except yaml.YAMLError as exc:
        raise ConfigError(f"override {override!r} 的值无法解析：{exc}") from exc
    return keys, value


def _set_path(container: Any, keys: list[str], value: Any, original: str) -> None:
    key, rest = keys[0], keys[1:]
    if isinstance(container, dict):
        if key not in container:
            raise ConfigError(f"override {original!r} 指向不存在的字段 {key!r}")
        if not rest:
            container[key] = value
            return
        _set_path(container[key], rest, value, original)
    elif isinstance(container, list):
        if not (key.isascii() and key.isdigit()):
            raise ConfigError(f"override {original!r} 的列表下标必须是整数，收到 {key!r}")
        index = int(key)
        if index >= len(container):
            raise ConfigError(f"override {original!r} 的列表下标越界：{index}")
        if not rest:
            container[index] = value
            return
        _set_path(container[index], rest, value, original)
    else:
        raise ConfigError(f"override {original!r} 无法写入路径 {key!r}")


def apply_overrides(raw: Mapping[str, Any], overrides: list[str]) -> dict[str, Any]:
    merged = yaml.safe_load(yaml.safe_dump(dict(raw)))
    if merged.get("ablation") is not None:
        entries = merged["ablation"] if isinstance(merged["ablation"], list) else [merged["ablation"]]
        for entry in entries:
            if isinstance(entry, dict):
                entry.update(_with_defaults(entry))
        merged["ablation"] = entries if isinstance(merged["ablation"], list) else entries[0]
    for override in overrides:
        keys, value = _parse_override(override)
        _set_path(merged, keys, value, override)
    return merged


def load_config(path: str, overrides: list[str] | None = None) -> Config:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle)
    except FileNotFoundError as exc:
        raise ConfigError(f"配置文件不存在：{path}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"配置文件 YAML 解析失败：{exc}") from exc
    if raw is None:
        raise ConfigError(f"配置文件为空：{path}")
    if overrides:
        raw = apply_overrides(raw, overrides)
    return validate_config(raw)


def dump_resolved(config: Config, path: str) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(config.effective(), handle, sort_keys=False, allow_unicode=True)
