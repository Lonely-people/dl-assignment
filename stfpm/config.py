"""配置解析、校验与哈希。

约定（AGENTS.md §4.2）：

- 字段严格校验：未知字段、已移除字段（例如 `layer_weights`、`gaussian_sigma`）
  一律报错，不静默忽略。
- 训练配置哈希只覆盖影响训练结果的字段（seed、data、model、train），
  与 `eval`、`ablation` 段无关；修改消融不会使基线训练被判为配置不符。
- 消融哈希覆盖推理规则（`eval`）与该次消融定义，保证基线与消融使用同一套
  评价规则。
- 任何 CLI override 都先合并进原始配置、再统一校验和哈希。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping

import yaml

from .constants import CATEGORIES, IMAGENET_MEAN, IMAGENET_STD, LAYERS


class ConfigError(ValueError):
    """配置内容不符合项目契约。"""


# ---------------------------------------------------------------- 字段定义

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
_MODEL_KEYS = {"backbone", "teacher_weights", "student_weights", "layers"}
_TRAIN_KEYS = {
    "epochs",
    "batch_size",
    "drop_last",
    "optimizer",
    "learning_rate",
    "weight_decay",
    "betas",
    "scheduler",
    "min_lr",
    "amp",
    "num_workers",
    "checkpoint_rule",
    "save_every",
}
_EVAL_KEYS = {
    "batch_size",
    "amp",
    "fusion",
    "interpolation",
    "align_corners",
    "image_score",
    "save_raw_maps",
}
_ABLATION_KEYS = {
    "name",
    "categories",
    "inference_layers",
    "fusion",
    "reuse_baseline_checkpoint",
}

# 跨层融合方式；论文只定义乘积，平均用于预登记的零训练消融。
# “取 max” 在方案中指空间维度的图像分数，不是跨层融合。
_FUSIONS = ("product", "mean")

# 明确禁止、已从方案中移除的字段：出现即报错并给出原因。
_REMOVED_FIELDS = {
    "layer_weights": "基线三层权重固定为 1.0，不支持可学习或手工层权重。",
    "gaussian_sigma": "基线不使用 Gaussian 平滑，展示与评分均基于原始异常图。",
}


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _require_section(raw: Mapping[str, Any], name: str, allowed: set[str]) -> dict[str, Any]:
    section = raw.get(name)
    if not isinstance(section, dict):
        raise ConfigError(f"配置缺少 `{name}` 段，或它不是映射。")
    unknown = set(section) - allowed
    if unknown:
        hint = "；".join(f"{k}（{_REMOVED_FIELDS[k]}）" for k in sorted(unknown) if k in _REMOVED_FIELDS)
        raise ConfigError(
            f"`{name}` 段存在未知字段：{sorted(unknown)}。" + (f" 其中：{hint}" if hint else "")
        )
    missing = allowed - set(section)
    if missing:
        raise ConfigError(f"`{name}` 段缺少字段：{sorted(missing)}")
    return section


def _require_choice(value: Any, choices: tuple, where: str) -> Any:
    if value not in choices:
        raise ConfigError(f"{where} 必须是 {list(choices)} 之一，收到 {value!r}")
    return value


def _require_number(value: Any, where: str, *, positive: bool = False) -> float:
    if not _is_number(value) or not (value > 0 if positive else value >= 0):
        raise ConfigError(f"{where} 必须是{'正' if positive else '非负'}数，收到 {value!r}")
    return float(value)


def _freeze(value: Any) -> Any:
    """递归冻结：dict -> MappingProxyType，list -> tuple。"""
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


def _thaw(value: Any) -> Any:
    """递归解冻：Mapping -> dict，tuple -> list，返回可写入的独立副本。"""
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_thaw(item) for item in value]
    return value


def _with_defaults(entry: Mapping[str, Any]) -> dict[str, Any]:
    """在应用 override 前补齐消融的可选字段，使 ``ablation.0.fusion=...`` 可用。"""
    filled = dict(entry)
    filled.setdefault("fusion", "product")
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
        raise ConfigError(
            f"experiment.seed 必须是 [0, 2**32) 内的整数（供 numpy/torch 使用），收到 {seed!r}"
        )
    return {"name": name, "seed": seed}


def _validate_data(section: dict[str, Any]) -> dict[str, Any]:
    size = section["image_size"]
    if (
        not isinstance(size, list)
        or len(size) != 2
        or not all(_is_int(v) and v > 0 for v in size)
    ):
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
    _require_choice(section["backbone"], ("resnet18",), "model.backbone")
    _require_choice(section["teacher_weights"], ("IMAGENET1K_V1",), "model.teacher_weights")
    if section["student_weights"] is not None:
        raise ConfigError("model.student_weights 必须为 null：Student 每类随机初始化。")
    layers = _require_layer_list(section["layers"], "model.layers")
    return {
        "backbone": section["backbone"],
        "teacher_weights": section["teacher_weights"],
        "student_weights": None,
        "layers": layers,
    }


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
    if (
        not isinstance(betas, list)
        or len(betas) != 2
        or not all(_is_number(b) and 0 <= b < 1 for b in betas)
    ):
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
    min_lr = _require_number(section["min_lr"], "train.min_lr")
    if min_lr > learning_rate:
        raise ConfigError(
            f"train.min_lr ({min_lr}) 不能大于 train.learning_rate ({learning_rate})；"
            "否则余弦退火会反向升高学习率"
        )
    return {
        "epochs": epochs,
        "batch_size": batch_size,
        "drop_last": section["drop_last"],
        "optimizer": section["optimizer"],
        "learning_rate": learning_rate,
        "weight_decay": _require_number(section["weight_decay"], "train.weight_decay"),
        "betas": [float(betas[0]), float(betas[1])],
        "scheduler": section["scheduler"],
        "min_lr": min_lr,
        "amp": section["amp"],
        "num_workers": num_workers,
        "checkpoint_rule": section["checkpoint_rule"],
        "save_every": save_every,
    }


def _validate_eval(section: dict[str, Any]) -> dict[str, Any]:
    batch_size = section["batch_size"]
    if not _is_int(batch_size) or batch_size <= 0:
        raise ConfigError(f"eval.batch_size 必须是正整数，收到 {batch_size!r}")
    if not isinstance(section["amp"], bool):
        raise ConfigError("eval.amp 必须是布尔值。")
    _require_choice(section["fusion"], _FUSIONS, "eval.fusion")
    _require_choice(section["interpolation"], ("bilinear",), "eval.interpolation")
    if section["align_corners"] is not False:
        raise ConfigError("eval.align_corners 必须为 false（课程与 AGENTS.md 固定）。")
    _require_choice(section["image_score"], ("max_after_restore",), "eval.image_score")
    if not isinstance(section["save_raw_maps"], bool):
        raise ConfigError("eval.save_raw_maps 必须是布尔值。")
    return {
        "batch_size": batch_size,
        "amp": section["amp"],
        "fusion": section["fusion"],
        "interpolation": section["interpolation"],
        "align_corners": False,
        "image_score": section["image_score"],
        "save_raw_maps": section["save_raw_maps"],
    }


def _validate_ablation_entry(entry: Any, index: int) -> dict[str, Any]:
    where = f"ablation[{index}]"
    if not isinstance(entry, dict):
        raise ConfigError(f"{where} 必须是映射。")
    unknown = set(entry) - _ABLATION_KEYS
    if unknown:
        raise ConfigError(f"{where} 存在未知字段：{sorted(unknown)}")
    missing = {"name", "categories", "inference_layers"} - set(entry)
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
    fusion = entry.get("fusion", "product")
    _require_choice(fusion, _FUSIONS, f"{where}.fusion")
    reuse = entry.get("reuse_baseline_checkpoint", True)
    if reuse is not True:
        raise ConfigError(f"{where}.reuse_baseline_checkpoint 必须为 true（本项目消融不重新训练）。")
    return {
        "name": name,
        "categories": list(categories),
        "inference_layers": _require_layer_list(entry["inference_layers"], f"{where}.inference_layers"),
        "fusion": fusion,
        "reuse_baseline_checkpoint": True,
    }


def _validate_ablations(raw: Any) -> list[dict[str, Any]]:
    if raw is None:
        return []
    entries = raw if isinstance(raw, list) else [raw]
    validated = [_validate_ablation_entry(entry, i) for i, entry in enumerate(entries)]
    names = [entry["name"] for entry in validated]
    if len(set(names)) != len(names):
        raise ConfigError(f"ablation 名称重复：{names}")
    return validated


# ---------------------------------------------------------------- 规范化与哈希

def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256(canonical: str) -> str:
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Config:
    """校验后的完整配置。``training_config_sha256`` 不含 eval/ablation。

    内部保存递归冻结的映射；对外属性返回深拷贝，调用方修改返回值不会
    影响配置或其哈希。
    """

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

    def ablation_config_sha256(self, ablation_name: str) -> str:
        """消融哈希：推理规则 + 该消融定义（同一基线下不同消融互不相同）。"""
        return _sha256(_canonical({"eval": self.eval, "ablation": self.ablation(ablation_name)}))

    def ablation(self, name: str) -> dict[str, Any]:
        for entry in self.ablations:
            if entry["name"] == name:
                return entry
        raise ConfigError(f"未登记的消融：{name!r}；已登记 {[a['name'] for a in self.ablations]}")

    def training_payload(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "data": self.data,
            "model": self.model,
            "train": self.train,
        }

    def effective(self) -> dict[str, Any]:
        """写入 config.resolved.yaml 的最终有效配置，含框架默认值。"""
        return {
            "experiment": self.experiment,
            "data": self.data,
            "model": self.model,
            "train": self.train,
            "eval": self.eval,
            "ablations": list(self.ablations),
            "effective": {
                "optimizer": {
                    "name": self.train["optimizer"],
                    "lr": self.train["learning_rate"],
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


def validate_config(raw: Mapping[str, Any]) -> Config:
    """校验原始配置字典，返回 Config；不读取文件。"""
    if not isinstance(raw, Mapping):
        raise ConfigError("配置根节点必须是映射。")
    allowed_top = {"experiment", "data", "model", "train", "eval", "ablation"}
    unknown = set(raw) - allowed_top
    if unknown:
        raise ConfigError(f"配置顶层存在未知段：{sorted(unknown)}")
    experiment = _validate_experiment(_require_section(raw, "experiment", _EXPERIMENT_KEYS))
    data = _validate_data(_require_section(raw, "data", _DATA_KEYS))
    model = _validate_model(_require_section(raw, "model", _MODEL_KEYS))
    train = _validate_train(_require_section(raw, "train", _TRAIN_KEYS))
    eval_section = _validate_eval(_require_section(raw, "eval", _EVAL_KEYS))
    ablations = _validate_ablations(raw.get("ablation"))
    for entry in ablations:
        extra = set(entry["inference_layers"]) - set(model["layers"])
        if extra:
            raise ConfigError(
                f"消融 {entry['name']!r} 的推理层 {sorted(extra)} 不在训练层 {model['layers']} 中"
            )
    training_hash = _sha256(
        _canonical({"seed": experiment["seed"], "data": data, "model": model, "train": train})
    )
    return Config(
        _payload=_freeze(
            {
                "experiment": experiment,
                "data": data,
                "model": model,
                "train": train,
                "eval": eval_section,
                "ablations": ablations,
            }
        ),
        training_config_sha256=training_hash,
    )


# ---------------------------------------------------------------- 读取与 override

_ALLOWED_OVERRIDE_ROOTS = {"experiment", "data", "model", "train", "eval", "ablation"}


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
    """把 CLI override 合入原始配置；校验仍由 :func:`validate_config` 统一执行。"""
    merged = yaml.safe_load(yaml.safe_dump(dict(raw)))  # 深拷贝，避免修改调用方对象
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
    """读取 YAML、应用 override、校验并返回 Config。"""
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
    """写出最终有效配置（含哈希与框架默认值）。"""
    with open(path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(config.effective(), handle, sort_keys=False, allow_unicode=True)
