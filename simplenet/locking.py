"""SimpleNet 实验锁定与 checkpoint 清单门禁。

遵循课程防泄漏规则：
1. 正式训练/评测前必须完成 plan 与 lock，生成 ``experiment_lock.json``；
2. 全部 15 类训练完成后冻结 ``checkpoint_manifest.json``（SHA-256）；
3. 正式评测拒绝未锁定实验、未完成/SMOKE_ONLY checkpoint 或测试用随机骨干。
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

from stfpm.constants import CATEGORIES
from stfpm.utils import sha256_file, write_json

from .config import Config
from .model import RANDOM_BACKBONE_SOURCE

LOCK_FILENAME = "experiment_lock.json"
LOCK_VERSION = 1


class LockError(RuntimeError):
    """锁定文件缺失、不匹配或 checkpoint 清单被篡改。"""


def metrics_sha256(repo_root: Path) -> str:
    return sha256_file(repo_root / "metrics.py")


def git_revision(repo_root: Path) -> dict[str, Any]:
    def _run(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=repo_root, capture_output=True, text=True, check=False
        ).stdout.strip()

    commit = _run("rev-parse", "HEAD")
    status = _run("status", "--porcelain")
    return {"commit": commit, "dirty": bool(status), "status_lines": status.splitlines()[:20]}


def source_sha256(repo_root: Path) -> str:
    """源码快照哈希：覆盖 simplenet/、共享数据与工具 stfpm/ 及 scripts/ 下的 .py 文件。"""
    digest = hashlib.sha256()
    for directory in ("simplenet", "stfpm", "scripts"):
        base = repo_root / directory
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.py")):
            relative = path.relative_to(repo_root).as_posix()
            digest.update(relative.encode("utf-8"))
            digest.update(b"\0")
            digest.update(path.read_bytes())
            digest.update(b"\0")
    return digest.hexdigest()


def build_lock_payload(config: Config, repo_root: Path, *, include_ablations: bool = True) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "lock_version": LOCK_VERSION,
        "method": "SimpleNet",
        "experiment_id": config.name,
        "seed": config.seed,
        "training_config_sha256": config.training_config_sha256,
        "effective_config": config.effective(),
        "metrics_sha256": metrics_sha256(repo_root),
        "metrics_path": str((repo_root / "metrics.py").resolve()),
        "source_sha256": source_sha256(repo_root),
        "git": git_revision(repo_root),
        "categories": list(CATEGORIES),
        "checkpoint_rule": config.train["checkpoint_rule"],
        "epochs": config.train["epochs"],
        "eval_rule": config.eval,
    }
    if config.baseline is not None:
        payload["baseline"] = config.baseline
    payload["ablations"] = {
        entry["name"]: _ablation_record(entry, config)
        for entry in (config.ablations if include_ablations else ())
    }
    return payload


def _ablation_record(entry: dict[str, Any], config: Config) -> dict[str, Any]:
    """消融条目的锁定记录；``tta`` 只在条目声明时写入，兼容无 TTA 的旧锁定文件。"""
    record = {
        "categories": entry["categories"],
        "gaussian_sigma": entry["gaussian_sigma"],
        "reuse_baseline_checkpoint": entry["reuse_baseline_checkpoint"],
        "ablation_config_sha256": config.ablation_config_sha256(entry["name"]),
    }
    if "tta" in entry:
        record["tta"] = entry["tta"]
    return record


def write_lock(config: Config, repo_root: Path, experiment_dir: Path) -> Path:
    target = experiment_dir / LOCK_FILENAME
    if target.exists():
        raise LockError(f"已存在锁定文件，拒绝覆盖：{target}")
    experiment_dir.mkdir(parents=True, exist_ok=True)
    payload = build_lock_payload(config, repo_root)
    write_json(target, payload)
    return target


def load_lock(experiment_dir: Path) -> dict[str, Any]:
    target = experiment_dir / LOCK_FILENAME
    if not target.is_file():
        raise LockError(f"缺少锁定文件 {target}；正式训练/评测前必须完成 lock 阶段")
    return json.loads(target.read_text(encoding="utf-8"))


def verify_lock(
    config: Config,
    repo_root: Path,
    experiment_dir: Path,
    *,
    check_metrics: bool = True,
    check_source: bool = True,
    check_baseline: bool = True,
) -> dict[str, Any]:
    lock = load_lock(experiment_dir)
    if lock.get("method") != "SimpleNet":
        raise LockError(f"锁定方法 {lock.get('method')!r} != 'SimpleNet'")
    if lock.get("experiment_id") != config.name:
        raise LockError(f"锁定实验 {lock.get('experiment_id')!r} != 当前实验 {config.name!r}")
    if lock.get("training_config_sha256") != config.training_config_sha256:
        raise LockError("当前训练配置哈希与锁定文件不符；正式训练不得在锁定后修改训练配置")
    if check_metrics and lock.get("metrics_sha256") != metrics_sha256(repo_root):
        raise LockError("课程 metrics.py 已变化，与锁定记录不符")
    if check_source and lock.get("source_sha256") != source_sha256(repo_root):
        raise LockError("项目源码已变化，与锁定记录不符；正式实验前请重新锁定")
    if lock.get("eval_rule") != config.eval:
        raise LockError("当前 eval 推理规则与锁定文件不符；锁定后不得修改插值/平滑/评分方式")
    if lock.get("baseline") != config.baseline:
        raise LockError("当前 baseline 声明与锁定文件不符；不得在锁定后更换复用的基线实验")
    locked_ablations = lock.get("ablations", {})
    current_ablations = {
        entry["name"]: _ablation_record(entry, config) for entry in config.ablations
    }
    if locked_ablations != current_ablations:
        raise LockError("当前 ablation 定义与锁定文件不符；锁定后不得增删或修改消融")
    if check_baseline and config.baseline is not None:
        verify_baseline_experiment(config, repo_root, experiment_dir)
    return lock


def verify_baseline_experiment(
    config: Config, repo_root: Path, experiment_dir: Path
) -> dict[str, Any]:
    """校验 ``baseline`` 段指向的已锁定实验：清单存在、哈希一致、checkpoint 完整。

    复用基线 checkpoint 的推理消融不得造成"基线身份不明"的结果；这里只做只读
    校验，不复制或改写基线产物。
    """
    baseline = config.baseline
    assert baseline is not None
    baseline_dir = experiment_dir.parent / baseline["experiment_id"]
    if not baseline_dir.is_dir():
        raise LockError(f"baseline 实验目录不存在：{baseline_dir}")
    baseline_lock_path = baseline_dir / LOCK_FILENAME
    manifest_path = baseline_dir / "checkpoint_manifest.json"
    if not baseline_lock_path.is_file():
        raise LockError(f"baseline 实验缺少锁定文件：{baseline_lock_path}")
    if not manifest_path.is_file():
        raise LockError(f"baseline 实验缺少 checkpoint 清单：{manifest_path}")
    baseline_lock = json.loads(baseline_lock_path.read_text(encoding="utf-8"))
    if baseline_lock.get("method") != "SimpleNet":
        raise LockError(f"baseline 锁定方法 {baseline_lock.get('method')!r} != 'SimpleNet'")
    if baseline_lock.get("experiment_id") != baseline["experiment_id"]:
        raise LockError(
            f"baseline 锁定文件实验 {baseline_lock.get('experiment_id')!r} "
            f"!= 配置 {baseline['experiment_id']!r}"
        )
    if baseline_lock.get("metrics_sha256") != metrics_sha256(repo_root):
        raise LockError("baseline 锁定记录中的课程 metrics.py 哈希与当前文件不符")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("lock_sha256") != sha256_file(baseline_lock_path):
        raise LockError("baseline checkpoint 清单不是由基线锁定文件生成")
    if manifest.get("training_config_sha256") != baseline_lock.get("training_config_sha256"):
        raise LockError("baseline checkpoint 清单的训练配置哈希与基线锁定文件不符")
    for category in baseline["categories"]:
        entry = manifest.get("categories", {}).get(category)
        if entry is None:
            raise LockError(f"baseline checkpoint 清单中没有类别 {category!r}")
        checkpoint_path = baseline_dir / category / "checkpoints" / "last.pt"
        if not checkpoint_path.is_file():
            raise LockError(f"baseline 类别 {category!r} 的 checkpoint 不存在：{checkpoint_path}")
        if not entry.get("completed", False):
            raise LockError(f"baseline 类别 {category!r} 的 checkpoint 未完成")
        actual = sha256_file(checkpoint_path)
        if actual != entry["sha256"]:
            raise LockError(
                f"baseline 类别 {category!r} 的 checkpoint SHA-256 与冻结清单不符"
            )
    return baseline_lock


def seal_checkpoints(
    experiment_dir: Path,
    categories: list[str],
    *,
    config: Config,
    repo_root: Path,
) -> Path:
    from stfpm.evaluator import load_checkpoint

    verify_lock(config, repo_root, experiment_dir)
    entries: dict[str, Any] = {}
    missing: list[str] = []
    for category in categories:
        checkpoint_path = experiment_dir / category / "checkpoints" / "last.pt"
        if not checkpoint_path.is_file():
            missing.append(category)
            continue
        payload = load_checkpoint(checkpoint_path, require_completed=True)
        if payload.get("method") != "SimpleNet":
            raise LockError(f"{category}: checkpoint 方法 {payload.get('method')!r} != 'SimpleNet'")
        if payload.get("experiment_id") != config.name:
            raise LockError(
                f"{category}: checkpoint 实验 {payload.get('experiment_id')!r} != {config.name!r}"
            )
        if payload.get("training_config_sha256") != config.training_config_sha256:
            raise LockError(f"{category}: checkpoint 训练配置哈希与锁定不符")
        backbone_source = payload.get("backbone", {}).get("source")
        if backbone_source == RANDOM_BACKBONE_SOURCE:
            raise LockError(f"{category}: 拒绝冻结测试用随机骨干的 checkpoint")
        entries[category] = {
            "path": str(checkpoint_path),
            "sha256": sha256_file(checkpoint_path),
            "epoch": payload.get("epoch"),
            "completed": payload.get("completed", False),
            "training_config_sha256": payload.get("training_config_sha256"),
        }
    if missing:
        raise LockError(f"以下类别缺少可用 checkpoint，不能冻结清单：{missing}")
    target = experiment_dir / "checkpoint_manifest.json"
    write_json(
        target,
        {
            "version": 1,
            "method": "SimpleNet",
            "experiment_id": config.name,
            "training_config_sha256": config.training_config_sha256,
            "lock_sha256": sha256_file(experiment_dir / LOCK_FILENAME),
            "categories": entries,
        },
    )
    return target


def verify_checkpoint_identity(
    checkpoint: dict[str, Any],
    config: Config,
    category: str,
    *,
    experiment_id: str | None = None,
    training_config_sha256: str | None = None,
) -> None:
    """校验 checkpoint 身份；复用基线 checkpoint 时传入基线身份覆盖本实验身份。"""
    expected_experiment = config.name if experiment_id is None else experiment_id
    expected_training = (
        config.training_config_sha256
        if training_config_sha256 is None
        else training_config_sha256
    )
    if checkpoint.get("method") != "SimpleNet":
        raise LockError(f"checkpoint 方法 {checkpoint.get('method')!r} != 'SimpleNet'")
    if checkpoint.get("category") != category:
        raise LockError(f"checkpoint 类别 {checkpoint.get('category')!r} != {category!r}")
    if checkpoint.get("experiment_id") != expected_experiment:
        raise LockError(
            f"checkpoint 实验 {checkpoint.get('experiment_id')!r} != {expected_experiment!r}"
        )
    if checkpoint.get("training_config_sha256") != expected_training:
        raise LockError("checkpoint 训练配置哈希与预期配置不符")
    if checkpoint.get("backbone", {}).get("source") == RANDOM_BACKBONE_SOURCE:
        raise LockError("拒绝用测试用随机骨干的 checkpoint 做正式评测")


def verify_checkpoint_manifest(experiment_dir: Path, category: str) -> str:
    manifest_path = experiment_dir / "checkpoint_manifest.json"
    if not manifest_path.is_file():
        raise LockError(f"缺少 checkpoint 清单 {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("lock_sha256") != sha256_file(experiment_dir / LOCK_FILENAME):
        raise LockError("checkpoint 清单不是由当前锁定文件生成，拒绝评测")
    entry = manifest.get("categories", {}).get(category)
    if entry is None:
        raise LockError(f"checkpoint 清单中没有类别 {category!r}")
    checkpoint_path = experiment_dir / category / "checkpoints" / "last.pt"
    actual = sha256_file(checkpoint_path)
    if actual != entry["sha256"]:
        raise LockError(f"{category}: checkpoint SHA-256 {actual} 与冻结清单 {entry['sha256']} 不符")
    return actual
