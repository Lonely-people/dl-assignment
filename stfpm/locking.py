"""实验锁定门禁（AGENTS.md §8.4）。

正式测试前必须：

1. 写出计划（不含测试表现）；
2. 锁定最终有效配置 + 课程指标哈希 + 代码版本；
3. 主方法训练完成后冻结 checkpoint 清单（SHA-256）。

未锁定的实验不得进入正式训练/评测。人工 fixture 走独立测试入口，不设可绕过门禁
的通用开关。
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

from .config import Config
from .constants import CATEGORIES
from .utils import sha256_file, write_json

LOCK_FILENAME = "experiment_lock.json"
LOCK_VERSION = 1


class LockError(RuntimeError):
    """锁定文件缺失、不匹配或清单被篡改。"""


def metrics_sha256(repo_root: Path) -> str:
    return sha256_file(repo_root / "metrics.py")


def git_revision(repo_root: Path) -> dict[str, Any]:
    """记录 HEAD 与工作区是否干净；不要求仓库有远端。"""
    def _run(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=repo_root, capture_output=True, text=True, check=False
        ).stdout.strip()

    commit = _run("rev-parse", "HEAD")
    status = _run("status", "--porcelain")
    return {"commit": commit, "dirty": bool(status), "status_lines": status.splitlines()[:20]}


def source_sha256(repo_root: Path) -> str:
    """源码快照哈希：把 stfpm/ 与 scripts/ 下 .py 的内容与相对路径按序哈希。"""
    digest = hashlib.sha256()
    for directory in ("stfpm", "scripts"):
        base = repo_root / directory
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
    payload["ablations"] = {
        entry["name"]: {
            "categories": entry["categories"],
            "inference_layers": entry["inference_layers"],
            "fusion": entry["fusion"],
            "reuse_baseline_checkpoint": entry["reuse_baseline_checkpoint"],
            "ablation_config_sha256": config.ablation_config_sha256(entry["name"]),
        }
        for entry in (config.ablations if include_ablations else ())
    }
    return payload


def write_lock(config: Config, repo_root: Path, experiment_dir: Path) -> Path:
    """生成并写出实验锁定文件；已存在时拒绝覆盖（锁定后不可重新生成）。"""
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
) -> dict[str, Any]:
    """校验配置、指标文件与源码是否仍与锁定一致。"""
    lock = load_lock(experiment_dir)
    if lock.get("experiment_id") != config.name:
        raise LockError(f"锁定实验 {lock.get('experiment_id')!r} != 当前实验 {config.name!r}")
    if lock.get("training_config_sha256") != config.training_config_sha256:
        raise LockError("当前训练配置哈希与锁定文件不符；正式训练不得在锁定后修改训练配置")
    if check_metrics and lock.get("metrics_sha256") != metrics_sha256(repo_root):
        raise LockError("课程 metrics.py 已变化，与锁定记录不符；请重新评估是否需要显式更新锁定")
    if check_source and lock.get("source_sha256") != source_sha256(repo_root):
        raise LockError("项目源码已变化，与锁定记录不符；正式实验前请重新锁定")
    # eval 推理规则与 ablation 定义同样属于锁定内容：锁定后改动它们会改变正式结果。
    if lock.get("eval_rule") != config.eval:
        raise LockError("当前 eval 推理规则与锁定文件不符；锁定后不得修改融合/插值/评分方式")
    locked_ablations = lock.get("ablations", {})
    current_ablations = {
        entry["name"]: {
            "categories": entry["categories"],
            "inference_layers": entry["inference_layers"],
            "fusion": entry["fusion"],
            "reuse_baseline_checkpoint": entry["reuse_baseline_checkpoint"],
            "ablation_config_sha256": config.ablation_config_sha256(entry["name"]),
        }
        for entry in config.ablations
    }
    if locked_ablations != current_ablations:
        raise LockError("当前 ablation 定义与锁定文件不符；锁定后不得增删或修改消融")
    return lock


def seal_checkpoints(
    experiment_dir: Path,
    categories: list[str],
    *,
    config: Config,
    repo_root: Path,
) -> Path:
    """冻结 checkpoint 清单：要求锁存在，逐类校验身份与完成状态并记录 SHA-256。"""
    from .evaluator import load_checkpoint

    lock = verify_lock(config, repo_root, experiment_dir)
    entries: dict[str, Any] = {}
    missing: list[str] = []
    for category in categories:
        checkpoint_path = experiment_dir / category / "checkpoints" / "last.pt"
        if not checkpoint_path.is_file():
            missing.append(category)
            continue
        payload = load_checkpoint(checkpoint_path, require_completed=True)
        if payload.get("experiment_id") != config.name:
            raise LockError(
                f"{category}: checkpoint 实验 {payload.get('experiment_id')!r} != {config.name!r}"
            )
        if payload.get("training_config_sha256") != config.training_config_sha256:
            raise LockError(f"{category}: checkpoint 训练配置哈希与锁定不符")
        teacher_source = payload.get("teacher", {}).get("source")
        if teacher_source == "random/unit-test-only":
            raise LockError(f"{category}: 拒绝冻结测试用随机 Teacher 的 checkpoint")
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
            "experiment_id": config.name,
            "training_config_sha256": config.training_config_sha256,
            "lock_sha256": sha256_file(experiment_dir / LOCK_FILENAME),
            "categories": entries,
        },
    )
    return target


def verify_checkpoint_identity(
    checkpoint: dict[str, Any], config: Config, category: str
) -> None:
    """正式评测前校验 checkpoint 属于当前实验与锁定配置，且 Teacher 不是测试权重。"""
    if checkpoint.get("category") != category:
        raise LockError(
            f"checkpoint 类别 {checkpoint.get('category')!r} != {category!r}"
        )
    if checkpoint.get("experiment_id") != config.name:
        raise LockError(
            f"checkpoint 实验 {checkpoint.get('experiment_id')!r} != {config.name!r}"
        )
    if checkpoint.get("training_config_sha256") != config.training_config_sha256:
        raise LockError("checkpoint 训练配置哈希与当前锁定配置不符")
    if checkpoint.get("teacher", {}).get("source") == "random/unit-test-only":
        raise LockError("拒绝用测试用随机 Teacher 的 checkpoint 做正式评测")


def verify_checkpoint_manifest(experiment_dir: Path, category: str) -> str:
    """评测前确认 checkpoint 与冻结清单一致，返回其 SHA-256。"""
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
        raise LockError(
            f"{category}: checkpoint SHA-256 {actual} 与冻结清单 {entry['sha256']} 不符"
        )
    return actual
