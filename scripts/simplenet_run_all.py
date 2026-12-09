"""按阶段驱动 SimpleNet 正式流程：plan / lock / train / seal-checkpoints / evaluate / ablation。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from simplenet.config import ConfigError, dump_resolved, load_config
from simplenet.locking import (
    LockError,
    seal_checkpoints,
    verify_baseline_experiment,
    verify_checkpoint_manifest,
    verify_lock,
    write_lock,
)
from simplenet.trainer import TrainingError, train_category
from stfpm.constants import CATEGORIES
from stfpm.data import DataError
from stfpm.evaluator import EvaluationError
from stfpm.utils import collect_env, sha256_file, write_json

from scripts.train import validate_experiment_id

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "simplenet.yaml"
DEFAULT_RUNS_DIR = REPO_ROOT / "runs"
STAGES = ("plan", "lock", "train", "seal-checkpoints", "evaluate", "ablation")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", required=True, choices=STAGES)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--runs-dir", default=str(DEFAULT_RUNS_DIR))
    parser.add_argument("--device", default=None)
    parser.add_argument("--resume", action="store_true", help="train 阶段中断后续跑")
    parser.add_argument(
        "--confirm-plan",
        action="store_true",
        help="lock 阶段要求显式确认：只在学生审阅 plan 后使用",
    )
    return parser


def stage_plan(config, experiment_dir: Path) -> int:
    experiment_dir.mkdir(parents=True, exist_ok=True)
    plan = {
        "method": "SimpleNet",
        "experiment_id": config.name,
        "seed": config.seed,
        "training_config_sha256": config.training_config_sha256,
        "categories": list(CATEGORIES),
        "model": config.model,
        "epochs": config.train["epochs"],
        "batch_size": config.train["batch_size"],
        "checkpoint_rule": config.train["checkpoint_rule"],
        "eval_rule": config.eval,
        "baseline": config.baseline,
        "ablations": [
            {
                "name": entry["name"],
                "categories": entry["categories"],
                "gaussian_sigma": entry["gaussian_sigma"],
                "tta": entry.get("tta"),
                "ablation_config_sha256": config.ablation_config_sha256(entry["name"]),
            }
            for entry in config.ablations
        ],
        "status": "AWAITING_STUDENT_CONFIRMATION",
    }
    target = write_json(experiment_dir / "experiment_plan.json", plan)
    print(f"计划写入 {target}；请学生审阅后使用 --stage lock --confirm-plan 锁定。")
    return 0


def stage_lock(config, experiment_dir: Path, *, confirmed: bool) -> int:
    if not confirmed:
        print("错误：lock 阶段需要 --confirm-plan（学生已确认计划）。", file=sys.stderr)
        return 2
    # 复用基线实验时先只读校验基线，避免生成一个指向不完整基线的锁定文件。
    if config.baseline is not None:
        try:
            verify_baseline_experiment(config, REPO_ROOT, experiment_dir)
        except LockError as exc:
            print(f"baseline 校验失败：{exc}", file=sys.stderr)
            return 1
    try:
        path = write_lock(config, REPO_ROOT, experiment_dir)
    except LockError as exc:
        print(f"锁定失败：{exc}", file=sys.stderr)
        return 1
    print(f"已锁定：{path}")
    verify_lock(config, REPO_ROOT, experiment_dir)
    print("锁定文件自检通过。")
    return 0


def _train_locked(config, data_root: str, experiment_dir: Path, device, resume: bool) -> int:
    try:
        verify_lock(config, REPO_ROOT, experiment_dir)
    except LockError as exc:
        print(f"锁定校验失败：{exc}", file=sys.stderr)
        return 2
    exit_code = 0
    for category in CATEGORIES:
        run_dir = experiment_dir / category
        checkpoint = run_dir / "checkpoints" / "last.pt"
        resume_from = None
        if checkpoint.exists():
            payload = __import__("torch").load(checkpoint, map_location="cpu", weights_only=False)
            if payload.get("completed"):
                print(f"跳过 {category}：已完成")
                continue
            if not resume:
                print(f"跳过 {category}：存在未完成 checkpoint，请加 --resume", file=sys.stderr)
                exit_code = 1
                continue
            resume_from = checkpoint
        try:
            run_dir.mkdir(parents=True, exist_ok=True)
            if not (run_dir / "config.resolved.yaml").exists():
                dump_resolved(config, str(run_dir / "config.resolved.yaml"))
            if not (run_dir / "env.json").exists():
                write_json(run_dir / "env.json", collect_env(data_root=data_root))
            train_category(
                config,
                data_root,
                category,
                run_dir,
                device=device,
                resume_from=resume_from,
                existing_run=resume_from is not None,
            )
        except (TrainingError, DataError, FileNotFoundError) as exc:
            print(f"[{category}] 训练失败：{exc}", file=sys.stderr)
            exit_code = 1
    return exit_code


def _evaluate_locked(config, data_root: str, experiment_dir: Path, device) -> int:
    from simplenet.evaluator import evaluate_category

    try:
        verify_lock(config, REPO_ROOT, experiment_dir)
    except LockError as exc:
        print(f"锁定校验失败：{exc}", file=sys.stderr)
        return 2
    # 复用基线实验（仅推理变体）：checkpoint 与前置指标都来自 baseline 实验。
    if config.baseline is not None:
        source_dir = experiment_dir.parent / config.baseline["experiment_id"]
        source_label = config.baseline["experiment_id"]
        baseline_lock = json.loads(
            (source_dir / "experiment_lock.json").read_text(encoding="utf-8")
        )
        source_training = baseline_lock["training_config_sha256"]
        evaluate_categories = list(config.baseline["categories"])
    else:
        source_dir = experiment_dir
        source_label = config.name
        source_training = config.training_config_sha256
        evaluate_categories = list(CATEGORIES)
    exit_code = 0
    for category in evaluate_categories:
        run_dir = experiment_dir / category
        checkpoint = source_dir / category / "checkpoints" / "last.pt"
        if not checkpoint.exists():
            print(f"跳过 {category}：缺少 checkpoint", file=sys.stderr)
            exit_code = 1
            continue
        try:
            verify_checkpoint_manifest(source_dir, category)
        except LockError as exc:
            print(f"[{category}] 清单校验失败：{exc}", file=sys.stderr)
            exit_code = 1
            continue
        try:
            metrics = evaluate_category(
                config,
                data_root,
                category,
                checkpoint,
                run_dir,
                device=device,
                checkpoint_experiment_id=source_label,
                checkpoint_training_config_sha256=source_training,
            )
        except (EvaluationError, RuntimeError) as exc:
            print(f"[{category}] 评测失败：{exc}", file=sys.stderr)
            exit_code = 1
            continue
        print(
            f"[{category}] Image={metrics['image_auroc']:.4f} Pixel={metrics['pixel_auroc']:.4f}"
        )
    return exit_code


def _run_ablations(config, data_root: str, experiment_dir: Path, device) -> int:
    from simplenet.evaluator import evaluate_category

    try:
        verify_lock(config, REPO_ROOT, experiment_dir)
    except LockError as exc:
        print(f"锁定校验失败：{exc}", file=sys.stderr)
        return 2
    # 消融复用的 checkpoint 来源：默认本实验自身，声明 baseline 时用已锁定基线实验。
    if config.baseline is not None:
        source_dir = experiment_dir.parent / config.baseline["experiment_id"]
        source_label = config.baseline["experiment_id"]
        baseline_lock = json.loads(
            (source_dir / "experiment_lock.json").read_text(encoding="utf-8")
        )
        source_training = baseline_lock["training_config_sha256"]
    else:
        source_dir = experiment_dir
        source_label = config.name
        source_training = config.training_config_sha256
    manifest_path = source_dir / "checkpoint_manifest.json"
    if not manifest_path.exists():
        print(
            f"错误：消融复用 {source_label} 的 checkpoint，但缺少 {manifest_path}；先运行 seal-checkpoints。",
            file=sys.stderr,
        )
        return 2
    exit_code = 0
    for entry in config.ablations:
        name = entry["name"]
        ablation_dir = experiment_dir / "ablations" / name
        for category in entry["categories"]:
            baseline_checkpoint = source_dir / category / "checkpoints" / "last.pt"
            try:
                verify_checkpoint_manifest(source_dir, category)
            except LockError as exc:
                print(f"[{name}/{category}] 清单校验失败：{exc}", file=sys.stderr)
                exit_code = 1
                continue
            run_dir = ablation_dir / category
            run_dir.mkdir(parents=True, exist_ok=True)
            record = {
                "ablation": entry,
                "baseline_experiment_id": source_label,
                "baseline_training_config_sha256": config.training_config_sha256,
                "ablation_config_sha256": config.ablation_config_sha256(name),
                "baseline_checkpoint_sha256": sha256_file(baseline_checkpoint),
            }
            if config.baseline is not None:
                record["baseline_config_sha256"] = config.baseline
            with open(run_dir / "config.resolved.yaml", "w", encoding="utf-8") as handle:
                yaml.safe_dump(record, handle, sort_keys=False, allow_unicode=True)
            try:
                metrics = evaluate_category(
                    config,
                    data_root,
                    category,
                    baseline_checkpoint,
                    run_dir,
                    device=device,
                    gaussian_sigma=entry["gaussian_sigma"],
                    ablation_config_sha256=config.ablation_config_sha256(name),
                    tta_override=entry.get("tta"),
                    checkpoint_experiment_id=source_label,
                    checkpoint_training_config_sha256=source_training,
                )
            except (EvaluationError, RuntimeError) as exc:
                print(f"[{name}/{category}] 消融失败：{exc}", file=sys.stderr)
                exit_code = 1
                continue
            print(
                f"[{name}/{category}] Image={metrics['image_auroc']:.4f} "
                f"Pixel={metrics['pixel_auroc']:.4f}"
            )
    return exit_code


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = load_config(args.config)
    except ConfigError as exc:
        print(f"配置错误：{exc}", file=sys.stderr)
        return 2
    try:
        validate_experiment_id(args.experiment_id)
    except ConfigError as exc:
        print(f"参数错误：{exc}", file=sys.stderr)
        return 2
    experiment_dir = Path(args.runs_dir) / args.experiment_id
    if args.stage == "plan":
        return stage_plan(config, experiment_dir)
    if args.stage == "lock":
        return stage_lock(config, experiment_dir, confirmed=args.confirm_plan)
    if args.stage == "train":
        if config.baseline is not None:
            print(
                "错误：本配置声明了 baseline（仅推理实验），不训练任何模型；"
                "请使用 --stage evaluate / ablation。",
                file=sys.stderr,
            )
            return 2
        return _train_locked(config, args.data_root, experiment_dir, args.device, args.resume)
    if args.stage == "seal-checkpoints":
        if config.baseline is not None:
            print(
                "错误：仅推理实验复用基线 checkpoint，不应重新冻结清单；"
                "基线的 checkpoint 清单已在基线实验目录中冻结。",
                file=sys.stderr,
            )
            return 2
        try:
            path = seal_checkpoints(
                experiment_dir, list(CATEGORIES), config=config, repo_root=REPO_ROOT
            )
        except LockError as exc:
            print(f"冻结失败：{exc}", file=sys.stderr)
            return 1
        print(f"checkpoint 清单已冻结：{path}")
        return 0
    if args.stage == "evaluate":
        return _evaluate_locked(config, args.data_root, experiment_dir, args.device)
    if args.stage == "ablation":
        return _run_ablations(config, args.data_root, experiment_dir, args.device)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
