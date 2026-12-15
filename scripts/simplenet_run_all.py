"""按阶段驱动 SimpleNet 正式流程：plan / lock / train / seal-checkpoints / evaluate / ablation。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

from simplenet.config import ConfigError, dump_resolved, load_config
from simplenet.locking import (
    LockError,
    seal_checkpoints,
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
    parser.add_argument(
        "--baseline-runs-dir",
        default=None,
        help="当配置启用 baseline 复用时，基线实验所在目录（默认同 --runs-dir）",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--resume", action="store_true", help="train 阶段中断后续跑")
    parser.add_argument(
        "--confirm-plan",
        action="store_true",
        help="lock 阶段要求显式确认：只在学生审阅 plan 后使用",
    )
    return parser


def _resolve_checkpoint_source(
    config,
    experiment_dir: Path,
    *,
    runs_dir: Path,
    baseline_runs_dir: str | None,
) -> Path:
    if config.baseline is None:
        return experiment_dir
    base_root = Path(baseline_runs_dir) if baseline_runs_dir is not None else runs_dir
    return base_root / config.baseline["experiment_id"]


def stage_plan(config, experiment_dir: Path) -> int:
    experiment_dir.mkdir(parents=True, exist_ok=True)
    ablation_plans = []
    for entry in config.ablations:
        item = {
            "name": entry["name"],
            "categories": entry["categories"],
            "gaussian_sigma": entry["gaussian_sigma"],
            "ablation_config_sha256": config.ablation_config_sha256(entry["name"]),
        }
        if "memory" in entry:
            item["memory"] = entry["memory"]
        ablation_plans.append(item)
    plan = {
        "method": "SimpleNet",
        "experiment_id": config.name,
        "seed": config.seed,
        "training_config_sha256": config.training_config_sha256,
        "categories": list(config.categories),
        "model": config.model,
        "epochs": config.train["epochs"],
        "batch_size": config.train["batch_size"],
        "checkpoint_rule": config.train["checkpoint_rule"],
        "eval_rule": config.eval,
        "baseline": config.baseline,
        "ablations": ablation_plans,
        "status": "AWAITING_STUDENT_CONFIRMATION",
    }
    target = write_json(experiment_dir / "experiment_plan.json", plan)
    print(f"计划写入 {target}；请学生审阅后使用 --stage lock --confirm-plan 锁定。")
    return 0


def stage_lock(config, experiment_dir: Path, *, confirmed: bool) -> int:
    if not confirmed:
        print("错误：lock 阶段需要 --confirm-plan（学生已确认计划）。", file=sys.stderr)
        return 2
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


def _evaluate_locked(
    config,
    data_root: str,
    experiment_dir: Path,
    device,
    *,
    checkpoint_root: Path,
) -> int:
    from simplenet.evaluator import evaluate_category

    try:
        verify_lock(config, REPO_ROOT, experiment_dir)
    except LockError as exc:
        print(f"锁定校验失败：{exc}", file=sys.stderr)
        return 2
    exit_code = 0
    for category in config.categories:
        run_dir = experiment_dir / category
        checkpoint = checkpoint_root / category / "checkpoints" / "last.pt"
        if not checkpoint.exists():
            print(f"跳过 {category}：缺少 checkpoint {checkpoint}", file=sys.stderr)
            exit_code = 1
            continue
        try:
            verify_checkpoint_manifest(checkpoint_root, category)
        except LockError as exc:
            print(f"[{category}] 清单校验失败：{exc}", file=sys.stderr)
            exit_code = 1
            continue
        try:
            if config.baseline is not None:
                run_dir.mkdir(parents=True, exist_ok=True)
                if not (run_dir / "config.resolved.yaml").exists():
                    dump_resolved(config, str(run_dir / "config.resolved.yaml"))
            metrics = evaluate_category(
                config, data_root, category, checkpoint, run_dir, device=device
            )
        except (EvaluationError, RuntimeError) as exc:
            print(f"[{category}] 评测失败：{exc}", file=sys.stderr)
            exit_code = 1
            continue
        print(
            f"[{category}] Image={metrics['image_auroc']:.4f} Pixel={metrics['pixel_auroc']:.4f}"
        )
    return exit_code


def _run_ablations(
    config,
    data_root: str,
    experiment_dir: Path,
    device,
    *,
    checkpoint_root: Path,
) -> int:
    from simplenet.evaluator import evaluate_category

    try:
        verify_lock(config, REPO_ROOT, experiment_dir)
    except LockError as exc:
        print(f"锁定校验失败：{exc}", file=sys.stderr)
        return 2
    manifest_path = checkpoint_root / "checkpoint_manifest.json"
    if not manifest_path.exists():
        print("错误：消融复用基线 checkpoint，先运行 seal-checkpoints。", file=sys.stderr)
        return 2
    exit_code = 0
    for entry in config.ablations:
        name = entry["name"]
        ablation_dir = experiment_dir / "ablations" / name
        for category in entry["categories"]:
            baseline_checkpoint = checkpoint_root / category / "checkpoints" / "last.pt"
            try:
                verify_checkpoint_manifest(checkpoint_root, category)
            except LockError as exc:
                print(f"[{name}/{category}] 清单校验失败：{exc}", file=sys.stderr)
                exit_code = 1
                continue
            run_dir = ablation_dir / category
            run_dir.mkdir(parents=True, exist_ok=True)
            record = {
                "ablation": entry,
                "baseline_experiment_id": (
                    config.baseline["experiment_id"] if config.baseline is not None else config.name
                ),
                "baseline_training_config_sha256": config.training_config_sha256,
                "ablation_config_sha256": config.ablation_config_sha256(name),
                "baseline_checkpoint_sha256": sha256_file(baseline_checkpoint),
            }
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
                    memory_overrides=entry.get("memory"),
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
    runs_dir = Path(args.runs_dir)
    experiment_dir = runs_dir / args.experiment_id
    checkpoint_root = _resolve_checkpoint_source(
        config, experiment_dir, runs_dir=runs_dir, baseline_runs_dir=args.baseline_runs_dir
    )
    if args.stage == "plan":
        return stage_plan(config, experiment_dir)
    if args.stage == "lock":
        return stage_lock(config, experiment_dir, confirmed=args.confirm_plan)
    if args.stage == "train":
        if config.baseline is not None:
            print("错误：当前配置启用了 baseline checkpoint 复用，不支持 --stage train。", file=sys.stderr)
            return 2
        return _train_locked(config, args.data_root, experiment_dir, args.device, args.resume)
    if args.stage == "seal-checkpoints":
        if config.baseline is not None:
            print("错误：当前配置启用了 baseline checkpoint 复用，无需 seal-checkpoints。", file=sys.stderr)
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
        return _evaluate_locked(
            config, args.data_root, experiment_dir, args.device, checkpoint_root=checkpoint_root
        )
    if args.stage == "ablation":
        return _run_ablations(
            config, args.data_root, experiment_dir, args.device, checkpoint_root=checkpoint_root
        )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
