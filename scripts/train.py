"""训练入口。

用法::

    uv run python -m scripts.train --config configs/stfpm.yaml --data-root /path/to/mvtec_ad \
        --category bottle --experiment-id stfpm_base
    # 短训练冒烟（产物标记 SMOKE_ONLY，禁止作为正式 checkpoint）
    uv run python -m scripts.train ... --smoke
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from stfpm.config import Config, ConfigError, load_config
from stfpm.constants import CATEGORIES
from stfpm.data import DataError
from stfpm.locking import LockError, verify_lock
from stfpm.trainer import TrainingError, train_category
from stfpm.utils import collect_env, write_json

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "stfpm.yaml"
DEFAULT_RUNS_DIR = REPO_ROOT / "runs"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--category", choices=CATEGORIES)
    parser.add_argument("--all", action="store_true", help="依次训练全部类别（与 --category 互斥）")
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--runs-dir", default=str(DEFAULT_RUNS_DIR))
    parser.add_argument("--device", default=None)
    parser.add_argument("--smoke", action="store_true", help="固定 1 epoch 冒烟，产物标记 SMOKE_ONLY")
    parser.add_argument(
        "--locked",
        action="store_true",
        help="正式训练：要求 runs/<experiment>/experiment_lock.json 且配置一致",
    )
    parser.add_argument("--resume", action="store_true", help="从已有的 last.pt 继续")
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="a.b.c=value",
        help="CLI 配置覆盖；先合并再校验与哈希",
    )
    return parser


def validate_experiment_id(experiment_id: str) -> str:
    """拒绝路径穿越与空白；允许字母、数字、`.`、`_`、`-`（如 exp.v1）。"""
    if (
        not experiment_id
        or experiment_id in (".", "..")
        or ".." in experiment_id
        or any(c in experiment_id for c in "/\\")
        or any(c.isspace() for c in experiment_id)
    ):
        raise ConfigError(f"experiment-id 非法：{experiment_id!r}")
    return experiment_id


def resolve_run_dir(runs_dir: Path, experiment_id: str, category: str) -> Path:
    validate_experiment_id(experiment_id)
    return runs_dir / experiment_id / category


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if bool(args.category) == bool(args.all):
        print("错误：--category 与 --all 必须且只能指定一个。", file=sys.stderr)
        return 2
    overrides = list(args.override)
    if args.smoke:
        overrides.append("train.epochs=1")
    try:
        config = load_config(args.config, overrides)
    except ConfigError as exc:
        print(f"配置错误：{exc}", file=sys.stderr)
        return 2

    categories = CATEGORIES if args.all else (args.category,)
    runs_dir = Path(args.runs_dir)
    if args.locked:
        if args.smoke:
            print("错误：--locked 与 --smoke 不能同时使用。", file=sys.stderr)
            return 2
        try:
            verify_lock(config, REPO_ROOT, runs_dir / args.experiment_id)
        except LockError as exc:
            print(f"锁定校验失败：{exc}", file=sys.stderr)
            return 2
    exit_code = 0
    for category in categories:
        run_dir = resolve_run_dir(runs_dir, args.experiment_id, category)
        checkpoint = run_dir / "checkpoints" / "last.pt"
        resume_from = None
        if checkpoint.exists():
            saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
            if saved.get("completed"):
                print(f"跳过 {category}：已完成 {checkpoint}", file=sys.stderr)
                exit_code = 1
                continue
            if not args.resume:
                print(f"跳过 {category}：存在未完成 checkpoint，请用 --resume", file=sys.stderr)
                exit_code = 1
                continue
            resume_from = checkpoint
        try:
            run_dir.mkdir(parents=True, exist_ok=True)
            if not (run_dir / "config.resolved.yaml").exists():
                from stfpm.config import dump_resolved

                dump_resolved(config, str(run_dir / "config.resolved.yaml"))
            if not (run_dir / "env.json").exists():
                write_json(run_dir / "env.json", collect_env(data_root=args.data_root))
            result = train_category(
                config,
                args.data_root,
                category,
                run_dir,
                device=args.device,
                smoke=args.smoke,
                resume_from=resume_from,
                existing_run=resume_from is not None,
            )
        except (TrainingError, DataError, FileNotFoundError) as exc:
            print(f"[{category}] 训练失败：{exc}", file=sys.stderr)
            exit_code = 1
            continue
        print(
            f"[{category}] 完成 {result.epochs_completed}/{result.total_epochs} epochs，"
            f"最终损失 {result.final_total_loss:.6f}，checkpoint {result.checkpoint_path}"
            + ("（SMOKE_ONLY）" if result.smoke_only else "")
        )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
