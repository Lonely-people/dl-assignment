"""评测入口。

用法::

    uv run python -m scripts.evaluate --config configs/stfpm.yaml --data-root /path/to/mvtec_ad \
        --category bottle --experiment-id stfpm_base
    uv run python -m scripts.evaluate ... --all

正式评价要求 checkpoint 已完成预定训练轮数且不是 SMOKE_ONLY。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from stfpm.config import ConfigError, load_config
from stfpm.constants import CATEGORIES
from stfpm.data import DataError
from stfpm.evaluator import EvaluationError, evaluate_category
from stfpm.locking import LockError, verify_checkpoint_manifest, verify_lock

from scripts.train import validate_experiment_id

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "stfpm.yaml"
DEFAULT_RUNS_DIR = REPO_ROOT / "runs"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--category", choices=CATEGORIES)
    parser.add_argument("--all", action="store_true", help="依次评测全部类别（互斥）")
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--runs-dir", default=str(DEFAULT_RUNS_DIR))
    parser.add_argument("--device", default=None)
    parser.add_argument("--override", action="append", default=[], metavar="a.b.c=value")
    parser.add_argument(
        "--skip-manifest",
        action="store_true",
        help="仅供内部 fixture 测试：跳过冻结清单校验（正式实验禁止使用）",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if bool(args.category) == bool(args.all):
        print("错误：--category 与 --all 必须且只能指定一个。", file=sys.stderr)
        return 2
    try:
        config = load_config(args.config, args.override)
    except ConfigError as exc:
        print(f"配置错误：{exc}", file=sys.stderr)
        return 2

    try:
        validate_experiment_id(args.experiment_id)
    except ConfigError as exc:
        print(f"参数错误：{exc}", file=sys.stderr)
        return 2
    categories = CATEGORIES if args.all else (args.category,)
    runs_dir = Path(args.runs_dir)
    experiment_dir = runs_dir / args.experiment_id
    try:
        verify_lock(config, REPO_ROOT, experiment_dir)
    except LockError as exc:
        print(f"锁定校验失败：{exc}", file=sys.stderr)
        return 2
    exit_code = 0
    for category in categories:
        run_dir = runs_dir / args.experiment_id / category
        checkpoint = run_dir / "checkpoints" / "last.pt"
        if not checkpoint.exists():
            print(f"跳过 {category}：缺少 {checkpoint}", file=sys.stderr)
            exit_code = 1
            continue
        # 正式评测必须校验 checkpoint 与冻结清单一致；仅内部 fixture 可显式跳过。
        if args.skip_manifest:
            print(f"[{category}] 警告：已跳过冻结清单校验（仅限 fixture）", file=sys.stderr)
        else:
            try:
                verify_checkpoint_manifest(experiment_dir, category)
            except LockError as exc:
                print(f"[{category}] checkpoint 清单校验失败：{exc}", file=sys.stderr)
                exit_code = 1
                continue
        try:
            metrics = evaluate_category(
                config,
                args.data_root,
                category,
                checkpoint,
                run_dir,
                device=args.device,
                require_completed=True,
            )
        except (EvaluationError, DataError, RuntimeError) as exc:
            print(f"[{category}] 评测失败：{exc}", file=sys.stderr)
            exit_code = 1
            continue
        print(
            f"[{category}] Image AUROC={metrics['image_auroc']:.4f} "
            f"Pixel AUROC={metrics['pixel_auroc']:.4f} "
            f"(good={metrics['n_test_good']}, anomaly={metrics['n_test_anomaly']})"
        )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
