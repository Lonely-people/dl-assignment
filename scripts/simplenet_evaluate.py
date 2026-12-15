"""SimpleNet 单类或全类正式评测入口。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from simplenet.config import ConfigError, load_config
from simplenet.evaluator import evaluate_category
from simplenet.locking import LockError, verify_checkpoint_manifest, verify_lock
from stfpm.constants import CATEGORIES
from stfpm.data import DataError
from stfpm.evaluator import EvaluationError

from scripts.train import validate_experiment_id

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "simplenet.yaml"
DEFAULT_RUNS_DIR = REPO_ROOT / "runs"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--category", choices=CATEGORIES)
    parser.add_argument("--all", action="store_true", help="依次评测全部类别（互斥）")
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--runs-dir", default=str(DEFAULT_RUNS_DIR))
    parser.add_argument(
        "--baseline-runs-dir",
        default=None,
        help="当配置启用 baseline 复用时，基线实验所在目录（默认同 --runs-dir）",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--override", action="append", default=[], metavar="a.b.c=value")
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

    categories = config.categories if args.all else (args.category,)
    runs_dir = Path(args.runs_dir)
    experiment_dir = runs_dir / args.experiment_id
    checkpoint_root = (
        (Path(args.baseline_runs_dir) if args.baseline_runs_dir is not None else runs_dir)
        / config.baseline["experiment_id"]
        if config.baseline is not None
        else experiment_dir
    )
    try:
        verify_lock(config, REPO_ROOT, experiment_dir)
    except LockError as exc:
        print(f"锁定校验失败：{exc}", file=sys.stderr)
        return 2

    exit_code = 0
    for category in categories:
        run_dir = experiment_dir / category
        checkpoint = checkpoint_root / category / "checkpoints" / "last.pt"
        if not checkpoint.exists():
            print(f"跳过 {category}：缺少 {checkpoint}", file=sys.stderr)
            exit_code = 1
            continue
        try:
            verify_checkpoint_manifest(checkpoint_root, category)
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
