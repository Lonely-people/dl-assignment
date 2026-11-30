"""训练数据检查：只扫描 ``<root>/<category>/train/good``。

该脚本用于 P1/P4 阶段确认数据隔离、路径与尺寸，不读取任何 test 图像或
ground_truth mask（AGENTS.md §2.2）。

用法::

    uv run python -m scripts.check_data --data-root /path/to/mvtec_ad --split train --category bottle
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from stfpm.constants import CATEGORIES
from stfpm.data import DataError, MVTecTrainDataset, image_mode, image_orig_hw

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "stfpm.yaml"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root", required=True, help="MVTec AD 根目录（含 15 个类别子目录）")
    parser.add_argument(
        "--split",
        default="train",
        choices=["train"],
        help="检查范围；本项目只允许 train/good（测试集检查属于正式评价阶段）",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--category", choices=CATEGORIES, help="只检查一个类别")
    group.add_argument("--all", action="store_true", help="检查全部 15 类")
    parser.add_argument(
        "--image-size",
        type=int,
        nargs=2,
        metavar=("H", "W"),
        default=None,
        help="预处理目标尺寸（默认使用 configs/stfpm.yaml 的值）",
    )
    return parser


def _resolve_image_size(args: argparse.Namespace) -> tuple[int, int]:
    if args.image_size is not None:
        return int(args.image_size[0]), int(args.image_size[1])
    from stfpm.config import load_config

    return load_config(str(DEFAULT_CONFIG)).image_size


def check_category(root: str, category: str, image_size: tuple[int, int]) -> dict:
    dataset = MVTecTrainDataset(root, category, image_size)
    sizes: Counter = Counter()
    modes: Counter = Counter()
    for path in dataset.paths:
        sizes[image_orig_hw(path)] += 1
        modes[image_mode(path)] += 1
    first = dataset[0]
    expected_hw = f"[3, {image_size[0]}, {image_size[1]}]"
    return {
        "category": category,
        "n_train_good": len(dataset),
        "orig_sizes": {f"{h}x{w}": count for (h, w), count in sorted(sizes.items())},
        "image_modes": dict(modes),
        "sample_tensor_shape": list(first.shape),
        "expected_tensor_shape": expected_hw,
        "tensor_ok": list(first.shape) == [3, image_size[0], image_size[1]],
        "first_sample_id": dataset.sample_ids[0],
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    image_size = _resolve_image_size(args)
    categories = CATEGORIES if args.all else (args.category,)
    results = []
    failed = False
    for category in categories:
        try:
            report = check_category(args.data_root, category, image_size)
        except (DataError, FileNotFoundError, ValueError) as exc:
            failed = True
            results.append({"category": category, "status": "ERROR", "error": str(exc)})
            print(f"[ERROR] {category}: {exc}", file=sys.stderr)
            continue
        report["status"] = "OK" if report.pop("tensor_ok") else "SHAPE_MISMATCH"
        if report["status"] != "OK":
            failed = True
        results.append(report)
        print(
            f"[{report['status']}] {category}: n_train_good={report['n_train_good']} "
            f"sizes={report['orig_sizes']} tensor={report['sample_tensor_shape']}"
        )
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
