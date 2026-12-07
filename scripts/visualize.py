"""从已保存的预测生成展示图；不进行推理或改动评分产物。"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path, PurePosixPath

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from stfpm.constants import CATEGORIES
from stfpm.data import load_mask


def render(experiment_dir: Path, data_root: Path, category: str, sample_ids: list[str], output_dir: Path) -> int:
    index = experiment_dir / category / "prediction_index.csv"
    with index.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    by_id = {row["sample_id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("预测索引含重复 sample_id")
    if not sample_ids:
        raise ValueError("请用 --sample-id 指定至少一个已有预测")
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError("sample_id 重复")
    items = []
    for sample_id in sample_ids:
        parts = PurePosixPath(sample_id).parts
        if len(parts) != 4 or parts[:2] != (category, "test") or any(p in (".", "..") for p in parts):
            raise ValueError(f"无效 sample_id: {sample_id}")
        if sample_id not in by_id:
            raise ValueError(f"索引中没有 {sample_id}")
        row = by_id[sample_id]
        map_path = experiment_dir / category / "maps" / "test" / parts[2] / (Path(parts[3]).stem + ".npy")
        if not map_path.is_file():
            raise FileNotFoundError(f"原始异常图不可用，可能已归档：{map_path}")
        anomaly = np.load(map_path, allow_pickle=False)
        hw = (int(row["orig_h"]), int(row["orig_w"]))
        if anomaly.shape != hw or anomaly.dtype != np.float32 or not np.isfinite(anomaly).all():
            raise ValueError(f"异常图尺寸、类型或数值无效：{sample_id}")
        with Image.open(data_root.joinpath(*parts)) as im:
            image = np.asarray(im.convert("RGB"))
        if image.shape[:2] != hw:
            raise ValueError(f"原图尺寸不符：{sample_id}")
        label = int(row["label"])
        if label not in (0, 1) or (parts[2] == "good") != (label == 0):
            raise ValueError(f"标签不符：{sample_id}")
        mask = np.zeros(hw, dtype=bool) if label == 0 else load_mask(
            data_root / category / "ground_truth" / parts[2] / (Path(parts[3]).stem + "_mask.png"), hw, sample_id=sample_id
        )
        items.append((sample_id, image, mask, anomaly))
    vmin = min(0.0, min(float(item[3].min()) for item in items))
    vmax = max(float(item[3].max()) for item in items)
    if vmax <= vmin:
        vmax = vmin + 1.0
    output_dir.mkdir(parents=True, exist_ok=True)
    for sample_id, image, mask, anomaly in items:
        destination = output_dir / (sample_id.replace("/", "__") + ".png")
        if destination.exists():
            raise FileExistsError(f"拒绝覆盖已有展示图：{destination}")
        fig, axes = plt.subplots(1, 4, figsize=(14, 4), constrained_layout=True)
        axes[0].imshow(image); axes[0].set_title("Original")
        axes[1].imshow(mask, cmap="gray", vmin=0, vmax=1); axes[1].set_title("Ground truth")
        heat = axes[2].imshow(anomaly, cmap="inferno", vmin=vmin, vmax=vmax); axes[2].set_title("Raw anomaly map")
        axes[3].imshow(image); axes[3].imshow(anomaly, cmap="inferno", vmin=vmin, vmax=vmax, alpha=0.5); axes[3].set_title("Overlay")
        for ax in axes:
            ax.axis("off")
        fig.colorbar(heat, ax=axes[2:], label="Anomaly score (shared scale)")
        fig.suptitle(sample_id)
        fig.savefig(destination, dpi=120)
        plt.close(fig)
    return len(items)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--category", choices=CATEGORIES, required=True)
    parser.add_argument("--sample-id", action="append", default=[])
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if Path(args.experiment_id).name != args.experiment_id or args.experiment_id in (".", ".."):
        parser.error("无效 experiment-id")
    try:
        count = render(args.runs_dir / args.experiment_id, args.data_root, args.category, args.sample_id, args.output_dir)
    except (OSError, ValueError, KeyError) as exc:
        print(f"可视化失败：{exc}", file=sys.stderr)
        return 2
    print(f"已生成 {count} 张展示图；共享色标仅适用于本次选取的样本。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
