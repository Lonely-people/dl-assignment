"""像素 AUROC 工作进程：独立进程计算并写出结果。

父进程完成推理后把 float32 异常图与 bool mask 落盘，本进程读取、调用课程
``metrics.pixel_auroc`` 与 ``metrics.image_auroc``，写出 JSON。进程退出后像素
内存全部归还，避免 15 类同时驻留内存。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from metrics import image_auroc
from stfpm.pixel_auroc import ScoreHistogram


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--request", required=True, help="包含图像分数与异常图/mask 路径的 JSON")
    parser.add_argument("--output", required=True, help="结果 JSON 输出路径")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    request = json.loads(Path(args.request).read_text(encoding="utf-8"))
    pairs = request["pairs"]
    if not pairs:
        print("错误：没有任何样本对", file=sys.stderr)
        return 1
    # 逐张读入并累加到唯一分数直方图：峰值内存与唯一分数个数相关，
    # 而不是像素总数。结果与课程 metrics.pixel_auroc 逐位一致。
    histogram = ScoreHistogram()
    for index, pair in enumerate(pairs):
        anomaly_map = np.load(pair["map"], allow_pickle=False)
        mask = np.load(pair["mask"], allow_pickle=False)
        if anomaly_map.shape != mask.shape:
            print(f"错误：第 {index} 对形状不一致 {anomaly_map.shape} != {mask.shape}", file=sys.stderr)
            return 1
        if anomaly_map.dtype != np.float32:
            print(f"错误：第 {index} 张异常图 dtype 为 {anomaly_map.dtype}，要求 float32", file=sys.stderr)
            return 1
        if mask.dtype != np.bool_:
            print(f"错误：第 {index} 张 mask dtype 为 {mask.dtype}，要求 bool", file=sys.stderr)
            return 1
        if not np.isfinite(anomaly_map).all():
            print(f"错误：第 {index} 张异常图含 NaN/Inf", file=sys.stderr)
            return 1
        histogram.add(anomaly_map.ravel(), mask.ravel())
    result = {
        "category": request["category"],
        "image_auroc": float(image_auroc(np.asarray(request["labels"]), np.asarray(request["scores"]))),
        "pixel_auroc": float(histogram.finalise()),
        "n_samples": len(pairs),
        "pixel_auroc_backend": "mergeable_histogram",
    }
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
