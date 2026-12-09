"""单类别评测：推理、按 sample_id 配对 mask、调用课程指标。

约束（AGENTS.md §7 / §4.4）：

- 图像可按固定尺寸批量前向；mask 不进入 DataLoader，按 ``sample_id`` 单独加载。
- 每个类别的 ``pixel_auroc`` 在独立子进程中计算，进程退出即归还像素内存。
- 异常图恢复原尺寸后取 max 作为图像分数；保存 float32 ``.npy`` 原始分数。
- 只调用课程 ``metrics.image_auroc`` / ``metrics.pixel_auroc``，不改写指标定义。
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from metrics import image_auroc, pixel_auroc

from .anomaly_map import fuse_anomaly_maps, restore_and_score
from .config import Config
from .data import EvalMetadata, MVTecEvalDataset, collate_eval_batch
from .locking import verify_checkpoint_identity
from .model import Student, Teacher, teacher_from_checkpoint
from .utils import Timer, cuda_memory_stats, resolve_device, sha256_file, write_json


class EvaluationError(RuntimeError):
    """评测输入不完整、shape/配对不符或 checkpoint 不可用。"""


@dataclass
class SamplePrediction:
    sample_id: str
    label: int
    orig_hw: tuple[int, int]
    image_score: float
    map_path: str
    mask_relpath: str | None


@dataclass
class CategoryPrediction:
    """一个类别全部测试图的预测；像素数据只在当前进程内短暂存在。"""

    category: str
    metadata: list[EvalMetadata] = field(default_factory=list)
    image_scores: list[float] = field(default_factory=list)
    maps: list[np.ndarray] = field(default_factory=list)
    masks: list[np.ndarray] = field(default_factory=list)

    def check_complete(self, *, maps_on_disk: bool = False) -> None:
        n = len(self.metadata)
        if n == 0:
            raise EvaluationError(f"{self.category}: 没有任何测试样本")
        names = ("image_scores", "masks") if maps_on_disk else ("image_scores", "maps", "masks")
        for name in names:
            if len(getattr(self, name)) != n:
                raise EvaluationError(
                    f"{self.category}: {name} 数量 {len(getattr(self, name))} != metadata {n}"
                )
        if len({meta.sample_id for meta in self.metadata}) != n:
            raise EvaluationError(f"{self.category}: sample_id 重复")


def load_checkpoint(path: str | Path, *, require_completed: bool) -> dict[str, Any]:
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise EvaluationError(f"checkpoint 不存在：{checkpoint_path}")
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if require_completed and not payload.get("completed", False):
        raise EvaluationError(
            f"checkpoint 未完成预定训练轮数（epoch={payload.get('epoch')}），拒绝正式评价"
        )
    if payload.get("smoke_only", False):
        raise EvaluationError("SMOKE_ONLY checkpoint 不能用于正式评价")
    return payload


def build_student_from_checkpoint(
    checkpoint: dict[str, Any], category: str, device: torch.device
) -> Student:
    if checkpoint.get("category") != category:
        raise EvaluationError(
            f"checkpoint 类别 {checkpoint.get('category')!r} != 评测类别 {category!r}"
        )
    student = Student()
    student.load_state_dict(checkpoint["student_state_dict"])
    student.to(device)
    student.eval()
    return student


@torch.inference_mode()
def predict_category(
    teacher: Teacher,
    student: Student,
    dataset: MVTecEvalDataset,
    config: Config,
    *,
    device: torch.device,
    layers: tuple[str, ...],
    fusion: str,
    map_dir: Path | None,
    batch_size: int,
) -> CategoryPrediction:
    """对当前类别全部测试图推理，返回同序的预测与 mask（同序收集，不依赖 batch 顺序）。"""
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,  # 评测不并行读图，避免 mask/图顺序问题
        collate_fn=collate_eval_batch,
    )
    teacher.eval()
    student.eval()
    prediction = CategoryPrediction(category=dataset.category)
    for images, metadata in loader:
        images = images.to(device)
        teacher_features = teacher(images)
        student_features = student(images)
        fused = fuse_anomaly_maps(
            teacher_features, student_features, layers, config.image_size, fusion=fusion
        )
        for index, meta in enumerate(metadata):
            anomaly_map, score = restore_and_score(fused[index : index + 1], meta.orig_hw)
            if anomaly_map.shape != meta.orig_hw:
                raise EvaluationError(
                    f"{meta.sample_id}: 异常图 {anomaly_map.shape} != 原尺寸 {meta.orig_hw}"
                )
            if anomaly_map.dtype != np.float32:
                raise EvaluationError(f"{meta.sample_id}: 异常图 dtype 不是 float32")
            mask = dataset.load_mask(meta.sample_id)
            if mask.shape != meta.orig_hw:
                raise EvaluationError(
                    f"{meta.sample_id}: mask {mask.shape} != 原尺寸 {meta.orig_hw}"
                )
            if meta.label == 0 and mask.any():
                raise EvaluationError(f"{meta.sample_id}: 正常图 mask 非全零")
            if meta.label == 1 and not mask.any():
                raise EvaluationError(f"{meta.sample_id}: 异常图 mask 全零")
            map_path = ""
            if map_dir is not None:
                relative = Path(meta.sample_id).relative_to(dataset.category)
                target = map_dir / relative.with_suffix(".npy")
                target.parent.mkdir(parents=True, exist_ok=True)
                np.save(target, anomaly_map)
                map_path = str(target)
            prediction.metadata.append(meta)
            prediction.image_scores.append(float(score))
            prediction.maps.append(anomaly_map)
            prediction.masks.append(mask)
    prediction.check_complete()
    return prediction


def compute_metrics(prediction: CategoryPrediction) -> dict[str, float]:
    labels = np.array([meta.label for meta in prediction.metadata], dtype=np.int64)
    scores = np.array(prediction.image_scores, dtype=np.float64)
    return {
        "image_auroc": float(image_auroc(labels, scores)),
        "pixel_auroc": float(pixel_auroc(prediction.masks, prediction.maps)),
    }


def run_pixel_auroc_subprocess(
    prediction: CategoryPrediction,
    output_dir: Path,
    *,
    python: str | None = None,
    timeout: float | None = None,
    saved_maps_dir: Path | None = None,
) -> dict[str, Any]:
    """把像素数组写入磁盘，在独立子进程中计算 pixel AUROC 与 image AUROC。

    父进程只读取子进程写出的 JSON；像素数据在子进程退出后全部归还。
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    maps_dir = output_dir / "pixel_maps"
    masks_dir = output_dir / "pixel_masks"
    index: list[dict[str, Any]] = []
    # 若推理阶段已写出原始异常图（save_raw_maps），直接复用，避免再存一份副本。
    reuse_from = saved_maps_dir if saved_maps_dir is not None else None
    # 以 metadata 为唯一驱动：maps 可能已被调用方提前释放（复用磁盘上的 maps）。
    for position, (meta, mask) in enumerate(zip(prediction.metadata, prediction.masks)):
        if reuse_from is not None:
            relative = Path(meta.sample_id).relative_to(prediction.category)
            map_path = reuse_from / relative.with_suffix(".npy")
            if not map_path.is_file():
                raise EvaluationError(f"复用的异常图不存在：{map_path}")
        else:
            safe = meta.sample_id.replace("/", "__")
            map_path = maps_dir / f"{safe}.npy"
            map_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(map_path, np.ascontiguousarray(prediction.maps[position], dtype=np.float32))
        safe = meta.sample_id.replace("/", "__")
        mask_path = masks_dir / f"{safe}.npy"
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(mask_path, np.ascontiguousarray(mask, dtype=bool))
        index.append({"map": str(map_path), "mask": str(mask_path)})
    request = {
        "category": prediction.category,
        "labels": [meta.label for meta in prediction.metadata],
        "scores": [float(score) for score in prediction.image_scores],
        "pairs": index,
    }
    request_path = output_dir / "request.json"
    result_path = output_dir / "result.json"
    write_json(request_path, request)
    command = [
        python or sys.executable,
        "-m",
        "scripts.metric_worker",
        "--request",
        str(request_path),
        "--output",
        str(result_path),
    ]
    repo_root = Path(__file__).resolve().parents[1]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            # 子进程需从仓库根导入 stfpm/scripts/metrics。
            cwd=repo_root,
        )
        if completed.returncode != 0:
            raise EvaluationError(
                f"像素 AUROC 子进程失败（exit {completed.returncode}）："
                f"{completed.stderr.strip()[-2000:]}"
            )
        return json.loads(result_path.read_text(encoding="utf-8"))
    finally:
        # 临时像素副本用完即删，避免每类额外占用数 GiB 磁盘。
        shutil.rmtree(maps_dir, ignore_errors=True)
        shutil.rmtree(masks_dir, ignore_errors=True)


def evaluate_category(
    config: Config,
    data_root: str | Path,
    category: str,
    checkpoint_path: str | Path,
    run_dir: str | Path,
    *,
    device: str | None = None,
    layers: tuple[str, ...] | None = None,
    fusion: str | None = None,
    require_completed: bool = True,
    subprocess_timeout: float | None = None,
    teacher: Teacher | None = None,
    ablation_config_sha256: str | None = None,
) -> dict[str, Any]:
    """单类别正式评测：推理 → 子进程算指标 → 写 metrics.json / prediction_index.csv。"""
    run_path = Path(run_dir)
    # 子进程需要能 import stfpm/scripts：以仓库根为工作目录。
    try:
        import metrics as _metrics

        metrics_path = Path(_metrics.__file__).resolve()
    except ImportError as exc:  # pragma: no cover
        raise EvaluationError(f"无法导入课程 metrics.py：{exc}") from exc

    checkpoint = load_checkpoint(checkpoint_path, require_completed=require_completed)
    # 正式评测：checkpoint 必须属于当前实验与配置，且不是测试用随机 Teacher。
    verify_checkpoint_identity(checkpoint, config, category)
    torch_device = resolve_device(device)
    eval_config = config.eval
    use_layers = tuple(layers if layers is not None else config.layers)
    use_fusion = fusion if fusion is not None else eval_config["fusion"]

    # Teacher 必须与训练时一致：从 checkpoint 记录的来源重建，默认加载
    # ImageNet 预训练；测试 fixture 用显式随机 Teacher 时走同一接口。
    if teacher is None:
        teacher = teacher_from_checkpoint(checkpoint)
    teacher.to(torch_device)
    student = build_student_from_checkpoint(checkpoint, category, torch_device)

    dataset = MVTecEvalDataset(data_root, category, config.image_size)
    counts = dataset.counts()
    run_path.mkdir(parents=True, exist_ok=True)
    map_dir = run_path / "maps" if eval_config["save_raw_maps"] else None

    timer = Timer()
    timer.start("inference")
    prediction = predict_category(
        teacher,
        student,
        dataset,
        config,
        device=torch_device,
        layers=use_layers,
        fusion=use_fusion,
        map_dir=map_dir,
        batch_size=int(eval_config["batch_size"]),
    )
    inference_seconds = timer.stop("inference")

    timer.start("metrics")
    # 若已保存原始异常图，worker 直接从磁盘读取；此时先释放父进程内存副本，
    # 避免子进程峰值期间父进程仍占用全类像素。
    reuse_dir = map_dir if map_dir is not None else None
    if reuse_dir is not None:
        prediction.maps.clear()
    result = run_pixel_auroc_subprocess(
        prediction,
        run_path / "subprocess",
        timeout=subprocess_timeout,
        saved_maps_dir=reuse_dir,
    )
    metrics_seconds = timer.stop("metrics")

    metrics_payload: dict[str, Any] = {
        "method": "STFPM",
        "category": category,
        "image_auroc": float(result["image_auroc"]),
        "pixel_auroc": float(result["pixel_auroc"]),
        "n_train": checkpoint.get("n_train"),
        "n_test_good": counts["test_good"],
        "n_test_anomaly": counts["test_anomaly"],
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "training_config_sha256": checkpoint.get("training_config_sha256"),
        "ablation_config_sha256": ablation_config_sha256,
        "status": "COMPLETED",
        "seed": config.seed,
        "device": str(torch_device),
        "layers": list(use_layers),
        "fusion": use_fusion,
        "inference_seconds": inference_seconds,
        "metrics_seconds": metrics_seconds,
        "cuda_memory": cuda_memory_stats(torch_device),
        "metrics_module": str(metrics_path),
    }
    write_json(run_path / "metrics.json", metrics_payload)

    index_path = run_path / "prediction_index.csv"
    with open(index_path, "w", encoding="utf-8", newline="") as handle:
        import csv

        writer = csv.writer(handle)
        writer.writerow(["sample_id", "label", "orig_h", "orig_w", "image_score", "map_path", "mask_relpath"])
        for meta, score in zip(prediction.metadata, prediction.image_scores):
            map_path = ""
            if map_dir is not None:
                relative = Path(meta.sample_id).relative_to(category)
                map_path = str(map_dir / relative.with_suffix(".npy"))
            writer.writerow(
                [
                    meta.sample_id,
                    meta.label,
                    meta.orig_hw[0],
                    meta.orig_hw[1],
                    repr(float(score)),
                    map_path,
                    str(meta.mask_path) if meta.mask_path is not None else "",
                ]
            )
    # 释放像素数据；metrics.json 已落盘。
    prediction.maps.clear()
    prediction.masks.clear()
    return metrics_payload
