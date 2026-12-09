"""SimpleNet 单类别评测：推理、按 sample_id 配对 mask、独立子进程调用课程指标。"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch.utils.data import DataLoader

from stfpm.data import MVTecEvalDataset, collate_eval_batch
from stfpm.evaluator import (
    CategoryPrediction,
    EvaluationError,
    load_checkpoint,
    run_pixel_auroc_subprocess,
)
from stfpm.utils import Timer, cuda_memory_stats, resolve_device, sha256_file, write_json

from .anomaly_map import restore_and_score, upsample_anomaly_map
from .config import Config
from .locking import verify_checkpoint_identity
from .model import BackboneExtractor, SimpleNet, backbone_from_checkpoint, build_simplenet
from .tta import TTASpec, predict_with_tta

# 原始 TTA 默认参数，用于"基线未启用 TTA 但消融覆盖了参数"的情形。
_TTA_DEFAULTS: dict[str, Any] = {
    "enabled": True,
    "alpha": 0.5,
    "penalty": 0.5,
    "brightness_factors": [0.95, 1.05],
    "horizontal_flip": False,
    "vertical_flip": False,
}


def _merge_tta_config(
    base: Mapping[str, Any] | None, override: Mapping[str, Any]
) -> dict[str, Any]:
    """把消融条目的 TTA 覆盖合并到基线 TTA 配置上并强制启用。"""
    merged = dict(_TTA_DEFAULTS if base is None else dict(base))
    merged.update(dict(override))
    merged["enabled"] = True
    return merged


def build_simplenet_from_checkpoint(
    checkpoint: dict[str, Any],
    config: Config,
    category: str,
    device: torch.device,
    *,
    backbone: BackboneExtractor | None = None,
) -> SimpleNet:
    if checkpoint.get("category") != category:
        raise EvaluationError(
            f"checkpoint 类别 {checkpoint.get('category')!r} != 评测类别 {category!r}"
        )
    extractor = backbone if backbone is not None else backbone_from_checkpoint(checkpoint)
    model_cfg = config.model
    if extractor.backbone_name != model_cfg["backbone"]:
        raise EvaluationError(
            f"骨干网络 {extractor.backbone_name!r} != 配置 {model_cfg['backbone']!r}"
        )
    model = build_simplenet(
        backbone_name=model_cfg["backbone"],
        layers=model_cfg["layers"],
        patch_size=model_cfg["patch_size"],
        adapter_dim=model_cfg["adapter_dim"],
        adapter_bias=model_cfg["adapter_bias"],
        discriminator_hidden_dim=model_cfg["discriminator_hidden_dim"],
        discriminator_norm=model_cfg.get("discriminator_norm", "batchnorm"),
        noise_std=model_cfg["noise_std"],
        mix_noise=model_cfg["mix_noise"],
        backbone=extractor,
    )
    model.adapter.load_state_dict(checkpoint["adapter_state_dict"])
    model.discriminator.load_state_dict(checkpoint["discriminator_state_dict"])
    model.to(device)
    model.eval()
    return model


@torch.inference_mode()
def predict_category(
    model: SimpleNet,
    dataset: MVTecEvalDataset,
    config: Config,
    *,
    device: torch.device,
    gaussian_sigma: float,
    map_dir: Path | None,
    batch_size: int,
    tta_spec: TTASpec | None = None,
) -> CategoryPrediction:
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_eval_batch,
    )
    model.eval()
    prediction = CategoryPrediction(category=dataset.category)
    for images, metadata in loader:
        images = images.to(device)
        # TTA 只作用于原始 patch 级分数图；上采样、平滑与图像级池化保持原流程。
        if tta_spec is None:
            patch_scores = model.predict_patch_scores(images)
        else:
            patch_scores = predict_with_tta(model.predict_patch_scores, images, tta_spec)
        upsampled = upsample_anomaly_map(
            patch_scores, config.image_size, gaussian_sigma=gaussian_sigma
        )
        for index, meta in enumerate(metadata):
            anomaly_map, score = restore_and_score(upsampled[index : index + 1], meta.orig_hw)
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
            if map_dir is not None:
                relative = Path(meta.sample_id).relative_to(dataset.category)
                target = map_dir / relative.with_suffix(".npy")
                target.parent.mkdir(parents=True, exist_ok=True)
                np.save(target, anomaly_map)
            prediction.metadata.append(meta)
            prediction.image_scores.append(float(score))
            prediction.maps.append(anomaly_map)
            prediction.masks.append(mask)
    prediction.check_complete()
    return prediction


def evaluate_category(
    config: Config,
    data_root: str | Path,
    category: str,
    checkpoint_path: str | Path,
    run_dir: str | Path,
    *,
    device: str | None = None,
    gaussian_sigma: float | None = None,
    require_completed: bool = True,
    subprocess_timeout: float | None = None,
    backbone: BackboneExtractor | None = None,
    ablation_config_sha256: str | None = None,
    tta_spec: TTASpec | None = None,
    tta_override: Mapping[str, Any] | None = None,
    checkpoint_experiment_id: str | None = None,
    checkpoint_training_config_sha256: str | None = None,
) -> dict[str, Any]:
    run_path = Path(run_dir)
    try:
        import metrics as _metrics

        metrics_path = Path(_metrics.__file__).resolve()
    except ImportError as exc:  # pragma: no cover
        raise EvaluationError(f"无法导入课程 metrics.py：{exc}") from exc

    checkpoint = load_checkpoint(checkpoint_path, require_completed=require_completed)
    verify_checkpoint_identity(
        checkpoint,
        config,
        category,
        experiment_id=checkpoint_experiment_id,
        training_config_sha256=checkpoint_training_config_sha256,
    )
    torch_device = resolve_device(device)
    eval_config = config.eval
    use_sigma = float(eval_config["gaussian_sigma"] if gaussian_sigma is None else gaussian_sigma)
    if tta_spec is None and tta_override is not None:
        tta_spec = TTASpec.from_config(_merge_tta_config(config.tta, tta_override))
    elif tta_spec is not None and tta_override is not None:
        raise EvaluationError("tta_spec 与 tta_override 不能同时指定")
    elif tta_spec is None and config.tta is not None:
        tta_spec = TTASpec.from_config(config.tta)

    model = build_simplenet_from_checkpoint(
        checkpoint, config, category, torch_device, backbone=backbone
    )
    dataset = MVTecEvalDataset(data_root, category, config.image_size)
    counts = dataset.counts()
    run_path.mkdir(parents=True, exist_ok=True)
    map_dir = run_path / "maps" if eval_config["save_raw_maps"] else None

    timer = Timer()
    timer.start("inference")
    prediction = predict_category(
        model,
        dataset,
        config,
        device=torch_device,
        gaussian_sigma=use_sigma,
        map_dir=map_dir,
        batch_size=int(eval_config["batch_size"]),
        tta_spec=tta_spec,
    )
    inference_seconds = timer.stop("inference")

    timer.start("metrics")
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
        "method": "SimpleNet",
        "category": category,
        "image_auroc": float(result["image_auroc"]),
        "pixel_auroc": float(result["pixel_auroc"]),
        "n_train": checkpoint.get("n_train"),
        "n_test_good": counts["test_good"],
        "n_test_anomaly": counts["test_anomaly"],
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "training_config_sha256": config.training_config_sha256,
        "checkpoint_training_config_sha256": checkpoint.get("training_config_sha256"),
        "checkpoint_experiment_id": checkpoint.get("experiment_id"),
        "ablation_config_sha256": ablation_config_sha256,
        "status": "COMPLETED",
        "seed": config.seed,
        "device": str(torch_device),
        "backbone": config.model["backbone"],
        "layers": list(config.layers),
        "noise_std": config.model["noise_std"],
        "gaussian_sigma": use_sigma,
        "tta": tta_spec.as_config() if tta_spec is not None else {"enabled": False},
        "inference_seconds": inference_seconds,
        "metrics_seconds": metrics_seconds,
        "cuda_memory": cuda_memory_stats(torch_device),
        "metrics_module": str(metrics_path),
    }
    write_json(run_path / "metrics.json", metrics_payload)

    index_path = run_path / "prediction_index.csv"
    with open(index_path, "w", encoding="utf-8", newline="") as handle:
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
    prediction.maps.clear()
    prediction.masks.clear()
    return metrics_payload
