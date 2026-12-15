"""SimpleNet 单类别评测：推理、按 sample_id 配对 mask、独立子进程调用课程指标。"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch.utils.data import DataLoader

from stfpm.data import MVTecEvalDataset, MVTecTrainDataset, collate_eval_batch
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
from .memory import (
    CalibrationStats,
    MemoryBank,
    build_memory_bank_and_calibration,
    compute_dual_branch_maps,
    compute_memory_distance,
    compute_peak_region_scores,
)
from .model import BackboneExtractor, SimpleNet, backbone_from_checkpoint, build_simplenet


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


def _resolve_image_score_mode(memory_cfg: Mapping[str, Any]) -> str:
    mode = str(memory_cfg.get("image_score_mode", "legacy"))
    if mode == "legacy":
        return "simplenet_max" if bool(memory_cfg["decouple_image_score"]) else "fused_max"
    if mode not in ("simplenet_max", "fused_max", "consistent_peak_region"):
        raise EvaluationError(f"不支持的 image_score_mode：{mode!r}")
    return mode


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
    memory_bank: MemoryBank | None = None,
    calibration_stats: CalibrationStats | None = None,
    memory_cfg: Mapping[str, Any] | None = None,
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
        batch_image_scores: torch.Tensor | None = None
        score_mode = "simplenet_max"
        if memory_bank is None:
            patch_scores = model.predict_patch_scores(images)
            upsampled_pixel = upsample_anomaly_map(
                patch_scores, config.image_size, gaussian_sigma=gaussian_sigma
            )
            upsampled_image = None
            score_mode = "fused_max"
        else:
            if memory_cfg is None:
                raise EvaluationError("传入 memory_bank 时必须同时提供 memory_cfg")
            features, patch_s = model.predict_features_and_patch_scores(images)
            patch_m = compute_memory_distance(features, memory_bank.features)
            average_map, consistency_map = compute_dual_branch_maps(
                patch_s,
                patch_m,
                calibration_stats,
                calibration=str(memory_cfg["calibration"]),
                fusion_alpha=float(memory_cfg["fusion_alpha"]),
            )
            pixel_fusion = str(memory_cfg.get("pixel_fusion", "average"))
            if pixel_fusion == "consistency":
                patch_pixel = consistency_map
            elif pixel_fusion == "average":
                patch_pixel = average_map
            else:
                raise EvaluationError(f"不支持的 pixel_fusion：{pixel_fusion!r}")
            upsampled_pixel = upsample_anomaly_map(
                patch_pixel, config.image_size, gaussian_sigma=gaussian_sigma
            )
            score_mode = _resolve_image_score_mode(memory_cfg)
            if score_mode == "simplenet_max":
                upsampled_image = upsample_anomaly_map(
                    patch_s, config.image_size, gaussian_sigma=gaussian_sigma
                )
            elif score_mode == "consistent_peak_region":
                upsampled_image = None
                batch_image_scores, _, _, _ = compute_peak_region_scores(
                    average_map,
                    consistency_map,
                    peak_weight=float(memory_cfg.get("peak_weight", 0.5)),
                    topk=memory_cfg.get("region_topk"),
                    topk_ratio=float(memory_cfg.get("region_topk_ratio", 0.01)),
                )
            else:
                upsampled_image = None

        for index, meta in enumerate(metadata):
            anomaly_map, coupled_score = restore_and_score(
                upsampled_pixel[index : index + 1], meta.orig_hw
            )
            if score_mode == "consistent_peak_region":
                assert batch_image_scores is not None
                score = float(batch_image_scores[index].item())
                if not math.isfinite(score):
                    raise EvaluationError(f"{meta.sample_id}: 图像异常分数为 NaN/Inf")
            elif upsampled_image is not None:
                _, score = restore_and_score(upsampled_image[index : index + 1], meta.orig_hw)
            else:
                score = coupled_score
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


def _resolve_memory_config(
    eval_config: Mapping[str, Any],
    memory_overrides: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    base_memory = eval_config.get("memory")
    if memory_overrides is None:
        return dict(base_memory) if base_memory is not None else None
    if base_memory is None:
        raise EvaluationError("传入了 memory_overrides，但配置未启用 eval.memory")
    merged = dict(base_memory)
    merged.update(memory_overrides)
    return merged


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
    memory_overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    run_path = Path(run_dir)
    try:
        import metrics as _metrics

        metrics_path = Path(_metrics.__file__).resolve()
    except ImportError as exc:  # pragma: no cover
        raise EvaluationError(f"无法导入课程 metrics.py：{exc}") from exc

    checkpoint = load_checkpoint(checkpoint_path, require_completed=require_completed)
    verify_checkpoint_identity(checkpoint, config, category)
    torch_device = resolve_device(device)
    eval_config = config.eval
    use_sigma = float(eval_config["gaussian_sigma"] if gaussian_sigma is None else gaussian_sigma)
    memory_cfg = _resolve_memory_config(eval_config, memory_overrides)
    use_memory = bool(memory_cfg is not None and memory_cfg.get("enabled", False))

    model = build_simplenet_from_checkpoint(
        checkpoint, config, category, torch_device, backbone=backbone
    )
    run_path.mkdir(parents=True, exist_ok=True)

    memory_bank: MemoryBank | None = None
    calibration_stats: CalibrationStats | None = None
    memory_build_seconds: float | None = None
    if use_memory:
        assert memory_cfg is not None
        train_dataset = MVTecTrainDataset(data_root, category, config.image_size)
        memory_bank, calibration_stats, memory_build_seconds = build_memory_bank_and_calibration(
            model,
            train_dataset,
            device=torch_device,
            memory_size=int(memory_cfg["memory_size"]),
            sampling=str(memory_cfg["sampling"]),
            batch_size=int(eval_config["batch_size"]),
            seed=config.seed,
            calibration_eps=float(memory_cfg["calibration_eps"]),
            exclude_same_source=bool(memory_cfg["exclude_same_source"]),
            proj_dim=int(memory_cfg["proj_dim"]),
            candidate_pool_size=int(memory_cfg["candidate_pool_size"]),
        )
        write_json(
            run_path / "memory_calibration.json",
            {
                "category": category,
                "seed": config.seed,
                "memory_config": memory_cfg,
                "memory_bank": {
                    "size": int(memory_bank.features.shape[0]),
                    "feature_dim": int(memory_bank.feature_dim),
                    "sampling": memory_bank.sampling,
                    "n_train_images": memory_bank.n_train_images,
                },
                "calibration": calibration_stats.to_dict(),
                "build_seconds": memory_build_seconds,
            },
        )

    dataset = MVTecEvalDataset(data_root, category, config.image_size)
    counts = dataset.counts()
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
        memory_bank=memory_bank,
        calibration_stats=calibration_stats,
        memory_cfg=memory_cfg,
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
        "training_config_sha256": checkpoint.get("training_config_sha256"),
        "ablation_config_sha256": ablation_config_sha256,
        "status": "COMPLETED",
        "seed": config.seed,
        "device": str(torch_device),
        "backbone": config.model["backbone"],
        "layers": list(config.layers),
        "noise_std": config.model["noise_std"],
        "gaussian_sigma": use_sigma,
        "inference_seconds": inference_seconds,
        "metrics_seconds": metrics_seconds,
        "cuda_memory": cuda_memory_stats(torch_device),
        "metrics_module": str(metrics_path),
    }
    if use_memory and memory_cfg is not None and calibration_stats is not None:
        metrics_payload["memory"] = {
            **memory_cfg,
            "actual_memory_size": int(memory_bank.features.shape[0]),
            "build_seconds": memory_build_seconds,
            "calibration_stats": calibration_stats.to_dict(),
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
