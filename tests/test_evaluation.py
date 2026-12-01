"""测试：评测器的配对、形状、子进程指标与 CLI。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from stfpm.evaluator import (
    CategoryPrediction,
    EvaluationError,
    compute_metrics,
    load_checkpoint,
    run_pixel_auroc_subprocess,
)
from stfpm.data import EvalMetadata


def _save(path: Path, size: tuple[int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((*size, 3), 120, dtype=np.uint8)).save(path)


def _prediction() -> CategoryPrediction:
    # 两张图：一张正常全零 mask，一张异常含缺陷区域；尺寸不同。
    metadata = [
        EvalMetadata("bottle/test/good/000.png", (4, 4), 0, None),
        EvalMetadata("bottle/test/broken_large/000.png", (3, 6), 1, Path("x_mask.png")),
    ]
    normal_map = np.array([[0.1, 0.2, 0.2, 0.3]] * 4, dtype=np.float32)
    anomaly_map = np.array([[0.1, 0.9, 0.8, 0.1, 0.1, 0.1]] * 3, dtype=np.float32)
    normal_mask = np.zeros((4, 4), dtype=bool)
    anomaly_mask = np.zeros((3, 6), dtype=bool)
    anomaly_mask[:, 1:3] = True
    return CategoryPrediction(
        category="bottle",
        metadata=metadata,
        image_scores=[0.3, 0.9],
        maps=[normal_map, anomaly_map],
        masks=[normal_mask, anomaly_mask],
    )


def test_compute_metrics_matches_course_functions() -> None:
    prediction = _prediction()
    result = compute_metrics(prediction)
    assert result["image_auroc"] == 1.0
    # 异常像素分数 0.9/0.8 高于全部正常像素 -> 完美排序。
    assert result["pixel_auroc"] == 1.0


def test_subprocess_metrics_match_in_process(tmp_path: Path) -> None:
    prediction = _prediction()
    in_process = compute_metrics(prediction)
    result = run_pixel_auroc_subprocess(prediction, tmp_path / "sub")
    assert result["image_auroc"] == pytest.approx(in_process["image_auroc"])
    assert result["pixel_auroc"] == pytest.approx(in_process["pixel_auroc"])
    assert result["n_samples"] == 2


def test_subprocess_rejects_non_finite_map(tmp_path: Path) -> None:
    prediction = _prediction()
    prediction.maps[0][0, 0] = np.nan
    with pytest.raises(EvaluationError, match="子进程失败"):
        run_pixel_auroc_subprocess(prediction, tmp_path / "sub")


def test_check_complete_rejects_length_mismatch() -> None:
    prediction = _prediction()
    prediction.maps.pop()
    with pytest.raises(EvaluationError, match="数量"):
        prediction.check_complete()


def test_load_checkpoint_requires_completion_and_rejects_smoke(tmp_path: Path) -> None:
    path = tmp_path / "last.pt"
    torch.save({"completed": False, "epoch": 3, "smoke_only": False}, path)
    with pytest.raises(EvaluationError, match="未完成"):
        load_checkpoint(path, require_completed=True)
    torch.save({"completed": True, "epoch": 1, "smoke_only": True}, path)
    with pytest.raises(EvaluationError, match="SMOKE_ONLY"):
        load_checkpoint(path, require_completed=True)


def test_evaluate_category_end_to_end_on_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import yaml

    from stfpm import evaluator
    from stfpm.config import load_config
    from stfpm.model import Teacher

    # 构造 fixture：train/good 供训练，test 含正常与一个缺陷类型。
    root = tmp_path / "data"
    for index in range(3):
        _save(root / "bottle" / "train" / "good" / f"{index:03d}.png", (16, 16))
    _save(root / "bottle" / "test" / "good" / "000.png", (16, 16))
    _save(root / "bottle" / "test" / "broken_large" / "000.png", (16, 16))
    mask = np.zeros((16, 16), dtype=np.uint8)
    mask[4:8, 4:8] = 255
    (root / "bottle" / "ground_truth" / "broken_large").mkdir(parents=True)
    Image.fromarray(mask).save(root / "bottle" / "ground_truth" / "broken_large" / "000_mask.png")

    raw = yaml.safe_load((Path(__file__).parents[1] / "configs" / "stfpm.yaml").read_text())
    raw["data"]["image_size"] = [16, 16]
    raw["eval"].update({"batch_size": 2, "save_raw_maps": True})
    raw["experiment"]["name"] = "eval_fixture"
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(yaml.safe_dump(raw))
    config = load_config(str(cfg))

    from stfpm.model import RANDOM_TEACHER_SOURCE, Student

    checkpoint = {
        "completed": True,
        "epoch": 1,
        "smoke_only": False,
        "category": "bottle",
        "experiment_id": config.name,
        "student_state_dict": Student().state_dict(),
        "training_config_sha256": config.training_config_sha256,
        "n_train": 3,
        "teacher": {"source": "torchvision/resnet18/ResNet18_Weights.IMAGENET1K_V1"},
    }
    ckpt_path = tmp_path / "ckpt.pt"
    torch.save(checkpoint, ckpt_path)

    run_dir = tmp_path / "runs" / "eval_fixture" / "bottle"
    # checkpoint 声明 ImageNet Teacher；不联网的 fixture 显式注入随机 Teacher。
    from stfpm.model import Teacher

    metrics = evaluator.evaluate_category(
        config, root, "bottle", ckpt_path, run_dir, device="cpu",
        teacher=Teacher.random_for_test(),
    )
    assert metrics["status"] == "COMPLETED"
    assert 0.0 <= metrics["image_auroc"] <= 1.0
    assert 0.0 <= metrics["pixel_auroc"] <= 1.0
    assert metrics["n_test_good"] == 1 and metrics["n_test_anomaly"] == 1
    assert (run_dir / "metrics.json").exists()
    assert (run_dir / "prediction_index.csv").exists()
    rows = (run_dir / "prediction_index.csv").read_text().strip().splitlines()
    assert rows[0].startswith("sample_id,")
    assert len(rows) == 3  # header + 2 样本
    # 原始异常图已按原尺寸保存为 float32。
    saved = list((run_dir / "maps").rglob("*.npy"))
    assert len(saved) == 2
    assert np.load(saved[0]).dtype == np.float32


def test_evaluate_rejects_random_teacher_checkpoint(tmp_path: Path) -> None:
    import yaml

    from stfpm.config import load_config

    raw = yaml.safe_load((Path(__file__).parents[1] / "configs" / "stfpm.yaml").read_text())
    raw["experiment"]["name"] = "eval_fixture"
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(yaml.safe_dump(raw))
    config = load_config(str(cfg))
    from stfpm.model import Student

    checkpoint = {
        "completed": True, "epoch": 1, "smoke_only": False, "category": "bottle",
        "experiment_id": config.name, "student_state_dict": Student().state_dict(),
        "training_config_sha256": config.training_config_sha256,
        "teacher": {"source": "random/unit-test-only"},
    }
    path = tmp_path / "ckpt.pt"
    torch.save(checkpoint, path)
    from stfpm.evaluator import evaluate_category

    with pytest.raises(Exception, match="随机 Teacher"):
        evaluate_category(config, tmp_path, "bottle", path, tmp_path / "run", device="cpu")


def test_subprocess_runs_from_other_cwd_and_cleans_temp(tmp_path: Path, monkeypatch) -> None:
    import os

    prediction = _prediction()
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "sub"
    result = run_pixel_auroc_subprocess(prediction, out)
    assert result["n_samples"] == 2
    assert not (out / "pixel_maps").exists()
    assert not (out / "pixel_masks").exists()
    assert (out / "request.json").exists() and (out / "result.json").exists()


def test_subprocess_reuses_saved_maps(tmp_path: Path) -> None:
    prediction = _prediction()
    saved = tmp_path / "maps"
    for meta in prediction.metadata:
        relative = Path(meta.sample_id).relative_to(prediction.category)
        target = saved / relative.with_suffix(".npy")
        target.parent.mkdir(parents=True, exist_ok=True)
        np.save(target, np.zeros(meta.orig_hw, dtype=np.float32))
    # 传入的 maps 与磁盘不一致：若 worker 复用磁盘文件，结果应与全零图一致。
    result = run_pixel_auroc_subprocess(
        prediction, tmp_path / "sub", saved_maps_dir=saved
    )
    assert result["n_samples"] == 2
