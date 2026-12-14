"""SimpleNet 训练器与评测器 fixture 端到端测试。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from simplenet.config import load_config
from simplenet.evaluator import evaluate_category
from simplenet.locking import LockError
from simplenet.model import BackboneExtractor, build_simplenet
from simplenet.trainer import TrainResult, TrainingError, train_category

CATEGORY = "bottle"


def _write(path: Path, value: int = 120, size: tuple[int, int] = (16, 16)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((*size, 3), value, dtype=np.uint8)).save(path)


def _build_data_root(tmp_path: Path, n_train: int = 5) -> Path:
    root = tmp_path / "data"
    for index in range(n_train):
        _write(root / CATEGORY / "train" / "good" / f"{index:03d}.png", 100 + index, (32, 32))
    _write(root / CATEGORY / "test" / "good" / "000.png", 100, (32, 32))
    _write(root / CATEGORY / "test" / "broken_large" / "000.png", 200, (24, 40))
    mask = np.zeros((24, 40), dtype=np.uint8)
    mask[6:14, 10:22] = 255
    (root / CATEGORY / "ground_truth" / "broken_large").mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask).save(root / CATEGORY / "ground_truth" / "broken_large" / "000_mask.png")
    return root


def _config_file(tmp_path: Path, epochs: int = 1) -> tuple:
    raw = yaml.safe_load((Path(__file__).parents[1] / "configs" / "simplenet.yaml").read_text())
    raw["data"]["image_size"] = [32, 32]
    raw["model"].update(
        {
            "backbone": "resnet18",
            "adapter_dim": None,
            "discriminator_hidden_dim": 64,
        }
    )
    raw["train"].update({"epochs": epochs, "batch_size": 2, "num_workers": 0, "amp": False})
    raw["eval"]["batch_size"] = 2
    raw["experiment"]["name"] = "simplenet_test"
    path = tmp_path / f"cfg_{epochs}.yaml"
    path.write_text(yaml.safe_dump(raw))
    return load_config(str(path)), path


@pytest.fixture(autouse=True)
def _random_backbone(monkeypatch: pytest.MonkeyPatch):
    import simplenet.trainer as trainer

    def _build(config):
        model_cfg = config.model
        return build_simplenet(
            backbone_name=model_cfg["backbone"],
            layers=model_cfg["layers"],
            patch_size=model_cfg["patch_size"],
            feature_mode=config.feature_mode,
            residual_alpha=config.residual_alpha,
            count_include_pad=config.count_include_pad,
            adapter_dim=model_cfg["adapter_dim"],
            adapter_bias=model_cfg["adapter_bias"],
            discriminator_hidden_dim=model_cfg["discriminator_hidden_dim"],
            discriminator_norm=config.discriminator_norm,
            noise_std=model_cfg["noise_std"],
            mix_noise=model_cfg["mix_noise"],
            backbone=BackboneExtractor.random_for_test(model_cfg["backbone"]),
        )

    monkeypatch.setattr(trainer, "build_model_from_config", _build)


def test_single_epoch_training_and_artifacts(tmp_path: Path) -> None:
    root = _build_data_root(tmp_path, n_train=5)
    config, _ = _config_file(tmp_path, epochs=1)
    run_dir = tmp_path / "runs" / "simplenet_test" / CATEGORY

    result = train_category(config, root, CATEGORY, run_dir, device="cpu")
    assert isinstance(result, TrainResult)
    assert result.epochs_completed == 1
    assert result.dropped_samples_per_epoch == 1
    assert result.steps == 2 and result.optimizer_updates == 2
    assert (run_dir / "train.csv").exists()
    assert (run_dir / "train_summary.json").exists()
    ckpt = torch.load(run_dir / "checkpoints" / "last.pt", weights_only=False)
    assert ckpt["method"] == "SimpleNet"
    assert ckpt["completed"] is True
    assert ckpt["training_config_sha256"] == config.training_config_sha256
    assert "adapter_state_dict" in ckpt and "discriminator_state_dict" in ckpt
    summary = json.loads((run_dir / "train_summary.json").read_text())
    assert summary["method"] == "SimpleNet"
    assert summary["dropped_samples_per_epoch"] == 1


def test_resume_continues_and_rejects_mismatched_config(tmp_path: Path) -> None:
    root = _build_data_root(tmp_path, n_train=4)
    config, cfg_path = _config_file(tmp_path, epochs=2)
    run_dir = tmp_path / "runs" / "simplenet_test" / CATEGORY
    res = train_category(config, root, CATEGORY, run_dir, device="cpu")
    assert res.epochs_completed == 2

    last = run_dir / "checkpoints" / "last.pt"
    ckpt = torch.load(last, weights_only=False)
    ckpt["epoch"] = 1
    ckpt["completed"] = False
    ckpt["history"] = ckpt["history"][:1]
    ckpt["steps"] = 2
    ckpt["optimizer_updates"] = 2
    torch.save(ckpt, last)

    resumed = train_category(
        config, root, CATEGORY, run_dir, device="cpu", resume_from=last, existing_run=True
    )
    assert resumed.steps == 4 and resumed.optimizer_updates == 4
    rows = (run_dir / "train.csv").read_text().strip().splitlines()
    assert len(rows) == 3

    other = load_config(str(cfg_path), ["model.noise_std=0.05"])
    with pytest.raises(TrainingError, match="哈希"):
        train_category(other, root, CATEGORY, run_dir, device="cpu", resume_from=last, existing_run=True)


def test_evaluate_category_end_to_end_and_rejects_random_backbone(tmp_path: Path) -> None:
    root = _build_data_root(tmp_path, n_train=4)
    config, _ = _config_file(tmp_path, epochs=1)
    run_dir = tmp_path / "runs" / "simplenet_test" / CATEGORY
    train_category(config, root, CATEGORY, run_dir, device="cpu")
    ckpt_path = run_dir / "checkpoints" / "last.pt"

    # 随机骨干来源必须被正式评价拦截
    with pytest.raises(LockError, match="随机骨干"):
        evaluate_category(config, root, CATEGORY, ckpt_path, run_dir, device="cpu")

    # 模拟正式来源并在显式注入骨干的测试环境下跑通全链路子进程评测
    ckpt = torch.load(ckpt_path, weights_only=False)
    ckpt["backbone"]["source"] = "torchvision/resnet18/ResNet18_Weights.IMAGENET1K_V1"
    torch.save(ckpt, ckpt_path)

    metrics = evaluate_category(
        config,
        root,
        CATEGORY,
        ckpt_path,
        run_dir,
        device="cpu",
        backbone=BackboneExtractor.random_for_test("resnet18"),
    )
    assert metrics["method"] == "SimpleNet"
    assert metrics["status"] == "COMPLETED"
    assert metrics["n_test_good"] == 1 and metrics["n_test_anomaly"] == 1
    assert 0.0 <= metrics["image_auroc"] <= 1.0
    assert 0.0 <= metrics["pixel_auroc"] <= 1.0
    saved_npy = sorted((run_dir / "maps").rglob("*.npy"))
    assert len(saved_npy) == 2
    assert np.load(saved_npy[0]).shape == (24, 40) or np.load(saved_npy[1]).shape == (24, 40)
    assert np.load(saved_npy[0]).dtype == np.float32


def test_local_residual_train_and_eval_roundtrip(tmp_path: Path) -> None:
    root = _build_data_root(tmp_path, n_train=4)
    raw = yaml.safe_load((Path(__file__).parents[1] / "configs" / "simplenet_local_residual.yaml").read_text())
    raw["data"]["image_size"] = [32, 32]
    raw["model"].update(
        {
            "backbone": "resnet18",
            "adapter_dim": 240,
            "discriminator_hidden_dim": 64,
        }
    )
    raw["train"].update({"epochs": 1, "batch_size": 2, "num_workers": 0, "amp": False})
    raw["eval"]["batch_size"] = 2
    raw["experiment"]["name"] = "simplenet_lr_test"
    cfg_path = tmp_path / "lr_cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(raw))
    config = load_config(str(cfg_path))

    run_dir = tmp_path / "runs" / "simplenet_lr_test" / CATEGORY
    result = train_category(config, root, CATEGORY, run_dir, device="cpu")
    assert result.epochs_completed == 1
    summary = json.loads((run_dir / "train_summary.json").read_text())
    assert summary["feature_mode"] == "local_residual_concat"

    ckpt_path = run_dir / "checkpoints" / "last.pt"
    ckpt = torch.load(ckpt_path, weights_only=False)
    assert ckpt["adapter_state_dict"]["proj.weight"].shape == (240, 768)
    ckpt["backbone"]["source"] = "torchvision/resnet18/ResNet18_Weights.IMAGENET1K_V1"
    torch.save(ckpt, ckpt_path)

    metrics = evaluate_category(
        config,
        root,
        CATEGORY,
        ckpt_path,
        run_dir,
        device="cpu",
        backbone=BackboneExtractor.random_for_test("resnet18"),
    )
    assert metrics["status"] == "COMPLETED"
    assert metrics["feature_mode"] == "local_residual_concat"
    assert metrics["count_include_pad"] is False


def test_avgpool_no_pad_control_roundtrip(tmp_path: Path) -> None:
    root = _build_data_root(tmp_path, n_train=4)
    raw = yaml.safe_load((Path(__file__).parents[1] / "configs" / "simplenet_avgpool_no_pad.yaml").read_text())
    raw["data"]["image_size"] = [32, 32]
    raw["model"].update(
        {
            "backbone": "resnet18",
            "adapter_dim": None,
            "discriminator_hidden_dim": 64,
        }
    )
    raw["train"].update({"epochs": 1, "batch_size": 2, "num_workers": 0, "amp": False})
    raw["eval"]["batch_size"] = 2
    raw["experiment"]["name"] = "simplenet_nopad_test"
    cfg_path = tmp_path / "nopad_cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(raw))
    config = load_config(str(cfg_path))

    run_dir = tmp_path / "runs" / "simplenet_nopad_test" / CATEGORY
    train_category(config, root, CATEGORY, run_dir, device="cpu")
    summary = json.loads((run_dir / "train_summary.json").read_text())
    assert summary["feature_mode"] == "avg_pool"
    assert summary["count_include_pad"] is False

    ckpt_path = run_dir / "checkpoints" / "last.pt"
    ckpt = torch.load(ckpt_path, weights_only=False)
    ckpt["backbone"]["source"] = "torchvision/resnet18/ResNet18_Weights.IMAGENET1K_V1"
    torch.save(ckpt, ckpt_path)

    metrics = evaluate_category(
        config,
        root,
        CATEGORY,
        ckpt_path,
        run_dir,
        device="cpu",
        backbone=BackboneExtractor.random_for_test("resnet18"),
    )
    assert metrics["status"] == "COMPLETED"
    assert metrics["feature_mode"] == "avg_pool"
    assert metrics["count_include_pad"] is False
