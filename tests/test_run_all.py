"""run_all 阶段与门禁的端到端测试（临时 fixture，不触碰真实测试集）。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from scripts.run_all import main


def _save(path: Path, size=(16, 16), value=120) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((*size, 3), value, dtype=np.uint8)).save(path)


def _root(tmp_path: Path) -> Path:
    root = tmp_path / "data"
    for category in ("bottle",):
        for index in range(3):
            _save(root / category / "train" / "good" / f"{index:03d}.png", (16, 16), 100 + index)
        _save(root / category / "test" / "good" / "000.png")
        _save(root / category / "test" / "broken_large" / "000.png")
        mask = np.zeros((16, 16), dtype=np.uint8)
        mask[4:8, 4:8] = 255
        (root / category / "ground_truth" / "broken_large").mkdir(parents=True)
        Image.fromarray(mask).save(root / category / "ground_truth" / "broken_large" / "000_mask.png")
    return root


def _config(tmp_path: Path) -> Path:
    raw = yaml.safe_load((Path(__file__).parents[1] / "configs" / "stfpm.yaml").read_text())
    raw["data"]["image_size"] = [16, 16]
    raw["train"].update({"epochs": 1, "batch_size": 2, "num_workers": 0, "amp": False})
    raw["experiment"]["name"] = "runall"
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def test_plan_then_lock_requires_confirmation(tmp_path: Path, capsys) -> None:
    cfg = _config(tmp_path)
    root = _root(tmp_path)
    runs = tmp_path / "runs"
    assert main(["--stage", "plan", "--config", str(cfg), "--data-root", str(root),
                 "--experiment-id", "runall", "--runs-dir", str(runs)]) == 0
    plan = json.loads((runs / "runall" / "experiment_plan.json").read_text())
    assert plan["status"] == "AWAITING_STUDENT_CONFIRMATION"

    # 未确认前 lock 必须失败。
    assert main(["--stage", "lock", "--config", str(cfg), "--data-root", str(root),
                 "--experiment-id", "runall", "--runs-dir", str(runs)]) == 2
    assert not (runs / "runall" / "experiment_lock.json").exists()

    assert main(["--stage", "lock", "--config", str(cfg), "--data-root", str(root),
                 "--experiment-id", "runall", "--runs-dir", str(runs), "--confirm-plan"]) == 0
    assert (runs / "runall" / "experiment_lock.json").exists()


def test_train_stage_requires_lock(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    root = _root(tmp_path)
    runs = tmp_path / "runs"
    exit_code = main(["--stage", "train", "--config", str(cfg), "--data-root", str(root),
                      "--experiment-id", "runall", "--runs-dir", str(runs)])
    assert exit_code == 2
    assert not (runs / "runall" / "bottle").exists()


def test_seal_and_evaluate_requires_manifest_coverage(tmp_path: Path, monkeypatch) -> None:
    cfg = _config(tmp_path)
    root = _root(tmp_path)
    runs = tmp_path / "runs" / "runall"
    # 用真实（随机 Teacher）训练器产出一个完成 checkpoint，仅 bottle 存在。
    from stfpm import trainer
    from stfpm.config import load_config
    from stfpm.model import Student, Teacher

    monkeypatch.setattr(
        trainer, "build_teacher_and_student", lambda: (Teacher.random_for_test(), Student())
    )
    config = load_config(str(cfg))
    trainer.train_category(config, root, "bottle", runs / "bottle")
    # seal 要求全部 15 类，缺类必须失败。
    assert main(["--stage", "seal-checkpoints", "--config", str(cfg), "--data-root", str(root),
                 "--experiment-id", "runall", "--runs-dir", str(tmp_path / "runs")]) == 1
    assert not (runs / "checkpoint_manifest.json").exists()


def test_evaluate_stage_uses_manifest_and_lock(tmp_path: Path, monkeypatch) -> None:
    cfg = _config(tmp_path)
    root = _root(tmp_path)
    base = tmp_path / "runs"
    exp = base / "runall"
    from stfpm import evaluator, trainer
    from stfpm.config import load_config
    from stfpm.model import Student, Teacher
    from stfpm.locking import seal_checkpoints, write_lock

    monkeypatch.setattr(
        trainer, "build_teacher_and_student", lambda: (Teacher.random_for_test(), Student())
    )
    config = load_config(str(cfg))
    trainer.train_category(config, root, "bottle", exp / "bottle")
    # 训练器记录的是随机 Teacher（fixture）；把 checkpoint 的来源改为正式权重，
    # 以便验证 seal/evaluate 的正式路径（评测时再显式注入随机 Teacher）。
    ckpt = exp / "bottle" / "checkpoints" / "last.pt"
    payload = torch.load(ckpt, weights_only=False)
    payload["teacher"]["source"] = "torchvision/resnet18/ResNet18_Weights.IMAGENET1K_V1"
    torch.save(payload, ckpt)
    write_lock(config, Path(__file__).parents[1], exp)
    # 只冻结 bottle，模拟部分完成；evaluate --all 会对缺失类别失败。
    seal_checkpoints(exp, ["bottle"], config=config, repo_root=Path(__file__).parents[1])

    # 篡改 checkpoint 后，清单校验必须拒绝。
    payload = torch.load(ckpt, weights_only=False)
    payload["epoch"] = 2
    torch.save(payload, ckpt)
    exit_code = main(["--stage", "evaluate", "--config", str(cfg), "--data-root", str(root),
                      "--experiment-id", "runall", "--runs-dir", str(base)])
    assert exit_code == 1
    assert not (exp / "bottle" / "metrics.json").exists()
