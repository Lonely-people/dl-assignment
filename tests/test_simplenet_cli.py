"""SimpleNet CLI（run_all / train / evaluate / summarize）端到端测试。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from scripts.simplenet_run_all import main as run_all_main
from scripts.simplenet_summarize import build_summary, results_markdown, write_results_csv
from simplenet.config import load_config
from simplenet.locking import seal_checkpoints, write_lock
from simplenet.model import BackboneExtractor, build_simplenet
from stfpm.constants import CATEGORIES
from stfpm.utils import sha256_file, write_json


def _save(path: Path, size=(32, 32), value=120) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((*size, 3), value, dtype=np.uint8)).save(path)


def _root(tmp_path: Path) -> Path:
    root = tmp_path / "data"
    for index in range(3):
        _save(root / "bottle" / "train" / "good" / f"{index:03d}.png", (32, 32), 100 + index)
    _save(root / "bottle" / "test" / "good" / "000.png", (32, 32), 100)
    _save(root / "bottle" / "test" / "broken_large" / "000.png", (32, 32), 200)
    mask = np.zeros((32, 32), dtype=np.uint8)
    mask[8:16, 8:16] = 255
    (root / "bottle" / "ground_truth" / "broken_large").mkdir(parents=True)
    Image.fromarray(mask).save(root / "bottle" / "ground_truth" / "broken_large" / "000_mask.png")
    return root


def _config(tmp_path: Path) -> Path:
    raw = yaml.safe_load((Path(__file__).parents[1] / "configs" / "simplenet.yaml").read_text())
    raw["data"]["image_size"] = [32, 32]
    raw["model"].update(
        {"backbone": "resnet18", "adapter_dim": None, "discriminator_hidden_dim": 64}
    )
    raw["train"].update({"epochs": 1, "batch_size": 2, "num_workers": 0, "amp": False})
    raw["eval"]["batch_size"] = 2
    raw["experiment"]["name"] = "sn_runall"
    path = tmp_path / "simplenet.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def test_plan_lock_train_gate(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    root = _root(tmp_path)
    runs = tmp_path / "runs"

    assert run_all_main([
        "--stage", "plan", "--config", str(cfg), "--data-root", str(root),
        "--experiment-id", "sn_runall", "--runs-dir", str(runs),
    ]) == 0
    plan = json.loads((runs / "sn_runall" / "experiment_plan.json").read_text())
    assert plan["method"] == "SimpleNet"
    assert plan["status"] == "AWAITING_STUDENT_CONFIRMATION"

    # 未 --confirm-plan 前 lock 必须拒绝
    assert run_all_main([
        "--stage", "lock", "--config", str(cfg), "--data-root", str(root),
        "--experiment-id", "sn_runall", "--runs-dir", str(runs),
    ]) == 2
    # 未锁前 train 必须拒绝
    assert run_all_main([
        "--stage", "train", "--config", str(cfg), "--data-root", str(root),
        "--experiment-id", "sn_runall", "--runs-dir", str(runs),
    ]) == 2

    assert run_all_main([
        "--stage", "lock", "--config", str(cfg), "--data-root", str(root),
        "--experiment-id", "sn_runall", "--runs-dir", str(runs), "--confirm-plan",
    ]) == 0
    assert (runs / "sn_runall" / "experiment_lock.json").is_file()


def test_ablation_reuses_baseline_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import simplenet.evaluator as evaluator
    import simplenet.trainer as trainer

    cfg_path = _config(tmp_path)
    root = _root(tmp_path)
    runs = tmp_path / "runs"
    exp = runs / "sn_runall"
    config = load_config(str(cfg_path))

    monkeypatch.setattr(
        trainer,
        "build_model_from_config",
        lambda c: build_simplenet(
            backbone_name=c.model["backbone"],
            layers=c.model["layers"],
            patch_size=c.model["patch_size"],
            adapter_dim=c.model["adapter_dim"],
            adapter_bias=c.model["adapter_bias"],
            discriminator_hidden_dim=c.model["discriminator_hidden_dim"],
            noise_std=c.model["noise_std"],
            mix_noise=c.model["mix_noise"],
            backbone=BackboneExtractor.random_for_test("resnet18"),
        ),
    )
    trainer.train_category(config, root, "bottle", exp / "bottle", device="cpu")
    ckpt = exp / "bottle" / "checkpoints" / "last.pt"
    payload = torch.load(ckpt, weights_only=False)
    payload["backbone"]["source"] = "torchvision/resnet18/ResNet18_Weights.IMAGENET1K_V1"
    torch.save(payload, ckpt)

    repo = Path(__file__).parents[1]
    write_lock(config, repo, exp)
    seal_checkpoints(exp, ["bottle"], config=config, repo_root=repo)

    original = evaluator.evaluate_category

    def _patched(*args, **kwargs):
        kwargs.setdefault("backbone", BackboneExtractor.random_for_test("resnet18"))
        return original(*args, **kwargs)

    monkeypatch.setattr(evaluator, "evaluate_category", _patched)
    exit_code = run_all_main([
        "--stage", "ablation", "--config", str(cfg_path), "--data-root", str(root),
        "--experiment-id", "sn_runall", "--runs-dir", str(runs), "--device", "cpu",
    ])
    ablation_dir = exp / "ablations" / "gaussian_smoothing" / "bottle"
    assert (ablation_dir / "config.resolved.yaml").is_file()
    assert (ablation_dir / "metrics.json").is_file()
    metrics = json.loads((ablation_dir / "metrics.json").read_text())
    assert metrics["method"] == "SimpleNet"
    assert metrics["gaussian_sigma"] == pytest.approx(4.0)
    assert metrics["ablation_config_sha256"] is not None
    assert exit_code in (0, 1)


def test_simplenet_summarize_macro_and_incomplete(tmp_path: Path) -> None:
    exp = tmp_path / "sn_exp"
    write_json(exp / "experiment_lock.json", {"experiment_id": "sn_exp", "method": "SimpleNet"})
    write_json(
        exp / "checkpoint_manifest.json",
        {"lock_sha256": sha256_file(exp / "experiment_lock.json")},
    )
    for idx, cat in enumerate(CATEGORIES):
        run = exp / cat
        run.mkdir(parents=True, exist_ok=True)
        write_json(
            run / "metrics.json",
            {
                "method": "SimpleNet",
                "category": cat,
                "image_auroc": 0.90 + 0.005 * idx,
                "pixel_auroc": 0.85 + 0.005 * idx,
                "n_test_good": 2,
                "n_test_anomaly": 3,
                "status": "COMPLETED",
                "checkpoint_sha256": "abc",
            },
        )
        (run / "maps").mkdir()

    summary, rows = build_summary(exp, check_lock=True)
    assert summary["status"] == "COMPLETED"
    assert summary["method"] == "SimpleNet"
    write_results_csv(exp / "results.csv", rows, summary)
    md = results_markdown(rows, summary)
    assert "SimpleNet" in md and "Macro (15)" in md

    # 缺一类必须标记 INCOMPLETE
    (exp / "zipper" / "metrics.json").unlink()
    partial, _ = build_summary(exp, check_lock=True)
    assert partial["status"] == "INCOMPLETE"
    assert partial["baseline"]["image_auroc"] is None
