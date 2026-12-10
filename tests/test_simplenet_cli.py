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


def _trainset_config(tmp_path: Path, name: str) -> Path:
    """训练一个 fixture 配置（resnet18 + 随机骨干），供复用路径测试共享。"""
    raw = yaml.safe_load((Path(__file__).parents[1] / "configs" / "simplenet.yaml").read_text())
    raw["data"]["image_size"] = [32, 32]
    raw["model"].update(
        {"backbone": "resnet18", "adapter_dim": None, "discriminator_hidden_dim": 64}
    )
    raw["train"].update({"epochs": 1, "batch_size": 2, "num_workers": 0, "amp": False})
    raw["eval"]["batch_size"] = 2
    raw["experiment"]["name"] = name
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def _seed_locked_baseline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    experiment: str,
    categories: list[str],
) -> tuple[Path, Path]:
    """在临时 runs 目录中生成一个已锁定、已冻结清单的基线实验。"""
    import simplenet.trainer as trainer

    cfg_path = _trainset_config(tmp_path, experiment)
    root = _root(tmp_path)
    runs = tmp_path / "runs"
    exp = runs / experiment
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
    for category in categories:
        trainer.train_category(config, root, category, exp / category, device="cpu")
        ckpt = exp / category / "checkpoints" / "last.pt"
        payload = torch.load(ckpt, weights_only=False)
        payload["backbone"]["source"] = "torchvision/resnet18/ResNet18_Weights.IMAGENET1K_V1"
        torch.save(payload, ckpt)
    repo = Path(__file__).parents[1]
    write_lock(config, repo, exp)
    seal_checkpoints(exp, categories, config=config, repo_root=repo)
    return cfg_path, exp


def _tta_reuse_config(tmp_path: Path, baseline_cfg: Path, baseline: str) -> Path:
    raw = yaml.safe_load(baseline_cfg.read_text(encoding="utf-8"))
    tta_raw = yaml.safe_load(
        (Path(__file__).parents[1] / "configs" / "simplenet_tta.yaml").read_text(encoding="utf-8")
    )
    raw["experiment"]["name"] = "sn_tta"
    raw["eval"]["tta"] = tta_raw["eval"]["tta"]
    raw["baseline"] = {"experiment_id": baseline, "categories": ["bottle"]}
    raw["ablation"] = [
        {
            **entry,
            "categories": ["bottle"],
        }
        for entry in tta_raw["ablation"][:1]
    ]
    path = tmp_path / "sn_tta.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def test_tta_experiment_requires_baseline_and_rejects_train(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    baseline_cfg, baseline_exp = _seed_locked_baseline(
        tmp_path, monkeypatch, experiment="sn_base", categories=["bottle"]
    )
    cfg = _tta_reuse_config(tmp_path, baseline_cfg, "sn_base")
    runs = tmp_path / "runs"
    root = tmp_path / "data"

    # 训练阶段对仅推理实验直接拒绝
    exit_code = run_all_main([
        "--stage", "train", "--config", str(cfg), "--data-root", str(root),
        "--experiment-id", "sn_tta", "--runs-dir", str(runs),
    ])
    assert exit_code == 2
    assert "不训练任何模型" in capsys.readouterr().err

    # 未锁定前 evaluate 必须拒绝
    exit_code = run_all_main([
        "--stage", "evaluate", "--config", str(cfg), "--data-root", str(root),
        "--experiment-id", "sn_tta", "--runs-dir", str(runs), "--device", "cpu",
    ])
    assert exit_code == 2

    # lock 时会校验基线实验的锁定文件与冻结清单
    assert run_all_main([
        "--stage", "lock", "--config", str(cfg), "--data-root", str(root),
        "--experiment-id", "sn_tta", "--runs-dir", str(runs), "--confirm-plan",
    ]) == 0
    assert (runs / "sn_tta" / "experiment_lock.json").is_file()
    lock = json.loads((runs / "sn_tta" / "experiment_lock.json").read_text())
    assert lock["baseline"] == {"experiment_id": "sn_base", "categories": ["bottle"]}
    assert lock["ablations"]["tta_mean"]["tta"]["alpha"] == pytest.approx(0.0)


def test_tta_evaluate_and_ablation_reuse_baseline_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import simplenet.evaluator as evaluator

    _, baseline_exp = _seed_locked_baseline(
        tmp_path, monkeypatch, experiment="sn_base", categories=["bottle"]
    )
    baseline_cfg = tmp_path / "sn_base.yaml"
    cfg = _tta_reuse_config(tmp_path, baseline_cfg, "sn_base")
    runs = tmp_path / "runs"
    root = tmp_path / "data"
    exp = runs / "sn_tta"

    # 先生成基线实验的真实 metrics.json（复用实验的对照来源）
    evaluator.evaluate_category(
        load_config(str(baseline_cfg)),
        root,
        "bottle",
        baseline_exp / "bottle" / "checkpoints" / "last.pt",
        baseline_exp / "bottle",
        device="cpu",
        backbone=BackboneExtractor.random_for_test("resnet18"),
    )
    assert run_all_main([
        "--stage", "lock", "--config", str(cfg), "--data-root", str(root),
        "--experiment-id", "sn_tta", "--runs-dir", str(runs), "--confirm-plan",
    ]) == 0
    # seal-checkpoints 不应为仅推理实验重新冻结清单
    assert run_all_main([
        "--stage", "seal-checkpoints", "--config", str(cfg), "--data-root", str(root),
        "--experiment-id", "sn_tta", "--runs-dir", str(runs),
    ]) == 2

    original = evaluator.evaluate_category

    def _patched(*args, **kwargs):
        kwargs.setdefault("backbone", BackboneExtractor.random_for_test("resnet18"))
        return original(*args, **kwargs)

    monkeypatch.setattr(evaluator, "evaluate_category", _patched)
    exit_code = run_all_main([
        "--stage", "evaluate", "--config", str(cfg), "--data-root", str(root),
        "--experiment-id", "sn_tta", "--runs-dir", str(runs), "--device", "cpu",
    ])
    metrics_path = exp / "bottle" / "metrics.json"
    assert metrics_path.is_file(), exit_code
    metrics = json.loads(metrics_path.read_text())
    assert metrics["tta"]["enabled"] is True
    assert metrics["tta"]["alpha"] == pytest.approx(0.5)
    assert metrics["checkpoint_experiment_id"] == "sn_base"
    assert metrics["checkpoint_training_config_sha256"] == metrics["training_config_sha256"]

    exit_code = run_all_main([
        "--stage", "ablation", "--config", str(cfg), "--data-root", str(root),
        "--experiment-id", "sn_tta", "--runs-dir", str(runs), "--device", "cpu",
    ])
    abl_metrics_path = exp / "ablations" / "tta_mean" / "bottle" / "metrics.json"
    assert abl_metrics_path.is_file(), exit_code
    abl = json.loads(abl_metrics_path.read_text())
    assert abl["tta"]["alpha"] == pytest.approx(0.0)
    assert abl["tta"]["penalty"] == pytest.approx(0.0)

    # 汇总：主结果来自 TTA 实验，基线与差值来自 sn_base
    from scripts import simplenet_summarize as summarize

    summary, rows = summarize.build_reuse_summary(
        exp, baseline_exp, categories=("bottle",), check_lock=False
    )
    assert summary["status"] == "COMPLETED"
    assert summary["baseline_experiment_id"] == "sn_base"
    assert summary["subset_macro"]["categories"] == ["bottle"]
    assert rows[0]["image_delta"] == pytest.approx(
        rows[0]["image_auroc"] - rows[0]["baseline_image_auroc"]
    )
    markdown = summarize.reuse_results_markdown(rows, summary)
    assert "Subset mean (1)" in markdown and "sn_base" in markdown


def test_tta_lock_rejects_baseline_switch_and_modified_ablation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, _ = _seed_locked_baseline(tmp_path, monkeypatch, experiment="sn_base", categories=["bottle"])
    baseline_cfg = tmp_path / "sn_base.yaml"
    cfg = _tta_reuse_config(tmp_path, baseline_cfg, "sn_base")
    runs = tmp_path / "runs"
    root = tmp_path / "data"
    assert run_all_main([
        "--stage", "lock", "--config", str(cfg), "--data-root", str(root),
        "--experiment-id", "sn_tta", "--runs-dir", str(runs), "--confirm-plan",
    ]) == 0

    from simplenet.config import load_config as _load
    from simplenet.locking import LockError, verify_lock

    raw = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    raw["baseline"]["experiment_id"] = "sn_other"
    bad_path = tmp_path / "sn_tta_bad.yaml"
    bad_path.write_text(yaml.safe_dump(raw))
    with pytest.raises(LockError, match="baseline"):
        verify_lock(_load(str(bad_path)), Path(__file__).parents[1], runs / "sn_tta")

    raw = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    raw["ablation"][0]["tta"]["penalty"] = 1.0
    bad_path.write_text(yaml.safe_dump(raw))
    with pytest.raises(LockError, match="ablation"):
        verify_lock(_load(str(bad_path)), Path(__file__).parents[1], runs / "sn_tta")


def test_tta_lock_rejects_missing_baseline_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, baseline_exp = _seed_locked_baseline(
        tmp_path, monkeypatch, experiment="sn_base", categories=["bottle"]
    )
    baseline_cfg = tmp_path / "sn_base.yaml"
    cfg = _tta_reuse_config(tmp_path, baseline_cfg, "sn_base")
    runs = tmp_path / "runs"
    root = tmp_path / "data"
    (baseline_exp / "checkpoint_manifest.json").unlink()
    exit_code = run_all_main([
        "--stage", "lock", "--config", str(cfg), "--data-root", str(root),
        "--experiment-id", "sn_tta", "--runs-dir", str(runs), "--confirm-plan",
    ])
    assert exit_code == 1
    assert not (runs / "sn_tta" / "experiment_lock.json").exists()


def test_tta_summarize_main_writes_subset_results_and_ablations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """复用实验的 summarize --baseline-id 必须完成，且不得写出空值的 MACRO(15) 行。"""
    import simplenet.evaluator as evaluator

    _, baseline_exp = _seed_locked_baseline(
        tmp_path, monkeypatch, experiment="sn_base", categories=["bottle"]
    )
    baseline_cfg = tmp_path / "sn_base.yaml"
    cfg = _tta_reuse_config(tmp_path, baseline_cfg, "sn_base")
    runs = tmp_path / "runs"
    root = tmp_path / "data"
    exp = runs / "sn_tta"

    evaluator.evaluate_category(
        load_config(str(baseline_cfg)),
        root,
        "bottle",
        baseline_exp / "bottle" / "checkpoints" / "last.pt",
        baseline_exp / "bottle",
        device="cpu",
        backbone=BackboneExtractor.random_for_test("resnet18"),
    )
    assert run_all_main([
        "--stage", "lock", "--config", str(cfg), "--data-root", str(root),
        "--experiment-id", "sn_tta", "--runs-dir", str(runs), "--confirm-plan",
    ]) == 0
    original = evaluator.evaluate_category

    def _patched(*args, **kwargs):
        kwargs.setdefault("backbone", BackboneExtractor.random_for_test("resnet18"))
        return original(*args, **kwargs)

    monkeypatch.setattr(evaluator, "evaluate_category", _patched)
    for stage in ("evaluate", "ablation"):
        assert run_all_main([
            "--stage", stage, "--config", str(cfg), "--data-root", str(root),
            "--experiment-id", "sn_tta", "--runs-dir", str(runs), "--device", "cpu",
        ]) == 0

    from scripts.simplenet_summarize import main as summarize_main

    assert summarize_main([
        "--experiment-id", "sn_tta", "--runs-dir", str(runs), "--baseline-id", "sn_base",
    ]) == 0
    summary = json.loads((exp / "summary.json").read_text())
    assert summary["variant"] == "reuse_baseline_checkpoint"
    assert summary["status"] == "COMPLETED"
    assert len(summary["ablations"]) == 1
    assert summary["ablations"][0]["ablation"] == "tta_mean"
    assert summary["lock_check_error"] is None
    csv_rows = (exp / "results.csv").read_text().strip().splitlines()
    assert not any(row.startswith("MACRO(15)") for row in csv_rows)
    assert any(row.startswith("SUBSET(1)") for row in csv_rows)
    markdown = (exp / "results.md").read_text()
    assert "Subset mean (1)" in markdown and "tta_mean" in markdown


def test_tta_summarize_full_scope_labels_macro_and_ablation_means(
    tmp_path: Path,
) -> None:
    """覆盖全部 15 类时必须标为 15 类宏平均，并给出每项消融的类别均值。"""
    from scripts.simplenet_summarize import build_reuse_summary, write_results_csv
    from stfpm.constants import CATEGORIES

    exp = tmp_path / "sn_tta"
    base = tmp_path / "sn_base"
    for index, category in enumerate(CATEGORIES):
        for root, image in ((exp, 0.9), (base, 0.8)):
            write_json(
                root / category / "metrics.json",
                {
                    "method": "SimpleNet",
                    "category": category,
                    "image_auroc": image + index * 1e-4,
                    "pixel_auroc": 0.8,
                    "n_test_good": 1,
                    "n_test_anomaly": 1,
                    "status": "COMPLETED",
                },
            )
        write_json(
            exp / "ablations" / "tta_mean" / category / "metrics.json",
            {
                "method": "SimpleNet",
                "category": category,
                "image_auroc": 0.85,
                "pixel_auroc": 0.7,
                "tta": {"alpha": 0.0, "penalty": 0.0},
                "status": "COMPLETED",
            },
        )
    summary, rows = build_reuse_summary(
        exp, base, categories=CATEGORIES, check_lock=False
    )
    assert summary["macro_scope"] == "all_15_categories"
    assert len(rows) == 15
    macro = summary["ablation_macro"]["tta_mean"]
    assert macro["n_categories"] == 15
    assert macro["image_auroc"] == pytest.approx(0.85)
    baseline_mean = sum(0.8 + i * 1e-4 for i in range(15)) / 15
    assert macro["image_delta"] == pytest.approx(0.85 - baseline_mean)

    write_results_csv(tmp_path / "results.csv", rows, summary)
    csv_rows = (tmp_path / "results.csv").read_text().strip().splitlines()
    assert any(row.startswith("MACRO(15)") for row in csv_rows)


def test_tta_reuse_markdown_does_not_double_macro_label(tmp_path: Path) -> None:
    """全 15 类复用实验的表格主行必须是 `Macro (15)`，不能写成 `Macro (15) (15)`。"""
    from scripts.simplenet_summarize import build_reuse_summary, reuse_results_markdown
    from stfpm.constants import CATEGORIES

    exp = tmp_path / "sn_tta"
    base = tmp_path / "sn_base"
    for category in CATEGORIES:
        for root in (exp, base):
            write_json(
                root / category / "metrics.json",
                {
                    "method": "SimpleNet",
                    "category": category,
                    "image_auroc": 0.8,
                    "pixel_auroc": 0.8,
                    "n_test_good": 1,
                    "n_test_anomaly": 1,
                    "status": "COMPLETED",
                },
            )
    summary, rows = build_reuse_summary(
        exp, base, categories=CATEGORIES, check_lock=False
    )
    markdown = reuse_results_markdown(rows, summary)
    assert "Macro (15)" in markdown
    assert "(15) (15)" not in markdown
