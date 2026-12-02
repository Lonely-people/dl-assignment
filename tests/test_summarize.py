"""测试：结果汇总只从真实产物生成，宏平均规则与锁定校验。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.summarize import build_summary, macro, write_results_csv, results_markdown
from stfpm.constants import CATEGORIES
from stfpm.utils import sha256_file, write_json


def _baseline_metrics(image: float, pixel: float) -> dict:
    return {
        "method": "STFPM",
        "category": "x",
        "image_auroc": image,
        "pixel_auroc": pixel,
        "n_test_good": 2,
        "n_test_anomaly": 3,
        "status": "COMPLETED",
        "checkpoint_sha256": "deadbeef",
    }


def _write_experiment(root: Path, categories=CATEGORIES) -> Path:
    experiment = root / "exp"
    lock = {"experiment_id": "exp"}
    write_json(experiment / "experiment_lock.json", lock)
    write_json(
        experiment / "checkpoint_manifest.json",
        {"lock_sha256": sha256_file(experiment / "experiment_lock.json")},
    )
    for index, category in enumerate(categories):
        run = experiment / category
        run.mkdir(parents=True, exist_ok=True)
        payload = _baseline_metrics(0.5 + 0.01 * index, 0.6 + 0.01 * index)
        payload["category"] = category
        write_json(run / "metrics.json", payload)
        (run / "maps").mkdir()
    return experiment


def test_macro_requires_all_categories() -> None:
    rows = [{"category": c, "image_auroc": 0.5} for c in CATEGORIES[:-1]]
    with pytest.raises(ValueError):
        macro(rows, "image_auroc")


def test_complete_experiment_yields_macro(tmp_path: Path) -> None:
    experiment = _write_experiment(tmp_path)
    summary, rows = build_summary(experiment, check_lock=True)
    assert summary["status"] == "COMPLETED"
    assert summary["categories_completed"] == 15
    assert summary["lock_check_error"] is None
    expected = macro(rows, "image_auroc")
    assert summary["baseline"]["image_auroc"] == expected
    assert summary["raw_maps_retained"] is True
    assert summary["raw_maps_archive"] is None


def test_missing_category_marks_incomplete_and_ignores_partial_mean(tmp_path: Path) -> None:
    experiment = _write_experiment(tmp_path, categories=CATEGORIES[:-1])
    summary, rows = build_summary(experiment, check_lock=True)
    assert summary["status"] == "INCOMPLETE"
    assert summary["categories_completed"] == 14
    assert summary["baseline"]["image_auroc"] is None


def test_lock_mismatch_is_reported(tmp_path: Path) -> None:
    experiment = _write_experiment(tmp_path)
    write_json(experiment / "checkpoint_manifest.json", {"lock_sha256": "wrong"})
    summary, _ = build_summary(experiment, check_lock=True)
    assert summary["lock_check_error"]


def test_results_csv_and_markdown_include_macro(tmp_path: Path) -> None:
    experiment = _write_experiment(tmp_path)
    summary, rows = build_summary(experiment, check_lock=True)
    write_results_csv(experiment / "results.csv", rows, summary)
    text = (experiment / "results.csv").read_text(encoding="utf-8")
    assert "MACRO(15)" in text
    markdown = results_markdown(rows, summary)
    assert "Macro (15)" in markdown and "**" in markdown


def test_ablation_deltas_are_reported(tmp_path: Path) -> None:
    experiment = _write_experiment(tmp_path)
    cat = experiment / "ablations" / "single_scale_inference" / "bottle"
    cat.mkdir(parents=True)
    base = json.loads((experiment / "bottle" / "metrics.json").read_text(encoding="utf-8"))
    payload = dict(base)
    payload["image_auroc"] = base["image_auroc"] - 0.05
    payload["pixel_auroc"] = base["pixel_auroc"] - 0.01
    payload["layers"] = ["layer2"]
    payload["ablation_config_sha256"] = "abc"
    write_json(cat / "metrics.json", payload)
    summary, _ = build_summary(experiment, check_lock=True)
    entry = summary["ablations"][0]
    assert entry["category"] == "bottle"
    assert entry["image_delta"] == pytest.approx(-0.05)
    assert entry["pixel_delta"] == pytest.approx(-0.01)
