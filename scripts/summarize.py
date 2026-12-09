"""汇总正式实验与消融结果（AGENTS.md §7.3 / §9）。

只读取真实、已通过完整性检查的 ``metrics.json``；不手工录入、不重新推理。
完整 15 类才产生主宏平均，缺类或失败时标记 ``INCOMPLETE``，不用部分均值代替。
逐类值保留完整精度求平均，展示时才统一舍入到四位小数。

用法::

    uv run python -m scripts.summarize --experiment-id stfpm_base
    uv run python -m scripts.summarize --experiment-id stfpm_base --runs-dir /tmp/runs
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

from stfpm.constants import CATEGORIES
from stfpm.utils import sha256_file, write_json

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNS_DIR = REPO_ROOT / "runs"
RESULT_FIELDS = ("category", "image_auroc", "pixel_auroc", "n_test_good", "n_test_anomaly")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--runs-dir", default=str(DEFAULT_RUNS_DIR))
    parser.add_argument(
        "--no-lock-check",
        action="store_true",
        help="仅供 fixture 测试；正式汇总必须校验锁定文件与清单",
    )
    return parser


def _load_metrics(run_dir: Path, *, category: str) -> dict[str, Any]:
    path = run_dir / "metrics.json"
    if not path.is_file():
        raise FileNotFoundError(f"{category}: 缺少 {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("category") != category:
        raise ValueError(f"{category}: metrics.json 类别为 {payload.get('category')!r}")
    if payload.get("method") != "STFPM":
        raise ValueError(f"{category}: 未预期的方法 {payload.get('method')!r}")
    if payload.get("status") != "COMPLETED":
        raise ValueError(f"{category}: 状态 {payload.get('status')!r} 不是 COMPLETED")
    for key in ("image_auroc", "pixel_auroc"):
        value = payload.get(key)
        if not isinstance(value, (int, float)) or not 0.0 <= float(value) <= 1.0:
            raise ValueError(f"{category}: {key}={value!r} 不是 [0,1] 内的数值")
    return payload


def collect_baseline(experiment_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    missing: list[str] = []
    for category in CATEGORIES:
        try:
            payload = _load_metrics(experiment_dir / category, category=category)
        except (FileNotFoundError, ValueError) as exc:
            missing.append(str(exc))
            continue
        rows.append(
            {
                "category": category,
                "image_auroc": float(payload["image_auroc"]),
                "pixel_auroc": float(payload["pixel_auroc"]),
                "n_test_good": payload.get("n_test_good"),
                "n_test_anomaly": payload.get("n_test_anomaly"),
                "checkpoint_sha256": payload.get("checkpoint_sha256"),
            }
        )
    if missing:
        return rows, {"status": "INCOMPLETE", "reason": missing}
    return rows, {"status": "COMPLETED"}


def macro(rows: list[dict[str, Any]], key: str, categories=CATEGORIES) -> float:
    """等权平均：只接受完整类别集合，且在未舍入值上计算。"""
    if len(rows) != len(categories) or {row["category"] for row in rows} != set(categories):
        raise ValueError(f"只有完整 {len(categories)} 类才能计算宏平均")
    return sum(row[key] for row in rows) / len(categories)


def collect_ablations(experiment_dir: Path) -> list[dict[str, Any]]:
    """读取已产出的消融结果，并与同类别基线逐项比较。"""
    results: list[dict[str, Any]] = []
    ablation_root = experiment_dir / "ablations"
    if not ablation_root.is_dir():
        return results
    for ablation_dir in sorted(p for p in ablation_root.iterdir() if p.is_dir()):
        for category in CATEGORIES:
            cat_dir = ablation_dir / category
            if not (cat_dir / "metrics.json").is_file():
                continue
            payload = json.loads((cat_dir / "metrics.json").read_text(encoding="utf-8"))
            baseline_path = experiment_dir / category / "metrics.json"
            baseline = json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path.is_file() else None
            record = {
                "ablation": ablation_dir.name,
                "category": category,
                "image_auroc": float(payload["image_auroc"]),
                "pixel_auroc": float(payload["pixel_auroc"]),
                "layers": payload.get("layers"),
                "fusion": payload.get("fusion"),
                "ablation_config_sha256": payload.get("ablation_config_sha256"),
                "status": payload.get("status"),
            }
            if baseline is not None:
                record["image_delta"] = record["image_auroc"] - float(baseline["image_auroc"])
                record["pixel_delta"] = record["pixel_auroc"] - float(baseline["pixel_auroc"])
            results.append(record)
    return results


def _fmt(value: float) -> str:
    return f"{value:.4f}"


def failure_reason(experiment_dir: Path, *, check_lock: bool) -> str | None:
    """正式汇总前确认锁定与 checkpoint 清单存在且一致。"""
    if not check_lock:
        return None
    lock_path = experiment_dir / "experiment_lock.json"
    manifest_path = experiment_dir / "checkpoint_manifest.json"
    if not lock_path.is_file():
        return f"缺少 {lock_path}；拒绝正式汇总"
    if not manifest_path.is_file():
        return f"缺少 {manifest_path}；拒绝正式汇总"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("lock_sha256") != sha256_file(lock_path):
        return "checkpoint 清单不是由当前锁定文件生成"
    return None


def build_summary(
    experiment_dir: Path, *, check_lock: bool = True
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows, baseline_status = collect_baseline(experiment_dir)
    raw_maps = experiment_dir / "bottle" / "maps"
    summary: dict[str, Any] = {
        "experiment_id": experiment_dir.name,
        "method": "STFPM",
        "categories_completed": len(rows),
        "status": baseline_status["status"],
        "raw_maps_retained": raw_maps.is_dir(),
        "raw_maps_archive": None,
        "baseline": {
            "image_auroc": None,
            "pixel_auroc": None,
            "macro": None,
        },
    }
    if baseline_status["status"] == "COMPLETED":
        image_macro = macro(rows, "image_auroc")
        pixel_macro = macro(rows, "pixel_auroc")
        summary["baseline"] = {
            "image_auroc": image_macro,
            "pixel_auroc": pixel_macro,
            "image_auroc_4dp": _fmt(image_macro),
            "pixel_auroc_4dp": _fmt(pixel_macro),
        }
    else:
        summary["reason"] = baseline_status["reason"]

    ablations = collect_ablations(experiment_dir)
    for entry in ablations:
        entry["image_auroc_4dp"] = _fmt(entry["image_auroc"])
        entry["pixel_auroc_4dp"] = _fmt(entry["pixel_auroc"])
        for key in ("image_delta", "pixel_delta"):
            if key in entry:
                entry[key + "_4dp"] = f"{entry[key]:+.4f}"
    summary["ablations"] = ablations
    summary["lock_check_error"] = failure_reason(experiment_dir, check_lock=check_lock)
    return summary, rows


def write_results_csv(path: Path, rows: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in RESULT_FIELDS})
        if summary["status"] == "COMPLETED":
            writer.writerow(
                {
                    "category": "MACRO(15)",
                    "image_auroc": summary["baseline"]["image_auroc"],
                    "pixel_auroc": summary["baseline"]["pixel_auroc"],
                    "n_test_good": sum(row["n_test_good"] or 0 for row in rows),
                    "n_test_anomaly": sum(row["n_test_anomaly"] or 0 for row in rows),
                }
            )


def results_markdown(rows: list[dict[str, Any]], summary: dict[str, Any]) -> str:
    lines = [
        "# STFPM 主结果与消融",
        "",
        f"- 实验：`{summary['experiment_id']}`",
        f"- 状态：**{summary['status']}**（完成 {summary['categories_completed']}/15 类）",
        f"- 原始异常图保留：`{summary['raw_maps_retained']}`，归档路径：`{summary['raw_maps_archive']}`",
    ]
    if summary["lock_check_error"]:
        lines.append(f"- 锁定校验：**失败** — {summary['lock_check_error']}")
    else:
        lines.append("- 锁定校验：通过（锁定文件与 checkpoint 清单哈希一致）")
    lines += [
        "",
        "## 主实验",
        "",
        "| Method | Category | Image AUROC | Pixel AUROC |",
        "|---|---|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| STFPM | {row['category']} | {_fmt(row['image_auroc'])} | {_fmt(row['pixel_auroc'])} |"
        )
    if summary["status"] == "COMPLETED":
        lines.append(
            f"| STFPM | Macro (15) | **{summary['baseline']['image_auroc_4dp']}** "
            f"| **{summary['baseline']['pixel_auroc_4dp']}** |"
        )
    else:
        lines.append("| STFPM | Macro (15) | INCOMPLETE | INCOMPLETE |")
    if summary["ablations"]:
        lines += [
            "",
            "## 消融（复用基线 checkpoint，仅改推理）",
            "",
            "| Ablation | Category | Layers | Image AUROC | ΔImage | Pixel AUROC | ΔPixel |",
            "|---|---|---|---:|---:|---:|---:|",
        ]
        for entry in summary["ablations"]:
            layers = ", ".join(entry["layers"] or [])
            image_delta = entry.get("image_delta_4dp", "—")
            pixel_delta = entry.get("pixel_delta_4dp", "—")
            lines.append(
                f"| {entry['ablation']} | {entry['category']} | {layers} "
                f"| {entry['image_auroc_4dp']} | {image_delta} "
                f"| {entry['pixel_auroc_4dp']} | {pixel_delta} |"
            )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    experiment_dir = Path(args.runs_dir) / args.experiment_id
    if not experiment_dir.is_dir():
        print(f"错误：实验目录不存在 {experiment_dir}", file=sys.stderr)
        return 2
    summary, rows = build_summary(experiment_dir, check_lock=not args.no_lock_check)
    if summary["lock_check_error"]:
        print(f"锁定校验失败：{summary['lock_check_error']}", file=sys.stderr)
        return 2
    write_results_csv(experiment_dir / "results.csv", rows, summary)
    write_json(experiment_dir / "summary.json", summary)
    (experiment_dir / "results.md").write_text(results_markdown(rows, summary), encoding="utf-8")
    if summary["status"] == "COMPLETED":
        print(
            f"主结果宏平均：Image {summary['baseline']['image_auroc_4dp']} "
            f"Pixel {summary['baseline']['pixel_auroc_4dp']}（15 类）；"
            f"消融 {len({e['ablation'] for e in summary['ablations']})} 项"
        )
    else:
        print(f"主结果 INCOMPLETE：完成 {summary['categories_completed']}/15 类", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
