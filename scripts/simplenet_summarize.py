"""汇总 SimpleNet 正式实验与消融结果。

仅读取真实、已通过完整性检查的 ``metrics.json``；完整 15 类才计算主宏平均，
缺类或失败时标记 ``INCOMPLETE``。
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

from scripts.summarize import RESULT_FIELDS, macro

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNS_DIR = REPO_ROOT / "runs"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--runs-dir", default=str(DEFAULT_RUNS_DIR))
    parser.add_argument(
        "--baseline-id",
        default=None,
        help="复用基线 checkpoint 的推理实验：从该已锁定实验读取基线与差值来源",
    )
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
    if payload.get("method") != "SimpleNet":
        raise ValueError(f"{category}: 未预期的方法 {payload.get('method')!r}")
    if payload.get("status") != "COMPLETED":
        raise ValueError(f"{category}: 状态 {payload.get('status')!r} 不是 COMPLETED")
    for key in ("image_auroc", "pixel_auroc"):
        value = payload.get(key)
        if not isinstance(value, (int, float)) or not 0.0 <= float(value) <= 1.0:
            raise ValueError(f"{category}: {key}={value!r} 不是 [0,1] 内的数值")
    return payload


def collect_baseline(
    experiment_dir: Path, categories: tuple[str, ...] = CATEGORIES
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    missing: list[str] = []
    for category in categories:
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


def collect_ablations(experiment_dir: Path) -> list[dict[str, Any]]:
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
                "gaussian_sigma": payload.get("gaussian_sigma"),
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


def _subset_mean(rows: list[dict[str, Any]], key: str) -> float:
    """在未舍入值上对给定子集等权平均；缺失字段的样本不参与统计。"""
    values = [float(row[key]) for row in rows if key in row]
    if not values:
        raise ValueError(f"没有可用于 {key} 的类别结果")
    return sum(values) / len(values)


def _category_scores(experiment_dir: Path, categories: list[str]) -> dict[str, dict[str, float]]:
    scores: dict[str, dict[str, float]] = {}
    for category in categories:
        path = experiment_dir / category / "metrics.json"
        if not path.is_file():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        scores[category] = {
            "image_auroc": float(payload["image_auroc"]),
            "pixel_auroc": float(payload["pixel_auroc"]),
        }
    return scores


def build_reuse_summary(
    experiment_dir: Path,
    baseline_dir: Path,
    *,
    categories: tuple[str, ...],
    check_lock: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """汇总复用基线 checkpoint 的推理实验。

    主结果来自 ``experiment_dir/<category>/metrics.json``；基线分数与逐类差值从
    ``baseline_dir`` 读取。``categories`` 必须是配置中预先登记的类别子集。
    """
    rows, status = collect_baseline(experiment_dir, categories)
    category_list = list(categories)
    baseline_scores = _category_scores(baseline_dir, category_list)
    for row in rows:
        base = baseline_scores.get(row["category"])
        if base is None:
            status = {
                "status": "INCOMPLETE",
                "reason": [f"{row['category']}: 基线缺失 metrics.json"],
            }
            continue
        row["baseline_image_auroc"] = base["image_auroc"]
        row["baseline_pixel_auroc"] = base["pixel_auroc"]
        row["image_delta"] = row["image_auroc"] - base["image_auroc"]
        row["pixel_delta"] = row["pixel_auroc"] - base["pixel_auroc"]
    summary: dict[str, Any] = {
        "experiment_id": experiment_dir.name,
        "baseline_experiment_id": baseline_dir.name,
        "method": "SimpleNet",
        "variant": "reuse_baseline_checkpoint",
        "categories_completed": len(rows),
        "categories_planned": category_list,
        "status": status["status"],
        "raw_maps_retained": any((experiment_dir / category / "maps").is_dir() for category in category_list),
        "raw_maps_archive": None,
        "baseline": {"image_auroc": None, "pixel_auroc": None, "macro": None},
    }
    if status["status"] == "COMPLETED" and rows:
        image_macro = _subset_mean(rows, "image_auroc")
        pixel_macro = _subset_mean(rows, "pixel_auroc")
        summary["subset_macro"] = {
            "categories": category_list,
            "image_auroc": image_macro,
            "pixel_auroc": pixel_macro,
            "image_auroc_4dp": _fmt(image_macro),
            "pixel_auroc_4dp": _fmt(pixel_macro),
        }
        baseline_rows = [row for row in rows if "baseline_image_auroc" in row]
        if baseline_rows:
            summary["subset_macro"]["baseline_image_auroc"] = _subset_mean(
                baseline_rows, "baseline_image_auroc"
            )
            summary["subset_macro"]["baseline_pixel_auroc"] = _subset_mean(
                baseline_rows, "baseline_pixel_auroc"
            )
            summary["subset_macro"]["image_delta"] = _subset_mean(baseline_rows, "image_delta")
            summary["subset_macro"]["pixel_delta"] = _subset_mean(baseline_rows, "pixel_delta")
        # 覆盖全部 15 类时该均值就是真正的 15 类宏平均，标签必须如实反映。
        summary["macro_scope"] = (
            "all_15_categories" if set(category_list) == set(CATEGORIES) else "subset"
        )
    else:
        summary["reason"] = status["reason"]
    # 复用实验的消融同样只覆盖预先登记的子集；差值相对基线同类别结果。
    summary["ablations"] = collect_reuse_ablations(experiment_dir, baseline_dir)
    summary["ablation_macro"] = _ablation_macro(summary["ablations"])
    summary["lock_check_error"] = reuse_failure_reason(experiment_dir, baseline_dir, check_lock=check_lock)
    return summary, rows


def _ablation_macro(entries: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """按消融名对覆盖到的类别等权平均；只汇总存在基线差值的完整条目。"""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for entry in entries:
        if "image_delta" not in entry:
            continue
        grouped.setdefault(entry["ablation"], []).append(entry)
    result: dict[str, dict[str, Any]] = {}
    for name, group in grouped.items():
        agg: dict[str, Any] = {
            "n_categories": len(group),
            "categories": [entry["category"] for entry in group],
            "image_auroc": _subset_mean(group, "image_auroc"),
            "pixel_auroc": _subset_mean(group, "pixel_auroc"),
            "baseline_image_auroc": _subset_mean(group, "baseline_image_auroc"),
            "baseline_pixel_auroc": _subset_mean(group, "baseline_pixel_auroc"),
        }
        agg["image_delta"] = _subset_mean(group, "image_delta")
        agg["pixel_delta"] = _subset_mean(group, "pixel_delta")
        agg["image_auroc_4dp"] = _fmt(agg["image_auroc"])
        agg["pixel_auroc_4dp"] = _fmt(agg["pixel_auroc"])
        result[name] = agg
    return result


def collect_reuse_ablations(experiment_dir: Path, baseline_dir: Path) -> list[dict[str, Any]]:
    """收集复用基线实验的消融指标，并附上与基线同类别结果的未舍入差值。"""
    results: list[dict[str, Any]] = []
    ablation_root = experiment_dir / "ablations"
    if not ablation_root.is_dir():
        return results
    for ablation_dir in sorted(p for p in ablation_root.iterdir() if p.is_dir()):
        for category_dir in sorted(p for p in ablation_dir.iterdir() if p.is_dir()):
            metrics_path = category_dir / "metrics.json"
            if not metrics_path.is_file():
                continue
            payload = json.loads(metrics_path.read_text(encoding="utf-8"))
            record: dict[str, Any] = {
                "ablation": ablation_dir.name,
                "category": category_dir.name,
                "image_auroc": float(payload["image_auroc"]),
                "pixel_auroc": float(payload["pixel_auroc"]),
                "gaussian_sigma": payload.get("gaussian_sigma"),
                "tta": payload.get("tta"),
                "ablation_config_sha256": payload.get("ablation_config_sha256"),
                "status": payload.get("status"),
            }
            baseline_path = baseline_dir / category_dir.name / "metrics.json"
            if baseline_path.is_file():
                baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
                record["baseline_image_auroc"] = float(baseline["image_auroc"])
                record["baseline_pixel_auroc"] = float(baseline["pixel_auroc"])
                record["image_delta"] = record["image_auroc"] - record["baseline_image_auroc"]
                record["pixel_delta"] = record["pixel_auroc"] - record["baseline_pixel_auroc"]
            results.append(record)
    return results


def reuse_failure_reason(
    experiment_dir: Path, baseline_dir: Path, *, check_lock: bool
) -> str | None:
    """复用基线实验的锁定校验：本实验有锁定文件，基线清单可由基线锁定文件验证。"""
    if not check_lock:
        return None
    lock_path = experiment_dir / "experiment_lock.json"
    if not lock_path.is_file():
        return f"缺少 {lock_path}；拒绝正式汇总"
    baseline_lock = baseline_dir / "experiment_lock.json"
    baseline_manifest = baseline_dir / "checkpoint_manifest.json"
    if not baseline_lock.is_file():
        return f"缺少基线锁定文件 {baseline_lock}"
    if not baseline_manifest.is_file():
        return f"缺少基线 checkpoint 清单 {baseline_manifest}"
    manifest = json.loads(baseline_manifest.read_text(encoding="utf-8"))
    if manifest.get("lock_sha256") != sha256_file(baseline_lock):
        return "基线 checkpoint 清单不是由基线锁定文件生成"
    return None


def reuse_results_markdown(rows: list[dict[str, Any]], summary: dict[str, Any]) -> str:
    full_scope = summary.get("macro_scope") == "all_15_categories"
    mean_label = "Macro (15)" if full_scope else "Subset mean"
    categories = ", ".join(summary.get("subset_macro", {}).get("categories", summary.get("categories_planned", []))) or "—"
    if summary.get("status") == "COMPLETED" and "subset_macro" in summary:
        sub = summary["subset_macro"]
        baseline_label = "基线 15 类宏平均" if full_scope else "基线子集均值"
        baseline_note = (
            f"- {baseline_label}：Image {_fmt(sub['baseline_image_auroc'])} / "
            f"Pixel {_fmt(sub['baseline_pixel_auroc'])}；"
            f"差值 ΔImage {_fmt_signed(sub['image_delta'])} / "
            f"ΔPixel {_fmt_signed(sub['pixel_delta'])}"
            if "baseline_image_auroc" in sub
            else f"- {baseline_label}：缺失"
        )
    else:
        baseline_note = f"- {scope_zh}尚未完成，未计算。"
    scope_note = (
        "- 说明：覆盖全部 15 类，均值即等权 15 类宏平均；差值为未舍入值相减。"
        if full_scope
        else "- 说明：子集均值只与基线同一子集比较，不与 15 类宏平均直接比较；差值为未舍入值相减。"
    )
    lines = [
        "# SimpleNet 复用基线 checkpoint 的推理实验",
        "",
        f"- 实验：`{summary['experiment_id']}`（复用 `{summary['baseline_experiment_id']}` 的 checkpoint）",
        f"- 类别：{categories}",
        f"- 状态：**{summary['status']}**（完成 {summary['categories_completed']} 类）",
        baseline_note,
        scope_note,
        "",
        "| Category | Baseline Image | Image AUROC | ΔImage | Baseline Pixel | Pixel AUROC | ΔPixel |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['category']} | {_fmt(row.get('baseline_image_auroc', float('nan')))} "
            f"| {_fmt(row['image_auroc'])} | {_fmt_signed(row.get('image_delta', float('nan')))} "
            f"| {_fmt(row.get('baseline_pixel_auroc', float('nan')))} "
            f"| {_fmt(row['pixel_auroc'])} | {_fmt_signed(row.get('pixel_delta', float('nan')))} |"
        )
    if "subset_macro" in summary:
        sub = summary["subset_macro"]
        lines.append(
            f"| **{mean_label} ({len(sub['categories'])})** | — | **{sub['image_auroc_4dp']}** "
            f"| {_fmt_signed(sub.get('image_delta', float('nan')))} | — "
            f"| **{sub['pixel_auroc_4dp']}** | {_fmt_signed(sub.get('pixel_delta', float('nan')))} |"
        )
    if summary.get("ablations"):
        lines += [
            "",
            "## 消融（复用同一基线 checkpoint，仅改推理端 TTA 参数）",
            "",
            "| Ablation | Alpha | Penalty | Category | Baseline Image | Image AUROC | ΔImage "
            "| Baseline Pixel | Pixel AUROC | ΔPixel |",
            "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|",
        ]
        for entry in summary["ablations"]:
            tta = entry.get("tta") or {}
            lines.append(
                f"| {entry['ablation']} | {tta.get('alpha', '—')} | {tta.get('penalty', '—')} "
                f"| {entry['category']} | {_fmt(entry.get('baseline_image_auroc', float('nan')))} "
                f"| {_fmt(entry['image_auroc'])} | {_fmt_signed(entry.get('image_delta', float('nan')))} "
                f"| {_fmt(entry.get('baseline_pixel_auroc', float('nan')))} "
                f"| {_fmt(entry['pixel_auroc'])} | {_fmt_signed(entry.get('pixel_delta', float('nan')))} |"
            )
        lines += [
            "",
            "### 消融均值（每个变体覆盖的类别等权平均）",
            "",
            "| Ablation | Categories | Image AUROC | ΔImage | Pixel AUROC | ΔPixel |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for name, agg in summary.get("ablation_macro", {}).items():
            lines.append(
                f"| {name} | {agg['n_categories']} | **{agg['image_auroc_4dp']}** "
                f"| {_fmt_signed(agg.get('image_delta', float('nan')))} "
                f"| **{agg['pixel_auroc_4dp']}** | {_fmt_signed(agg.get('pixel_delta', float('nan')))} |"
            )
    lines.append("")
    return "\n".join(lines)


def _fmt_signed(value: float) -> str:
    return "—" if value != value else f"{value:+.4f}"


def _planned_categories(experiment_dir: Path) -> tuple[str, ...]:
    """从锁定文件中读取 baseline.categories，避免把计划子集写死在汇总脚本里。"""
    lock_path = experiment_dir / "experiment_lock.json"
    if not lock_path.is_file():
        raise FileNotFoundError(f"缺少锁定文件 {lock_path}；无法确定复用实验的类别子集")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    baseline = lock.get("baseline")
    if not isinstance(baseline, dict) or not baseline.get("categories"):
        raise ValueError(f"{lock_path} 缺少 baseline.categories；该实验不是复用基线实验")
    return tuple(baseline["categories"])


def failure_reason(experiment_dir: Path, *, check_lock: bool) -> str | None:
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
        "method": "SimpleNet",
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
        if summary.get("variant") == "reuse_baseline_checkpoint":
            # 复用实验只覆盖预先登记的子集，不得写成能冒充 15 类宏平均的 MACRO(15) 行。
            if summary["status"] == "COMPLETED" and "subset_macro" in summary:
                sub = summary["subset_macro"]
                write_results_csv_subset = (
                    "MACRO(15)"
                    if summary.get("macro_scope") == "all_15_categories"
                    else f"SUBSET({len(sub['categories'])})"
                )
                writer.writerow(
                    {
                        "category": write_results_csv_subset,
                        "image_auroc": sub["image_auroc"],
                        "pixel_auroc": sub["pixel_auroc"],
                        "n_test_good": sum(row["n_test_good"] or 0 for row in rows),
                        "n_test_anomaly": sum(row["n_test_anomaly"] or 0 for row in rows),
                    }
                )
        elif summary["status"] == "COMPLETED":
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
        "# SimpleNet 主结果与消融",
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
            f"| SimpleNet | {row['category']} | {_fmt(row['image_auroc'])} | {_fmt(row['pixel_auroc'])} |"
        )
    if summary["status"] == "COMPLETED":
        lines.append(
            f"| SimpleNet | Macro (15) | **{summary['baseline']['image_auroc_4dp']}** "
            f"| **{summary['baseline']['pixel_auroc_4dp']}** |"
        )
    else:
        lines.append("| SimpleNet | Macro (15) | INCOMPLETE | INCOMPLETE |")
    if summary["ablations"]:
        lines += [
            "",
            "## 消融（复用基线 checkpoint，仅改推理平滑）",
            "",
            "| Ablation | Category | Gaussian Sigma | Image AUROC | ΔImage | Pixel AUROC | ΔPixel |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for entry in summary["ablations"]:
            sigma = entry.get("gaussian_sigma", "—")
            image_delta = entry.get("image_delta_4dp", "—")
            pixel_delta = entry.get("pixel_delta_4dp", "—")
            lines.append(
                f"| {entry['ablation']} | {entry['category']} | {sigma} "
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
    if args.baseline_id is not None:
        categories = _planned_categories(experiment_dir)
        summary, rows = build_reuse_summary(
            experiment_dir,
            Path(args.runs_dir) / args.baseline_id,
            categories=categories,
            check_lock=not args.no_lock_check,
        )
    else:
        summary, rows = build_summary(experiment_dir, check_lock=not args.no_lock_check)
    if summary["lock_check_error"]:
        print(f"锁定校验失败：{summary['lock_check_error']}", file=sys.stderr)
        return 2
    write_results_csv(experiment_dir / "results.csv", rows, summary)
    write_json(experiment_dir / "summary.json", summary)
    if summary["status"] == "COMPLETED":
        if summary.get("variant") == "reuse_baseline_checkpoint":
            sub = summary["subset_macro"]
            label = (
                "15 类宏平均"
                if summary.get("macro_scope") == "all_15_categories"
                else f"子集均值（{len(sub['categories'])} 类，非 15 类宏平均）"
            )
            print(
                f"{label}："
                f"Image {sub['image_auroc_4dp']} / Pixel {sub['pixel_auroc_4dp']}；"
                f"差值 ΔImage {_fmt_signed(sub.get('image_delta', float('nan')))} / "
                f"ΔPixel {_fmt_signed(sub.get('pixel_delta', float('nan')))}；"
                f"消融 {len({e['ablation'] for e in summary['ablations']})} 项"
            )
        else:
            print(
                f"主结果宏平均：Image {summary['baseline']['image_auroc_4dp']} "
                f"Pixel {summary['baseline']['pixel_auroc_4dp']}（15 类）；"
                f"消融 {len({e['ablation'] for e in summary['ablations']})} 项"
            )
    else:
        print(f"主结果 INCOMPLETE：完成 {summary['categories_completed']}/15 类", file=sys.stderr)
    if args.baseline_id is not None:
        (experiment_dir / "results.md").write_text(
            reuse_results_markdown(rows, summary), encoding="utf-8"
        )
    else:
        (experiment_dir / "results.md").write_text(
            results_markdown(rows, summary), encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
