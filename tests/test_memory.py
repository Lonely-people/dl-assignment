"""内存压测与子进程回落测试（小规模；完整 160×1024² 见 PROGRESS.md 实测）。"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from scripts.memory_bench import run_benchmark


def test_small_benchmark_runs_and_reports() -> None:
    result = run_benchmark(n_images=4, h=64, w=64)
    assert 0.0 <= result["pixel_auroc"] <= 1.0
    assert result["n_images"] == 4
    assert result["peak_rss"] > 0
    assert result["parent_rss_after"] >= 0
    # 小规模下父进程不应保留像素数据。
    assert result["parent_memory_recovered"] is True
    assert result["threshold"] == 0.60


def test_worker_writes_json(tmp_path: Path) -> None:
    output = tmp_path / "out.json"
    completed = subprocess.run(
        [sys.executable, "-m", "scripts.memory_bench", "--worker", str(output), "2", "32", "32"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(output.read_text())
    assert payload["n_images"] == 2 and payload["shape"] == [32, 32]
    assert payload["peak_rss"] >= payload["baseline_rss"]
