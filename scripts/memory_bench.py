"""内存压测：``160 × 1024 × 1024`` 的课程 pixel_auroc 峰值与子进程回落。

AGENTS.md §4.4 要求记录峰值 RSS；本机可用内存只有约 3 GiB，需实测决定是否
按缺陷类型分块。脚本只生成合成数据，不读真实数据集。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def _rss_bytes() -> int:
    """当前进程 RSS，读 /proc/self/status（kB）。"""
    with open("/proc/self/status", "r", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    return 0


def _hw() -> dict:
    info: dict = {}
    with open("/proc/meminfo", "r", encoding="utf-8") as handle:
        for line in handle:
            key, _, rest = line.partition(":")
            if key in ("MemTotal", "MemAvailable"):
                info[key] = int(rest.split()[0]) * 1024
    return info


def worker_main(output: str, n_images: int, h: int, w: int) -> int:
    """子进程：生成数据并调用课程 pixel_auroc，记录峰值 RSS。"""
    import resource

    from metrics import pixel_auroc

    rng = np.random.default_rng(0)
    maps = [rng.random((h, w), dtype=np.float32) for _ in range(n_images)]
    masks = [rng.random((h, w)) > 0.95 for _ in range(n_images)]
    baseline = _rss_bytes()
    result = pixel_auroc(masks, maps)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024  # Linux: KiB -> bytes
    Path(output).write_text(
        json.dumps(
            {
                "pixel_auroc": result,
                "n_images": n_images,
                "shape": [h, w],
                "baseline_rss": baseline,
                "peak_rss": peak,
                "meminfo": _hw(),
            }
        ),
        encoding="utf-8",
    )
    return 0


def run_benchmark(
    n_images: int = 160, h: int = 1024, w: int = 1024, *, python: str | None = None
) -> dict:
    """父进程启动子进程压测，记录子进程前后父进程 RSS。"""
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "result.json"
        before = _rss_bytes()
        completed = subprocess.run(
            [python or sys.executable, "-m", "scripts.memory_bench", "--worker",
             str(output), str(n_images), str(h), str(w)],
            capture_output=True,
            text=True,
            check=False,
        )
        after = _rss_bytes()
        if completed.returncode != 0:
            raise RuntimeError(f"压测子进程失败：{completed.stderr.strip()[-2000:]}")
        result = json.loads(output.read_text(encoding="utf-8"))
    available = result["meminfo"].get("MemAvailable", 0)
    # 峰值 RSS 相对可用内存的比例；超过 60% 时按 §4.4 考虑分块评测。
    result["peak_vs_available"] = result["peak_rss"] / available if available else None
    result["parent_rss_before"] = before
    result["parent_rss_after"] = after
    result["parent_rss_delta"] = after - before
    threshold = 0.60
    result["threshold"] = threshold
    result["chunking_needed"] = bool(
        result["peak_vs_available"] is not None and result["peak_vs_available"] > threshold
    )
    # 子进程退出后父进程 RSS 应回落到基线附近（允许 64 MiB 波动）。
    result["parent_memory_recovered"] = result["parent_rss_delta"] < 64 * 2**20
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--worker", nargs=4, metavar=("OUTPUT", "N", "H", "W"))
    parser.add_argument("--n-images", type=int, default=160)
    parser.add_argument("--size", type=int, nargs=2, default=[1024, 1024])
    parser.add_argument("--json", action="store_true", help="只输出 JSON")
    args = parser.parse_args(argv)
    if args.worker:
        output, n, h, w = args.worker
        return worker_main(output, int(n), int(h), int(w))
    result = run_benchmark(args.n_images, int(args.size[0]), int(args.size[1]))
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(
            f"{result['n_images']} × {result['shape'][0]}×{result['shape'][1]}: "
            f"peak RSS {result['peak_rss'] / 2**20:.0f} MiB, "
            f"available {result['meminfo'].get('MemAvailable', 0) / 2**20:.0f} MiB, "
            f"peak/available {result['peak_vs_available']:.1%}, "
            f"parent delta {result['parent_rss_delta'] / 2**20:+.1f} MiB, "
            f"chunking_needed={result['chunking_needed']}"
        )
    # 触发分块只表示需要替代方案，不是脚本失败。
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
