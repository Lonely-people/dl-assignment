"""可复现性、设备与运行环境记录。

不引入 psutil：内存读 ``/proc/meminfo``，磁盘用 ``shutil.disk_usage``，
系统信息读 ``/etc/os-release`` 与 ``nvidia-smi``（只读查询）。
"""

from __future__ import annotations

import json
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch


def set_seed(seed: int, *, deterministic: bool = True) -> dict[str, Any]:
    """设置 Python/NumPy/torch 的随机种子，返回实际生效的确定性设置。

    确定性模式在算子或平台受限时可能不可用；这里只记录真实设置，
    不保证跨平台逐位一致（AGENTS.md §6.3）。
    """
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2**32:
        raise ValueError(f"seed 必须是 [0, 2**32) 内的整数，收到 {seed!r}")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # cuDNN：deterministic=True 时禁止非确定性算法；benchmark 关闭以避免自动调优。
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = False
    settings = {
        "seed": seed,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cuda_available": torch.cuda.is_available(),
    }
    if deterministic:
        # torch.use_deterministic_algorithms 在部分算子缺少确定性实现时会抛错；
        # 先尝试开启，失败则记录原因并保持默认，不静默假装已开启。
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
            settings["deterministic_algorithms"] = "warn_only"
        except Exception as exc:  # pragma: no cover - 依赖平台
            settings["deterministic_algorithms"] = f"unavailable: {exc}"
    return settings


def make_generator(seed: int) -> torch.Generator:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def seed_worker(worker_id: int) -> None:
    """DataLoader worker 初始化：从 torch 派生的种子重置各库。"""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def resolve_device(requested: str | None = None) -> torch.device:
    if requested is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"请求了 {requested}，但本机 torch.cuda.is_available() 为 False")
    return device


class Timer:
    """累计计时；每个阶段单独记录，不把估算写成实测。"""

    def __init__(self) -> None:
        self._starts: dict[str, float] = {}
        self.totals: dict[str, float] = {}

    def start(self, name: str) -> None:
        self._starts[name] = time.perf_counter()

    def stop(self, name: str) -> float:
        if name not in self._starts:
            raise KeyError(f"计时器 {name!r} 尚未 start")
        elapsed = time.perf_counter() - self._starts.pop(name)
        self.totals[name] = self.totals.get(name, 0.0) + elapsed
        return elapsed


def _read_meminfo() -> dict[str, int]:
    info: dict[str, int] = {}
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as handle:
            for line in handle:
                key, _, rest = line.partition(":")
                value = rest.strip().split()[0] if rest.strip() else "0"
                if value.isdigit():
                    info[key] = int(value) * 1024  # kB -> 字节
    except OSError:
        pass
    return info


def _os_release() -> dict[str, str]:
    result: dict[str, str] = {}
    try:
        with open("/etc/os-release", "r", encoding="utf-8") as handle:
            for line in handle:
                key, _, value = line.strip().partition("=")
                if key in ("NAME", "VERSION_ID", "PRETTY_NAME"):
                    result[key] = value.strip('"')
    except OSError:
        pass
    return result


def gpu_info() -> dict[str, Any]:
    if not torch.cuda.is_available():
        return {"cuda_available": False}
    properties = torch.cuda.get_device_properties(0)
    info: dict[str, Any] = {
        "cuda_available": True,
        "name": properties.name,
        "capability": list(torch.cuda.get_device_capability(0)),
        "total_vram_bytes": properties.total_memory,
        "device_count": torch.cuda.device_count(),
    }
    try:
        output = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        lines = output.stdout.strip().splitlines()
        if output.returncode == 0 and lines:
            info["driver_version"] = lines[0]
    except (OSError, subprocess.SubprocessError):
        pass
    return info


def collect_env(*, data_root: str | Path | None = None) -> dict[str, Any]:
    """记录可复现所需的环境信息；只做只读查询。"""
    import torchvision

    memory = _read_meminfo()
    env: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "os_release": _os_release(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "cuda_runtime": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "numpy": np.__version__,
        "gpu": gpu_info(),
        "memory": {
            "total_bytes": memory.get("MemTotal"),
            "available_bytes": memory.get("MemAvailable"),
            "swap_total_bytes": memory.get("SwapTotal"),
        },
    }
    try:
        import sklearn

        env["scikit_learn"] = sklearn.__version__
    except ImportError:  # pragma: no cover
        pass
    if data_root is not None:
        root = Path(data_root)
        if root.exists():
            usage = __import__("shutil").disk_usage(root)
            env["disk"] = {
                "path": str(root.resolve()),
                "total_bytes": usage.total,
                "free_bytes": usage.free,
                "used_bytes": usage.used,
            }
    return env


def write_json(path: str | Path, payload: Any) -> Path:
    """原子写出 JSON：先写临时文件再替换，失败不破坏已有文件。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, target)
    return target


def sha256_file(path: str | Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cuda_memory_stats(device: torch.device | None = None) -> dict[str, int] | None:
    """记录 torch 口径的显存峰值；与 nvidia-smi 的进程口径不同。"""
    if not torch.cuda.is_available():
        return None
    index = device.index if device is not None and device.index is not None else torch.cuda.current_device()
    return {
        "max_memory_allocated": int(torch.cuda.max_memory_allocated(index)),
        "max_memory_reserved": int(torch.cuda.max_memory_reserved(index)),
    }
