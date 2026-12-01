"""utils 单元测试：种子、设备、计时、环境记录、原子写。"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from stfpm.utils import (
    Timer,
    collect_env,
    make_generator,
    resolve_device,
    set_seed,
    sha256_file,
    write_json,
)


def test_set_seed_is_reproducible_across_libraries() -> None:
    set_seed(42)
    first = (random.random(), float(np.random.rand()), torch.rand(3))
    set_seed(42)
    second = (random.random(), float(np.random.rand()), torch.rand(3))
    assert first[0] == second[0]
    assert first[1] == second[1]
    assert torch.equal(first[2], second[2])


def test_set_seed_rejects_invalid_values() -> None:
    for bad in (-1, 2**32, 1.5, True):
        with pytest.raises(ValueError):
            set_seed(bad)  # type: ignore[arg-type]


def test_set_seed_records_real_determinism_settings() -> None:
    settings = set_seed(0)
    assert settings["seed"] == 0
    assert settings["cudnn_deterministic"] is True
    assert settings["cudnn_benchmark"] is False
    assert settings["deterministic_algorithms"] == "warn_only"


def test_make_generator_is_deterministic() -> None:
    a = torch.rand(4, generator=make_generator(7))
    b = torch.rand(4, generator=make_generator(7))
    assert torch.equal(a, b)


def test_resolve_device_defaults_to_cpu_without_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device().type == "cpu"
    with pytest.raises(RuntimeError, match="cuda"):
        resolve_device("cuda")


def test_timer_accumulates_and_reports() -> None:
    timer = Timer()
    timer.start("op")
    timer.stop("op")
    timer.start("op")
    timer.stop("op")
    assert timer.totals["op"] >= 0.0
    assert "op" not in timer._starts
    with pytest.raises(KeyError):
        timer.stop("missing")


def test_collect_env_has_required_fields(tmp_path: Path) -> None:
    env = collect_env(data_root=tmp_path)
    for key in ("python", "torch", "torchvision", "cuda_runtime", "gpu", "memory"):
        assert key in env
    assert env["disk"]["path"] == str(tmp_path.resolve())


def test_write_json_is_atomic_and_readable(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "out.json"
    write_json(path, {"b": 2, "a": 1})
    assert json.loads(path.read_text()) == {"b": 2, "a": 1}
    assert not path.with_name("out.json.tmp").exists()


def test_sha256_file_matches_hashlib(tmp_path: Path) -> None:
    import hashlib

    path = tmp_path / "f.bin"
    path.write_bytes(b"stfpm")
    assert sha256_file(path) == hashlib.sha256(b"stfpm").hexdigest()
