"""check_data CLI 的端到端测试（临时 fixture，不读真实数据）。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from scripts.check_data import main


def _write(path: Path, size: tuple[int, int] = (6, 8)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full(size, 100, dtype=np.uint8)).save(path)


def _parse_json(stdout: str) -> list[dict]:
    # CLI 先输出人类可读的 [OK]/[ERROR] 行，最后输出一个 JSON 数组（独占起始行）。
    lines = stdout.splitlines()
    start = next(i for i, line in enumerate(lines) if line.strip() == "[")
    return json.loads("\n".join(lines[start:]))


def test_check_data_reports_counts_and_tensor_shape(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    root = tmp_path
    _write(root / "bottle" / "train" / "good" / "000.png")
    _write(root / "bottle" / "train" / "good" / "001.png")
    # 测试图存在，但 train 检查不得扫描它。
    _write(root / "bottle" / "test" / "good" / "000.png")
    exit_code = main(
        ["--data-root", str(root), "--category", "bottle", "--image-size", "4", "4"]
    )
    assert exit_code == 0
    report = _parse_json(capsys.readouterr().out)
    assert report[0]["status"] == "OK"
    assert report[0]["n_train_good"] == 2
    assert report[0]["orig_sizes"] == {"6x8": 2}
    assert report[0]["sample_tensor_shape"] == [3, 4, 4]


def test_check_data_fails_on_escape_symlink(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    root = tmp_path
    _write(root / "bottle" / "train" / "good" / "000.png")
    _write(root / "bottle" / "test" / "good" / "000.png")
    (root / "bottle" / "train" / "good" / "leak.png").symlink_to(
        (root / "bottle" / "test" / "good" / "000.png").resolve()
    )
    exit_code = main(["--data-root", str(root), "--category", "bottle"])
    assert exit_code == 1
    report = _parse_json(capsys.readouterr().out)
    assert report[0]["status"] == "ERROR"


def test_check_data_rejects_invalid_category(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        main(["--data-root", str(tmp_path), "--category", "unicorn"])


def test_check_data_requires_category_or_all(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        main(["--data-root", str(tmp_path)])


def test_check_data_all_reports_every_category(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    from stfpm.constants import CATEGORIES

    for category in CATEGORIES:
        _write(tmp_path / category / "train" / "good" / "000.png")
    exit_code = main(
        ["--data-root", str(tmp_path), "--all", "--image-size", "4", "4"]
    )
    assert exit_code == 0
    report = _parse_json(capsys.readouterr().out)
    assert [row["category"] for row in report] == list(CATEGORIES)
    assert all(row["status"] == "OK" and row["n_train_good"] == 1 for row in report)
