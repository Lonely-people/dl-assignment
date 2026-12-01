"""训练器单元测试：用临时 fixture 做端到端 1 epoch 训练与恢复。

Teacher 使用 ``random_for_test()`` 以免依赖权重下载；正式训练由
``scripts.train`` 通过 ``build_teacher_and_student()`` 加载 ImageNet 权重。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from stfpm.config import load_config, validate_config
from stfpm.trainer import TrainResult, TrainingError, train_category
from stfpm.trainer import build_optimizer_and_scheduler
from stfpm.model import Student

CATEGORY = "bottle"


def _write(path, value=120, size=(16, 16)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((*size, 3), value, dtype=np.uint8)).save(path)


def _build_root(tmp_path, n_train=4):
    root = tmp_path / "data"
    for index in range(n_train):
        _write(root / CATEGORY / "train" / "good" / f"{index:03d}.png", 100 + index)
    return root


def _config_file(tmp_path, **overrides):
    raw = yaml.safe_load((Path(__file__).parents[1] / "configs" / "stfpm.yaml").read_text())
    raw["data"]["image_size"] = [32, 32]
    raw["train"].update({"epochs": 1, "batch_size": 2, "num_workers": 0, "amp": False})
    raw["experiment"]["name"] = "test_exp"
    override_text = [f"{key}={value}" for key, value in overrides.items()] if overrides else []
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(raw))
    return load_config(str(path), override_text)


@pytest.fixture(autouse=True)
def _random_teacher(monkeypatch: pytest.MonkeyPatch):
    # 训练器内部调用 build_teacher_and_student；测试替换为随机 Teacher。
    import stfpm.trainer as trainer

    from stfpm.model import Teacher

    monkeypatch.setattr(
        trainer, "build_teacher_and_student", lambda: (Teacher.random_for_test(), Student())
    )


def test_single_epoch_training_writes_artifacts(tmp_path) -> None:
    root = _build_root(tmp_path, n_train=5)
    config = _config_file(tmp_path)
    run_dir = tmp_path / "runs" / "test_exp" / CATEGORY
    result = train_category(config, root, CATEGORY, run_dir)

    assert isinstance(result, TrainResult)
    assert result.epochs_completed == 1 and result.total_epochs == 1
    # 5 张 / batch=2 / drop_last -> 每 epoch 丢弃 1 张，2 步。
    assert result.dropped_samples_per_epoch == 1
    assert result.steps == 2 and result.optimizer_updates == 2
    assert (run_dir / "train.csv").exists()
    assert (run_dir / "train_summary.json").exists()
    checkpoint = torch.load(run_dir / "checkpoints" / "last.pt", weights_only=False)
    assert checkpoint["completed"] is True
    assert checkpoint["category"] == CATEGORY
    assert checkpoint["training_config_sha256"] == config.training_config_sha256
    assert checkpoint["rng"]["torch"] is not None
    summary = __import__("json").loads((run_dir / "train_summary.json").read_text())
    assert summary["dropped_samples_per_epoch"] == 1
    assert summary["rng_state"]["torch_rng_available"] is True


def test_student_weights_change_and_teacher_does_not(tmp_path, monkeypatch) -> None:
    from stfpm.model import Student as _Student
    from stfpm.model import Teacher as _Teacher

    import stfpm.trainer as trainer

    root = _build_root(tmp_path, n_train=4)
    config = _config_file(tmp_path)
    run_dir = tmp_path / "runs" / "test_exp" / CATEGORY

    fixed_teacher = _Teacher.random_for_test()
    teacher_buffers = {n: b.clone() for n, b in fixed_teacher.trunk.named_buffers()}
    teacher_params = {n: p.clone() for n, p in fixed_teacher.trunk.named_parameters()}

    # 构造 Student 后立即快照初始权重，再交给训练器使用。
    student = _Student()
    student_before = {n: p.detach().clone() for n, p in student.named_parameters()}
    monkeypatch.setattr(trainer, "build_teacher_and_student", lambda: (fixed_teacher, student))

    train_category(config, root, CATEGORY, run_dir)

    changed = [
        n for n, p in student.named_parameters()
        if not torch.equal(p.detach().cpu(), student_before[n])
    ]
    assert changed, "训练后 Student 参数应发生变化"
    assert all(torch.equal(b.cpu(), teacher_buffers[n]) for n, b in fixed_teacher.trunk.named_buffers())
    assert all(torch.equal(p.detach().cpu(), teacher_params[n]) for n, p in fixed_teacher.trunk.named_parameters())
    checkpoint = torch.load(run_dir / "checkpoints" / "last.pt", weights_only=False)
    assert checkpoint["teacher"]["source"] == "random/unit-test-only"


def test_existing_checkpoint_is_not_overwritten(tmp_path) -> None:
    root = _build_root(tmp_path, n_train=2)
    config = _config_file(tmp_path)
    run_dir = tmp_path / "runs" / "test_exp" / CATEGORY
    train_category(config, root, CATEGORY, run_dir)
    with pytest.raises(TrainingError, match="拒绝静默覆盖"):
        train_category(config, root, CATEGORY, run_dir)


def test_resume_rejects_completed_checkpoint(tmp_path) -> None:
    root = _build_root(tmp_path, n_train=4)
    config = _config_file(tmp_path)
    run_dir = tmp_path / "runs" / "test_exp" / CATEGORY
    train_category(config, root, CATEGORY, run_dir)
    with pytest.raises(TrainingError, match="没有可继续"):
        train_category(
            config, root, CATEGORY, run_dir,
            resume_from=run_dir / "checkpoints" / "last.pt", existing_run=True,
        )
    # 原汇总不得被覆盖。
    summary = __import__("json").loads((run_dir / "train_summary.json").read_text())
    assert summary["steps"] == 2


def test_resume_continues_from_checkpoint(tmp_path) -> None:
    root = _build_root(tmp_path, n_train=4)
    _config_file(tmp_path)  # 先写出 cfg.yaml
    raw = yaml.safe_load((tmp_path / "cfg.yaml").read_text())
    raw["train"]["epochs"] = 2
    (tmp_path / "cfg2.yaml").write_text(yaml.safe_dump(raw))
    config = load_config(str(tmp_path / "cfg2.yaml"))
    run_dir = tmp_path / "runs" / "test_exp" / CATEGORY
    result = train_category(config, root, CATEGORY, run_dir)
    assert result.epochs_completed == 2

    # 模拟“第 1 epoch 后中断”：把 checkpoint 回退到 epoch=1、completed=False。
    last = run_dir / "checkpoints" / "last.pt"
    checkpoint = torch.load(last, weights_only=False)
    checkpoint["epoch"] = 1
    checkpoint["completed"] = False
    checkpoint["history"] = checkpoint["history"][:1]
    # 真实中断时 checkpoint 的累计统计也对应第 1 轮：2 步、2 次更新。
    checkpoint["steps"] = 2
    checkpoint["optimizer_updates"] = 2
    torch.save(checkpoint, last)

    resumed = train_category(
        config, root, CATEGORY, run_dir,
        resume_from=last, existing_run=True,
    )
    assert resumed.epochs_completed == 2
    final = torch.load(last, weights_only=False)
    assert final["epoch"] == 2 and final["completed"] is True
    summary = __import__("json").loads((run_dir / "train_summary.json").read_text())
    assert summary["resumed_from"].endswith("last.pt")
    # 步数与更新数必须继承，不能被清零。
    # 4 张图 / batch=2 -> 每 epoch 2 步；回退到第 1 轮后只补跑第 2 轮，累计仍为 4。
    assert summary["steps"] == 4 and summary["optimizer_updates"] == 4
    # CSV 不应出现重复 epoch 行：header + 2 epochs。
    rows = (run_dir / "train.csv").read_text().strip().splitlines()
    assert len(rows) == 3


def test_resume_rejects_mismatched_config(tmp_path) -> None:
    root = _build_root(tmp_path, n_train=2)
    config = _config_file(tmp_path)
    run_dir = tmp_path / "runs" / "test_exp" / CATEGORY
    train_category(config, root, CATEGORY, run_dir)

    raw = yaml.safe_load((tmp_path / "cfg.yaml").read_text())
    raw["train"]["batch_size"] = 1
    (tmp_path / "cfg_other.yaml").write_text(yaml.safe_dump(raw))
    other = load_config(str(tmp_path / "cfg_other.yaml"))
    with pytest.raises(TrainingError, match="哈希"):
        train_category(
            other, root, CATEGORY, run_dir,
            resume_from=run_dir / "checkpoints" / "last.pt", existing_run=True,
        )


def test_smoke_flag_is_recorded(tmp_path) -> None:
    root = _build_root(tmp_path, n_train=2)
    config = _config_file(tmp_path)
    run_dir = tmp_path / "runs" / "smoke" / CATEGORY
    train_category(config, root, CATEGORY, run_dir, smoke=True)
    summary = __import__("json").loads((run_dir / "train_summary.json").read_text())
    assert summary["smoke_only"] is True


def test_optimizer_holds_only_student_parameters() -> None:
    config = validate_config(yaml.safe_load((Path(__file__).parents[1] / "configs" / "stfpm.yaml").read_text()))
    student = Student()
    optimizer, _ = build_optimizer_and_scheduler(student, config)
    optimizer_ids = {id(p) for group in optimizer.param_groups for p in group["params"]}
    student_ids = {id(p) for p in student.parameters() if p.requires_grad}
    assert optimizer_ids == student_ids
    assert optimizer.defaults["eps"] == 1e-8
