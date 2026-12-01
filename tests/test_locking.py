"""锁定门禁单元测试。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from stfpm.config import load_config
from stfpm.locking import (
    LockError,
    load_lock,
    seal_checkpoints,
    verify_checkpoint_manifest,
    verify_lock,
    write_lock,
)

REPO = Path(__file__).parents[1]


def _config(tmp_path: Path):
    import yaml

    raw = yaml.safe_load((REPO / "configs" / "stfpm.yaml").read_text())
    raw["experiment"]["name"] = "lock_test"
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(raw))
    return load_config(str(path))


def _fake_checkpoint(
    path: Path,
    *,
    completed: bool = True,
    experiment_id: str = "lock_test",
    training_config_sha256: str = "",
    teacher_source: str = "torchvision/resnet18/ResNet18_Weights.IMAGENET1K_V1",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "category": path.parents[2].name,
            "experiment_id": experiment_id,
            "epoch": 1,
            "completed": completed,
            "smoke_only": False,
            "training_config_sha256": training_config_sha256,
            "student_state_dict": {},
            "teacher": {"source": teacher_source},
        },
        path,
    )


def test_lock_roundtrip_and_verification(tmp_path: Path) -> None:
    config = _config(tmp_path)
    experiment_dir = tmp_path / "runs" / "lock_test"
    path = write_lock(config, REPO, experiment_dir)
    lock = load_lock(experiment_dir)
    assert lock["experiment_id"] == "lock_test"
    assert lock["metrics_sha256"]
    assert lock["source_sha256"]
    assert "single_scale_inference" in lock["ablations"]
    assert verify_lock(config, REPO, experiment_dir)["training_config_sha256"] == config.training_config_sha256
    assert path.exists()


def test_write_lock_refuses_to_overwrite(tmp_path: Path) -> None:
    config = _config(tmp_path)
    experiment_dir = tmp_path / "runs" / "lock_test"
    write_lock(config, REPO, experiment_dir)
    with pytest.raises(LockError, match="拒绝覆盖"):
        write_lock(config, REPO, experiment_dir)


def test_verify_lock_detects_training_config_change(tmp_path: Path) -> None:
    import yaml

    config = _config(tmp_path)
    experiment_dir = tmp_path / "runs" / "lock_test"
    write_lock(config, REPO, experiment_dir)

    raw = yaml.safe_load((tmp_path / "cfg.yaml").read_text())
    raw["train"]["batch_size"] = 32
    (tmp_path / "cfg2.yaml").write_text(yaml.safe_dump(raw))
    changed = load_config(str(tmp_path / "cfg2.yaml"))
    with pytest.raises(LockError, match="训练配置哈希"):
        verify_lock(changed, REPO, experiment_dir)


def test_verify_lock_detects_metrics_change(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = _config(tmp_path)
    experiment_dir = tmp_path / "runs" / "lock_test"
    write_lock(config, REPO, experiment_dir)
    monkeypatch.setattr("stfpm.locking.metrics_sha256", lambda root: "0" * 64)
    with pytest.raises(LockError, match="metrics.py"):
        verify_lock(config, REPO, experiment_dir)


def test_verify_lock_requires_file(tmp_path: Path) -> None:
    config = _config(tmp_path)
    with pytest.raises(LockError, match="缺少锁定文件"):
        verify_lock(config, REPO, tmp_path / "runs" / "missing")


def _locked_experiment(tmp_path: Path):
    config = _config(tmp_path)
    experiment_dir = tmp_path / "runs" / "lock_test"
    write_lock(config, REPO, experiment_dir)
    return config, experiment_dir


def test_seal_requires_all_categories_and_completed(tmp_path: Path) -> None:
    config, experiment_dir = _locked_experiment(tmp_path)
    sha = config.training_config_sha256
    _fake_checkpoint(
        experiment_dir / "bottle" / "checkpoints" / "last.pt", training_config_sha256=sha
    )
    with pytest.raises(LockError, match="缺少可用 checkpoint"):
        seal_checkpoints(experiment_dir, ["bottle", "carpet"], config=config, repo_root=REPO)

    _fake_checkpoint(
        experiment_dir / "carpet" / "checkpoints" / "last.pt",
        completed=False,
        training_config_sha256=sha,
    )
    # 未完成的 checkpoint 由 evaluator.load_checkpoint 拒绝；seal 透传该错误。
    with pytest.raises(RuntimeError, match="未完成"):
        seal_checkpoints(experiment_dir, ["bottle", "carpet"], config=config, repo_root=REPO)


def test_seal_rejects_foreign_or_random_checkpoint(tmp_path: Path) -> None:
    config, experiment_dir = _locked_experiment(tmp_path)
    sha = config.training_config_sha256
    ckpt = experiment_dir / "bottle" / "checkpoints" / "last.pt"
    _fake_checkpoint(ckpt, training_config_sha256=sha, experiment_id="other_exp")
    with pytest.raises(LockError, match="实验"):
        seal_checkpoints(experiment_dir, ["bottle"], config=config, repo_root=REPO)
    _fake_checkpoint(ckpt, training_config_sha256=sha, teacher_source="random/unit-test-only")
    with pytest.raises(LockError, match="随机 Teacher"):
        seal_checkpoints(experiment_dir, ["bottle"], config=config, repo_root=REPO)


def test_checkpoint_manifest_detects_tampering(tmp_path: Path) -> None:
    config, experiment_dir = _locked_experiment(tmp_path)
    sha = config.training_config_sha256
    checkpoint = experiment_dir / "bottle" / "checkpoints" / "last.pt"
    _fake_checkpoint(checkpoint, training_config_sha256=sha)
    seal_checkpoints(experiment_dir, ["bottle"], config=config, repo_root=REPO)
    assert verify_checkpoint_manifest(experiment_dir, "bottle")

    _fake_checkpoint(checkpoint, training_config_sha256=sha)  # 重写不同内容的 checkpoint
    torch.save(torch.load(checkpoint, weights_only=False) | {"epoch": 2}, checkpoint)
    with pytest.raises(LockError, match="SHA-256"):
        verify_checkpoint_manifest(experiment_dir, "bottle")


def test_manifest_missing_category(tmp_path: Path) -> None:
    config, experiment_dir = _locked_experiment(tmp_path)
    _fake_checkpoint(
        experiment_dir / "bottle" / "checkpoints" / "last.pt",
        training_config_sha256=config.training_config_sha256,
    )
    seal_checkpoints(experiment_dir, ["bottle"], config=config, repo_root=REPO)
    with pytest.raises(LockError, match="没有类别"):
        verify_checkpoint_manifest(experiment_dir, "carpet")


def test_lock_payload_is_json_serialisable(tmp_path: Path) -> None:
    config = _config(tmp_path)
    experiment_dir = tmp_path / "runs" / "lock_test"
    write_lock(config, REPO, experiment_dir)
    payload = json.loads((experiment_dir / "experiment_lock.json").read_text())
    assert payload["lock_version"] == 1
    assert isinstance(payload["git"], dict)


def test_verify_lock_rejects_eval_and_ablation_changes(tmp_path: Path) -> None:
    import yaml

    config = _config(tmp_path)
    experiment_dir = tmp_path / "runs" / "lock_test"
    write_lock(config, REPO, experiment_dir)

    raw = yaml.safe_load((tmp_path / "cfg.yaml").read_text())
    raw["eval"]["fusion"] = "mean"
    (tmp_path / "eval.yaml").write_text(yaml.safe_dump(raw))
    with pytest.raises(LockError, match="eval"):
        verify_lock(load_config(str(tmp_path / "eval.yaml")), REPO, experiment_dir)

    raw = yaml.safe_load((tmp_path / "cfg.yaml").read_text())
    raw["ablation"][0]["categories"] = ["grid"]
    (tmp_path / "abl.yaml").write_text(yaml.safe_dump(raw))
    with pytest.raises(LockError, match="ablation"):
        verify_lock(load_config(str(tmp_path / "abl.yaml")), REPO, experiment_dir)
