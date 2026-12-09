"""VisA 数据集身份在配置、训练、锁定、评测与汇总中的门禁测试（全部人工 fixture）。"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from simplenet.config import load_config
from simplenet.constants import DATASET_CATEGORIES, VISA_CATEGORIES
from simplenet.evaluator import evaluate_category
from simplenet.locking import LockError, seal_checkpoints, verify_lock, write_lock
from simplenet.model import BackboneExtractor, build_simplenet
from simplenet.trainer import TrainingError, train_category
from scripts.simplenet_summarize import build_summary

REPO = Path(__file__).resolve().parents[1]


def _save(path: Path, size: tuple[int, int] = (24, 32), value: int = 120) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((*size, 3), value, dtype=np.uint8)).save(path)


def _visa_fixture(root: Path, categories=VISA_CATEGORIES[:3], n_train: int = 4) -> Path:
    """构造最小 VisA 布局：正常训练图 + 测试正常/异常图与多类 mask。

    同名 ``same.JPG`` 同时存在于 Normal 与 Anomaly，验证按完整相对路径配对。
    """
    rows = []
    for index, category in enumerate(categories):
        for item in range(n_train):
            rel = f"{category}/Data/Images/Normal/t{index}_{item}.JPG"
            _save(root / rel, (24, 32), 100 + item)
            rows.append([category, "train", "normal", rel, ""])
        normal = f"{category}/Data/Images/Normal/same.JPG"
        _save(root / normal, (24, 32), 130)
        rows.append([category, "test", "normal", normal, ""])
        anomaly = f"{category}/Data/Images/Anomaly/same.JPG"
        _save(root / anomaly, (20, 36), 200)
        mask = f"{category}/Data/Masks/Anomaly/same.png"
        array = np.zeros((20, 36), dtype=np.uint8)
        array[4:12, 8:28] = 3  # 官方多类标注：非零即异常
        (root / mask).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(array).save(root / mask)
        rows.append([category, "test", "anomaly", anomaly, mask])
    with (root / "1cls.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["object", "split", "label", "image", "mask"])
        writer.writerows(rows)
    return root


def _visa_config(tmp_path: Path, *, dataset: str = "visa", name: str = "simplenet_visa_fixture"):
    raw = yaml.safe_load((REPO / "configs" / "simplenet_visa_base.yaml").read_text())
    if dataset != "visa":
        raw.pop("dataset", None)
    raw["experiment"]["name"] = name
    raw["data"]["image_size"] = [32, 32]
    raw["model"].update(
        {"backbone": "resnet18", "adapter_dim": None, "discriminator_hidden_dim": 64}
    )
    raw["train"].update({"epochs": 1, "batch_size": 2, "num_workers": 0, "amp": False})
    raw["eval"]["batch_size"] = 2
    path = tmp_path / f"cfg_{dataset}.yaml"
    path.write_text(yaml.safe_dump(raw))
    return load_config(str(path)), path


@pytest.fixture(autouse=True)
def _random_backbone(monkeypatch: pytest.MonkeyPatch):
    import simplenet.trainer as trainer

    def _build(config):
        model_cfg = config.model
        return build_simplenet(
            backbone_name=model_cfg["backbone"],
            layers=model_cfg["layers"],
            patch_size=model_cfg["patch_size"],
            adapter_dim=model_cfg["adapter_dim"],
            adapter_bias=model_cfg["adapter_bias"],
            discriminator_hidden_dim=model_cfg["discriminator_hidden_dim"],
            noise_std=model_cfg["noise_std"],
            mix_noise=model_cfg["mix_noise"],
            backbone=BackboneExtractor.random_for_test(model_cfg["backbone"]),
        )

    monkeypatch.setattr(trainer, "build_model_from_config", _build)


def test_visa_config_categories_and_single_factor() -> None:
    visa_base = load_config(str(REPO / "configs" / "simplenet_visa_base.yaml"))
    visa_multi = load_config(str(REPO / "configs" / "simplenet_visa_multinoise.yaml"))
    mvtec = load_config(str(REPO / "configs" / "simplenet.yaml"))
    assert visa_base.categories == VISA_CATEGORIES
    assert len(visa_base.categories) == 12
    assert mvtec.dataset == "mvtec" and mvtec.categories == DATASET_CATEGORIES["mvtec"]
    assert visa_base.model["mix_noise"] == 1 and visa_multi.model["mix_noise"] == 3
    # 数据集身份参与训练哈希：VisA 与 MVTec 配置互不兼容。
    assert visa_base.training_config_sha256 != mvtec.training_config_sha256


def test_trainer_uses_visa_dataset_and_records_identity(tmp_path: Path) -> None:
    root = _visa_fixture(tmp_path)
    config, _ = _visa_config(tmp_path)
    run_dir = tmp_path / "runs" / config.name / "candle"
    result = train_category(config, root, "candle", run_dir, device="cpu")
    assert result.steps == 2  # 4 张，batch 2，drop_last
    checkpoint = torch.load(run_dir / "checkpoints" / "last.pt", weights_only=False)
    assert checkpoint["dataset"] == "visa"
    assert json.loads((run_dir / "train_summary.json").read_text())["dataset"] == "visa"

    # 用 MVTec 配置恢复同一 checkpoint 必须被拒绝（数据集身份进入训练哈希）。
    mvtec_config, _ = _visa_config(tmp_path, dataset="mvtec", name=config.name)
    with pytest.raises(TrainingError, match="哈希|数据集"):
        train_category(
            mvtec_config,
            root,
            "candle",
            run_dir,
            device="cpu",
            resume_from=run_dir / "checkpoints" / "last.pt",
            existing_run=True,
        )


def test_train_rejects_category_of_other_dataset(tmp_path: Path) -> None:
    root = _visa_fixture(tmp_path)
    config, _ = _visa_config(tmp_path)
    with pytest.raises(Exception):
        train_category(config, root, "bottle", tmp_path / "runs" / config.name / "bottle", device="cpu")


def test_lock_records_and_verifies_dataset(tmp_path: Path) -> None:
    config, _ = _visa_config(tmp_path)
    experiment_dir = tmp_path / "runs" / config.name
    write_lock(config, REPO, experiment_dir, data_fingerprint={"split_csv": "1cls.csv"})
    lock = json.loads((experiment_dir / "experiment_lock.json").read_text())
    assert lock["dataset"] == "visa"
    assert lock["categories"] == list(VISA_CATEGORIES)
    assert lock["data_fingerprint"] == {"split_csv": "1cls.csv"}
    assert verify_lock(config, REPO, experiment_dir)["dataset"] == "visa"

    # 篡改为 MVTec 身份后必须被拒。
    lock["dataset"] = "mvtec"
    (experiment_dir / "experiment_lock.json").write_text(json.dumps(lock))
    with pytest.raises(LockError, match="数据集"):
        verify_lock(config, REPO, experiment_dir)


def test_evaluate_rejects_dataset_mismatch(tmp_path: Path) -> None:
    root = _visa_fixture(tmp_path)
    config, _ = _visa_config(tmp_path)
    run_dir = tmp_path / "runs" / config.name / "candle"
    train_category(config, root, "candle", run_dir, device="cpu")
    checkpoint = run_dir / "checkpoints" / "last.pt"
    payload = torch.load(checkpoint, weights_only=False)
    payload["backbone"]["source"] = "torchvision/resnet18/ResNet18_Weights.IMAGENET1K_V1"
    torch.save(payload, checkpoint)

    mvtec_config, _ = _visa_config(tmp_path, dataset="mvtec", name=config.name)
    with pytest.raises(Exception, match="数据集"):
        evaluate_category(mvtec_config, root, "candle", checkpoint, run_dir, device="cpu")


def test_summarize_visa_requires_all_12_categories(tmp_path: Path) -> None:
    from stfpm.utils import sha256_file, write_json

    experiment = tmp_path / "exp"
    write_json(experiment / "experiment_lock.json", {"experiment_id": "exp", "dataset": "visa"})
    write_json(
        experiment / "checkpoint_manifest.json",
        {"lock_sha256": sha256_file(experiment / "experiment_lock.json")},
    )
    for index, category in enumerate(VISA_CATEGORIES):
        write_json(
            experiment / category / "metrics.json",
            {
                "method": "SimpleNet",
                "dataset": "visa",
                "category": category,
                "image_auroc": 0.80 + 0.01 * index,
                "pixel_auroc": 0.70 + 0.01 * index,
                "n_test_good": 1,
                "n_test_anomaly": 1,
                "status": "COMPLETED",
            },
        )
    summary, rows = build_summary(
        experiment, check_lock=True, categories=VISA_CATEGORIES, dataset="visa"
    )
    assert summary["status"] == "COMPLETED"
    assert summary["categories_total"] == 12 and summary["categories_completed"] == 12
    expected = sum(row["image_auroc"] for row in rows) / 12
    assert summary["baseline"]["image_auroc"] == pytest.approx(expected)

    # 缺一类时不产生宏平均；MVTec 15 类范围也不能误用 VisA 结果。
    (experiment / VISA_CATEGORIES[-1] / "metrics.json").unlink()
    partial, _ = build_summary(
        experiment, check_lock=True, categories=VISA_CATEGORIES, dataset="visa"
    )
    assert partial["status"] == "INCOMPLETE" and partial["baseline"]["image_auroc"] is None
    mvtec_scope, _ = build_summary(
        experiment, check_lock=False, categories=DATASET_CATEGORIES["mvtec"], dataset="mvtec"
    )
    assert mvtec_scope["status"] == "INCOMPLETE"


def test_visa_mask_rejects_wrong_size(tmp_path: Path) -> None:
    from simplenet.visa_data import VisAEvalDataset
    from stfpm.data import DataError

    root = _visa_fixture(tmp_path)
    dataset = VisAEvalDataset(root, "candle", (32, 32))
    anomaly = next(m for m in dataset._entries if m.label == 1)
    Image.fromarray(np.zeros((21, 36), dtype=np.uint8)).save(anomaly.mask_path)
    with pytest.raises(DataError, match="尺寸"):
        dataset.load_mask(anomaly.sample_id)


def test_seal_rejects_checkpoint_with_other_dataset(tmp_path: Path) -> None:
    root = _visa_fixture(tmp_path)
    config, _ = _visa_config(tmp_path)
    experiment_dir = tmp_path / "runs" / config.name
    run_dir = experiment_dir / "candle"
    train_category(config, root, "candle", run_dir, device="cpu")
    checkpoint = run_dir / "checkpoints" / "last.pt"
    payload = torch.load(checkpoint, weights_only=False)
    payload["dataset"] = "mvtec"
    torch.save(payload, checkpoint)
    write_lock(config, REPO, experiment_dir)
    with pytest.raises(LockError, match="数据集"):
        seal_checkpoints(experiment_dir, ["candle"], config=config, repo_root=REPO)
