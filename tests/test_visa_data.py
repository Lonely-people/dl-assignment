from pathlib import Path
import csv
import tarfile
import numpy as np
import pytest
from PIL import Image
from simplenet.visa_data import VisATrainDataset, VisAEvalDataset
from stfpm.data import DataError


def fixture(root: Path):
    normal = "candle/Data/Images/Normal/train.JPG"
    test = "candle/Data/Images/Normal/test.JPG"
    bad = "candle/Data/Images/Anomaly/ab.JPG"
    mask = "candle/Data/Masks/Anomaly/ab.png"
    for name in (normal, test, bad, mask):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        array = np.zeros((5, 7), dtype=np.uint8)
        if name == mask:
            array[1:3, 2:4] = 3
        Image.fromarray(array).save(root / name)
    with (root / "1cls.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["object", "split", "label", "image", "mask"])
        writer.writerows([["candle", "train", "normal", normal, ""], ["candle", "test", "normal", test, ""], ["candle", "test", "anomaly", bad, mask]])


def test_train_isolated_and_evaluation_multiclass_mask(tmp_path):
    fixture(tmp_path)
    train = VisATrainDataset(tmp_path, "candle", (8, 8))
    assert len(train) == 1 and train[0].shape == (3, 8, 8)
    evaluation = VisAEvalDataset(tmp_path, "candle", (8, 8))
    assert evaluation.counts() == {"test_good": 1, "test_anomaly": 1}
    _, meta = evaluation[1]
    mask = evaluation.load_mask(meta.sample_id)
    assert mask.shape == (5, 7) and mask.dtype == bool and mask.sum() == 4


def test_train_does_not_open_test_or_mask(tmp_path):
    fixture(tmp_path)
    (tmp_path / "candle/Data/Images/Anomaly/ab.JPG").unlink()
    (tmp_path / "candle/Data/Masks/Anomaly/ab.png").unlink()
    assert len(VisATrainDataset(tmp_path, "candle")) == 1
    with pytest.raises(DataError):
        VisAEvalDataset(tmp_path, "candle")


def test_train_rejects_symlink_and_duplicate(tmp_path):
    fixture(tmp_path)
    path = tmp_path / "candle/Data/Images/Normal/train.JPG"
    path.unlink()
    path.symlink_to(tmp_path / "candle/Data/Images/Normal/test.JPG")
    with pytest.raises(DataError, match="重定向"):
        VisATrainDataset(tmp_path, "candle")


def test_prepare_extracts_only_normal_training_files(tmp_path, monkeypatch):
    import scripts.visa_prepare_train as prepare
    from stfpm.utils import sha256_file

    fixture(tmp_path)
    paths = list((tmp_path / "candle").rglob("*"))
    with tarfile.open(tmp_path / "VisA_20220922.tar", "w") as archive:
        for path in paths:
            if path.is_file():
                archive.add(path, arcname=path.relative_to(tmp_path).as_posix())
    for path in paths:
        if path.is_file():
            path.unlink()
    monkeypatch.setattr(prepare, "OFFICIAL_SPLIT_SHA256", sha256_file(tmp_path / "1cls.csv"))
    monkeypatch.setattr("sys.argv", ["visa_prepare_train", "--data-root", str(tmp_path), "--category", "candle"])
    prepare.main()
    assert len(VisATrainDataset(tmp_path, "candle")) == 1
    assert not (tmp_path / "candle/Data/Images/Normal/test.JPG").exists()
    assert not (tmp_path / "candle/Data/Masks/Anomaly/ab.png").exists()


def test_prepare_test_stage_extracts_images_and_masks(tmp_path, monkeypatch):
    import scripts.visa_prepare_train as prepare
    from stfpm.utils import sha256_file

    fixture(tmp_path)
    paths = list((tmp_path / "candle").rglob("*"))
    with tarfile.open(tmp_path / "VisA_20220922.tar", "w") as archive:
        for path in paths:
            if path.is_file():
                archive.add(path, arcname=path.relative_to(tmp_path).as_posix())
    for path in paths:
        if path.is_file():
            path.unlink()
    monkeypatch.setattr(prepare, "OFFICIAL_SPLIT_SHA256", sha256_file(tmp_path / "1cls.csv"))
    monkeypatch.setattr("sys.argv", ["visa_prepare_train", "--data-root", str(tmp_path),
                                     "--category", "candle", "--stage", "test"])
    prepare.main()
    assert (tmp_path / "candle/Data/Images/Normal/test.JPG").is_file()
    assert (tmp_path / "candle/Data/Images/Anomaly/ab.JPG").is_file()
    assert (tmp_path / "candle/Data/Masks/Anomaly/ab.png").is_file()
    # 训练阶段未提取时，训练读取仍不受影响
    assert not (tmp_path / "candle/Data/Images/Normal/train.JPG").exists()
    with pytest.raises(FileExistsError):
        prepare.main()


def test_evaluation_rejects_train_test_overlap(tmp_path):
    fixture(tmp_path)
    csv_path = tmp_path / "1cls.csv"
    text = csv_path.read_text()
    text = text.replace("candle/Data/Images/Normal/test.JPG", "candle/Data/Images/Normal/train.JPG")
    csv_path.write_text(text)
    with pytest.raises(DataError, match="重复"):
        VisAEvalDataset(tmp_path, "candle")
