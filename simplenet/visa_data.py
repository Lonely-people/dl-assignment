"""VisA 官方 1-class 数据：训练及评价严格分开，训练不读取测试字段。"""
from __future__ import annotations

import csv
from pathlib import Path, PurePosixPath

import numpy as np
import torch
from PIL import Image

from stfpm.data import DataError, EvalMetadata, _as_image_size, image_orig_hw, read_image_tensor

from .constants import VISA_CATEGORIES

# 官方 1-class 划分文件的固定 SHA-256（SPot-the-Difference 仓库 commit 2a692ab）。
OFFICIAL_SPLIT_SHA256 = "a48557e6033318cb90556f706196bc9d247a776a23ea51aecee5a80dd0332995"


def _safe_path(root: Path, relative: str, category: str, prefix: str) -> Path:
    path = PurePosixPath(relative)
    expected_prefix = tuple(prefix.split("/"))
    if (
        path.is_absolute()
        or ".." in path.parts
        or path.parts[: len(expected_prefix)] != expected_prefix
    ):
        raise DataError(f"非法 VisA 路径：{relative!r}")
    full = root.joinpath(*path.parts)
    if full.resolve() != root.resolve().joinpath(*path.parts) or not full.is_file():
        raise DataError(f"文件缺失或路径重定向：{full}")
    return full


def _rows(split_csv: Path, category: str, split: str):
    if category not in VISA_CATEGORIES:
        raise DataError(f"未知 VisA 类别：{category}")
    if not split_csv.is_file():
        raise DataError(f"缺少 VisA 官方划分文件：{split_csv}")
    with split_csv.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["object", "split", "label", "image", "mask"]:
            raise DataError("VisA CSV 表头不符合官方格式")
        for row in reader:
            # 先判断分割与类别，避免训练代码访问测试标签、路径和 mask。
            if row["split"] != split or row["object"] != category:
                continue
            yield row


class VisATrainDataset(torch.utils.data.Dataset):
    """指定类别的官方 ``train`` 正常图；构造时只按 CSV 训练行枚举。"""

    def __init__(self, root, category, image_size=(320, 320)):
        root = Path(root)
        self.root = root
        self.category = category
        self.image_size = _as_image_size(image_size)
        self._paths = []
        for row in _rows(root / "1cls.csv", category, "train"):
            if row["label"] != "normal" or row["mask"]:
                raise DataError("训练集只允许无 mask 的正常图")
            self._paths.append(
                _safe_path(root, row["image"], category, f"{category}/Data/Images/Normal")
            )
        self._paths.sort()
        if not self._paths or len(set(self._paths)) != len(self._paths):
            raise DataError("VisA 正常训练样本为空或重复")

    def __len__(self):
        return len(self._paths)

    def __getitem__(self, index):
        return read_image_tensor(self._paths[index], self.image_size)


class VisAEvalDataset(torch.utils.data.Dataset):
    """仅正式评价及人工 fixture 使用；原始多类 mask 按官方规则非零为异常。"""

    def __init__(self, root, category, image_size=(320, 320)):
        root = Path(root)
        self.root = root
        self.category = category
        self.image_size = _as_image_size(image_size)
        train_ids = {row["image"] for row in _rows(root / "1cls.csv", category, "train")}
        self._entries = []
        self._paths = []
        used_masks = set()
        for row in _rows(root / "1cls.csv", category, "test"):
            label = row["label"]
            if row["image"] in train_ids:
                raise DataError("训练图与测试图重复")
            if label not in ("normal", "anomaly"):
                raise DataError(f"未知标签：{label!r}")
            anomaly = label == "anomaly"
            image_folder = "Anomaly" if anomaly else "Normal"
            image = _safe_path(
                root, row["image"], category, f"{category}/Data/Images/{image_folder}"
            )
            mask = (
                _safe_path(root, row["mask"], category, f"{category}/Data/Masks/Anomaly")
                if anomaly
                else None
            )
            if mask is not None:
                if mask in used_masks:
                    raise DataError("多个测试样本引用同一 mask")
                used_masks.add(mask)
            if not anomaly and row["mask"]:
                raise DataError("正常图不得包含 mask")
            self._entries.append(
                EvalMetadata(row["image"], image_orig_hw(image), int(anomaly), mask)
            )
            self._paths.append(image)
        if not self._entries or len({m.sample_id for m in self._entries}) != len(self._entries):
            raise DataError("VisA 测试样本为空或重复")
        self._by_id = {m.sample_id: m for m in self._entries}

    def __len__(self):
        return len(self._entries)

    def __getitem__(self, index):
        return read_image_tensor(self._paths[index], self.image_size), self._entries[index]

    def load_mask(self, sample_id):
        meta = self._by_id[sample_id]
        if meta.mask_path is None:
            return np.zeros(meta.orig_hw, dtype=bool)
        with Image.open(meta.mask_path) as image:
            # 官方 VisA 为多类标注，任意非零值均视为异常像素（数据集专用规则）。
            mask = np.asarray(image)
        if mask.ndim != 2 or mask.shape != meta.orig_hw:
            raise DataError(f"{sample_id}: mask 尺寸 {mask.shape} 与原图 {meta.orig_hw} 不符")
        if mask.dtype.kind not in "bui":
            raise DataError(f"{sample_id}: mask dtype {mask.dtype} 不受支持")
        return mask != 0

    def counts(self):
        return {
            "test_good": sum(m.label == 0 for m in self._entries),
            "test_anomaly": sum(m.label == 1 for m in self._entries),
        }
