"""VisA 官方 1-class 数据：训练及评价严格分开，训练不读取测试字段。"""
from __future__ import annotations

import csv
from pathlib import Path, PurePosixPath

import numpy as np
import torch
from PIL import Image

from stfpm.data import DataError, EvalMetadata, _as_image_size, image_orig_hw, read_image_tensor

VISA_CATEGORIES = ("candle", "capsules", "cashew", "chewinggum", "fryum", "macaroni1", "macaroni2", "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum")


def _safe_path(root: Path, relative: str, category: str, prefix: str) -> Path:
    path = PurePosixPath(relative)
    if path.is_absolute() or ".." in path.parts or tuple(path.parts[:len(prefix.split('/'))]) != tuple(prefix.split('/')):
        raise DataError(f"非法 VisA 路径：{relative!r}")
    full = root.joinpath(*path.parts)
    if full.resolve() != root.resolve().joinpath(*path.parts) or not full.is_file():
        raise DataError(f"文件缺失或路径重定向：{full}")
    return full


def _rows(split_csv: Path, category: str, split: str):
    if category not in VISA_CATEGORIES:
        raise DataError(f"未知 VisA 类别：{category}")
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
    def __init__(self, root, category, image_size=(320, 320)):
        root = Path(root)
        self.category = category
        self.image_size = _as_image_size(image_size)
        self._paths = []
        for row in _rows(root / "1cls.csv", category, "train"):
            if row["label"] != "normal" or row["mask"]:
                raise DataError("训练集只允许无 mask 的正常图")
            self._paths.append(_safe_path(root, row["image"], category, f"{category}/Data/Images/Normal"))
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
            image = _safe_path(root, row["image"], category, f"{category}/Data/Images/{'Anomaly' if anomaly else 'Normal'}")
            mask = _safe_path(root, row["mask"], category, f"{category}/Data/Masks/Anomaly") if anomaly else None
            if mask is not None:
                if mask in used_masks:
                    raise DataError("多个测试样本引用同一 mask")
                used_masks.add(mask)
            if not anomaly and row["mask"]:
                raise DataError("正常图不得包含 mask")
            self._entries.append(EvalMetadata(row["image"], image_orig_hw(image), int(anomaly), mask))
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
            mask = np.asarray(image)
        if mask.ndim != 2 or mask.shape != meta.orig_hw or mask.dtype.kind not in "bui":
            raise DataError(f"{sample_id}: mask 类型或尺寸错误")
        return mask != 0

    def counts(self):
        return {"test_good": sum(m.label == 0 for m in self._entries), "test_anomaly": sum(m.label == 1 for m in self._entries)}
