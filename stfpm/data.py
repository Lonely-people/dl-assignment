"""MVTec AD 数据读取。

设计约束（AGENTS.md §2.2）：

- 训练集只枚举 ``<root>/<category>/train/good``，不读取也不持有测试标签或 mask。
- 评测集返回图像张量与独立 metadata，mask 通过 sample_id 单独加载和校验，
  不依赖 DataLoader 的 batch 顺序。
- 图像一律 ``PIL.Image.open(...).convert("RGB")``，resize 使用
  ``Image.Resampling.BILINEAR`` 且参数顺序为 ``(W, H)``；异常图的 torch 插值
  是另一套实现，不可互换。
- mask 只接受 bool、全 0/1 或全 0/255；其他取值、缺失文件、重复身份、
  尺寸不符都必须报错，不静默修复或跳过。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .constants import CATEGORIES, IMAGENET_MEAN, IMAGENET_STD

ImageSize = tuple[int, int]  # (H, W)


class DataError(RuntimeError):
    """数据目录、配对或 mask 内容不符合契约。"""


@dataclass(frozen=True)
class EvalMetadata:
    """单张测试图的身份信息；sample_id 是相对路径，不是 basename。"""

    sample_id: str
    orig_hw: ImageSize
    label: int  # 0 正常，1 异常
    mask_path: Path | None  # 正常图为 None


def _as_image_size(image_size: ImageSize) -> ImageSize:
    if (
        not isinstance(image_size, (tuple, list))
        or len(image_size) != 2
        or not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in image_size)
    ):
        raise ValueError(f"image_size 必须是 (H, W) 两个正整数，收到 {image_size!r}")
    return int(image_size[0]), int(image_size[1])


def _inside(child: Path, parent: Path) -> bool:
    try:
        child.relative_to(parent)
    except ValueError:
        return False
    return True


def _check_category(root: Path, category: str) -> Path:
    if category not in CATEGORIES:
        raise ValueError(f"未知类别 {category!r}；合法类别见 stfpm.constants.CATEGORIES")
    category_dir = root / category
    if not category_dir.is_dir():
        raise DataError(f"类别目录不存在：{category_dir}")
    resolved = category_dir.resolve()
    if not _inside(resolved, root.resolve()):
        raise DataError(f"类别目录解析到数据根目录之外：{category_dir} -> {resolved}")
    return category_dir


def _png_files(directory: Path, *, where: str) -> list[Path]:
    """稳定排序地列出目录下的 PNG；任何其他常规文件都视为错误。"""
    files: list[Path] = []
    for entry in sorted(directory.iterdir(), key=lambda p: p.name):
        if entry.is_dir():
            raise DataError(f"{where} 下不应有子目录：{entry}")
        if entry.suffix.lower() != ".png":
            raise DataError(f"{where} 下存在非 PNG 文件：{entry}")
        if not entry.is_file():
            raise DataError(f"{where} 下存在非普通文件：{entry}")
        files.append(entry)
    return files


def read_image_tensor(path: Path, image_size: ImageSize) -> torch.Tensor:
    """读取图像并返回模型输入张量 ``[3, H, W]``（已按 ImageNet 归一化）。"""
    new_h, new_w = _as_image_size(image_size)
    with Image.open(path) as image:
        resized = image.convert("RGB").resize(
            (new_w, new_h), resample=Image.Resampling.BILINEAR
        )
        array = np.asarray(resized, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)
    return (tensor - mean) / std


def image_orig_hw(path: Path) -> ImageSize:
    """只读取图像头部得到原始 (H, W)，不进行解码。"""
    with Image.open(path) as image:
        width, height = image.size
    return int(height), int(width)


def mask_to_bool(array: np.ndarray, *, where: str) -> np.ndarray:
    """校验 mask 取值并转换为 bool；中间灰度值一律报错。"""
    if array.ndim != 2 or array.size == 0:
        raise DataError(f"{where}：mask 必须是非空二维数组，收到 shape={array.shape}")
    if array.dtype == np.bool_:
        return array.copy()
    if array.dtype.kind not in "ui":
        raise DataError(f"{where}：mask 必须是布尔或整数类型，收到 dtype={array.dtype}")
    values = np.unique(array)
    if np.isin(values, [0, 1]).all():
        return array.astype(bool)
    if np.isin(values, [0, 255]).all():
        return array != 0
    raise DataError(f"{where}：mask 只能取 bool、0/1 或 0/255，实际取值 {values.tolist()}")


def load_mask(path: Path, orig_hw: ImageSize, *, sample_id: str) -> np.ndarray:
    """读取原尺寸 mask 并返回 bool 数组；尺寸不符或取值非法时报错。"""
    expected_h, expected_w = _as_image_size(orig_hw)
    with Image.open(path) as image:
        array = np.asarray(image.convert("L"))
    if array.shape != (expected_h, expected_w):
        raise DataError(
            f"{sample_id}：mask 尺寸 {array.shape} 与原图 {(expected_h, expected_w)} 不一致"
        )
    return mask_to_bool(array, where=f"{sample_id} 的 mask {path}")


class MVTecTrainDataset(torch.utils.data.Dataset):
    """某类别的 ``train/good`` 图像集合。

    构造时只枚举训练目录；不接触 test 或 ground_truth。每个样本是预处理后的
    ``[3, image_h, image_w]`` 张量，sample_id 仅供日志定位。
    """

    def __init__(self, root: str | Path, category: str, image_size: ImageSize = (320, 320)):
        self.root = Path(root)
        if not self.root.is_dir():
            raise DataError(f"数据根目录不存在：{self.root}")
        self.category = category
        self.image_size = _as_image_size(image_size)
        category_dir = _check_category(self.root, category)
        train_good = category_dir / "train" / "good"
        if not train_good.is_dir():
            raise DataError(f"训练目录不存在：{train_good}")
        resolved_train = train_good.resolve()
        if not _inside(resolved_train, self.root.resolve()):
            raise DataError(f"训练目录解析到数据根目录之外：{train_good} -> {resolved_train}")

        files = _png_files(train_good, where=f"{category}/train/good")
        if not files:
            raise DataError(f"训练目录为空：{train_good}")
        for file in files:
            resolved = file.resolve()
            if not _inside(resolved, resolved_train):
                raise DataError(
                    f"训练样本的实际路径越界（疑似符号链接指向测试数据）：{file} -> {resolved}"
                )
        self._paths = tuple(files)
        self.sample_ids = tuple(
            f"{category}/train/good/{path.name}" for path in self._paths
        )

    @property
    def paths(self) -> tuple[Path, ...]:
        return self._paths

    def __len__(self) -> int:
        return len(self._paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        return read_image_tensor(self._paths[index], self.image_size)


class MVTecEvalDataset(torch.utils.data.Dataset):
    """某类别的完整测试集（正常 + 全部缺陷类型）。

    仅在正式评价或人工 fixture 测试中使用。每个样本返回
    ``(image_tensor, EvalMetadata)``；mask 不在此处读取，调用方通过
    :meth:`load_mask` 按 sample_id 单独加载，避免不同尺寸的 mask 被 collate。
    """

    def __init__(self, root: str | Path, category: str, image_size: ImageSize = (320, 320)):
        self.root = Path(root)
        if not self.root.is_dir():
            raise DataError(f"数据根目录不存在：{self.root}")
        self.category = category
        self.image_size = _as_image_size(image_size)
        category_dir = _check_category(self.root, category)
        test_dir = category_dir / "test"
        if not test_dir.is_dir():
            raise DataError(f"测试目录不存在：{test_dir}")
        resolved_test = test_dir.resolve()
        if not _inside(resolved_test, self.root.resolve()):
            raise DataError(f"测试目录解析到数据根目录之外：{test_dir} -> {resolved_test}")

        ground_truth_dir = category_dir / "ground_truth"
        entries: list[EvalMetadata] = []
        seen_paths: dict[Path, str] = {}
        seen_ids: set[str] = set()

        for defect_dir in sorted(test_dir.iterdir(), key=lambda p: p.name):
            if not defect_dir.is_dir():
                raise DataError(f"{category}/test 下存在非目录条目：{defect_dir}")
            is_good = defect_dir.name == "good"
            defect = defect_dir.name
            for image_path in _png_files(defect_dir, where=f"{category}/test/{defect}"):
                sample_id = f"{category}/test/{defect}/{image_path.name}"
                if sample_id in seen_ids:
                    raise DataError(f"重复的样本身份：{sample_id}")
                seen_ids.add(sample_id)
                resolved = image_path.resolve()
                if not _inside(resolved, resolved_test):
                    raise DataError(
                        f"测试样本的实际路径越界（疑似符号链接）：{image_path} -> {resolved}"
                    )
                if resolved in seen_paths:
                    raise DataError(
                        f"同一实际文件被登记为两个样本：{seen_paths[resolved]} 与 {sample_id}"
                    )
                seen_paths[resolved] = sample_id

                orig_hw = image_orig_hw(image_path)
                if is_good:
                    entries.append(EvalMetadata(sample_id, orig_hw, 0, None))
                    continue

                mask_path = ground_truth_dir / defect / f"{image_path.stem}_mask.png"
                if not mask_path.is_file():
                    raise DataError(f"异常图缺少对应 mask：{sample_id} -> {mask_path}")
                mask_resolved = mask_path.resolve()
                if not _inside(mask_resolved, ground_truth_dir.resolve()):
                    raise DataError(
                        f"mask 的实际路径越界：{mask_path} -> {mask_resolved}"
                    )
                entries.append(EvalMetadata(sample_id, orig_hw, 1, mask_path))

        if not entries:
            raise DataError(f"测试集为空：{test_dir}")
        if ground_truth_dir.is_dir():
            for mask in sorted(ground_truth_dir.rglob("*_mask.png")):
                stem = mask.name[: -len("_mask.png")]
                defect = mask.parent.name
                if not (test_dir / defect / f"{stem}.png").is_file():
                    raise DataError(f"mask 没有对应的测试图：{mask}")

        self._entries = tuple(entries)
        self._by_id = {meta.sample_id: meta for meta in entries}
        self.metadata = self._entries

    def __len__(self) -> int:
        return len(self._entries)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, EvalMetadata]:
        meta = self._entries[index]
        image_path = self.root / meta.sample_id
        return read_image_tensor(image_path, self.image_size), meta

    def load_mask(self, sample_id: str) -> np.ndarray:
        """按完整 sample_id 返回原尺寸 bool mask；正常图为全零。"""
        meta = self._by_id.get(sample_id)
        if meta is None:
            raise DataError(f"未知 sample_id：{sample_id}")
        if meta.mask_path is None:
            return np.zeros(meta.orig_hw, dtype=bool)
        return load_mask(meta.mask_path, meta.orig_hw, sample_id=sample_id)

    def counts(self) -> dict[str, int]:
        return {
            "test_good": sum(1 for m in self._entries if m.label == 0),
            "test_anomaly": sum(1 for m in self._entries if m.label == 1),
        }
