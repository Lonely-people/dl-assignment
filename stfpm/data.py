"""MVTec AD 数据读取。

设计约束（AGENTS.md §2.2）：

- 训练集只枚举 ``<root>/<category>/train/good``，不读取也不持有测试标签或 mask。
- 评测集返回图像张量与独立 metadata，mask 通过 sample_id 单独加载和校验，
  不依赖 DataLoader 的 batch 顺序；批量前向请使用 :func:`collate_eval_batch`。
- 图像一律 ``PIL.Image.open(...).convert("RGB")``，resize 使用
  ``Image.Resampling.BILINEAR`` 且参数顺序为 ``(W, H)``；异常图的 torch 插值
  是另一套实现，不可互换。
- mask 只接受 bool、全 0/1 或全 0/255；其他取值、缺失文件、重复身份、
  尺寸不符都必须报错，不静默修复或跳过。
- 符号链接只允许出现在数据根目录本身；类别、train/test/ground_truth 及其
  子目录、单个图像与 mask 文件都必须是约定位置的实际路径，防止训练样本
  借目录软链接读到测试数据。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .constants import CATEGORIES, IMAGENET_MEAN, IMAGENET_STD

ImageSize = tuple[int, int]  # (H, W)
_MASK_SUFFIX = "_mask.png"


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


def _expect_resolved(path: Path, expected: Path, *, where: str) -> Path:
    """要求 ``path`` 解析到约定位置；任何一层软链接重定向都会报错。"""
    actual = path.resolve()
    if actual != expected:
        raise DataError(
            f"{where} 的实际路径为 {actual}，按目录约定应为 {expected}；"
            "不允许通过符号链接重定向到其他位置"
        )
    return actual


def _check_category(root: Path, category: str) -> tuple[Path, Path]:
    """返回 (类别目录, 其解析后路径)；类别目录必须是 root/<category> 本身。"""
    if category not in CATEGORIES:
        raise ValueError(f"未知类别 {category!r}；合法类别见 stfpm.constants.CATEGORIES")
    root_resolved = root.resolve()
    category_dir = root / category
    if not category_dir.is_dir():
        raise DataError(f"类别目录不存在：{category_dir}")
    resolved = _expect_resolved(
        category_dir, root_resolved / category, where=f"类别目录 {category_dir}"
    )
    return category_dir, resolved


def _check_subdir(parent: Path, resolved_parent: Path, name: str, *, where: str) -> Path:
    """校验 parent/name 存在且未重定向，返回其解析路径。"""
    child = parent / name
    if not child.is_dir():
        raise DataError(f"{where} 不存在：{child}")
    return _expect_resolved(child, resolved_parent / name, where=f"{where} {child}")


def _png_files(directory: Path, resolved_dir: Path, *, where: str) -> list[Path]:
    """稳定排序地列出目录下的 PNG；其他文件、子目录、重定向文件都视为错误。"""
    files: list[Path] = []
    for entry in sorted(directory.iterdir(), key=lambda p: p.name):
        if entry.is_dir():
            raise DataError(f"{where} 下不应有子目录：{entry}")
        if entry.suffix.lower() != ".png":
            raise DataError(f"{where} 下存在非 PNG 文件：{entry}")
        if not entry.is_file():
            raise DataError(f"{where} 下存在非普通文件：{entry}")
        _expect_resolved(entry, resolved_dir / entry.name, where=f"{where} 中的文件 {entry}")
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


def image_mode(path: Path) -> str:
    """返回原始图像模式（如 L / RGB），用于数据检查报告。"""
    with Image.open(path) as image:
        return image.mode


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
        if image.mode not in ("1", "L"):
            raise DataError(
                f"{sample_id}：mask 必须是单通道（1 或 L），实际模式 {image.mode}; "
                "带 Alpha 或高位深图像会被截断，拒绝读取"
            )
        array = np.asarray(image)
    if array.shape != (expected_h, expected_w):
        raise DataError(
            f"{sample_id}：mask 尺寸 {array.shape} 与原图 {(expected_h, expected_w)} 不一致"
        )
    return mask_to_bool(array, where=f"{sample_id} 的 mask {path}")


def collate_eval_batch(
    batch: list[tuple[torch.Tensor, EvalMetadata]],
) -> tuple[torch.Tensor, list[EvalMetadata]]:
    """评测 DataLoader 的 collate：图像堆叠，metadata 保持为独立列表。

    图像可以按固定尺寸批量前向；metadata 不参与张量堆叠，mask 由调用方按
    sample_id 单独加载，因此不会把不同原尺寸的 mask 合并成一个张量。
    """
    images = torch.stack([image for image, _ in batch], dim=0)
    metadata = [meta for _, meta in batch]
    return images, metadata


class MVTecTrainDataset(torch.utils.data.Dataset):
    """某类别的 ``train/good`` 图像集合。

    构造时只枚举训练目录；不接触 test 或 ground_truth。每个样本是预处理后的
    ``[3, image_h, image_w]`` 张量；sample_ids 仅供日志定位。
    """

    def __init__(self, root: str | Path, category: str, image_size: ImageSize = (320, 320)):
        self.root = Path(root)
        if not self.root.is_dir():
            raise DataError(f"数据根目录不存在：{self.root}")
        self.category = category
        self.image_size = _as_image_size(image_size)
        category_dir, resolved_category = _check_category(self.root, category)
        resolved_train = _check_subdir(
            category_dir, resolved_category, "train", where=f"{category} 的训练目录"
        )
        train_dir = category_dir / "train"
        resolved_good = _check_subdir(
            train_dir, resolved_train, "good", where=f"{category} 的训练数据目录"
        )
        train_good = train_dir / "good"

        files = _png_files(train_good, resolved_good, where=f"{category}/train/good")
        if not files:
            raise DataError(f"训练目录为空：{train_good}")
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
    批量前向时请配合 :func:`collate_eval_batch`。
    """

    def __init__(self, root: str | Path, category: str, image_size: ImageSize = (320, 320)):
        self.root = Path(root)
        if not self.root.is_dir():
            raise DataError(f"数据根目录不存在：{self.root}")
        self.category = category
        self.image_size = _as_image_size(image_size)
        category_dir, resolved_category = _check_category(self.root, category)
        resolved_test = _check_subdir(
            category_dir, resolved_category, "test", where=f"{category} 的测试目录"
        )
        test_dir = category_dir / "test"

        # 1) 严格枚举 test：每个条目必须是未重定向的缺陷目录。
        test_images: dict[str, list[tuple[Path, Path]]] = {}
        for defect_dir in sorted(test_dir.iterdir(), key=lambda p: p.name):
            if not defect_dir.is_dir():
                raise DataError(f"{category}/test 下存在非目录条目：{defect_dir}")
            defect = defect_dir.name
            resolved_defect = _expect_resolved(
                defect_dir,
                resolved_test / defect,
                where=f"{category}/test/{defect}",
            )
            if defect in test_images:
                raise DataError(f"重复的测试缺陷目录：{defect}")
            test_images[defect] = [
                (path, resolved_defect)
                for path in _png_files(
                    defect_dir, resolved_defect, where=f"{category}/test/{defect}"
                )
            ]
            if not test_images[defect]:
                raise DataError(f"{category}/test/{defect} 为空")

        # 2) 严格校验 ground_truth：只允许 test 中非 good 缺陷目录的 *_mask.png。
        gt_dir = category_dir / "ground_truth"
        masks: dict[str, dict[str, Path]] = {}
        if gt_dir.exists():
            if not gt_dir.is_dir():
                raise DataError(f"ground_truth 不是目录：{gt_dir}")
            resolved_gt = _expect_resolved(
                gt_dir, resolved_category / "ground_truth", where=f"{category}/ground_truth"
            )
            for gt_entry in sorted(gt_dir.iterdir(), key=lambda p: p.name):
                defect = gt_entry.name
                if defect == "good":
                    raise DataError(
                        f"{category}/ground_truth/good 不允许存在：正常图没有真值 mask"
                    )
                if not gt_entry.is_dir():
                    raise DataError(f"{category}/ground_truth 下存在非目录条目：{gt_entry}")
                if defect not in test_images or defect == "good":
                    raise DataError(
                        f"{category}/ground_truth/{defect} 没有对应的测试缺陷目录"
                    )
                resolved_defect_gt = _expect_resolved(
                    gt_entry,
                    resolved_gt / defect,
                    where=f"{category}/ground_truth/{defect}",
                )
                masks[defect] = {}
                for mask in sorted(gt_entry.iterdir(), key=lambda p: p.name):
                    if mask.is_dir():
                        raise DataError(
                            f"{category}/ground_truth/{defect} 下不允许子目录：{mask}"
                        )
                    if not mask.name.endswith(_MASK_SUFFIX):
                        raise DataError(
                            f"{category}/ground_truth/{defect} 下存在非 *_mask.png 文件：{mask}"
                        )
                    stem = mask.name[: -len(_MASK_SUFFIX)]
                    if not stem:
                        raise DataError(f"mask 文件名缺少 stem：{mask}")
                    if not (test_dir / defect / f"{stem}.png").is_file():
                        raise DataError(f"mask 没有对应的测试图：{mask}")
                    _expect_resolved(
                        mask,
                        resolved_defect_gt / mask.name,
                        where=f"{category}/ground_truth/{defect} 中的 mask {mask}",
                    )
                    masks[defect][stem] = mask

        # 3) 建立样本：异常图必须找到自己的 mask，正常图必须没有 mask。
        entries: list[EvalMetadata] = []
        paths: list[Path] = []
        seen: set[str] = set()
        for defect in sorted(test_images):
            is_good = defect == "good"
            for image_path, _ in test_images[defect]:
                stem = image_path.stem
                sample_id = f"{category}/test/{defect}/{image_path.name}"
                if sample_id in seen:
                    raise DataError(f"重复的样本身份：{sample_id}")
                seen.add(sample_id)
                orig_hw = image_orig_hw(image_path)
                if is_good:
                    entries.append(EvalMetadata(sample_id, orig_hw, 0, None))
                else:
                    mask_path = masks.get(defect, {}).get(stem)
                    if mask_path is None:
                        raise DataError(
                            f"异常图缺少对应 mask：{sample_id} -> "
                            f"{gt_dir / defect / (stem + _MASK_SUFFIX)}"
                        )
                    entries.append(EvalMetadata(sample_id, orig_hw, 1, mask_path))
                paths.append(image_path)

        if not entries:
            raise DataError(f"测试集为空：{test_dir}")

        self._entries = tuple(entries)
        self._paths = tuple(paths)
        self._by_id = {meta.sample_id: meta for meta in entries}
        self.metadata = self._entries

    def __len__(self) -> int:
        return len(self._entries)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, EvalMetadata]:
        return read_image_tensor(self._paths[index], self.image_size), self._entries[index]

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
