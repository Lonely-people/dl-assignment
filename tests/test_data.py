"""数据模块单元测试：隔离、身份配对、原尺寸、mask 取值、预处理后端。

全部使用 ``tmp_path`` 构造的临时 MVTec 目录，不读取真实数据集。
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from stfpm.data import (
    DataError,
    MVTecEvalDataset,
    MVTecTrainDataset,
    image_orig_hw,
    mask_to_bool,
    read_image_tensor,
)


# ---------------------------------------------------------------- fixture 工具

def _save(path: Path, array: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path)
    return path


def _rgb(h: int, w: int, value: int = 120) -> np.ndarray:
    return np.full((h, w, 3), value, dtype=np.uint8)


def build_dataset(root: Path) -> Path:
    """构造 bottle 与 cable 两类；cable 用作“其他类别”，不得被 bottle 枚举。"""
    bottle = root / "bottle"
    for index in range(3):
        _save(bottle / "train" / "good" / f"{index:03d}.png", _rgb(6, 8, 100 + index))
    # 训练目录之外的诱饵：若实现误扫 train/ 或 test/，会被读取或计数。
    _save(bottle / "train" / "bad_decoy" / "000.png", _rgb(6, 8, 1))
    _save(bottle / "test" / "good" / "000.png", _rgb(6, 8, 2))
    for defect, value in (("broken_large", 3), ("broken_small", 4)):
        _save(bottle / "test" / defect / "000.png", _rgb(7, 9, value))
        # 两个缺陷目录下同名 000.png，但各自 mask 内容不同，用于验证按完整路径配对。
        mask = np.zeros((7, 9), dtype=np.uint8)
        if defect == "broken_large":
            mask[1:3, 2:5] = 255
        else:
            mask[4, 6] = 1
        _save(bottle / "ground_truth" / defect / "000_mask.png", mask)
    _save(root / "cable" / "train" / "good" / "000.png", _rgb(5, 5, 9))
    return root


# ---------------------------------------------------------------- 隔离

def test_train_dataset_only_enumerates_own_category_train_good(tmp_path: Path) -> None:
    root = build_dataset(tmp_path)
    dataset = MVTecTrainDataset(root, "bottle", (4, 4))
    assert len(dataset) == 3
    assert dataset.sample_ids == (
        "bottle/train/good/000.png",
        "bottle/train/good/001.png",
        "bottle/train/good/002.png",
    )
    # 枚举结果不得包含 test、其他训练子目录或其他类别。
    assert all("/test/" not in sid and "bad_decoy" not in sid for sid in dataset.sample_ids)
    assert dataset[0].shape == (3, 4, 4)


def test_train_dataset_rejects_other_category_files(tmp_path: Path) -> None:
    root = build_dataset(tmp_path)
    dataset = MVTecTrainDataset(root, "bottle", (4, 4))
    paths = {path.resolve() for path in dataset._paths}
    assert (root / "cable" / "train" / "good" / "000.png").resolve() not in paths
    assert (root / "bottle" / "test" / "good" / "000.png").resolve() not in paths


def test_train_dataset_rejects_symlink_escape(tmp_path: Path) -> None:
    root = build_dataset(tmp_path)
    link = root / "bottle" / "train" / "good" / "leak.png"
    target = root / "bottle" / "test" / "good" / "000.png"
    os.symlink(target.resolve(), link)
    with pytest.raises(DataError, match="重定向"):
        MVTecTrainDataset(root, "bottle", (4, 4))


def test_unknown_category_is_rejected(tmp_path: Path) -> None:
    root = build_dataset(tmp_path)
    with pytest.raises(ValueError, match="未知类别"):
        MVTecTrainDataset(root, "not_a_class", (4, 4))
    with pytest.raises(ValueError, match="未知类别"):
        MVTecEvalDataset(root, "not_a_class", (4, 4))


def test_non_png_file_in_train_dir_is_rejected(tmp_path: Path) -> None:
    root = build_dataset(tmp_path)
    (root / "bottle" / "train" / "good" / "notes.txt").write_text("x")
    with pytest.raises(DataError, match="非 PNG"):
        MVTecTrainDataset(root, "bottle", (4, 4))


# ---------------------------------------------------------------- 身份与配对

def test_eval_metadata_identity_and_mask_pairing(tmp_path: Path) -> None:
    root = build_dataset(tmp_path)
    dataset = MVTecEvalDataset(root, "bottle", (4, 4))
    ids = [meta.sample_id for meta in dataset.metadata]
    assert ids == [
        "bottle/test/broken_large/000.png",
        "bottle/test/broken_small/000.png",
        "bottle/test/good/000.png",
    ]
    counts = dataset.counts()
    assert counts == {"test_good": 1, "test_anomaly": 2}

    # 同名 000.png 必须按完整路径对应各自的 mask。
    large_mask = dataset.load_mask("bottle/test/broken_large/000.png")
    small_mask = dataset.load_mask("bottle/test/broken_small/000.png")
    assert large_mask.shape == (7, 9) and large_mask.dtype == np.bool_
    assert large_mask[1:3, 2:5].all()
    assert not large_mask[4, 6]
    # broken_small 的 mask 只有 (4,6) 一个 set 像素：读取到的是它自己的文件而不是 broken_large 的。
    assert small_mask.dtype == np.bool_ and small_mask.sum() == 1 and small_mask[4, 6]
    assert dataset._by_id["bottle/test/broken_small/000.png"].mask_path.name == "000_mask.png"


def test_normal_image_uses_zero_mask_and_has_no_mask_path(tmp_path: Path) -> None:
    root = build_dataset(tmp_path)
    dataset = MVTecEvalDataset(root, "bottle", (4, 4))
    meta = dataset._by_id["bottle/test/good/000.png"]
    assert meta.label == 0 and meta.mask_path is None and meta.orig_hw == (6, 8)
    mask = dataset.load_mask(meta.sample_id)
    assert mask.shape == (6, 8) and mask.dtype == np.bool_ and not mask.any()


def test_missing_anomaly_mask_is_an_error(tmp_path: Path) -> None:
    root = build_dataset(tmp_path)
    (root / "bottle" / "ground_truth" / "broken_small" / "000_mask.png").unlink()
    with pytest.raises(DataError, match="缺少对应 mask"):
        MVTecEvalDataset(root, "bottle", (4, 4))


def test_orphan_mask_is_an_error(tmp_path: Path) -> None:
    root = build_dataset(tmp_path)
    _save(root / "bottle" / "ground_truth" / "broken_large" / "999_mask.png", np.zeros((7, 9), dtype=np.uint8))
    with pytest.raises(DataError, match="没有对应的测试图"):
        MVTecEvalDataset(root, "bottle", (4, 4))


def test_mask_size_mismatch_is_an_error(tmp_path: Path) -> None:
    root = build_dataset(tmp_path)
    _save(root / "bottle" / "ground_truth" / "broken_large" / "000_mask.png", np.zeros((5, 5), dtype=np.uint8))
    dataset = MVTecEvalDataset(root, "bottle", (4, 4))
    with pytest.raises(DataError, match="尺寸"):
        dataset.load_mask("bottle/test/broken_large/000.png")


def test_unknown_sample_id_is_rejected(tmp_path: Path) -> None:
    root = build_dataset(tmp_path)
    dataset = MVTecEvalDataset(root, "bottle", (4, 4))
    with pytest.raises(DataError, match="未知 sample_id"):
        dataset.load_mask("bottle/test/good/999.png")


# ---------------------------------------------------------------- 原尺寸与通道

def test_original_hw_preserved_for_non_square_and_mixed_sizes(tmp_path: Path) -> None:
    root = build_dataset(tmp_path)
    dataset = MVTecEvalDataset(root, "bottle", (4, 4))
    hw = {meta.sample_id: meta.orig_hw for meta in dataset.metadata}
    assert hw["bottle/test/broken_large/000.png"] == (7, 9)  # PIL.size 是 (W,H)，这里必须是 (H,W)
    assert hw["bottle/test/good/000.png"] == (6, 8)
    image, meta = dataset[0]
    assert image.shape == (3, 4, 4) and image.dtype == torch.float32
    assert meta.orig_hw == (7, 9)


def test_grayscale_image_becomes_three_channels(tmp_path: Path) -> None:
    root = tmp_path
    gray = np.arange(6 * 8, dtype=np.uint8).reshape(6, 8)
    path = _save(root / "bottle" / "train" / "good" / "000.png", gray)
    with Image.open(path) as image:
        assert image.mode == "L"
    tensor = read_image_tensor(path, (6, 8))
    assert tensor.shape == (3, 6, 8)
    # 每个通道都是同一灰度值经各自 ImageNet 参数归一化（灰度转 RGB 不引入颜色差异）。
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    recovered = (tensor * std + mean) * 255.0
    for channel in range(3):
        np.testing.assert_allclose(
            recovered[channel].numpy(), gray.astype(np.float32), atol=1e-4
        )


def test_read_image_tensor_uses_pil_bilinear_not_torch(tmp_path: Path) -> None:
    # 固定像素回归测试：PIL 与 torch 的双线性结果不同，实现必须走 PIL。
    array = (np.arange(9, dtype=np.uint8).reshape(3, 3) * 20)
    path = _save(tmp_path / "g.png", array)
    tensor = read_image_tensor(path, (2, 2))
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    got = (tensor[0] * std[0, 0, 0] + mean[0, 0, 0]) * 255.0
    pil_expected = np.asarray(
        Image.fromarray(array, "L").resize((2, 2), resample=Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    torch_bilinear = F.interpolate(
        torch.from_numpy(array.astype(np.float32)).view(1, 1, 3, 3),
        size=(2, 2),
        mode="bilinear",
        align_corners=False,
    )[0, 0].numpy()
    np.testing.assert_allclose(got.numpy(), pil_expected, atol=1e-4)
    assert not np.allclose(pil_expected, torch_bilinear, atol=0.5)


# ---------------------------------------------------------------- mask 取值

@pytest.mark.parametrize(
    "array",
    [
        np.array([[False, True]]),
        np.array([[0, 1]], dtype=np.uint8),
        np.array([[0, 255]], dtype=np.uint8),
        np.array([[0, 200]], dtype=np.uint8) * 0 + np.array([[0, 1]], dtype=np.int64),
    ],
)
def test_mask_values_are_normalised_to_the_same_bool_array(array: np.ndarray) -> None:
    result = mask_to_bool(array, where="test")
    assert result.dtype == np.bool_
    np.testing.assert_array_equal(result, np.array([[False, True]]))


@pytest.mark.parametrize("value", [2, 51, 128, 200])
def test_intermediate_mask_gray_values_are_rejected(value: int) -> None:
    array = np.array([[0, value]], dtype=np.uint8)
    with pytest.raises(DataError, match="mask 只能取"):
        mask_to_bool(array, where="test")


def test_mask_rejects_non_integer_dtypes() -> None:
    with pytest.raises(DataError, match="布尔或整数"):
        mask_to_bool(np.array([[0.0, 1.0]]), where="test")


def test_image_orig_hw_reads_header_only(tmp_path: Path) -> None:
    path = _save(tmp_path / "x.png", _rgb(11, 13))
    assert image_orig_hw(path) == (11, 13)


# ---------------------------------------------------------------- 目录级软链接与批量 collate

def test_train_dataset_rejects_symlinked_train_good_directory(tmp_path: Path) -> None:
    root = build_dataset(tmp_path)
    train_dir = root / "bottle" / "train"
    real = tmp_path / "elsewhere_good"
    (train_dir / "good").rename(real)
    os.symlink(real.resolve(), train_dir / "good")
    with pytest.raises(DataError, match="重定向"):
        MVTecTrainDataset(root, "bottle", (4, 4))


def test_train_dataset_rejects_symlinked_train_directory(tmp_path: Path) -> None:
    root = build_dataset(tmp_path)
    category_dir = root / "bottle"
    real = tmp_path / "elsewhere_train"
    (category_dir / "train").rename(real)
    os.symlink(real.resolve(), category_dir / "train")
    with pytest.raises(DataError, match="重定向"):
        MVTecTrainDataset(root, "bottle", (4, 4))


def test_train_dataset_rejects_symlinked_category_directory(tmp_path: Path) -> None:
    root = build_dataset(tmp_path)
    category_dir = root / "bottle"
    real = tmp_path / "elsewhere_bottle"
    category_dir.rename(real)
    os.symlink(real.resolve(), category_dir)
    with pytest.raises(DataError, match="重定向"):
        MVTecTrainDataset(root, "bottle", (4, 4))


def test_eval_dataset_rejects_symlinked_test_directory(tmp_path: Path) -> None:
    root = build_dataset(tmp_path)
    category_dir = root / "bottle"
    real = tmp_path / "elsewhere_test"
    (category_dir / "test").rename(real)
    os.symlink(real.resolve(), category_dir / "test")
    with pytest.raises(DataError, match="重定向"):
        MVTecEvalDataset(root, "bottle", (4, 4))


def test_root_itself_may_be_a_symlink(tmp_path: Path) -> None:
    real_root = build_dataset(tmp_path / "real")
    link_root = tmp_path / "link_root"
    os.symlink(real_root.resolve(), link_root)
    dataset = MVTecTrainDataset(link_root, "bottle", (4, 4))
    assert len(dataset) == 3
    eval_dataset = MVTecEvalDataset(link_root, "bottle", (4, 4))
    assert len(eval_dataset) == 3


def test_eval_collate_stacks_images_and_keeps_metadata_list(tmp_path: Path) -> None:
    from torch.utils.data import DataLoader

    from stfpm.data import collate_eval_batch

    root = build_dataset(tmp_path)
    dataset = MVTecEvalDataset(root, "bottle", (4, 4))
    loader = DataLoader(dataset, batch_size=2, collate_fn=collate_eval_batch, shuffle=False)
    batches = list(loader)
    assert len(batches) == 2
    images, metadata = batches[0]
    assert images.shape == (2, 3, 4, 4) and images.dtype == torch.float32
    assert isinstance(metadata, list) and len(metadata) == 2
    # metadata 与图像同序，可用于按 sample_id 单独加载原尺寸 mask。
    assert [meta.sample_id for meta in metadata] == [
        "bottle/test/broken_large/000.png",
        "bottle/test/broken_small/000.png",
    ]
    assert [dataset.load_mask(meta.sample_id).shape for meta in metadata] == [(7, 9), (7, 9)]


# ---------------------------------------------------------------- ground_truth 结构

def test_ground_truth_good_directory_is_rejected(tmp_path: Path) -> None:
    root = build_dataset(tmp_path)
    _save(root / "bottle" / "ground_truth" / "good" / "000_mask.png", np.zeros((6, 8), np.uint8))
    with pytest.raises(DataError, match="正常图没有真值 mask"):
        MVTecEvalDataset(root, "bottle", (4, 4))


def test_ground_truth_non_mask_file_is_rejected(tmp_path: Path) -> None:
    root = build_dataset(tmp_path)
    (root / "bottle" / "ground_truth" / "broken_large" / "notes.txt").write_text("x")
    with pytest.raises(DataError, match=r"非 \*_mask.png"):
        MVTecEvalDataset(root, "bottle", (4, 4))


def test_ground_truth_nested_directory_is_rejected(tmp_path: Path) -> None:
    root = build_dataset(tmp_path)
    (root / "bottle" / "ground_truth" / "broken_large" / "nested").mkdir()
    with pytest.raises(DataError, match="不允许子目录"):
        MVTecEvalDataset(root, "bottle", (4, 4))


def test_ground_truth_defect_without_test_directory_is_rejected(tmp_path: Path) -> None:
    root = build_dataset(tmp_path)
    _save(
        root / "bottle" / "ground_truth" / "ghost" / "000_mask.png",
        np.zeros((7, 9), dtype=np.uint8),
    )
    with pytest.raises(DataError, match="没有对应的测试缺陷目录"):
        MVTecEvalDataset(root, "bottle", (4, 4))


def test_mask_with_alpha_channel_is_rejected(tmp_path: Path) -> None:
    root = build_dataset(tmp_path)
    rgba = np.zeros((7, 9, 4), dtype=np.uint8)
    rgba[..., 3] = 255
    Image.fromarray(rgba, "RGBA").save(
        root / "bottle" / "ground_truth" / "broken_large" / "000_mask.png"
    )
    dataset = MVTecEvalDataset(root, "bottle", (4, 4))
    with pytest.raises(DataError, match="单通道"):
        dataset.load_mask("bottle/test/broken_large/000.png")
