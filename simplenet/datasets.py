"""按配置的数据集身份选择训练/评测数据入口，并记录数据版本指纹。"""

from __future__ import annotations

from pathlib import Path

from stfpm.data import DataError, MVTecEvalDataset, MVTecTrainDataset
from stfpm.utils import sha256_file

from .config import Config
from .visa_data import OFFICIAL_SPLIT_SHA256, VisAEvalDataset, VisATrainDataset


def train_dataset(config: Config, data_root, category: str):
    if config.dataset == "mvtec":
        return MVTecTrainDataset(data_root, category, config.image_size)
    if config.dataset == "visa":
        return VisATrainDataset(data_root, category, config.image_size)
    raise ValueError(f"未知数据集 {config.dataset!r}")


def eval_dataset(config: Config, data_root, category: str):
    if config.dataset == "mvtec":
        return MVTecEvalDataset(data_root, category, config.image_size)
    if config.dataset == "visa":
        return VisAEvalDataset(data_root, category, config.image_size)
    raise ValueError(f"未知数据集 {config.dataset!r}")


def split_file(config: Config, data_root) -> Path | None:
    """返回数据集划分文件路径；MVTec AD 没有单独划分文件。"""
    if config.dataset == "visa":
        return Path(data_root) / "1cls.csv"
    return None


def dataset_fingerprint(config: Config, data_root) -> dict[str, str]:
    """记录数据版本：VisA 以官方 1-class 划分 CSV 的 SHA-256 标识。"""
    path = split_file(config, data_root)
    if path is None:
        return {}
    if not path.is_file():
        raise DataError(f"缺少数据集划分文件：{path}")
    return {"split_csv": path.name, "split_sha256": sha256_file(path)}


def require_official_visa_split(data_root) -> str:
    """锁定 VisA 正式实验前核验官方划分文件版本。"""
    path = Path(data_root) / "1cls.csv"
    if not path.is_file():
        raise DataError(f"缺少 VisA 官方划分文件：{path}")
    actual = sha256_file(path)
    if actual != OFFICIAL_SPLIT_SHA256:
        raise DataError(
            f"VisA 划分文件 SHA-256 {actual} 与官方固定版本 {OFFICIAL_SPLIT_SHA256} 不符"
        )
    return actual


__all__ = [
    "dataset_fingerprint",
    "eval_dataset",
    "require_official_visa_split",
    "split_file",
    "train_dataset",
]
