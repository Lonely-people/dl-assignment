"""SimpleNet 支持的数据集身份与类别清单。

MVTec AD 的 15 类顺序是课程主结果定义；VisA 的 12 类顺序取自官方 1-class
划分，仅用于补充实验，两者不可混用或合并平均。
"""

from __future__ import annotations

from stfpm.constants import CATEGORIES

VISA_CATEGORIES = (
    "candle",
    "capsules",
    "cashew",
    "chewinggum",
    "fryum",
    "macaroni1",
    "macaroni2",
    "pcb1",
    "pcb2",
    "pcb3",
    "pcb4",
    "pipe_fryum",
)

DATASETS = ("mvtec", "visa")
DATASET_CATEGORIES: dict[str, tuple[str, ...]] = {
    "mvtec": CATEGORIES,
    "visa": VISA_CATEGORIES,
}

__all__ = ["DATASETS", "DATASET_CATEGORIES", "VISA_CATEGORIES"]
