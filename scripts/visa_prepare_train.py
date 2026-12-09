"""从 VisA 原始 tar 按阶段提取某一类别数据（默认只提取正常训练图）。"""
from __future__ import annotations

import argparse
import csv
import shutil
import tarfile
from pathlib import Path, PurePosixPath

from simplenet.constants import VISA_CATEGORIES
from stfpm.utils import sha256_file

OFFICIAL_SPLIT_SHA256 = "a48557e6033318cb90556f706196bc9d247a776a23ea51aecee5a80dd0332995"


def _split_paths(split: Path, category: str, stage: str) -> set[str]:
    """按阶段返回需要的 tar 成员。train 只含正常训练图；test 为冻结后的评价数据。"""
    paths: set[str] = set()
    with split.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["object"] != category:
                continue
            if stage == "train":
                if row["split"] != "train":
                    continue
                if row["label"] != "normal" or row["mask"]:
                    raise ValueError("训练记录不是无 mask 的正常图")
            elif row["split"] != "test":
                continue
            path = PurePosixPath(row["image"])
            prefix = (category, "Data", "Images", "Anomaly" if row["label"] == "anomaly" else "Normal")
            if (path.is_absolute() or ".." in path.parts or path.parts[:4] != prefix
                    or str(path) in paths):
                raise ValueError(f"图像路径不符合官方约束：{row['image']}")
            paths.add(str(path))
            if stage == "test" and row["mask"]:
                mask = PurePosixPath(row["mask"])
                if (mask.is_absolute() or ".." in mask.parts
                        or mask.parts[:4] != (category, "Data", "Masks", "Anomaly")):
                    raise ValueError(f"mask 路径不符合官方约束：{row['mask']}")
                paths.add(str(mask))
    if not paths:
        raise ValueError("没有可提取的记录")
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--category", choices=VISA_CATEGORIES, required=True)
    parser.add_argument(
        "--stage",
        choices=("train", "test"),
        default="train",
        help="train=仅正常训练图；test=冻结清单后的全部测试图与 mask",
    )
    args = parser.parse_args()
    root = Path(args.data_root).resolve()
    split = root / "1cls.csv"
    if sha256_file(split) != OFFICIAL_SPLIT_SHA256:
        raise ValueError("官方划分文件 SHA-256 不符")
    paths = _split_paths(split, args.category, args.stage)
    missing = set(paths)
    written: set[str] = set()
    with tarfile.open(root / "VisA_20220922.tar", mode="r|") as archive:
        for member in archive:
            if member.name not in paths:
                continue
            if member.name not in missing or not member.isfile():
                raise ValueError("压缩包成员重复或不是普通文件")
            destination = root.joinpath(*PurePosixPath(member.name).parts)
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.parent.resolve() != root.joinpath(*PurePosixPath(member.name).parts[:-1]):
                raise ValueError("提取路径存在符号链接")
            if destination.exists():
                # 已提取过的数据不覆盖；仅当大小与归档一致时视为已完成。
                if destination.stat().st_size != member.size:
                    raise FileExistsError(f"目标文件已存在且大小不符，拒绝覆盖：{destination}")
                missing.remove(member.name)
                written.add(member.name)
                continue
            source = archive.extractfile(member)
            if source is None:
                raise ValueError("压缩包成员不可读取")
            with source, destination.open("xb") as target:
                shutil.copyfileobj(source, target)
            missing.remove(member.name)
            written.add(member.name)
    if missing:
        raise ValueError(f"压缩包缺失 {len(missing)} 个成员")
    print(f"已提取 {args.category}（{args.stage}）: {len(written)} 个文件")


if __name__ == "__main__":
    main()
