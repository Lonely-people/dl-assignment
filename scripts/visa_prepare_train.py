"""从 VisA 原始 tar 仅提取某一类别 1-class 正常训练图。"""
from __future__ import annotations

import argparse
import csv
import shutil
import tarfile
from pathlib import Path, PurePosixPath

from simplenet.visa_data import VISA_CATEGORIES
from stfpm.utils import sha256_file
from scripts.visa_smoke import SPLIT_HASH


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--category", choices=VISA_CATEGORIES, required=True)
    args = parser.parse_args()
    root = Path(args.data_root).resolve()
    split = root / "1cls.csv"
    if sha256_file(split) != SPLIT_HASH:
        raise ValueError("官方划分文件 SHA-256 不符")
    paths = set()
    with split.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["split"] != "train" or row["object"] != args.category:
                continue
            path = PurePosixPath(row["image"])
            if (row["label"] != "normal" or row["mask"] or path.is_absolute()
                or ".." in path.parts or path.parts[:4] != (args.category, "Data", "Images", "Normal")
                or str(path) in paths):
                raise ValueError("训练记录不符合官方正常数据路径约束")
            paths.add(str(path))
    if not paths:
        raise ValueError("没有训练图")
    missing = set(paths)
    with tarfile.open(root / "VisA_20220922.tar", mode="r|") as archive:
        for member in archive:
            if member.name not in paths:
                continue
            if member.name not in missing or not member.isfile():
                raise ValueError("压缩包训练成员重复或不是普通文件")
            destination = root.joinpath(*PurePosixPath(member.name).parts)
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.parent.resolve() != root.joinpath(*PurePosixPath(member.name).parts[:-1]):
                raise ValueError("提取路径存在符号链接")
            source = archive.extractfile(member)
            if source is None:
                raise ValueError("训练成员不可读取")
            with source, destination.open("xb") as target:
                shutil.copyfileobj(source, target)
            missing.remove(member.name)
    if missing:
        raise ValueError(f"压缩包缺失 {len(missing)} 张训练图")
    print(f"已提取 {args.category}: {len(paths)} 张正常训练图")


if __name__ == "__main__":
    main()
