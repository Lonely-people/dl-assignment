"""仅对 VisA 正常训练图运行 1 epoch smoke；不提供正式训练或评价入口。"""
from __future__ import annotations

import argparse
from pathlib import Path

from simplenet.config import load_config
from simplenet.constants import VISA_CATEGORIES
from simplenet.datasets import require_official_visa_split
from simplenet.trainer import train_category
from simplenet.visa_data import VisATrainDataset
from stfpm.utils import collect_env, write_json

SPLIT_HASH = "a48557e6033318cb90556f706196bc9d247a776a23ea51aecee5a80dd0332995"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--category", choices=VISA_CATEGORIES, required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    root, run_dir = Path(args.data_root), Path(args.run_dir)
    require_official_visa_split(root)
    if run_dir.exists():
        raise FileExistsError(f"输出目录已存在：{run_dir}")
    config = load_config("configs/simplenet_multinoise.yaml", ["train.epochs=1"])
    dataset = VisATrainDataset(root, args.category, config.image_size)
    run_dir.mkdir(parents=True)
    write_json(run_dir / "env.json", collect_env(data_root=root))
    result = train_category(config, root, args.category, run_dir, device=args.device,
                            smoke=True, dataset_override=dataset)
    print(f"SMOKE_ONLY: {result.category}, {result.steps} steps, loss={result.final_total_loss:.6f}")


if __name__ == "__main__":
    main()
