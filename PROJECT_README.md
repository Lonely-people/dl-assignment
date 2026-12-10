# 工业异常检测课程项目运行说明（STFPM & SimpleNet）

本仓库包含两个满足课程数据隔离与统一评测协议的异常检测实现：

1. **STFPM**（`stfpm/`、`configs/stfpm.yaml`）：逐类别以正常训练图训练随机初始化 Student，用 ImageNet 预训练且冻结的 ResNet18 Teacher 进行多尺度特征匹配。
2. **SimpleNet**（`simplenet/`、`configs/simplenet.yaml`，当前 `feat/simplenet` 分支新增）：冻结 ImageNet 预训练 `wide_resnet50_2` 提取局部邻域聚合特征，在特征空间加入可控高斯噪声合成伪异常特征，仅训练轻量 `FeatureAdapter` 与 `Discriminator`。

课程原始说明和评分代码分别见 `README.md`、`metrics.py`。实验协议、实际结果和历史记录见 `docs/EXPERIMENT_PLAN.md`、`PROGRESS.md`；报告草稿见 `docs/REPORT_OUTLINE.md`。

## 环境与基础校验

依赖以 `pyproject.toml` 和 `uv.lock` 为准，使用项目内环境；重建环境须按项目依赖审批规则进行：

```bash
uv sync --locked
uv run --locked --no-sync python -m pytest -q
uv run --locked --no-sync python check_metrics.py
uv run --locked --no-sync python example_metrics.py
```

## STFPM 运行入口

```bash
uv run --locked --no-sync python -m scripts.summarize --experiment-id stfpm_base
uv run --locked --no-sync python -m scripts.run_all --help
```

汇总读取已有的正式结果并写入汇总文件。原始数据、检查点及结果位于未跟踪目录，代码仓库本身不足以重建已有产物。已有 `stfpm_base` 实验的锁定源码门禁因锁定后增加汇总和可视化脚本而失败；不要重锁或绕过门禁冒充原始验证。

## SimpleNet 运行入口（`feat/simplenet` 分支）

1. **仅正常训练图冒烟测试**（不触碰测试集，`SMOKE_ONLY` 标记）：

```bash
uv run --locked --no-sync python -m scripts.simplenet_train --config configs/simplenet.yaml --data-root dataset1 --category bottle --experiment-id simplenet_smoke_bottle --smoke
```

2. **正式流程（计划 → 学生确认并锁定 → 15 类训练 → 冻结清单 → 评测 → 消融 → 汇总）**：

```bash
uv run --locked --no-sync python -m scripts.simplenet_run_all --stage plan --config configs/simplenet.yaml --data-root dataset1 --experiment-id simplenet_base
uv run --locked --no-sync python -m scripts.simplenet_run_all --stage lock --config configs/simplenet.yaml --data-root dataset1 --experiment-id simplenet_base --confirm-plan
uv run --locked --no-sync python -m scripts.simplenet_run_all --stage train --config configs/simplenet.yaml --data-root dataset1 --experiment-id simplenet_base --device cuda
uv run --locked --no-sync python -m scripts.simplenet_run_all --stage seal-checkpoints --config configs/simplenet.yaml --data-root dataset1 --experiment-id simplenet_base
uv run --locked --no-sync python -m scripts.simplenet_run_all --stage evaluate --config configs/simplenet.yaml --data-root dataset1 --experiment-id simplenet_base --device cuda
uv run --locked --no-sync python -m scripts.simplenet_run_all --stage ablation --config configs/simplenet.yaml --data-root dataset1 --experiment-id simplenet_base --device cuda
uv run --locked --no-sync python -m scripts.simplenet_summarize --experiment-id simplenet_base
```

> **防泄漏硬约束**：`noise_std`（$\sigma = 0.015$）、`gaussian_sigma`（基线 `0.0`，消融 `4.0`）、轮数与学习率等超参必须在任何真实测试集推理前完成锁定；禁止根据测试分数或热图微调参数。

## 可视化（仅消费已有预测）

可视化指定已有预测，使用所选样本共享色标，不重新推理或修改评分文件。输出目录应单独指定；图名已存在时拒绝覆盖。例如：

```bash
uv run --locked --no-sync python -m scripts.visualize --experiment-id stfpm_base --data-root dataset1 --category bottle --sample-id bottle/test/good/002.png --sample-id bottle/test/broken_large/003.png --output-dir runs/visualization_example
```

若原始 map 已归档，工具会提示缺失；请先恢复文件。案例和色标仅用于展示，不可用于调整已锁定方法。正式报告、数据隔离历史和可复现性限制须由学生检查。

## SimpleNet TTA 推理变体（`feat/simplenet-tta` 分支）

`configs/simplenet_tta.yaml` 在 `simplenet_base` 的已训练 checkpoint 上评估 Residual TTA
Stability Scoring：对原图与亮度视图分别推理，逐 patch 计算均值 `mu` 与标准差 `sigma`，
按 `S = alpha*S0 + (1-alpha)*(mu - penalty*sigma)` 融合。该配置**不训练模型**，只复用
`baseline.experiment_id` 指向的已锁定实验 checkpoint；`train` 与 `seal-checkpoints` 阶段会被拒绝。

```bash
# 基线 simplenet_base 位于 NTFS 分区时先只读挂载（本机 /dev/nvme0n1p3，标签 OS）
udisksctl mount -b /dev/nvme0n1p3 -o ro
# TTA 产物写到可写目录；该目录下用只读符号链接指向基线，满足“同一 runs-dir”约定
mkdir -p /var/tmp/dl-assignment-runs
ln -sfn /media/nyans/OS/dl-assignment-runs/simplenet_base /var/tmp/dl-assignment-runs/simplenet_base

RUNS=/var/tmp/dl-assignment-runs
uv run --locked --no-sync python -m scripts.simplenet_run_all --stage plan --config configs/simplenet_tta.yaml --data-root dataset1 --experiment-id simplenet_tta --runs-dir "$RUNS"
uv run --locked --no-sync python -m scripts.simplenet_run_all --stage lock --config configs/simplenet_tta.yaml --data-root dataset1 --experiment-id simplenet_tta --runs-dir "$RUNS" --confirm-plan
uv run --locked --no-sync python -u -m scripts.simplenet_run_all --stage evaluate --config configs/simplenet_tta.yaml --data-root dataset1 --experiment-id simplenet_tta --runs-dir "$RUNS" --device cuda
uv run --locked --no-sync python -u -m scripts.simplenet_run_all --stage ablation --config configs/simplenet_tta.yaml --data-root dataset1 --experiment-id simplenet_tta --runs-dir "$RUNS" --device cuda
uv run --locked --no-sync python -m scripts.simplenet_summarize --experiment-id simplenet_tta --runs-dir "$RUNS" --baseline-id simplenet_base
```

`--runs-dir` 必须包含已锁定的 `simplenet_base` 目录。`alpha`、`penalty`、视图集合必须在
真实测试集推理前锁定，锁定后不得根据测试分数调整。完整定义、消融表与实测开销见
`docs/EXPERIMENT_PLAN.md`。

2026-12-09 已在 bottle、carpet、screw 上完成正式评测与 3 项评分消融（复用
`simplenet_base` checkpoint，`lock_check_error: null`）。子集均值 Image AUROC 0.9651
（基线 0.9647，Δ+0.0004）、Pixel AUROC 0.9800（基线 0.9801，Δ-0.0000）；逐类与消融表见
`docs/EXPERIMENT_PLAN.md` 或 `/var/tmp/dl-assignment-runs/simplenet_tta/results.md`。

2026-12-10 用参数完全相同的 `configs/simplenet_tta15.yaml`（实验 ID `simplenet_tta15`，
`eval.save_raw_maps=false` 以免 15 类 map 占用约 6 GiB）把评测扩展到全部 15 类，并完成
3 项消融：**15 类宏平均 Image AUROC 0.976515（基线 0.976336，Δ+0.000179）、Pixel AUROC
0.974423（基线 0.974427，Δ-0.000004）**；消融均值见 `docs/EXPERIMENT_PLAN.md`。命令与上
相同，只需把 `simplenet_tta` 换成 `simplenet_tta15`、配置换成 `configs/simplenet_tta15.yaml`。
该提升幅度很小，不能据此宣称 TTA 优于基线。

`configs/simplenet_tta_all15.yaml`（实验 ID `simplenet_tta_all15`）同时在 15 类上开启三种
变换：亮度 ×0.95/×1.05、水平翻转、垂直翻转，共 5 视图；`alpha=0.5`、`penalty=0.5` 与
`simplenet_tta15` 完全一致。它额外登记了 3 项变换贡献消融（`brightness_only`、
`brightness_hflip`、`brightness_vflip`），同样只复用 `simplenet_base` checkpoint，仅推理。
命令与上相同，把实验 ID 与配置换成 `simplenet_tta_all15` / `configs/simplenet_tta_all15.yaml`。
结果见 `docs/EXPERIMENT_PLAN.md` 的 `simplenet_tta_all15` 一节。
