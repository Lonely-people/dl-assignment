# 实验计划与锁定记录

## SimpleNet 局部上下文残差与边界池化对照实验（`feat/simplenet-local-residual` 分支，核心 3 组状态：COMPLETED；其余 2 组变体：NOT_RUN）

- **基准分支与配置**：基于 `feat/simplenet`（`d810053`，`simplenet_base`）新建分支 `feat/simplenet-local-residual`，保持骨干（`wide_resnet50_2`、`[layer2, layer3]`）、分辨率（`320×320`）、伪异常噪声（`noise_std=0.015, mix_noise=1`）、优化器/调度/轮数（`AdamW`、`epochs=40`、`batch_size=16`、`seed=42`）与推理评估规则不变，仅改变局部特征聚合方式及对应输入/Adapter 维度。
- **混杂变量识别与隔离**：
  - 原基线 `simplenet_base`（`feature_mode=avg_pool`）在 `3×3` 平均池化中使用 `count_include_pad=True`，全 1 特征图左上角边界池化值为 $4/9 \approx 0.4444$；
  - 局部残差模式计算 $C = \operatorname{AvgPool}_{3\times 3}(F)$ 与 $R = F - C$ 时采用 `count_include_pad=False`（全 1 特征图左上角 $C=1.0000, R=0.0000$），避免边界零填充在平坦特征边缘产生虚假残差；
  - 为将“局部残差表达”与“边界池化规则”两个因素解耦，保留原基线 `simplenet_base` 不变，并在正式测试前额外登记纯平均池化对照 `simplenet_avgpool_no_pad`（仅将 `count_include_pad` 设为 `false`，参数量与 `simplenet_base` 完全一致）。
- **已执行的核心 3 组对照实验（均已完成 `plan` → `lock --confirm-plan` → `train` → `seal-checkpoints` → `evaluate` → `ablation` → `simplenet_summarize`，`lock_check_error: null`；`raw_maps_retained: false`）**：
  - `simplenet_avgpool_no_pad`（`configs/simplenet_avgpool_no_pad.yaml`，`/media/nyans/OS/dl-assignment-runs/simplenet_avgpool_no_pad`，占 **3.4G**）：`feature_mode=avg_pool`、`count_include_pad=false`、`adapter_dim=1536`、`amp=true`，可训练参数 **3,936,256**；训练 8,840 步（0 跳过），训练耗时 **2187.37 秒**（峰值显存 `1,220,506,112` allocated / `1,551,892,480` reserved），推理 **71.76 秒**（峰值显存 `484,150,272`），课程指标耗时 **524.64 秒**。**15 类宏平均：Image AUROC = 0.969369（0.9694），Pixel AUROC = 0.972187（0.9722）**。
  - `simplenet_local_residual`（`configs/simplenet_local_residual.yaml`，`/media/nyans/OS/dl-assignment-runs/simplenet_local_residual`，占 **5.3G**）：`feature_mode=local_residual_concat`（$\operatorname{Concat}(C, F-C)$，`count_include_pad=false`）、`in_dim=3072`、`adapter_dim=1536`、`amp=true`，可训练参数 **6,295,552**；训练 8,840 步（0 跳过），训练耗时 **1897.71 秒**（峰值显存 `2,214,482,944` allocated / `2,359,296,000` reserved），推理 **60.97 秒**（峰值显存 `648,645,632`），课程指标耗时 **365.09 秒**。**15 类宏平均：Image AUROC = 0.971214（0.9712），Pixel AUROC = 0.970010（0.9700）**。
  - `simplenet_local_residual_matched`（`configs/simplenet_local_residual_matched.yaml`，`/media/nyans/OS/dl-assignment-runs/simplenet_local_residual_matched`，占 **3.4G**）：`feature_mode=local_residual_concat`、`in_dim=3072`、`adapter_dim=960`，Adapter `2,949,120` + Discriminator `987,136` = **3,936,256**（与 `simplenet_base` / `simplenet_avgpool_no_pad` 逐参数相同；因 5 类在 `train/good` 训练阶段于 `GradScaler` 默认 `scale=65536` 下触发 FP16 溢出中止、且为保持既有锁定源码 `source_sha256` 不变，统一以 `amp=false` FP32 重新锁定并从头训练）；训练 8,840 步（0 跳过），训练耗时 **2603.17 秒**（峰值显存 `2,187,714,560` allocated / `2,778,726,400` reserved），推理 **59.96 秒**（峰值显存 `610,634,752`），课程指标耗时 **366.63 秒**。**15 类宏平均：Image AUROC = 0.976755（0.9768），Pixel AUROC = 0.969480（0.9695）**。
- **未执行变体（`NOT_RUN`）**：
  - `simplenet_local_residual_abs`（`configs/simplenet_local_residual_abs.yaml`）：残差幅值拼接变体，`feature_mode=local_residual_abs_concat`（$\operatorname{Concat}(C, |F-C|)$），`NOT_RUN`。
  - `simplenet_local_residual_add`（`configs/simplenet_local_residual_add.yaml`）：保通道残差增强变体，`feature_mode=local_residual_add`（$C + \alpha(F-C), \alpha=2.0$），`NOT_RUN`。

### 核心 3 组对照 15 类主结果对比表（真实产物，6 位小数；先平均后舍入）

| 类别 | `avgpool_no_pad` Image | `avgpool_no_pad` Pixel | `local_residual` Image | `local_residual` Pixel | `matched` Image | `matched` Pixel |
|---|---:|---:|---:|---:|---:|---:|
| carpet | 0.983547 | 0.977784 | 0.984350 | 0.982278 | 0.988363 | 0.979273 |
| grid | 0.994152 | 0.982122 | 1.000000 | 0.990149 | 0.993317 | 0.988693 |
| leather | 1.000000 | 0.988901 | 1.000000 | 0.991918 | 0.999660 | 0.988974 |
| tile | 0.992063 | 0.930517 | 0.997114 | 0.938117 | 0.993506 | 0.936090 |
| wood | 0.986842 | 0.936554 | 0.987719 | 0.930927 | 0.987719 | 0.922775 |
| bottle | 0.999206 | 0.979255 | 1.000000 | 0.977043 | 1.000000 | 0.978567 |
| cable | 0.953523 | 0.970761 | 0.977136 | 0.965208 | 0.976012 | 0.966656 |
| capsule | 0.958117 | 0.987858 | 0.971280 | 0.988625 | 0.978859 | 0.988479 |
| hazelnut | 1.000000 | 0.982057 | 0.999643 | 0.981150 | 0.995714 | 0.979425 |
| metal_nut | 0.998534 | 0.988843 | 0.998045 | 0.987113 | 1.000000 | 0.985563 |
| pill | 0.965357 | 0.978803 | 0.969449 | 0.975287 | 0.959629 | 0.976067 |
| screw | 0.889117 | 0.978929 | 0.905308 | 0.986704 | 0.934413 | 0.983618 |
| toothbrush | 0.847222 | 0.967483 | 0.813889 | 0.933871 | 0.883333 | 0.955411 |
| transistor | 0.993333 | 0.950795 | 0.982917 | 0.935413 | 0.984167 | 0.925894 |
| zipper | 0.979517 | 0.982138 | 0.981355 | 0.986342 | 0.976628 | 0.986707 |
| **宏平均 (15)** | **0.969369** | **0.972187** | **0.971214** | **0.970010** | **0.976755** | **0.969480** |

### 核心 3 组 `gaussian_smoothing` 消融表（复用各自 checkpoint，仅推理端 `gaussian_sigma: 0.0 -> 4.0`）

| 实验 | 类别 | Image AUROC | ΔImage | Pixel AUROC | ΔPixel |
|---|---|---:|---:|---:|---:|
| `simplenet_avgpool_no_pad` | carpet | 0.982343 | -0.001204 | 0.978074 | +0.000290 |
| `simplenet_avgpool_no_pad` | bottle | 1.000000 | +0.000794 | 0.979324 | +0.000069 |
| `simplenet_avgpool_no_pad` | screw | 0.884812 | -0.004304 | 0.980892 | +0.001963 |
| `simplenet_local_residual` | carpet | 0.980738 | -0.003612 | 0.982862 | +0.000584 |
| `simplenet_local_residual` | bottle | 1.000000 | +0.000000 | 0.977606 | +0.000562 |
| `simplenet_local_residual` | screw | 0.897110 | -0.008198 | 0.989527 | +0.002823 |
| `simplenet_local_residual_matched` | carpet | 0.986356 | -0.002006 | 0.979987 | +0.000714 |
| `simplenet_local_residual_matched` | bottle | 1.000000 | +0.000000 | 0.979053 | +0.000486 |
| `simplenet_local_residual_matched` | screw | 0.925190 | -0.009223 | 0.987553 | +0.003935 |

---

## SimpleNet 正式实验与锁定记录（`feat/simplenet` 分支，状态：COMPLETED）

- **实验 ID**：`simplenet_base`（配置文件 `configs/simplenet.yaml`，存储目录 `/media/nyans/OS/dl-assignment-runs/simplenet_base`，共占 **11 GiB**，保留原始 float32 `.npy` 异常图 `raw_maps_retained: true`）。
- **锁定状态**：按学生确认（方案 A + 锁定参数）于首次正式训练与测试前完成 `plan` → `lock --confirm-plan` → `train` → `seal-checkpoints` → `evaluate` → `ablation` → `simplenet_summarize`；`lock_check_error: null`，训练配置与推理/消融哈希完全分离且未改任何 `.py` 代码。
- **原理与锁定配置**：
  - 冻结骨干：`torchvision` `wide_resnet50_2`（`Wide_ResNet50_2_Weights.IMAGENET1K_V1`），截断至 `layer3`（`eval()` 且 `requires_grad=False`）。
  - 局部邻域聚合：提取 `layer2`（512 通道，40×40）与 `layer3`（1024 通道，20×20），各自做 `3×3` 邻域平均池化（`stride=1, padding=1`），将 `layer3` 双线性插值（`align_corners=False`）对齐至 `40×40` 后拼接为 1536 维局部特征。
  - 可训练模块（每类独立随机初始化、仅在 `train/good` 上训练，合计 **3,936,256** 参数）：
    - `FeatureAdapter`：`Linear(1536, 1536, bias=False)`（2,359,296 参数）；
    - `Discriminator`：`Linear(1536, 1024) → BatchNorm1d(1024) → LeakyReLU(0.2) → Linear(1024, 1, bias=False)`（1,576,960 参数）。
  - 伪异常生成与优化：`noise_std = 0.015`、`mix_noise = 1`，截断 L1 损失（$th^+ = 0.5$，$th^- = -0.5$）；`320×320` 双线性输入、`seed=42`、`epochs=40`、`batch_size=16`、`drop_last=true`、`AdamW`（Adapter `lr=1e-4`、Discriminator `lr=2e-4`、`weight_decay=1e-5`）、余弦退火至 `1e-6`、`AMP=true`、`checkpoint_rule=last_epoch`。
  - 推理与评分：不加噪声，`-D(G(x))` 经两阶段双线性插值（`align_corners=False`）恢复至 `orig_hw`，保存 `float32` 连续 `.npy`，图像分数取 `max_after_restore`；基线禁用后处理平滑（`gaussian_sigma=0.0`）。

### SimpleNet 主实验结果表（真实产物，6 位小数；报告时统一 4 位并先平均后舍入）

| 类别 | 训练图 | 正常测试 | 异常测试 | Image AUROC | Pixel AUROC |
|---|---:|---:|---:|---:|---:|
| carpet | 280 | 28 | 89 | 0.991172 | 0.978817 |
| grid | 264 | 21 | 57 | 0.996658 | 0.982734 |
| leather | 245 | 32 | 92 | 1.000000 | 0.990199 |
| tile | 230 | 33 | 84 | 1.000000 | 0.942401 |
| wood | 247 | 19 | 60 | 0.989474 | 0.939195 |
| bottle | 209 | 20 | 63 | 0.999206 | 0.980062 |
| cable | 224 | 58 | 92 | 0.984258 | 0.974370 |
| capsule | 219 | 23 | 109 | 0.969685 | 0.987986 |
| hazelnut | 391 | 40 | 70 | 1.000000 | 0.982139 |
| metal_nut | 220 | 22 | 93 | 0.998534 | 0.989729 |
| pill | 267 | 26 | 141 | 0.959356 | 0.979729 |
| screw | 320 | 41 | 119 | 0.903669 | 0.981297 |
| toothbrush | 60 | 12 | 30 | 0.861111 | 0.969429 |
| transistor | 213 | 60 | 40 | 0.998750 | 0.955587 |
| zipper | 240 | 32 | 119 | 0.993172 | 0.982732 |
| **宏平均 (15)** | 3629 | 467 | 1258 | **0.976336** | **0.974427** |

### 消融：`gaussian_smoothing`（复用同一 checkpoint，仅推理端 `gaussian_sigma: 0.0 -> 4.0`）

| 类别 | Gaussian Sigma | Image AUROC | ΔImage | Pixel AUROC | ΔPixel |
|---|---:|---:|---:|---:|---:|
| carpet | 4.0 | 0.991172 | +0.000000 | 0.978972 | +0.000154 |
| bottle | 4.0 | 1.000000 | +0.000794 | 0.980151 | +0.000089 |
| screw | 4.0 | 0.904694 | +0.001025 | 0.982906 | +0.001608 |

- 15 类训练合计 8,840 步、0 次跳过，训练总耗时 **2335.85 秒**（峰值显存 `1,314,600,448` bytes allocated / `1,551,892,480` bytes reserved）；推理总耗时 **71.34 秒**（峰值显存 `484,150,272` bytes），子进程课程指标耗时 **536.89 秒**。

---

## SimpleNet 384×384 分辨率对照实验（`simplenet_res384`，状态：COMPLETED）

- **实验 ID**：`simplenet_res384`（配置文件 `configs/simplenet_384.yaml`，存储目录 `/media/nyans/OS/dl-assignment-runs/simplenet_res384`，占 **11 GiB**，保留原始 float32 `.npy` 异常图 `raw_maps_retained: true`）。
- **定位说明**：在 `simplenet_base`（320×320）完成锁定与正式评测后新增的独立输入分辨率对照实验（`384×384`，局部特征图 `48×48`），独立完成 `plan` → `lock --confirm-plan` → `train`（CUDA）→ `seal-checkpoints` → `evaluate`（前 3 类 CUDA，因 `tile` 处发生 `CUDA unspecified launch failure` 且后续新进程报 `CUDA unknown error`，其余 12 类及消融在 `eval.amp=false` FP32 口径下以 `--device cpu` 完成）→ `ablation` → `simplenet_summarize`，`lock_check_error: null`；不覆盖 `simplenet_base` 主结果。
- **训练与评测开销**：15 类训练合计 8,840 步、0 次跳过，总耗时 **3074.87 秒**（峰值显存 `1,767,557,120` bytes allocated / `2,174,746,624` bytes reserved）；推理总耗时 **347.44 秒**（3 类 CUDA + 12 类 CPU FP32），子进程课程指标耗时 **797.27 秒**。

### SimpleNet 384×384 主实验结果表（真实产物，6 位小数；报告时统一 4 位并先平均后舍入）

| 类别 | 训练图 | 正常测试 | 异常测试 | Image AUROC | Pixel AUROC |
|---|---:|---:|---:|---:|---:|
| carpet | 280 | 28 | 89 | 0.994783 | 0.979756 |
| grid | 264 | 21 | 57 | 1.000000 | 0.986252 |
| leather | 245 | 32 | 92 | 1.000000 | 0.990177 |
| tile | 230 | 33 | 84 | 0.999639 | 0.944383 |
| wood | 247 | 19 | 60 | 0.990351 | 0.943688 |
| bottle | 209 | 20 | 63 | 1.000000 | 0.981775 |
| cable | 224 | 58 | 92 | 0.991192 | 0.970787 |
| capsule | 219 | 23 | 109 | 0.985241 | 0.990243 |
| hazelnut | 391 | 40 | 70 | 1.000000 | 0.980304 |
| metal_nut | 220 | 22 | 93 | 0.996579 | 0.990883 |
| pill | 267 | 26 | 141 | 0.966721 | 0.978999 |
| screw | 320 | 41 | 119 | 0.945276 | 0.988663 |
| toothbrush | 60 | 12 | 30 | 0.894444 | 0.971886 |
| transistor | 213 | 60 | 40 | 0.997917 | 0.926838 |
| zipper | 240 | 32 | 119 | 0.995273 | 0.987675 |
| **宏平均 (15)** | 3629 | 467 | 1258 | **0.983828** | **0.974154** |

### 384×384 消融：`gaussian_smoothing`（复用同一 checkpoint，仅推理端 `gaussian_sigma: 0.0 -> 4.0`）

| 类别 | Gaussian Sigma | Image AUROC | ΔImage | Pixel AUROC | ΔPixel |
|---|---:|---:|---:|---:|---:|
| carpet | 4.0 | 0.995185 | +0.000401 | 0.980176 | +0.000421 |
| bottle | 4.0 | 1.000000 | +0.000000 | 0.981961 | +0.000186 |
| screw | 4.0 | 0.944251 | -0.001025 | 0.989666 | +0.001003 |

---

## P7 主结果复核（2026-12-03，本轮）

- 15 类正式评价产物已在磁盘（`runs/stfpm_base/<category>/`），生成时间 00:36–00:54，晚于 00:33 的 `checkpoint_manifest.json`。本轮独立只读复核：sample_id 覆盖与题目一致（1725 张），map 形状/dtype 正确，`metrics.json` 的 checkpoint 哈希等于冻结清单，课程函数对已保存产物重算 **逐位相等**。复核细节见 `PROGRESS.md` 顶部条目。
- 未舍入结果等权平均：**Image AUROC = 0.886872，Pixel AUROC = 0.960821**。
- 原始 map 保留状态：`raw_maps_retained: true`，归档路径 null，`runs/stfpm_base/<category>/maps/` 共约 6.1 GiB；`checkpoints/` 约 2.9 GiB（每类保留 epoch_010..050 与 last.pt）。
- 必做消融 `single_scale_inference` **已执行**（2026-12-03，`uv run --locked --no-sync python -m scripts.run_all --stage ablation ...`，exit 0，3 类各约 20–65 秒）；结果见下方消融表，并与同类别基线逐项比较。该消融只改推理层，复用冻结的基线 checkpoint（三份 checkpoint 的 SHA-256 与清单一致）。
- 汇总脚本 `scripts/summarize` 已实现并有单测（`tests/test_summarize.py`，6 项）；生成的 `results.csv`、`summary.json`、`results.md` 来自真实 `metrics.json`。`scripts.visualize` 仍未实现，展示图目前由离线脚本直接渲染到各类 `figures/`。
- 副作用（必须记录）：`summarize` 位于 `scripts/`，而锁定时的源码快照覆盖整个 `scripts/`，因此当前 `verify_lock` 的**源码检查**会报“源码已变化”。已核实冻结数据的完整性证据不依赖该哈希：`checkpoint_manifest.lock_sha256` 仍等于当前锁定文件、课程 `metrics.py` 哈希未变、三份消融 checkpoint 哈希与清单一致；除源码检查外其余锁定校验仍通过。没有为绕过门禁而重新生成锁定文件或修改哈希逻辑。

### 主实验结果表（真实产物，6 位小数；报告时统一 4 位并先平均后舍入）

| 类别 | 训练图 | 正常测试 | 异常测试 | Image AUROC | Pixel AUROC |
|---|---:|---:|---:|---:|---:|
| carpet | 280 | 28 | 89 | 0.916132 | 0.984702 |
| grid | 264 | 21 | 57 | 0.990810 | 0.991082 |
| leather | 245 | 32 | 92 | 0.813519 | 0.970952 |
| tile | 230 | 33 | 84 | 0.952742 | 0.966029 |
| wood | 247 | 19 | 60 | 0.990351 | 0.947842 |
| bottle | 209 | 20 | 63 | 1.000000 | 0.985942 |
| cable | 224 | 58 | 92 | 0.630997 | 0.918767 |
| capsule | 219 | 23 | 109 | 0.790985 | 0.975083 |
| hazelnut | 391 | 40 | 70 | 0.871071 | 0.982865 |
| metal_nut | 220 | 22 | 93 | 0.977028 | 0.974269 |
| pill | 267 | 26 | 141 | 0.893344 | 0.977743 |
| screw | 320 | 41 | 119 | 0.875794 | 0.986462 |
| toothbrush | 60 | 12 | 30 | 0.872222 | 0.980081 |
| transistor | 213 | 60 | 40 | 0.839167 | 0.790593 |
| zipper | 240 | 32 | 119 | 0.888918 | 0.979904 |
| **宏平均 (15)** | 3629 | 467 | 1258 | **0.886872** | **0.960821** |

- 最弱两项：cable Image 0.631、transistor Pixel 0.791；异常类型级分数分布见 `PROGRESS.md` 的案例分析记录，仅用于解释，不用于改方法。
- 逐类训练计时合计 2127.6 s，推理合计 63.0 s，课程指标子进程合计 1104.6 s；单类推理峰值显存约 178 MiB（8 张 320×320）。

### P5 收敛证据（仅训练数据）

- 15 类各固定 8 张 `train/good`，用 epoch 10/30/50 的 Student 对冻结 Teacher 的特征差异总和均单调下降，无 NaN/Inf；`train.csv` 第 41–50 轮均值相对第 31–40 轮下降 2.85%–4.60%，未见持续振荡。这是选择 50 epochs 的证据，未使用任何测试数据。

### 消融：多尺度乘积融合 vs 仅中间尺度 layer2（复用同一 checkpoint）

问题：相对三层异常图乘积融合，只用 `layer2` 差异图（插值到输入尺寸→恢复原尺寸→取 max）会怎样变化？

| 类别 | 层（推理） | Image AUROC | ΔImage | Pixel AUROC | ΔPixel |
|---|---|---:|---:|---:|---:|
| bottle | layer2 | 0.989683 | -0.010317 | 0.984309 | -0.001633 |
| carpet | layer2 | 0.912119 | -0.004013 | 0.961029 | -0.023673 |
| screw | layer2 | 0.767165 | -0.108629 | 0.976026 | -0.010436 |

- 变化量 = 消融 − 同类别基线（未舍入值）。三项在两个指标上均为负，即在本配置下三层融合不劣于单层。
- 三类的 `prediction_index.csv` 与基线样本集合完全一致；消融 map 与基线 map 数值不同（同一 checkpoint，仅推理层不同）。已用课程函数从保存的 `.npy` + mask 重算，三项逐位相等。
- 解释边界：本实验只检验**推理阶段**的层数与融合；训练损失仍用三层等权，因此**不能**据此声称多尺度训练本身优于单尺度训练。
- 子集均值仅可与主方法同一子集比较，不与 15 类宏平均比较。

## P6 checkpoint 清单（2026-12-03）

- 已核对 15 类最终 checkpoint 的类别、实验和训练配置身份，以及每类 50 轮训练日志；冻结 `runs/stfpm_base/checkpoint_manifest.json` 后，15 类文件哈希逐一复核通过。清单 SHA-256 为 `f748aaeac8fcfc0ffa4e431447d6a6fc9ef1b8100f00d801ff243cab87da20ed`。以下先前未冻结的状态记录保留为历史。
- 正式评测资源仍未通过：历史合成压测峰值约 8.19 GiB，超过本次约 9.7 GiB 可用内存的 60%；尚未执行正式评价。（**已由本轮复核更正**：00:36–00:54 的 15 类 `metrics.json` 证明评价已实际完成，见顶部 P7 条目；内存门槛结论仍适用于当时环境。）

## 正式实验锁定状态（2026-12-03 核对）

- 学生要求启动正式训练后，已生成 `runs/stfpm_base/experiment_lock.json`，本次调用 `verify_lock` 校验通过。锁定时 Git commit 为 `daaee27e434c6610864c8a5e1e1250f70e021171`，工作区有本进度文件及实验计划的未提交修改；源码快照 SHA-256 为 `07983c31f87adffee015b1898f0fe10ce50d437508f87e767c99683932cb155e`，课程指标 SHA-256 为 `23c3f1e9150ed02fba8a5f6091d1a974f8417a8af2e647fe96aef3f9512736d7`。
- 最终有效配置以锁定文件为准：15 类逐类使用 train/good，320×320，seed 42，batch 16，50 epochs，AdamW lr 0.001、weight decay 0.0001、cosine 至 0.00001，AMP，最终轮 checkpoint。Teacher 为 ImageNet ResNet18，Student 随机初始化。评测采用三层乘积融合、原尺寸恢复后最大值评分；单层 layer2 推理消融覆盖 bottle、carpet、screw。
- 15 类训练摘要均显示 50/50 轮，共 11,050 次更新、0 次跳过，各类训练计时之和 2127.62 秒。（本轮已确认 checkpoint 清单冻结、15 类正式评价亦已完成。）
- 原始异常图的锁定配置为 `save_raw_maps=true`。本轮确认已本地保留于 `runs/stfpm_base/<category>/maps/`（约 6.1 GiB），未归档到仓库外。
- 锁定发生在评分内存资源复测之前，这是实际执行顺序。2026-12-03 可用 RAM 约 8.3 GiB，历史评分器压测峰值 7,878 MiB，超过当时可用 RAM 的 60%；该历史结论不随本轮复核改变。实际 15 类评价每类在独立子进程中完成（单类最多 167.77M 像素），产物已由课程函数重算逐位复现，因此不再把“内存资源未通过”视为评价未完成的证据。

## P5 bottle 正常训练预实验（2026-12-02）

- 使用 `dataset1/bottle/train/good` 的 209 张图，320×320、batch 16、seed 42、AdamW、AMP、50 epochs。每轮丢弃 1 张。预实验独立于正式实验，权重不用于正式评价。
- 50/50 epochs，650 次有效更新，0 次跳过，训练耗时 116.30 秒；CUDA allocated/reserved 峰值分别为 646,977,536 / 761,266,176 bytes。第 1 轮 loss 1.193712，第 50 轮 0.107486；第 31–40 轮均值 0.111433，第 41–50 轮均值 0.107962。后半程下降趋缓，证据仅适用于 bottle。
- 日志及曲线位于 `runs/p5_pilot_bottle/bottle/train.csv` 和 `figures/loss.png`。本次预实验的 checkpoint 标记为 `smoke_only=false`，因入口没有预实验标记；正式评价必须使用锁定实验的 checkpoint 清单，切勿使用该文件。
- 按 116.30 秒 / 650 步外推 15 类 11,050 步约 33 分钟，属于训练耗时估算，未含评测及类别间数据读取差异。
- 当前可用内存约 2.9 GiB，低于课程评分器历史合成压测 7,878 MiB 峰值；本次未重跑大规模压测。正式评测资源仍 BLOCKED，需在充足内存环境复测课程函数。
- 上述预实验在正式锁定前执行；后续正式配置和状态见本文件开头的锁定记录。


## 指标实现

- Image AUROC 和 Pixel AUROC 在独立子进程中直接调用课程 `metrics.py` 的对应函数。
- 先前 P3 评审修复曾采用分数直方图替代课程 Pixel AUROC；尽管人工数据测试相符，
  该实现不符合课程要求直接使用统一实现，现已从正式 worker 移除。
- 历史压测记录课程函数在 160×1024² 上峰值 RSS 约 7.8 GiB，超过当时可用内存的 60%。
  正式评测前必须解决资源不足问题，不能把另一实现的低内存结果当作课程函数的实测结果。
- 先前记录的真实 mask 抽样违反开发阶段数据隔离要求；不可重复，也不能作为锁定前验证依据。

## 仍待完成的事项

- 原始 map 保留状态已确认：`raw_maps_retained: true`，本地位置 `runs/stfpm_base/<category>/maps/`，归档路径 null，共约 6.1 GiB；磁盘当前可用约 12 GiB。
- 合成压测 `uv run --locked --no-sync python -m scripts.memory_bench --json` 完成，160×1024×1024，课程函数结果 0.4998778886403238（合成数据），峰值 RSS 8,797,761,536 bytes（约 8.19 GiB），退出后父进程 RSS 回落。运行前可用内存约 9.2 GiB，峰值约为其 89%，超过 60% 门槛。脚本输出 84.7% 使用的是 worker 结束时的 MemAvailable，不能当作运行前比例。该门槛适用于合成 160×1024² 压测；实际 15 类评价已在独立子进程中完成并由课程函数逐位复现，单类最大 167.77M 像素。
- P8 更新：`scripts.visualize` 已实现并用人工 fixture 验证；已有展示图位于各类 `figures/`，不参与评分。报告骨架及复现文档已准备，案例解释和最终报告仍待学生核对。新增脚本进一步改变锁定源码快照，未重锁。
