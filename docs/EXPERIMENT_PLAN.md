# 实验计划与锁定记录

## SimpleNet GLASS 协同合成实验（`simplenet_glass`，`feat/simplenet-glass` 分支，状态：COMPLETED）

- **实验 ID**：`simplenet_glass`（配置文件 `configs/simplenet_glass.yaml`）。
- **存储与原始图策略（2026-12-09 学生指示执行训练/评测/消融后登记）**：`--runs-dir /var/tmp/dl-assignment-runs`（与仓库同在 `/` 分区，可用约 36 GiB），产物目录 `/var/tmp/dl-assignment-runs/simplenet_glass`。`save_raw_maps=true`，15 类主实验与 3 类消融的 float32 `.npy` 原图**保留在原处**（预计约 7.4 GiB），不移动、不归档；`summary.json` 记录 `raw_maps_retained: true`、`raw_maps_archive: null`。`/var/tmp` 属易失目录，需要长期保存时应由学生迁移到外接盘。
- **研究问题**：在已锁定的 `simplenet_base` 上，把训练期伪异常来源从“各向同性高斯噪声”替换为 GLASS（Chen et al., ECCV 2024）的两路协同合成，能否改善对微弱缺陷的判别；判别器、损失与推理路径保持不变。
- **改动范围（训练端，代码层 + 配置层）**：
  - **GAS（特征空间，GLASS §3.2）**：先加 `noise_std=0.015` 的各向同性高斯噪声，再沿“判别器 logit **下降**”方向（等价于 GLASS 式 1 对异常损失的梯度上升）做 `gas_steps=3` 步归一化梯度步进，最后把扰动范数截断到 `[0.5, 1.0] * r_ref`（`r_ref = noise_std * sqrt(adapter_dim)`）的环形壳层，使合成异常贴近正常流形外缘。合成阶段判别器临时 `eval()`，不更新 BN 统计。
  - **LAS（图像空间，GLASS §3.3）**：Perlin 型带限噪声生成 mask（面积 `[0.02, 0.15]`，按 256-bin Otsu 前景约束），从**同批另一张正常训练图**取纹理（不引入 DTD 外部数据），按 `beta ~ N(0.5, 0.1)` 截断到 `[0.1, 0.9]` 叠加；只对 mask 内 patch 计截断 L1 损失（`las_loss`）。
  - 判别器、Adapter、优化器、40 epochs、batch 16、loss 阈值与推理规则与 `simplenet_base` 完全相同；`frozen backbone` 不变。
- **对照关系**：`training_config_sha256` 因新增 `model.synthesis` 段而不同于基线（该段只在新配置出现），基线 `simplenet_base` 的哈希 `6a0bfdb9…` 逐位不变。单类损失与 AUROC 与 `simplenet_base` 同类别逐项比较。
- **消融**：`gaussian_smoothing`（`gaussian_sigma: 0.0 → 4.0`），类别 bottle / carpet / screw，复用本实验 checkpoint。
- **防泄漏**：训练只用各类 `train/good`；pilot 的损失收敛检查与表示坍缩检查都在训练图与随机人工张量上完成，不读任何 `test/` 图像或 `ground_truth/`。正式锁定与 15 类训练需学生在审阅本计划后确认再执行。
- **Pilot 证据（已完成，真实运行）**：`bottle/train/good`，40 epochs，CUDA；损失 `1.9523 → 0.4662`（epoch 20）后趋于平台，`fake_loss 0.76 → 0.014`、`las_loss 0.52 → 0.11`，无 NaN；与失败的历史 `simplenet_manifold`（损失停滞在 ≈1.0、宏 Image AUROC 0.5066）形成对照。详见 `PROGRESS.md`。

### `simplenet_glass` 正式运行结果（2026-12-09，真实产物，未舍入；报告统一 4 位、先平均后舍入）

- **流程**：`plan` → `lock --confirm-plan`（`training_config_sha256 = 1453350b…0c49`）→ `train`（CUDA，中途被会话中断后 `--resume` 续跑，已完成类别跳过；`hazelnut` 从 epoch 25 恢复）→ `seal-checkpoints`（15 类 `last.pt` 冻结）→ `evaluate`（CUDA）→ `ablation` → `simplenet_summarize`。`lock_check_error: null`。
- **训练统计**：15 类 × 40 epochs，`n_train=3629`，总步数 8,840、优化器更新 8,827、AMP 跳过 13、总耗时 3,370.05 s；峰值显存（`train_summary.json` 中各类最大值）allocated 2,252,904,448 B（约 2.10 GiB）、reserved 2,757,754,880 B（约 2.57 GiB）。训练损失在各类均收敛至平台（bottle 0.4099、carpet 0.0865、wood 0.2042、zipper 0.2217 等），无 NaN。
- **负结果**：宏平均 Image AUROC **0.841655**（0.8417）、Pixel AUROC **0.735529**（0.7355）。对比 `simplenet_base`（0.976336 / 0.974427）：Image **−0.134681**、Pixel **−0.238898**，15 类中除 grid、zipper 等少数类别外普遍下降，`pill` 像素级仅 0.2910、`wood` 两项均约 0.6。
- **可能原因（待验证，不据此改方法）**：GLASS 合成的伪异常更强、更贴近流形外缘，判别器把“正常度”边界压得过窄（训练 `true_loss` 明显高于基线同轮值），对微弱缺陷的响应被削弱；这是基于训练曲线与逐类结果的推测，未做因果实验确认。

| 类别 | 正常测试 | 异常测试 | Image AUROC | Pixel AUROC |
|---|---:|---:|---:|---:|
| carpet | 28 | 89 | 0.694222 | 0.816574 |
| grid | 21 | 57 | 0.978279 | 0.982062 |
| leather | 32 | 92 | 0.831522 | 0.627920 |
| tile | 33 | 84 | 0.948413 | 0.728390 |
| wood | 19 | 60 | 0.628070 | 0.600632 |
| bottle | 20 | 63 | 0.979365 | 0.782251 |
| cable | 58 | 92 | 0.756372 | 0.678221 |
| capsule | 23 | 109 | 0.951336 | 0.896905 |
| hazelnut | 40 | 70 | 0.796071 | 0.814723 |
| metal_nut | 22 | 93 | 0.928152 | 0.815479 |
| pill | 26 | 141 | 0.785052 | 0.291001 |
| screw | 41 | 119 | 0.787866 | 0.796751 |
| toothbrush | 12 | 30 | 0.800000 | 0.603727 |
| transistor | 60 | 40 | 0.785833 | 0.676278 |
| zipper | 32 | 119 | 0.974265 | 0.922024 |
| **宏平均 (15)** | 467 | 1258 | **0.841655** | **0.735529** |

### 消融：`gaussian_smoothing`（复用本实验 checkpoint，仅推理端 `gaussian_sigma: 0.0 → 4.0`）

| 类别 | Gaussian Sigma | Image AUROC | ΔImage | Pixel AUROC | ΔPixel |
|---|---:|---:|---:|---:|---:|
| carpet | 4.0 | 0.699839 | +0.005618 | 0.823253 | +0.006679 |
| bottle | 4.0 | 0.961905 | −0.017460 | 0.786125 | +0.003874 |
| screw | 4.0 | 0.774749 | −0.013117 | 0.789483 | −0.007269 |

- 平滑对两指标的影响很小且方向不一致，无法补救该变体相对基线的差距。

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
