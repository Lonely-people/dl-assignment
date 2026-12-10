# 实验计划与锁定记录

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

---

## SimpleNet Residual TTA Stability Scoring（`feat/simplenet-tta` 分支，状态：IMPLEMENTED / FORMAL_RUN_NOT_RUN）

- **实验 ID**：`simplenet_tta`（配置文件 `configs/simplenet_tta.yaml`）。分支从 `feat/simplenet` 的 `d810053` 创建。
- **定位**：纯推理变体，**不训练任何模型**。`simplenet_run_all --stage evaluate` 直接复用已锁定的 `simplenet_base`（`configs/simplenet.yaml`，训练配置哈希 `6a0bfdb9…`）15 个 checkpoint；`train` 与 `seal-checkpoints` 阶段对本配置直接拒绝，避免产生未经训练的"主结果"。
- **配置一致性**：`simplenet_tta` 的 `experiment.seed`/`data`/`model`/`train` 与 `simplenet_base` 完全相同，因此 `training_config_sha256 == 6a0bfdb9cfa3d57a025a77e4c55194030f512ee00c456640e852c11d1c2a9127`；TTA 只写入 `eval.tta`，只影响 `eval` 与消融哈希，不改变训练哈希。
- **评分定义**（$K$ 个视图，第 0 个恒为原图；$S_k$ 为未平滑、未池化的原始 patch 分数图，翻转视图先做空间逆映射）：

  $$\mu(p)=\frac1K\sum_k S_k(p),\quad \sigma(p)=\sqrt{\frac1K\sum_k (S_k(p)-\mu(p))^2},$$
  $$S_{\mathrm{final}}(p)=\alpha S_0(p)+(1-\alpha)(\mu(p)-\lambda\sigma(p)),\quad s_{\mathrm{img}}=\max_p S_{\mathrm{final}}(p).$$

  融合后仍走原有流程：patch 分数 → 双线性上采样到 320×320（`gaussian_sigma=0.0`）→ 双线性恢复原尺寸 → 取最大值。所有视图的亮度增强在 RGB $[0,1]$ 空间完成（先反归一化、夹紧、缩放、再夹紧、重新归一化），不做逐视图 Min-Max。
- **第一版参数（初始值，未经验证）**：`alpha=0.5`、`penalty=0.5`、`brightness_factors=[0.95, 1.05]`、双翻转关闭（共 3 视图）。
- **预先登记的评分消融**（同一批视图，只改 $\alpha/\lambda$，复用同一批基线 checkpoint）：

  | 消融 | 图像级评分 | alpha | penalty |
  |---|---|---:|---:|
  | 基线（`simplenet_base` 同类别结果） | $\max S_0$ | — | — |
  | `tta_mean` | $\max\mu$ | 0.0 | 0.0 |
  | `tta_std` | $\max(\mu-\lambda\sigma)$ | 0.0 | 0.5 |
  | `tta_residual` | $\max S_{\mathrm{final}}$ | 0.5 | 0.5 |

  三类（bottle、carpet、screw）与已登记的推理消融保持一致，基于数据类型选择，非测试成绩。
- **实测开销（本地 RTX 4060 Laptop，batch=8，320×320，`wide_resnet50_2`，FP32，随机权重仅用于计时）**：原版前向 72.7 ms/batch，TTA 3 视图 218.6 ms/batch（约 3.0×）；峰值 `max_memory_allocated` 477.4 MiB、`reserved` 612.0 MiB。该计时不含数据加载与课程指标，且使用随机骨干，仅作量级参考，正式运行需以实际 `metrics.json` 的 `inference_seconds` 为准。
- **验证状态**：
  - 单元测试（`tests/test_simplenet_tta.py`）覆盖：视图构造与 RGB 范围、翻转逆映射、$\alpha=1$ 与 $K=1$ 退化为原图、手算融合值、稳定响应保留 / 孤立峰值受罚、非有限值拒绝。
  - 配置测试覆盖：训练哈希与基线相同、TTA 只进 eval/消融哈希、非法参数拒绝、消融必须声明 `baseline` 且类别一致。
  - CLI 端到端（人工 fixture）覆盖：未锁定拒绝 evaluate、`train`/`seal-checkpoints` 拒绝、锁定校验基线清单、evaluate/ablation 复用基线 checkpoint 且 `metrics.json` 记录 `checkpoint_experiment_id`、复用汇总的子集均值与差值。
  - **正式运行（真实测试集）`DONE`（2026-12-09）**：已执行 `plan → lock --confirm-plan → evaluate → ablation → simplenet_summarize --baseline-id simplenet_base`；基线 checkpoint 经只读挂载校验、哈希与冻结清单一致，`lock_check_error: null`。结果见下方"正式结果"。
- **执行命令（本轮实际运行）**：

  ```bash
  uv run --locked --no-sync python -m scripts.simplenet_run_all --stage plan --config configs/simplenet_tta.yaml --data-root dataset1 --experiment-id simplenet_tta --runs-dir /var/tmp/dl-assignment-runs
  uv run --locked --no-sync python -m scripts.simplenet_run_all --stage lock --config configs/simplenet_tta.yaml --data-root dataset1 --experiment-id simplenet_tta --runs-dir /var/tmp/dl-assignment-runs --confirm-plan
  uv run --locked --no-sync python -u -m scripts.simplenet_run_all --stage evaluate --config configs/simplenet_tta.yaml --data-root dataset1 --experiment-id simplenet_tta --runs-dir /var/tmp/dl-assignment-runs --device cuda
  uv run --locked --no-sync python -u -m scripts.simplenet_run_all --stage ablation --config configs/simplenet_tta.yaml --data-root dataset1 --experiment-id simplenet_tta --runs-dir /var/tmp/dl-assignment-runs --device cuda
  uv run --locked --no-sync python -m scripts.simplenet_summarize --experiment-id simplenet_tta --runs-dir /var/tmp/dl-assignment-runs --baseline-id simplenet_base
  ```

  其中 `<runs-dir>` 必须包含可解析到已锁定 `simplenet_base` 产物的目录。本机基线位于 NTFS 分区（`/media/nyans/OS/dl-assignment-runs/simplenet_base`），先以 `udisksctl mount -b /dev/nvme0n1p3 -o ro` 只读挂载；TTA 产物写入 `/var/tmp/dl-assignment-runs/simplenet_tta`，并用只读符号链接 `simplenet_base` 指向基线目录（不复制、不改写基线）。
- **正式结果（真实产物，6 位小数；课程 `metrics.py`；子集均值仅与基线同子集比较）**：

  | 类别 | 基线 Image | TTA Image | ΔImage | 基线 Pixel | TTA Pixel | ΔPixel |
  |---|---:|---:|---:|---:|---:|---:|
  | bottle | 0.999206 | 0.999206 | +0.000000 | 0.980062 | 0.979974 | -0.000088 |
  | carpet | 0.991172 | 0.991172 | +0.000000 | 0.978817 | 0.978779 | -0.000038 |
  | screw | 0.903669 | 0.904899 | +0.001230 | 0.981297 | 0.981365 | +0.000067 |
  | **子集均值 (3)** | **0.964682** | **0.965092** | **+0.000410** | **0.980059** | **0.980039** | **-0.000020** |

  评分消融（未舍入差值相对基线同类别）：

  | 消融 | alpha | penalty | bottle ΔImg/ΔPix | carpet ΔImg/ΔPix | screw ΔImg/ΔPix |
  |---|---:|---:|---|---|---|
  | `tta_mean` | 0.0 | 0.0 | +0.000000 / -0.001336 | +0.000000 / -0.000016 | +0.001435 / -0.000322 |
  | `tta_std` | 0.0 | 0.5 | +0.000794 / -0.000212 | +0.000000 / -0.000078 | +0.003279 / +0.000118 |
  | `tta_residual` | 0.5 | 0.5 | +0.000000 / -0.000088 | +0.000000 / -0.000038 | +0.001230 / +0.000067 |

  3 类推理合计 TTA 19.32 s vs 基线 14.06 s（约 1.37×，含数据加载；纯前向约 3×）；类别推理峰值显存 503,913,472 bytes（约 480.6 MiB）。保存的 `.npy` + mask 已用课程函数逐位复算，与 `metrics.json` 相等。
- **结论与局限（基于本轮实测）**：本次 3 视图设置对 bottle/carpet 几乎没有影响（图像级排序不变，Pixel 略降），对 screw 有小幅正增益（Image +0.0012）；`tta_std` 是唯一在 screw 上两项指标同时提升的变体。整体变化幅度接近排序噪声，不能据此宣称 TTA 显著优于基线。翻转视图、其他亮度系数与全 15 类扩展均未评估，且不得基于本结果追加改参。
- **防泄漏约束**：$\alpha$、$\lambda$、视图集合与翻转开关在真实测试集推理前已锁定；未根据已观察的测试分数或热图修改这些参数、更换基线 checkpoint 或追加未登记的消融。评价指标为课程 `metrics.image_auroc` 与 `metrics.pixel_auroc`，逐类计算、同类别与基线比较，子集均值不与 15 类宏平均直接比较。

---

## SimpleNet Residual TTA 15 类完整评测（`simplenet_tta15`，状态：COMPLETED，2026-12-10）

- **实验 ID**：`simplenet_tta15`（配置文件 `configs/simplenet_tta15.yaml`，存储目录 `/var/tmp/dl-assignment-runs/simplenet_tta15`，占 **4.3 MiB**，`raw_maps_retained: false`）。
- **定位**：上节 `simplenet_tta` 的 3 类运行只覆盖 bottle、carpet、screw，属于预注册的推理消融子集；本节在同一批已锁定参数（`alpha=0.5`、`penalty=0.5`、亮度 0.95/1.05、双翻转关闭，**未改动**）下把评测扩展到全部 15 类，复用 `simplenet_base` 的 15 个冻结 checkpoint。旧锁定文件不可覆盖，因此使用独立实验 ID；训练配置哈希仍为 `6a0bfdb9…`。
- **存储说明**：15 类原尺寸 float32 异常图约 6.0 GiB，超出当前磁盘余量，故 `eval.save_raw_maps=false`。逐类指标仍由课程 `metrics.py` 在完整原尺寸数组上计算，指标定义不变；无法从磁盘复算 15 类像素指标（已用子进程请求/结果文件核验一致性，必要时可用同一锁定 checkpoint 重新推理生成 map，不改变已记录分数）。
- **执行命令（真实运行）**：

  ```bash
  RUNS=/var/tmp/dl-assignment-runs   # 内含只读符号链接 simplenet_base
  uv run --locked --no-sync python -m scripts.simplenet_run_all --stage plan --config configs/simplenet_tta15.yaml --data-root dataset1 --experiment-id simplenet_tta15 --runs-dir "$RUNS"
  uv run --locked --no-sync python -m scripts.simplenet_run_all --stage lock --config configs/simplenet_tta15.yaml --data-root dataset1 --experiment-id simplenet_tta15 --runs-dir "$RUNS" --confirm-plan
  uv run --locked --no-sync python -u -m scripts.simplenet_run_all --stage evaluate --config configs/simplenet_tta15.yaml --data-root dataset1 --experiment-id simplenet_tta15 --runs-dir "$RUNS" --device cuda
  uv run --locked --no-sync python -u -m scripts.simplenet_run_all --stage ablation --config configs/simplenet_tta15.yaml --data-root dataset1 --experiment-id simplenet_tta15 --runs-dir "$RUNS" --device cuda
  uv run --locked --no-sync python -m scripts.simplenet_summarize --experiment-id simplenet_tta15 --runs-dir "$RUNS" --baseline-id simplenet_base
  ```

- **主结果（真实产物，6 位小数；课程 `metrics.py`；15 类等权宏平均）**：

  | 类别 | 基线 Image | TTA Image | ΔImage | 基线 Pixel | TTA Pixel | ΔPixel |
  |---|---:|---:|---:|---:|---:|---:|
  | carpet | 0.991172 | 0.991172 | +0.000000 | 0.978817 | 0.978779 | -0.000038 |
  | grid | 0.996658 | 0.996658 | +0.000000 | 0.982734 | 0.982745 | +0.000011 |
  | leather | 1.000000 | 1.000000 | +0.000000 | 0.990199 | 0.990205 | +0.000006 |
  | tile | 1.000000 | 1.000000 | +0.000000 | 0.942401 | 0.942271 | -0.000130 |
  | wood | 0.989474 | 0.989474 | +0.000000 | 0.939195 | 0.939093 | -0.000103 |
  | bottle | 0.999206 | 0.999206 | +0.000000 | 0.980062 | 0.979974 | -0.000088 |
  | cable | 0.984258 | 0.984258 | +0.000000 | 0.974370 | 0.974343 | -0.000027 |
  | capsule | 0.969685 | 0.970882 | +0.001197 | 0.987986 | 0.987939 | -0.000047 |
  | hazelnut | 1.000000 | 1.000000 | +0.000000 | 0.982139 | 0.982162 | +0.000024 |
  | metal_nut | 0.998534 | 0.998534 | +0.000000 | 0.989729 | 0.989747 | +0.000018 |
  | pill | 0.959356 | 0.959083 | -0.000273 | 0.979729 | 0.979925 | +0.000195 |
  | screw | 0.903669 | 0.904899 | +0.001230 | 0.981297 | 0.981365 | +0.000067 |
  | toothbrush | 0.861111 | 0.861111 | +0.000000 | 0.969429 | 0.969421 | -0.000009 |
  | transistor | 0.998750 | 0.998750 | +0.000000 | 0.955587 | 0.955812 | +0.000225 |
  | zipper | 0.993172 | 0.993697 | +0.000525 | 0.982732 | 0.982564 | -0.000168 |
  | **宏平均 (15)** | **0.976336** | **0.976515** | +0.000179 | **0.974427** | **0.974423** | -0.000004 |

- **消融均值（每个变体覆盖全部 15 类；差值为未舍入值相减）**：

  | 消融 | alpha | penalty | Image AUROC | ΔImage | Pixel AUROC | ΔPixel |
  |---|---:|---:|---:|---:|---:|---:|
  | `tta_mean` | 0.0 | 0.0 | 0.976048 | -0.000288 | 0.974088 | -0.000339 |
  | `tta_std` | 0.0 | 0.5 | 0.976747 | +0.000411 | 0.974404 | -0.000023 |
  | `tta_residual` | 0.5 | 0.5 | 0.976515 | +0.000179 | 0.974423 | -0.000004 |

- **结论与局限**：15 类宏平均的 Image 提升 +0.000179、Pixel 变化 -0.000004，远小于类别间差异与排序不确定性，不能宣称 TTA 优于基线。逐类仅 capsule（+0.0012）、screw（+0.0012）、zipper（+0.0005）的图像级有可见正变化，pill 为 -0.0003；定位指标均在 ±0.0002 内波动。`tta_std` 的 Image 均值最高（+0.000411），但 Pixel 略降。推理开销 95.28 s vs 基线 71.34 s（约 1.34×）。翻转视图与其他亮度系数未评估；不得基于本轮结果追加改参。

---

## SimpleNet TTA 三种变换 15 类全量评测（`simplenet_tta_all15`，状态：COMPLETED，2026-12-10）

- **实验 ID**：`simplenet_tta_all15`（配置文件 `configs/simplenet_tta_all15.yaml`，存储目录 `/var/tmp/dl-assignment-runs/simplenet_tta_all15`，占 8.0 MiB，`raw_maps_retained: false`）。
- **定位**：`simplenet_tta15` 的扩展实验。唯一改动是把 `horizontal_flip` 与 `vertical_flip` 由 `false` 改为 `true`，`alpha=0.5`、`penalty=0.5`、`brightness_factors=[0.95, 1.05]` 原样沿用；因此主实验从 3 视图变为 5 视图：原图、亮度 ×0.95、亮度 ×1.05、水平翻转、垂直翻转。仍复用 `simplenet_base` 的 15 个冻结 checkpoint，`train`/`seal-checkpoints` 阶段被拒绝。
- **锁定记录**：`experiment_lock.json` 的 `git.commit = 2b1e70d`、`source_sha256 = ebcd6e31…`、`metrics_sha256 = 23c3f1e9…`；训练配置哈希仍为 `6a0bfdb9…`，与基线一致。全部参数与 6 项消融在首次真实测试集推理前写入锁定文件，未根据任何测试结果调整。
- **预先登记的消融（全部 15 类，复用同一批基线 checkpoint）**：

  | 消融 | 视图数 K | 视图集合 | alpha | penalty |
  |---|---:|---|---:|---:|
  | `tta_mean` | 5 | 原图 + 2 亮度 + 双翻转 | 0.0 | 0.0 |
  | `tta_std` | 5 | 同上 | 0.0 | 0.5 |
  | `tta_residual` | 5 | 同上 | 0.5 | 0.5 |
  | `brightness_only` | 3 | 原图 + 2 亮度 | 0.5 | 0.5 |
  | `brightness_hflip` | 4 | 原图 + 2 亮度 + 水平翻转 | 0.5 | 0.5 |
  | `brightness_vflip` | 4 | 原图 + 2 亮度 + 垂直翻转 | 0.5 | 0.5 |

  `brightness_only` 与已锁定的 `simplenet_tta15` 主结果参数完全等价；实测 15 类逐位相同（图像级与像素级 AUROC 全部相等），作为同一推理路径的复现性检查。
- **执行命令（真实运行）**：

  ```bash
  uv run --locked --no-sync python -m scripts.simplenet_run_all --stage plan --config configs/simplenet_tta_all15.yaml --data-root /home/nyans/Desktop/dl-assignment/dataset1 --experiment-id simplenet_tta_all15 --runs-dir /var/tmp/dl-assignment-runs
  uv run --locked --no-sync python -m scripts.simplenet_run_all --stage lock --config configs/simplenet_tta_all15.yaml --data-root /home/nyans/Desktop/dl-assignment/dataset1 --experiment-id simplenet_tta_all15 --runs-dir /var/tmp/dl-assignment-runs --confirm-plan
  uv run --locked --no-sync python -u -m scripts.simplenet_run_all --stage evaluate --config configs/simplenet_tta_all15.yaml --data-root /home/nyans/Desktop/dl-assignment/dataset1 --experiment-id simplenet_tta_all15 --runs-dir /var/tmp/dl-assignment-runs --device cuda
  uv run --locked --no-sync python -u -m scripts.simplenet_run_all --stage ablation --config configs/simplenet_tta_all15.yaml --data-root /home/nyans/Desktop/dl-assignment/dataset1 --experiment-id simplenet_tta_all15 --runs-dir /var/tmp/dl-assignment-runs --device cuda
  uv run --locked --no-sync python -m scripts.simplenet_summarize --experiment-id simplenet_tta_all15 --runs-dir /var/tmp/dl-assignment-runs --baseline-id simplenet_base
  ```

  首次 evaluate 曾以相对路径 `dataset1` 运行，因工作目录为 worktree 而全部判定"数据根目录不存在"（exit 0 但无任何类别产物），改用绝对路径后重跑；没有任何测试图在该失败轮次被读取。
- **主结果（真实产物，6 位小数；课程 `metrics.py`；15 类等权宏平均）**：

  | 类别 | 基线 Image | 3 视图 Image | 5 视图 Image | ΔImage(5−base) | 基线 Pixel | 3 视图 Pixel | 5 视图 Pixel | ΔPixel(5−base) |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|
  | carpet | 0.991172 | 0.991172 | 0.992376 | +0.001204 | 0.978817 | 0.978779 | 0.979681 | +0.000864 |
  | grid | 0.996658 | 0.996658 | 0.999165 | +0.002506 | 0.982734 | 0.982745 | 0.983487 | +0.000752 |
  | leather | 1.000000 | 1.000000 | 1.000000 | +0.000000 | 0.990199 | 0.990205 | 0.990167 | -0.000032 |
  | tile | 1.000000 | 1.000000 | 1.000000 | +0.000000 | 0.942401 | 0.942271 | 0.943905 | +0.001504 |
  | wood | 0.989474 | 0.989474 | 0.992982 | +0.003509 | 0.939195 | 0.939093 | 0.941463 | +0.002268 |
  | bottle | 0.999206 | 0.999206 | 0.998413 | -0.000794 | 0.980062 | 0.979974 | 0.980704 | +0.000642 |
  | cable | 0.984258 | 0.984258 | 0.986882 | +0.002624 | 0.974370 | 0.974343 | 0.974874 | +0.000504 |
  | capsule | 0.969685 | 0.970882 | 0.973275 | +0.003590 | 0.987986 | 0.987939 | 0.988200 | +0.000214 |
  | hazelnut | 1.000000 | 1.000000 | 1.000000 | +0.000000 | 0.982139 | 0.982162 | 0.982714 | +0.000575 |
  | metal_nut | 0.998534 | 0.998534 | 0.999022 | +0.000489 | 0.989729 | 0.989747 | 0.990547 | +0.000817 |
  | pill | 0.959356 | 0.959083 | 0.961811 | +0.002455 | 0.979729 | 0.979925 | 0.981392 | +0.001663 |
  | screw | 0.903669 | 0.904899 | 0.914737 | +0.011068 | 0.981297 | 0.981365 | 0.985696 | +0.004399 |
  | toothbrush | 0.861111 | 0.861111 | 0.852778 | -0.008333 | 0.969429 | 0.969421 | 0.971079 | +0.001650 |
  | transistor | 0.998750 | 0.998750 | 0.998750 | +0.000000 | 0.955587 | 0.955812 | 0.957824 | +0.002237 |
  | zipper | 0.993172 | 0.993697 | 0.996586 | +0.003414 | 0.982732 | 0.982564 | 0.983785 | +0.001053 |
  | **宏平均 (15)** | **0.976336** | **0.976515** | **0.977785** | **+0.001449** | **0.974427** | **0.974423** | **0.975701** | **+0.001274** |

- **消融均值（每项覆盖全部 15 类，类别等权；差值为未舍入逐类差值再平均）**：

  | 消融 | K | alpha | penalty | Image AUROC | ΔImage | Pixel AUROC | ΔPixel |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | `tta_mean` | 5 | 0.0 | 0.0 | 0.970643 | -0.005693 | 0.974879 | +0.000452 |
  | `tta_std` | 5 | 0.0 | 0.5 | 0.977087 | +0.000750 | 0.976304 | +0.001877 |
  | `tta_residual` | 5 | 0.5 | 0.5 | 0.977785 | +0.001449 | 0.975701 | +0.001274 |
  | `brightness_only` | 3 | 0.5 | 0.5 | 0.976515 | +0.000179 | 0.974423 | -0.000004 |
  | `brightness_hflip` | 4 | 0.5 | 0.5 | 0.977025 | +0.000689 | 0.975095 | +0.000668 |
  | `brightness_vflip` | 4 | 0.5 | 0.5 | 0.976793 | +0.000457 | 0.975068 | +0.000641 |

  逐类方向统计（5 视图主结果 vs 基线）：Image 9 类上升、2 类下降、4 类不变（已饱和到 1.0）；Pixel 14 类上升、1 类下降。
- **结果解读**：
  - 两种翻转变换是本次增益的主体：3 视图（仅亮度）Image +0.000179 → 加入翻转后 +0.001449，Pixel 由 -0.000004 转为 +0.001274。单开水平翻转（+0.000689）略优于单开垂直翻转（+0.000457），两者合并（+0.001449）超过各自单独增益，说明两类视图提供了互补的排序信息。
  - 增益高度集中在 screw（Image +0.0111）、toothbrush（-0.0083 为唯一显著负类）和 pill/zipper/wood/capsule（+0.0025～+0.0036）。screw、toothbrush 都是小目标/细长结构，基线图像分数本身方差大，翻转视图对单张图打分的平滑作用最明显，方向也最不稳定。
  - `tta_mean`（纯 5 视图均值）Image 大幅下降（-0.0057），逐类看 pill -0.0387、toothbrush -0.0333、screw -0.0105；但 Pixel 反而小幅上升。原因是在 5 视图下均值会把某些类别中仅原图视角突出的异常响应稀释掉，而像素级排序受单点峰值影响较小。
  - `tta_std`（5 视图均值减去 0.5 倍标准差）取得最高 Pixel（0.976304，+0.001877）与次高 Image（0.977087）；`tta_residual`（α=0.5 保留原图证据）取得最高 Image（0.977785）。两者之差说明：保留原图分量有利于图像级排序，而强调跨视图一致性更有利于定位。
- **实测开销**：15 类主推理合计 **167.3 s**（3 视图 95.3 s，基线 71.3 s；分别约 1.76× 与 2.35×）；子进程课程指标 371.8 s。6 项消融共 90 次类别推理，推理 678.0 s、指标子进程 2294.6 s。逐类推理峰值 `max_memory_allocated` **523,727,872 bytes（约 499.5 MiB）**，`reserved` 687,865,856 bytes（约 656.0 MiB）。
- **一致性核验**：15 类主结果与 90 次消融的 `metrics.json` 均与各自 `subprocess/result.json` 逐位相等；图像计数合计 467 正常 + 1258 异常 = 1725 张；`lock_check_error: null`；`raw_maps_retained: false`（15 类原尺寸 map 约 6 GiB，未落盘；指标在完整原尺寸数组上由课程函数计算）。
- **结论与局限**：这是本项目目前 TTA 系列中最大的一次提升（Image +0.0014、Pixel +0.0013），但绝对幅度仍小，且集中在少数类别；toothbrush 的图像级下降说明多视图一致性评分并非对所有类别有利。本实验只检验推理端视图扩充，不能证明"训练时加入翻转增强"也有同样效果。翻转、亮度系数与其他融合权重均已在推理前锁定，不得依据本结果继续调参；如需评估更多视图或权重，须另建实验 ID 并预先登记。
- **过程记录**：消融运行期间基线分区曾被卸载，导致一次 `ablation_exit=2`（锁定校验无法读取 `simplenet_base`）；重新以只读方式挂载后从已完成类别继续，最终 `ablation_exit=0`，两次运行均未改写基线产物。
