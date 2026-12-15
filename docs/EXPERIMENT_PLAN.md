# 实验计划与锁定记录

## 双分支空间一致性与峰值-区域联合评分实验（`feat/simplenet-consistent-scoring` 分支，状态：COMPLETED）

- **实验 ID**：`simplenet_consistent_scoring_reuse`（零重训复用配置 [configs/simplenet_consistent_scoring_reuse.yaml](../configs/simplenet_consistent_scoring_reuse.yaml)，复用已封存 `runs/simplenet_memory` 15 类 checkpoint，存储目录 `/home/nyans/Desktop/dl-assignment/runs/simplenet_consistent_scoring_reuse`，占 **2.9 MiB**，`raw_maps_retained: false`；另保留独立完整配置 [configs/simplenet_consistent_scoring.yaml](../configs/simplenet_consistent_scoring.yaml)）。
- **锁定与执行状态**：经学生明确指令复用 `simplenet_memory` checkpoint 后依次完成 `plan` → `lock --confirm-plan` → `evaluate`（15 类 CUDA）→ `ablation`（6 项 × 3 类 CUDA）→ `simplenet_summarize`，`lock_check_error: null`；锁定后未改动任何 `.py` 源码、配置文件或 `metrics.py`。
- **基准与哈希**：与 `simplenet_memory` / `simplenet_base` 共享同一训练配置哈希 `training_config_sha256: 6a0bfdb9cfa3d57a025a77e4c55194030f512ee00c456640e852c11d1c2a9127`。
- **方法定义（仅修改推理期双分支聚合与图像级评分，训练期不变）**：
  - 复用 `train/good` 排除同源检索的分位数校准，得到两个校准后异常图 $S(p)$ 与 $M(p)$（`40×40` 特征网格）。
  - 平均响应图 $F(p) = \frac{S(p)+M(p)}{2}$ 与空间一致性响应图 $C(p) = \min(S(p), M(p))$。
  - 局部峰值分数 $s_{\text{peak}} = \max_p C(p)$，区域异常分数 $s_{\text{region}} = \frac{1}{K}\sum_{p\in\text{TopK}(F)} F(p)$（`320×320` 对应 `40×40` 网格最高 1%，即 $K=16$）。
  - 联合图像异常分数 $s_{\text{image}} = 0.5\,s_{\text{peak}} + 0.5\,s_{\text{region}}$（预先固定的等权系数）；像素级定位图维持 $\operatorname{Restore}(F)$。
- **评测实测资源统计（15 类，1,725 张测试图，CUDA）**：记忆库构建与校准 **310.36 秒**、测试推理 **90.43 秒**、子进程课程指标 **1,050.31 秒**；评测峰值显存 `max_memory_allocated` **744,107,008 bytes（约 709.6 MiB）**，`max_memory_reserved` **899,678,208 bytes（约 858.0 MiB）**。

### 双分支空间一致性与联合评分主实验结果表（真实产物，6 位小数；对比 `simplenet_memory`）

| 类别 | 训练图 | 正常测试 | 异常测试 | Image AUROC | ΔImage vs Memory | Pixel AUROC | ΔPixel vs Memory |
|---|---:|---:|---:|---:|---:|---:|---:|
| carpet | 280 | 28 | 89 | 0.994382 | +0.003210 | 0.984599 | +0.000000 |
| grid | 264 | 21 | 57 | 0.996658 | +0.000000 | 0.987767 | +0.000000 |
| leather | 245 | 32 | 92 | 1.000000 | +0.000000 | 0.992467 | +0.000000 |
| tile | 230 | 33 | 84 | 1.000000 | +0.000000 | 0.955786 | +0.000000 |
| wood | 247 | 19 | 60 | 0.992105 | +0.002632 | 0.948566 | +0.000000 |
| bottle | 209 | 20 | 63 | 1.000000 | +0.000794 | 0.985947 | +0.000000 |
| cable | 224 | 58 | 92 | 0.993253 | +0.008996 | 0.983562 | +0.000000 |
| capsule | 219 | 23 | 109 | 0.975668 | +0.005983 | 0.989895 | +0.000000 |
| hazelnut | 391 | 40 | 70 | 1.000000 | +0.000000 | 0.986841 | +0.000000 |
| metal_nut | 220 | 22 | 93 | 1.000000 | +0.001466 | 0.991376 | +0.000000 |
| pill | 267 | 26 | 141 | 0.976268 | +0.016912 | 0.986066 | +0.000000 |
| screw | 320 | 41 | 119 | 0.926829 | +0.023160 | 0.983205 | +0.000000 |
| toothbrush | 60 | 12 | 30 | 0.891667 | +0.030556 | 0.988000 | +0.000000 |
| transistor | 213 | 60 | 40 | 0.999167 | +0.000417 | 0.962013 | +0.000000 |
| zipper | 240 | 32 | 119 | 0.987132 | -0.006040 | 0.984976 | +0.000000 |
| **宏平均 (15)** | 3629 | 467 | 1258 | **0.982209** | **+0.005872** | **0.980738** | **+0.000000** |

### 消融实验结果（复用同一锁定 checkpoint，预选 3 类 `carpet`、`bottle`、`screw`，相对同类别主方法变化量）

| 消融 ID | 变更变量 | carpet (Img / Pix) | bottle (Img / Pix) | screw (Img / Pix) | 3 类均值 (Img / Pix) | ΔImage / ΔPixel |
|---|---|---|---|---|---|---|
| 主方法（参考） | — | 0.9944 / 0.9846 | 1.0000 / 0.9859 | 0.9268 / 0.9832 | 0.9737 / 0.9846 | +0.0000 / +0.0000 |
| `simplenet_memory_baseline` | `image_score_mode=simplenet_max` | 0.9912 / 0.9846 | 0.9992 / 0.9859 | 0.9037 / 0.9832 | 0.9647 / 0.9846 | -0.0091 / +0.0000 |
| `consistency_peak_only` | `peak_weight=1.0` | 0.9936 / 0.9846 | 1.0000 / 0.9859 | 0.9090 / 0.9832 | 0.9675 / 0.9846 | -0.0062 / +0.0000 |
| `region_topk_only` | `peak_weight=0.0` | 0.9944 / 0.9846 | 1.0000 / 0.9859 | 0.9225 / 0.9832 | 0.9723 / 0.9846 | -0.0014 / +0.0000 |
| `uncalibrated_consistent` | `calibration=none` | 0.9920 / 0.9797 | 1.0000 / 0.9810 | 0.9213 / 0.9822 | 0.9711 / 0.9810 | -0.0026 / -0.0036 |
| `consistency_pixel_map` | `pixel_fusion=consistency` | 0.9944 / 0.9905 | 1.0000 / 0.9876 | 0.9268 / 0.9663 | 0.9737 / 0.9815 | +0.0000 / -0.0031 |
| `fused_max_only` | `image_score_mode=fused_max` | 0.9952 / 0.9846 | 1.0000 / 0.9859 | 0.9276 / 0.9832 | 0.9743 / 0.9846 | +0.0005 / +0.0000 |

---

## Memory-Augmented SimpleNet 与检测定位解耦实验（`feat/simplenet-memory` 分支，状态：COMPLETED）

- **实验 ID**：`simplenet_memory`（配置文件 [configs/simplenet_memory.yaml](../configs/simplenet_memory.yaml)，存储目录 `runs/simplenet_memory`，总占 **3.4 GiB**，`raw_maps_retained: false`）。另保留可选复用配置 [configs/simplenet_memory_reuse.yaml](../configs/simplenet_memory_reuse.yaml)。
- **锁定与执行状态**：经学生确认后依次完成 `lock --confirm-plan` → `train`（15 类 CUDA）→ `seal-checkpoints` → `evaluate`（前 4 类随 `run_all` 完成、服务端重启后由 `simplenet_evaluate` 续跑完成其余 11 类，均在同一锁定清单下完成）→ `ablation`（6 项 × 3 类）→ `simplenet_summarize`；`lock_check_error: null`，锁定后未改动任何 `.py` 源码、配置文件或 `metrics.py`。
- **核心设计（`training_config_sha256: 6a0bfdb9cfa3d57a025a77e4c55194030f512ee00c456640e852c11d1c2a9127` 与 `simplenet_base` 一致）**：
  - **共享特征提取**：冻结 `wide_resnet50_2`（`IMAGENET1K_V1`）提取 `layer2 + layer3` 并经 `PatchAggregator`（`3×3` 邻域均值池化与双线性对齐）得到局部特征 $F_p \in \mathbb{R}^{1536}$。
  - **双分支异常评分**：SimpleNet 分支 $A_S(p) = -D(G(F_p))$；记忆库分支仅从当前类别 `train/good` 构建 L2 归一化记忆库 $\mathcal{M}$（`memory_size=4096`，候选池上限 `40960` 经 `proj_dim=128` 贪心 k-center coreset 采样），计算 $A_M(p) = \min_{m \in \mathcal{M}} \|\hat{F}_p - \hat{m}\|_2^2$。
  - **同源排除分位数校准**：仅在 `train/good` 上计算各自分支的 $(Q_{50}, Q_{99})$，并在记忆库检索时强制排除来自同一训练图像的特征（`exclude_same_source: true`），再做 $\widetilde{A} = (A - Q_{50}) / (Q_{99} - Q_{50} + 10^{-6})$。
  - **检测与定位解耦**：图像级检测分数保留 SimpleNet 独立输出 $s_{image} = \max(\operatorname{Restore}(A_S))$；像素级定位图融合双分支校准分数 $A_{pixel} = \operatorname{Restore}(0.5\widetilde{A}_S + 0.5\widetilde{A}_M)$。
- **训练与评测实测资源统计（15 类，CUDA）**：
  - 训练：`n_train=3,629`，总步数 **8,840**，AMP 跳过步数 **0**，可训练参数 **3,936,256**，各类训练计时之和 **2,756.38 秒**（wall-clock 47m3s）；峰值显存 `max_memory_allocated` **1,270,109,184 bytes（约 1.18 GiB）**，`max_memory_reserved` **1,551,892,480 bytes（约 1.45 GiB）**。
  - 评测（1,725 张测试图）：记忆库构建与校准合计 **317.57 秒**、测试推理 **96.05 秒**、子进程课程指标 **702.45 秒**；评测峰值显存 `max_memory_allocated` **744,107,008 bytes（约 709.6 MiB）**，`max_memory_reserved` **899,678,208 bytes（约 858.0 MiB）**。

### Memory-Augmented SimpleNet 主实验结果表（真实产物，6 位小数；对比 `simplenet_base`）

| 类别 | 训练图 | 正常测试 | 异常测试 | Image AUROC | Pixel AUROC | ΔPixel vs Base |
|---|---:|---:|---:|---:|---:|---:|
| carpet | 280 | 28 | 89 | 0.991172 | 0.984599 | +0.005782 |
| grid | 264 | 21 | 57 | 0.996658 | 0.987767 | +0.005033 |
| leather | 245 | 32 | 92 | 1.000000 | 0.992467 | +0.002268 |
| tile | 230 | 33 | 84 | 1.000000 | 0.955786 | +0.013385 |
| wood | 247 | 19 | 60 | 0.989474 | 0.948566 | +0.009371 |
| bottle | 209 | 20 | 63 | 0.999206 | 0.985947 | +0.005885 |
| cable | 224 | 58 | 92 | 0.984258 | 0.983562 | +0.009192 |
| capsule | 219 | 23 | 109 | 0.969685 | 0.989895 | +0.001909 |
| hazelnut | 391 | 40 | 70 | 1.000000 | 0.986841 | +0.004702 |
| metal_nut | 220 | 22 | 93 | 0.998534 | 0.991376 | +0.001647 |
| pill | 267 | 26 | 141 | 0.959356 | 0.986066 | +0.006337 |
| screw | 320 | 41 | 119 | 0.903669 | 0.983205 | +0.001908 |
| toothbrush | 60 | 12 | 30 | 0.861111 | 0.988000 | +0.018571 |
| transistor | 213 | 60 | 40 | 0.998750 | 0.962013 | +0.006426 |
| zipper | 240 | 32 | 119 | 0.993172 | 0.984976 | +0.002244 |
| **宏平均 (15)** | 3629 | 467 | 1258 | **0.976336** | **0.980738** | **+0.006311** |

- 15 类全类别的 Pixel AUROC 均高于 `simplenet_base`（宏平均 `0.9744 → 0.9807`，**+0.63 pp**），同时解耦评分使 Image AUROC 严格保持 `0.976336`（`0.9763`）。

### 消融实验结果（复用同一锁定 checkpoint，预选 3 类 `carpet`、`bottle`、`screw`，相对同类别主方法变化量）

| 消融 ID | 变更变量 | carpet (Img / Pix) | bottle (Img / Pix) | screw (Img / Pix) | 3 类均值 (Img / Pix) | ΔImage / ΔPixel |
|---|---|---|---|---|---|---|
| 主方法（参考） | — | 0.9912 / 0.9846 | 0.9992 / 0.9859 | 0.9037 / 0.9832 | 0.9647 / 0.9846 | +0.0000 / +0.0000 |
| `simplenet_only` | `alpha=1.0, cal=none` | 0.9912 / 0.9788 | 0.9992 / 0.9801 | 0.9037 / 0.9813 | 0.9647 / 0.9801 | +0.0000 / -0.0045 |
| `memory_only` | `alpha=0.0, decouple=false` | 0.9815 / 0.9904 | 1.0000 / 0.9884 | 0.8416 / 0.9460 | 0.9410 / 0.9749 | -0.0236 / -0.0097 |
| `coupled_fusion` | `decouple=false` | 0.9952 / 0.9846 | 1.0000 / 0.9859 | 0.9276 / 0.9832 | 0.9743 / 0.9846 | +0.0096 / +0.0000 |
| `uncalibrated_fusion` | `calibration=none` | 0.9912 / 0.9797 | 0.9992 / 0.9810 | 0.9037 / 0.9822 | 0.9647 / 0.9810 | +0.0000 / -0.0036 |
| `memory_size_1024` | `memory_size=1024` | 0.9912 / 0.9844 | 0.9992 / 0.9857 | 0.9037 / 0.9817 | 0.9647 / 0.9839 | +0.0000 / -0.0006 |
| `random_sampling` | `sampling=random` | 0.9912 / 0.9840 | 0.9992 / 0.9850 | 0.9037 / 0.9831 | 0.9647 / 0.9841 | +0.0000 / -0.0005 |

- 如实结论：
  1. **双分支互补性**：混合方案（3 类 Pixel 均值 `0.9846`）显著高于 `simplenet_only`（`0.9801`，`-0.0045`）与 `memory_only`（`0.9749`，`-0.0097`）；`memory_only` 在 `carpet`/`bottle` 定位突出，但在存在旋转与细小结构变化的 `screw` 上明显回落（Image `-0.0621`、Pixel `-0.0372`），而双分支融合在 `screw` 上仍高于纯 SimpleNet。
  2. **分位数校准必要性**：取消校准（`uncalibrated_fusion`）后，由于 15 类中 `scale_s`（`0.4587–0.7032`）比 `scale_m`（`0.0348–0.1129`）大 **6–17 倍**，融合图被 SimpleNet 分支主导，3 类 Pixel 均值下降 `-0.0036`。
  3. **记忆库容量与采样**：`memory_size=1024`（`-0.0006`）与 `random_sampling`（`-0.0005`）均略低于 `4096 + coreset` 主方案。
  4. **解耦 vs 耦合的客观发现**：`coupled_fusion` 在像素级指标上与主方法完全一致（`0.9846`），而在 `carpet`/`bottle`/`screw` 子集上意外使 Image AUROC 高出 `+0.0096`（`screw` 从 `0.9037` 升至 `0.9276`）；按实验锁定规则不据此修改已锁定主方法，该结果表明分位数校准后的融合图本身也具备改善部分类别图像检测的能力，而解耦方案在保证 Image AUROC 零回退风险（对比 `memory_only` 的 `-0.0236`）与定位增益之间取得了稳健折中。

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
