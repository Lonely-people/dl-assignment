# 实验计划与锁定记录

## P7 主结果复核（2026-12-03，本轮）

- 15 类正式评价产物已在磁盘（`runs/stfpm_base/<category>/`），生成时间 00:36–00:54，晚于 00:33 的 `checkpoint_manifest.json`。本轮独立只读复核：sample_id 覆盖与题目一致（1725 张），map 形状/dtype 正确，`metrics.json` 的 checkpoint 哈希等于冻结清单，课程函数对已保存产物重算 **逐位相等**。复核细节见 `PROGRESS.md` 顶部条目。
- 未舍入结果等权平均：**Image AUROC = 0.886872，Pixel AUROC = 0.960821**。
- 原始 map 保留状态：`raw_maps_retained: true`，归档路径 null，`runs/stfpm_base/<category>/maps/` 共约 6.1 GiB；`checkpoints/` 约 2.9 GiB（每类保留 epoch_010..050 与 last.pt）。
- 仍未执行：必做消融 `single_scale_inference`（bottle/carpet/screw、仅 layer2、复用基线 checkpoint）；尚无 `runs/stfpm_base/ablations/`。`scripts.summarize`/`scripts.visualize` 未实现。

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
- 未完成：必做消融 `single_scale_inference`（bottle/carpet/screw，仅 layer2 推理，复用基线 checkpoint）；`scripts.summarize` 与 `scripts.visualize`；`results.csv`/`summary.json`/`results.md` 汇总产物。展示用热图已从真实预测离线渲染到各类 `figures/`，不参与评分。
