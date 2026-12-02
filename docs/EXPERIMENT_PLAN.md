# 实验计划与锁定记录

## P6 checkpoint 清单（2026-12-03）

- 已核对 15 类最终 checkpoint 的类别、实验和训练配置身份，以及每类 50 轮训练日志；冻结 `runs/stfpm_base/checkpoint_manifest.json` 后，15 类文件哈希逐一复核通过。清单 SHA-256 为 `f748aaeac8fcfc0ffa4e431447d6a6fc9ef1b8100f00d801ff243cab87da20ed`。以下先前未冻结的状态记录保留为历史。
- 正式评测资源仍未通过：历史合成压测峰值约 8.19 GiB，超过本次约 9.7 GiB 可用内存的 60%；尚未执行正式评价。

## 正式实验锁定状态（2026-12-03 核对）

- 学生要求启动正式训练后，已生成 `runs/stfpm_base/experiment_lock.json`，本次调用 `verify_lock` 校验通过。锁定时 Git commit 为 `daaee27e434c6610864c8a5e1e1250f70e021171`，工作区有本进度文件及实验计划的未提交修改；源码快照 SHA-256 为 `07983c31f87adffee015b1898f0fe10ce50d437508f87e767c99683932cb155e`，课程指标 SHA-256 为 `23c3f1e9150ed02fba8a5f6091d1a974f8417a8af2e647fe96aef3f9512736d7`。
- 最终有效配置以锁定文件为准：15 类逐类使用 train/good，320×320，seed 42，batch 16，50 epochs，AdamW lr 0.001、weight decay 0.0001、cosine 至 0.00001，AMP，最终轮 checkpoint。Teacher 为 ImageNet ResNet18，Student 随机初始化。评测采用三层乘积融合、原尺寸恢复后最大值评分；单层 layer2 推理消融覆盖 bottle、carpet、screw。
- 15 类训练摘要均显示 50/50 轮，共 11,050 次更新、0 次跳过，各类训练计时之和 2127.62 秒。checkpoint 清单冻结和正式评价尚未执行。
- 原始异常图的锁定配置为 `save_raw_maps=true`。长期保留或归档位置尚未确定；不把未决定的归档策略当成已确认。
- 锁定发生在评分内存资源复测之前，这是实际执行顺序。2026-12-03 可用 RAM 约 8.3 GiB，历史评分器压测峰值 7,878 MiB，仍超过可用 RAM 的 60%。不得据此宣称评分资源验证通过；正式评测前须在充足内存条件下复测课程原函数。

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

- 学生选择本地保留全部原尺寸 float32 `.npy`，位置为 `runs/stfpm_base/<category>/maps/` 和相应消融结果目录；计划记录 `raw_maps_retained: true`，归档路径为 null。实际产生并核验后才在结果汇总中报告已保留。预估主实验约 6.0 GiB、消融约 1.33 GiB，压测时磁盘可用约 18 GiB。
- 合成压测 `uv run --locked --no-sync python -m scripts.memory_bench --json` 完成，160×1024×1024，课程函数结果 0.4998778886403238（合成数据），峰值 RSS 8,797,761,536 bytes（约 8.19 GiB），退出后父进程 RSS 回落。运行前可用内存约 9.2 GiB，峰值约为其 89%，超过 60% 门槛。脚本输出 84.7% 使用的是 worker 结束时的 MemAvailable，不能当作运行前比例。正式评分内存条件尚未通过，须寻找足够内存并复测，不改变课程评分函数。
