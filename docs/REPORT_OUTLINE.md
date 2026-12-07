# 报告骨架（供学生核对和改写）

## 任务与数据

对 MVTec AD 15 类分别用正常训练图训练模型，输出图像级异常分数与原图尺寸异常图。Image AUROC 基于类别内图像分数；Pixel AUROC 汇集该类别全部像素后使用课程指标计算。宏平均对 15 类未舍入结果等权平均。

## 方法与实验设置

### 主方法 A：STFPM（`main` 分支）

冻结 ImageNet 预训练 ResNet18 Teacher，随机初始化 Student；对 layer1、layer2、layer3 的通道归一化特征做匹配。推理时对各层差异图插值后相乘，再恢复原图尺寸并取最大值作为图像分数。输入 320×320；AdamW、batch 16、50 epochs、seed 42、AMP、cosine 调度，固定最终轮 checkpoint。每类训练 2,782,784 个 Student 参数，drop_last 丢弃数量逐类见 `train_summary.json`。这与论文的训练设置不同。

### 对比/扩展方法 B：SimpleNet（`feat/simplenet` 分支，已完成 15 类实测）

冻结 ImageNet 预训练 `wide_resnet50_2` 提取 `layer2`、`layer3` 特征并做 `3×3` 局部邻域平均聚合（1536 维），仅训练 `FeatureAdapter`（2,359,296 参数）与 2 层 MLP `Discriminator`（1,576,960 参数，合计 3,936,256 参数），通过固定标准差 $\sigma=0.015$ 的特征空间高斯噪声合成伪异常特征并采用截断 L1 损失（40 epochs，batch 16，seed 42，AMP）。15 类总训练耗时 2335.85 秒，峰值显存约 1.22 GiB allocated / 1.45 GiB reserved。在纯连续双线性上采样基线（`gaussian_sigma=0.0`）下，15 类宏平均 Image AUROC **0.9763**（较 STFPM 提升 +0.0894）、Pixel AUROC **0.9744**（较 STFPM 提升 +0.0136）；`gaussian_smoothing`（`sigma=4.0`）在 `bottle / carpet / screw` 上小幅提升两项指标（分别至 1.0000/0.9802、0.9912/0.9790、0.9047/0.9829）。

环境记录为 Ubuntu 22.04.5、Python 3.12.16、torch 2.9.1+cu128、RTX 4060 Laptop GPU（8186822656 bytes 显存）。15 类实际训练计时总和 2127.62 秒；逐类显存、时间和损失见 `runs/stfpm_base/<category>/`。训练损失后期下降及固定正常图检查见 `PROGRESS.md`，不是测试集验证。

## 结果与消融

完整逐类结果见 `docs/EXPERIMENT_PLAN.md` 和 `runs/stfpm_base/results.md`。15 类宏平均 Image AUROC **0.8869**、Pixel AUROC **0.9608**。最低图像级结果为 cable 0.6310，最低像素级结果为 transistor 0.7906。单层 layer2 推理复用基线 checkpoint：bottle、carpet、screw 的两个指标均低于三层基线，逐类数值与差值见结果表；该实验仅检验推理层选择，不能证明多尺度训练的单独贡献。

## 案例、局限与复现

已有 bottle、carpet、screw 案例图及逐类 loss 曲线位于各自 `figures/`；学生应结合图像与原始分数核对成功和困难案例，区分观察与推测。案例分析不能用于修改实验。原始图保留在本地 `runs/stfpm_base/<category>/maps/`，未归档；复现入口见 `PROJECT_README.md`。

必须披露：锁定前曾抽样检查六类真实 mask，另曾枚举测试结构及 mask 文件类型，违反开发阶段数据隔离；没有证据证明其进入训练或影响配置，但不能排除人为影响。锁定后新增汇总和可视化脚本使源码快照检查失败，未重新锁定；锁定提交的快照和 checkpoint 清单的历史核对见 `PROGRESS.md`。Teacher 权重哈希、训练时数据内容清单未记录，独立追溯有限。评分合成内存压测超过预设 60% 门槛；实际评测已完成并复算，但不能声称该门槛当时通过。

## 参考资料与 AI 使用

参见 `docs/SOURCES.md` 和 `docs/AI_USAGE.md`。最终 Word 文档应按课程模板排版，由学生检查事实、解释方法和补充个人信息；模板示例正文不得保留。课程 presentation 不超过五分钟。
