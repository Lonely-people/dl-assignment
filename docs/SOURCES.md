# 来源与使用范围

- 课程材料：仓库原始 `README.md`、`metrics.py`、`check_metrics.py`、`example_metrics.py`，以及本地未跟踪的 `AD_assignment.pdf`。课程统一指标由 `metrics.py` 提供；人工示例不代表模型成绩。
- Wang 等，Student-Teacher Feature Pyramid Matching for Anomaly Detection，BMVC 2021：[论文](https://arxiv.org/abs/2103.04257)。本项目 `stfpm/` 采用其特征匹配和乘积融合思想；训练参数与验证策略有课程适配，不称为精确复现。
- Liu 等，SimpleNet: A Simple Network for Image Anomaly Detection and Localization，CVPR 2023：[论文](https://arxiv.org/abs/2303.15140)。本分支 `simplenet/` 独立实现了其核心思想（冻结预训练骨干 + 局部邻域聚合 + 可训练 Adapter + 特征空间高斯噪声合成 + MLP Discriminator + 截断 L1 损失），未复制官方仓库代码或任何 MVTec AD 专用权重。
- Chen 等，A Unified Anomaly Synthesis Strategy with Gradient Ascent for Industrial Anomaly Detection，ECCV 2024（GLASS）：[arXiv:2407.09359](https://arxiv.org/abs/2407.09359)。`feat/simplenet-glass` 分支的 `simplenet/model.py`（`_gas_synthesize`）与 `simplenet/las.py` 参考其 §3.2 式 (1)(2)、§3.3 式 (3)(4) 的思路**独立实现**：
  - GAS 保留“高斯噪声 → 归一化梯度上升 → 截断投影”三步；判别器沿用 SimpleNet 的“正常度”输出，故梯度方向取负号（等价于论文对异常损失的上升）。
  - LAS 未使用论文的 DTD 外部纹理数据集（课程禁止未经批准引入外部数据），改用同批正常训练图纹理；mask 用带限噪声替代 Perlin 噪声。
  - 上述裁剪点已在 `simplenet/las.py` 模块注释与本文件写明，**不称为 GLASS 的精确复现**，仅借鉴其合成策略；未复制其官方仓库代码或 MVTec AD 专用权重。
- MVTec AD：[数据集官方页面](https://www.mvtec.com/company/research/datasets/mvtec-ad)。数据由本地提供，不包含在仓库。
- torchvision 预训练骨干：
  - ResNet18（`ResNet18_Weights.IMAGENET1K_V1`，[官方模型文档](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)）：用于 STFPM 冻结 Teacher。
  - WideResNet50-2（`Wide_ResNet50_2_Weights.IMAGENET1K_V1`，[官方模型文档](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.wide_resnet50_2.html)）：用于 SimpleNet 冻结特征提取骨干，加载时显式校验权重哈希（`check_hash=True, weights_only=True`）。
- `课程项目参考格式.docx` 仅为排版模板，不作为技术来源。

本工程实现与 AI 辅助范围、历史异常和需要学生核对的事项分别见 `AI_USAGE.md` 和 `PROGRESS.md`。以上来源条目应在最终提交前由学生按课程格式核对。
