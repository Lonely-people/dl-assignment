# 来源与使用范围

- 课程材料：仓库原始 `README.md`、`metrics.py`、`check_metrics.py`、`example_metrics.py`，以及本地未跟踪的 `AD_assignment.pdf`。课程统一指标由 `metrics.py` 提供；人工示例不代表模型成绩。
- Wang 等，Student-Teacher Feature Pyramid Matching for Anomaly Detection，BMVC 2021：[论文](https://arxiv.org/abs/2103.04257)。本项目采用其特征匹配和乘积融合思想；训练参数与验证策略有课程适配，不称为精确复现。
- MVTec AD：[数据集官方页面](https://www.mvtec.com/company/research/datasets/mvtec-ad)。数据由本地提供，不包含在仓库。
- torchvision ResNet18：[官方模型文档](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)。Teacher 指定 `IMAGENET1K_V1`，Student 随机初始化；实际 checkpoint 未记录 Teacher 权重文件哈希。
- `课程项目参考格式.docx` 仅为排版模板，不作为技术来源。

本工程实现与 AI 辅助范围、历史异常和需要学生核对的事项分别见 `AI_USAGE.md` 和 `PROGRESS.md`。以上来源条目应在最终提交前由学生按课程格式核对。
