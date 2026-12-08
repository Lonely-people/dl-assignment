# AI 使用记录

本项目使用 AI 编程助手协助阅读材料、设计和实现 PyTorch 工程、编写测试、执行实验命令、核对产物及整理文档。具体阶段、命令、实际输出和已知偏差见 `PROGRESS.md` 及 Git 历史。

- 2026-12-03：协助完成 STFPM 工程实现、15 类训练/消融/汇总、可视化入口、人工 fixture 测试及交付文档整理。
- 2026-12-07（`feat/simplenet` 分支）：协助在独立分支设计与实现 SimpleNet（`simplenet/`、`configs/simplenet.yaml`、`scripts/simplenet_*.py`、对应单元测试与文档更新），复用现有数据隔离与课程子进程指标框架。
- 2026-12-09（`feat/simplenet-glass` 分支）：协助阅读 GLASS 论文（arXiv:2407.09359），在 SimpleNet 基线上设计并实现 GAS 特征空间梯度合成与 LAS 图像空间局部合成（`simplenet/model.py`、`simplenet/las.py`、`configs/simplenet_glass.yaml`、单元测试与文档）。实现选择（梯度符号、截断壳层、用同批纹理替代 DTD）由 AI 提出并附实测证据，需学生核对是否符合课程要求。

实验数据和指标来自本地实际运行产物；AI 整理不构成学生已独立验证的证明。学生应亲自检查代码、实验方案、结果、数据隔离历史及报告内容，并按课程要求披露实际使用情况。本文件不填写姓名、学号或代替学生署名。
