# AI 使用记录

本项目使用 AI 编程助手协助阅读材料、设计和实现 PyTorch 工程、编写测试、执行实验命令、核对产物及整理文档。具体阶段、命令、实际输出和已知偏差见 `PROGRESS.md` 及 Git 历史。

- 2026-12-03：协助完成 STFPM 工程实现、15 类训练/消融/汇总、可视化入口、人工 fixture 测试及交付文档整理。
- 2026-12-07（`feat/simplenet` 分支）：协助在独立分支设计与实现 SimpleNet（`simplenet/`、`configs/simplenet.yaml`、`scripts/simplenet_*.py`、对应单元测试与文档更新），复用现有数据隔离与课程子进程指标框架。
- 2026-12-16（`feat/simplenet-consistent-scoring` 分支）：协助以 `simplenet_memory` 为基准实现双分支空间一致性评分（$F(p)$、$C(p)=\min(S, M)$）与峰值-Top-K 区域联合评分（$s_{\text{peak}}$、$s_{\text{region}}$、$s_{\text{image}}$），编写配置、单元测试与文档记录。

实验数据和指标来自本地实际运行产物；AI 整理不构成学生已独立验证的证明。学生应亲自检查代码、实验方案、结果、数据隔离历史及报告内容，并按课程要求披露实际使用情况。本文件不填写姓名、学号或代替学生署名。
