# STFPM 课程项目运行说明

本项目逐类别以正常训练图训练 Student，用 ImageNet 预训练且冻结的 Teacher 进行特征匹配。课程原始说明和评分代码分别见 `README.md`、`metrics.py`。实验协议、实际结果和历史偏差见 `docs/EXPERIMENT_PLAN.md`、`PROGRESS.md`；报告草稿见 `docs/REPORT_OUTLINE.md`。

依赖以 `pyproject.toml` 和 `uv.lock` 为准，使用项目内环境；重建环境须按项目依赖审批规则进行：

```bash
uv sync --locked
uv run --locked --no-sync python -m pytest -q
uv run --locked --no-sync python check_metrics.py
uv run --locked --no-sync python example_metrics.py
uv run --locked --no-sync python -m scripts.summarize --experiment-id stfpm_base
```

汇总读取已有的正式结果并写入汇总文件。原始数据、检查点及结果位于未跟踪目录，代码仓库本身不足以重建已有产物。已有实验的锁定源码门禁因锁定后增加汇总和可视化脚本而失败；不要重锁或绕过门禁冒充原始验证。完整训练、正式评测及再次运行须先检查协议与授权，具体入口使用 `uv run --locked --no-sync python -m scripts.run_all --help`。

可视化指定已有预测，使用所选样本共享色标，不重新推理或修改评分文件。输出目录应单独指定；图名已存在时拒绝覆盖。例如：

```bash
uv run --locked --no-sync python -m scripts.visualize --experiment-id stfpm_base --data-root dataset1 --category bottle --sample-id bottle/test/good/002.png --sample-id bottle/test/broken_large/003.png --output-dir runs/visualization_example
```

若原始 map 已归档，工具会提示缺失；请先恢复文件。案例和色标仅用于展示，不可用于调整已锁定方法。正式报告、数据隔离历史和可复现性限制须由学生检查。
