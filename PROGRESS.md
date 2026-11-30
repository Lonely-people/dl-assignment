# PROGRESS.md — STFPM 工业异常检测课程项目

> 本文件记录每个阶段的**实际**执行情况：命令、真实输出、产物、检查结果、阻塞与下一步。
> 未实际运行的内容一律标记 `NOT_RUN`；被阻塞的标记 `BLOCKED`。

## P0 — 阅读材料、仓库审计、环境检查

- 状态：DONE（P1 的实现依赖下方“待学生审批”的依赖方案，尚未开始）
- 修改文件：`PROGRESS.md`（新增）
- 执行命令：
  ```bash
  ls -la; git log --oneline -5; git status --short; git branch -a
  git ls-files
  cat README.md .gitignore metrics.py check_metrics.py example_metrics.py
  # 阅读 AD_assignment.pdf（第 1–4 页）与 AGENTS.md
  uv --version
  python3 --version
  nvidia-smi
  df -h .; free -h; lscpu | grep -E "Model name|^CPU\(s\)"
  uv python list
  # 课程自检：系统 Python 3.10 无 numpy，改用临时环境，不改动系统/项目环境
  uv run --no-project --with numpy --with scikit-learn python check_metrics.py
  uv run --no-project --with numpy --with scikit-learn python example_metrics.py
  # 数据规模核对（仅 train/good 与元数据）
  find dataset1/*/train/good -maxdepth 1 -type f -name '*.png' | wc -l
  file dataset1/bottle/train/good/000.png ...（尺寸/通道元数据）
  # 依赖候选版本核对（只查询索引，未安装）
  curl -s https://download.pytorch.org/whl/cu128/torch/ ...
  ```
- 实际输出与产物：
  - 仓库：`main` 分支，工作区干净，2 个提交（`350b2dc` 初始化、`bfc9576` 规范收紧），无 remote。
    已跟踪文件只有 `.gitignore`、`AGENTS.md`、`README.md`、`check_metrics.py`、`example_metrics.py`、`metrics.py`；
    `dataset1/`、`AD_assignment.pdf`、`课程项目参考格式.docx` 均未跟踪（`.gitignore` 已覆盖）。
    **尚无任何 `stfpm/`、`scripts/`、`tests/`、`configs/`、`pyproject.toml`、`uv.lock`。**
  - 课程自检（临时环境，非项目环境）：
    - `check_metrics.py`：Ran 8 tests，**OK**。
    - `example_metrics.py`：Image AUROC = 1.0000，Pixel AUROC = 0.8000，与期望一致。
  - 环境实测：

    | 项目 | 实测值 |
    |---|---|
    | 操作系统 | Ubuntu 22.04.5 LTS |
    | CPU | Intel Core i9-14900HX，32 逻辑核 |
    | 内存 | 15 GiB 总计；空闲约 1.2 GiB，available 约 4.2 GiB，Swap 15 GiB |
    | GPU | NVIDIA GeForce RTX 4060 Laptop GPU，8188 MiB |
    | 驱动 / CUDA 版本 | 595.99.02 / 13.2 |
    | 磁盘 | `/home` 76G，已用 38G，可用 35G |
    | uv | 0.13.9 |
    | Python | 系统 3.10.12（无 numpy/torch/PIL）；uv 已本地安装 3.12.16、3.11.18 |

  - 数据：`dataset1/` 共 5.0 GB，15 类齐全，`train/good` 合计 **3629** 张，与课程手册逐类数量完全一致
    （bottle 209、cable 224、capsule 219、carpet 280、grid 264、hazelnut 391、leather 245、metal_nut 220、
    pill 267、screw 320、tile 230、toothbrush 60、transistor 213、wood 247、zipper 240）。
    每个类别 `train/` 下只有 `good/`，无其他训练子目录。bottle 为 900×900 RGB；grid/screw 为 1024×1024 灰度
    （单通道，需 `convert("RGB")`）。**未读取任何 `test/` 图像或 `ground_truth/` mask**（只用 `find` 计了数量）。
- 检查结果：
  - P0 完成标准中的“评分器自检通过”“保存真实环境信息”“识别数据路径”均满足。
  - 课程 `metrics.py` 内容与 AGENTS.md §7 一致，**未修改**（后续会用 SHA-256 记录）。
  - 风险 1：available 内存仅约 4.2 GiB，而 §4.4 要求 `160×1024×1024` 像素压测（float32 + bool 约 0.5 GB，
    加上 sklearn 排序临时量）。P3 压测时以实测峰值记录，超 60% available 即按规程启用按缺陷类型分块。
  - 风险 2：15 类原尺寸 float32 异常图约 6.0 GiB，磁盘仅剩 35 GiB（还需容纳 torch 等约 3–5 GiB 与运行缓存），
    按 §7.3 默认只保留当前类别并在汇总后归档。
- 配置变更及理由：无（`configs/stfpm.yaml` 尚未创建）。
- 依赖变更：**无，等待学生审批**，方案见下节。
- Git 提交：见 `git log --grep "Record P0 environment audit"`（P0 记录自身所在提交，哈希在下一阶段记录中引用）
- 阻塞/风险：
  - P1 起需要 torch/torchvision 等依赖；AGENTS.md §0.2 要求先审批。**当前阻塞在依赖审批。**
- 下一项：学生审批依赖方案 → 用 `uv` 建 `pyproject.toml`、Python 3.12 环境、`.python-version`、
  更新 `.gitignore`，然后进入 P1 数据模块与配置。

### P0 待审批依赖方案（请学生逐项确认）

| 项 | 提议 | 理由 |
|---|---|---|
| Python | 3.12.16（uv 已本地安装，`uv` 自带，无需下载） | torch 2.9.1 支持 ≥3.10；3.12 与 torch/torchvision 预编译轮子成熟 |
| torch | `2.9.1+cu128`（PyTorch cu128 索引，轮子 0.84 GiB） | 与 RTX 4060（sm_89）兼容；配套 nvidia-cu12 运行时随 wheel 安装，不依赖系统 CUDA；与 driver 595 向下兼容 |
| torchvision | `0.24.1+cu128`（约 0.01 GiB） | 官方配套版本，元数据精确 pin `torch==2.9.1`，避免错配 |
| numpy / Pillow | numpy 2.x，Pillow 11.x（由 uv 解析并锁定） | 数据处理与图像读取（§2.2 要求 Pillow ≥ 9.1 的 `Resampling` 枚举） |
| scikit-learn | 1.9.x | 课程 `metrics.py` 依赖，锁文件固定版本 |
| PyYAML | 6.x | 解析 `configs/stfpm.yaml` |
| matplotlib | 3.x | 仅可视化 |
| tqdm | 4.x | 训练进度 |
| pytest（dev 依赖） | 8.x | 单元测试 |

- 安装来源：`https://download.pytorch.org/whl/cu128`（写入 `pyproject.toml` 的 `[tool.uv.index]`/`[tool.uv.sources]`），
  PyPI 用于其余包。
- 预期体积：torch + CUDA 运行时约 3.5–4.5 GiB 磁盘（解压后），首次 `uv sync` 需要网络下载。
- 不升级驱动、不装系统级 CUDA；版本以 `uv.lock` 锁定。
- 如学生希望改用更新的 torch（如 2.14/2.15 系列需 cu126/cu129/cu130 索引与 Python ≥3.11），
  请在审批时说明，我再按对应官方配套版本调整。
