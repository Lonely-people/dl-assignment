# VisA 独立实验准备（流水线已实现，未锁定）

## 数据与许可

- 候选：Amazon Visual Anomaly（VisA），12 个对象场景，10,821 张图，含图像和像素标注。采用官方 1-class 划分，只用各类正常训练图训练。来源：https://github.com/amazon-science/spot-diff 和 https://registry.opendata.aws/visa 。访问日期：2026-12-10。
- 数据许可 CC BY 4.0：https://creativecommons.org/licenses/by/4.0/ 。使用、再分发或改写时保留适当署名、许可链接并说明修改。报告引用 Zou 等人，*SPot-the-Difference Self-Supervised Pre-training for Anomaly Detection and Segmentation*, ECCV 2022；代码仓库使用 Apache-2.0，数据许可与代码许可分别处理。当前未复制官方代码。
- 官方准备脚本：https://github.com/amazon-science/spot-diff/blob/2a692ab575001cbde74d402d897a7286086c6199/utils/prepare_data.py ；官方 1-class 划分位于同一版本 `split_csv/1cls.csv`，SHA-256 `a48557e6033318cb90556f706196bc9d247a776a23ea51aecee5a80dd0332995`。固定该版本并在运行时核验，不把这个散列当作数据归档散列。
- 官方 2022-09-22 tar URL：https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar 。2026-12-10 HTTP HEAD 显示 1,929,840,640 bytes，ETag `05c830591a1172938cb714895c9e0cfb-113`（multipart ETag 不保证是文件 MD5）；下载后需记录 SHA-256，不能把它当作官方提供的可信校验值。
- 学生已确认此前没有查看 VisA 测试结果，也没有用它调参。VisA 是另一来源的数据集，但未核验与本地 MVTec 的样本重复或预训练数据重叠，不能声称已证明无重叠。重叠检查不能把 VisA 测试标签、mask、图像内容用于方法选择；如需跨数据集去重，需先设计不暴露测试内容的独立审计并记录局限。

## 配置与评价方案

- 全部 12 类固定顺序：`candle, capsules, cashew, chewinggum, fryum, macaroni1, macaroni2, pcb1, pcb2, pcb3, pcb4, pipe_fryum`（`simplenet/constants.py` 的 `VISA_CATEGORIES`）。不依据测试结果选择类别。
- 比较 `simplenet_visa_base`（`mix_noise=1`）和 `simplenet_visa_multinoise`（`mix_noise=3`）；其他训练、推理和随机种子设置一致，输入 320×320、40 epochs、batch 16、seed 42、最后一轮 checkpoint。配置位于 `configs/simplenet_visa_*.yaml`，顶层 `dataset: visa` 为必填数据集身份，参与训练配置哈希；MVTec 配置缺省该字段，既有配置哈希保持不变。
- 不沿用 MVTec 类别的 Gaussian 消融。这个实验的预登记对照为两种独立训练的噪声设置；保持全部预处理、原图尺寸恢复与图像分数一致。Image AUROC 和 Pixel AUROC 使用课程 `metrics.py`，每类完整聚合，12 类未舍入数值等权平均；同时报告逐类及成对差值。VisA 结果是补充实验，不能替代课程 MVTec 15 类结果。
- 两个配置和整个数据版本、官方划分、类别、预处理、源码快照、种子、checkpoint 规则、指标及资源计划经学生确认后分别锁定；两组各 12 类 checkpoint 全部完成并冻结，再开始任一组测试评价。若任何组失败，保留失败记录，不产生完整宏平均。测试结果不用于选择新参数或模型。

## 已实现的适配（人工 fixture 与真实正常图 smoke 验证）

1. **数据入口**：`simplenet/visa_data.py` 实现 `VisATrainDataset`（只按官方 CSV 训练行枚举正常图，稳定排序、拒绝越界符号链接与重复身份、不读取测试字段）和 `VisAEvalDataset`（按官方 CSV 测试行配对，正常图为全零 mask）。`simplenet/datasets.py` 按配置 `dataset` 身份分派 MVTec/VisA，并提供划分文件指纹与官方哈希核验。
2. **官方多类 mask**：评测阶段将原始多类标注的非零值统一视为异常（`mask != 0`），保留原图尺寸；MVTec 的严格 mask 校验不变。`scripts/visa_prepare_train.py --stage train|test` 按阶段提取，训练阶段只解包正常训练图，测试阶段须在冻结清单后运行。
3. **数据集身份端到端传递**：`Config.dataset`/`Config.categories` 决定类别清单；训练器记录 `dataset` 字段并在恢复时校验；锁定文件记录 `dataset`、类别清单与 `data_fingerprint`（划分 CSV 的 SHA-256），`verify_lock`、`seal_checkpoints`、`verify_checkpoint_identity` 与 `evaluate_category` 均拒绝跨数据集 checkpoint；`scripts/simplenet_run_all`、`scripts/simplenet_train/evaluate` 与 `scripts/simplenet_summarize --dataset` 使用配置类别，按 12 类计算宏平均。MVTec 15 类行为与既有配置哈希不变。
4. **测试**：`tests/test_visa_pipeline.py` 覆盖配置单因素、训练器数据身份与恢复拒绝、错类别拒绝、锁定数据集校验、评测数据集不符拒绝、12 类汇总与缺项 `INCOMPLETE`、mask 尺寸错误、清单数据集校验；`tests/test_visa_data.py` 覆盖数据隔离、路径重定向、多类 mask 与分阶段提取。全套测试通过。
5. **环境**：两方法统一在启动 Python 前设置 `CUBLAS_WORKSPACE_CONFIG=:4096:8`；正常图 smoke 记录显存与计时。

## 状态和资源

数据包已下载至被 Git 忽略的 `datasets/visa/`，本机 SHA-256 `2eb8690c803ab37de0324772964100169ec8ba1fa3f7e94291c9ca673f40f362`（不是官方校验值）；官方 `1cls.csv` 哈希 `a48557e6033318cb90556f706196bc9d247a776a23ea51aecee5a80dd0332995` 已在运行时核验。只读扫描 tar 目录（不解压）统计：训练图 8,659 张约 1.42 GiB、测试图 2,162 张约 0.36 GiB、mask 1,200 张（体积极小）。当前只提取了 candle 的 900 张正常训练图；正式流程需要更多类别的正常训练图，测试阶段在冻结后提取。

官方 CSV 训练行统计：12 类每轮合计 537 steps（batch 16、drop_last），40 epochs 每方法约 21,480 steps，两方法约 42,960 steps。candle 1 epoch smoke（56 steps）计时约 7.2 秒；正常图 40 epoch 收敛 pilot 的实际耗时见 `PROGRESS.md`。正式锁定的 `--runs-dir`、磁盘配额、原尺寸地图保留/归档策略与 AUROC 内存仍需在 student 确认前按真实数据重算；`/media/nyans/OS` 为只读，不可作为输出目录。正式锁定、训练与测试评价：`NOT_RUN`。

## 锁定记录（2026-12-10，学生确认后）

- 学生确认推进两组锁定与 12 类训练，且不长期保留原始异常图。
- 锁定前固定（非测试表现调参）：`eval.save_raw_maps: false`、`train.save_every: 40`（每类仅 `last.pt` 与 `epoch_040.pt`）。估算两方法 checkpoint 约 2.3–7.6 GiB；正式产物写入仓库内 `runs/`，`/media/nyans/OS` 只读不可用。
- 已锁定：`simplenet_visa_base`（`training_config_sha256 = e81c2ed0…`）与 `simplenet_visa_multinoise`（`3418e921…`），各自记录 `dataset=visa`、12 类清单与官方划分指纹 `a48557e6…`。锁定文件冻结了源码快照；训练期间不得修改 `simplenet/`、`stfpm/`、`scripts/` 下的 `.py` 或 `metrics.py`。
- 数据：12 类正常训练图已按 `--stage train` 解包至 `datasets/visa/`（8,659 张，约 1.42 GiB，Git 忽略）；测试图与 mask 尚未解包，须在两组 checkpoint 冻结后按 `--stage test` 提取并评价。
- 训练状态见 `PROGRESS.md`；测试集评价与 12 类汇总在两组训练和冻结完成后执行。
