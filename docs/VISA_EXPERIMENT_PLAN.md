# VisA 独立实验准备（草案，未锁定）

## 数据与许可

- 候选：Amazon Visual Anomaly（VisA），12 个对象场景，10,821 张图，含图像和像素标注。采用官方 1-class 划分，只用各类正常训练图训练。来源：https://github.com/amazon-science/spot-diff 和 https://registry.opendata.aws/visa 。访问日期：2026-12-10。
- 数据许可 CC BY 4.0：https://creativecommons.org/licenses/by/4.0/ 。使用、再分发或改写时保留适当署名、许可链接并说明修改。报告引用 Zou 等人，*SPot-the-Difference Self-Supervised Pre-training for Anomaly Detection and Segmentation*, ECCV 2022；代码仓库使用 Apache-2.0，数据许可与代码许可分别处理。当前未复制官方代码或下载数据。
- 官方准备脚本：https://github.com/amazon-science/spot-diff/blob/2a692ab575001cbde74d402d897a7286086c6199/utils/prepare_data.py ；官方 1-class 划分位于同一版本 `split_csv/1cls.csv`，SHA-256 `a48557e6033318cb90556f706196bc9d247a776a23ea51aecee5a80dd0332995`。固定该版本并在运行时核验，不把这个散列当作数据归档散列。
- 官方 2022-09-22 tar URL：https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar 。2026-12-10 HTTP HEAD 显示 1,929,840,640 bytes，ETag `05c830591a1172938cb714895c9e0cfb-113`（multipart ETag 不保证是文件 MD5）；下载后需记录 SHA-256，不能把它当作官方提供的可信校验值。
- 学生已确认此前没有查看 VisA 测试结果，也没有用它调参。VisA 是另一来源的数据集，但未核验与本地 MVTec 的样本重复或预训练数据重叠，不能声称已证明无重叠。重叠检查不能把 VisA 测试标签、mask、图像内容用于方法选择；如需跨数据集去重，需先设计不暴露测试内容的独立审计并记录局限。

## 配置与评价草案

- 全部 12 类固定顺序：`candle, capsules, cashew, chewinggum, fryum, macaroni1, macaroni2, pcb1, pcb2, pcb3, pcb4, pipe_fryum`。不依据测试结果选择类别。
- 比较 `simplenet_visa_base`（`mix_noise=1`）和 `simplenet_visa_multinoise`（`mix_noise=3`）；其他训练、推理和随机种子设置一致，输入 320×320、40 epochs、batch 16、seed 42、最后一轮 checkpoint。草案配置位于 `configs/simplenet_visa_*.yaml`，包含未被现有解析器接受的 `dataset: visa`，故意禁止旧驱动误运行；正式适配后重建并验证，不得仅删除字段绕过。
- 不沿用 MVTec 类别的 Gaussian 消融。这个实验的预登记对照为两种独立训练的噪声设置；保持全部预处理、原图尺寸恢复与图像分数一致。Image AUROC 和 Pixel AUROC 使用课程 `metrics.py`，每类完整聚合，12 类未舍入数值等权平均；同时报告逐类及成对差值。VisA 结果是补充实验，不能替代课程 MVTec 15 类结果。
- 两个配置和整个数据版本、官方划分、类别、预处理、源码快照、种子、checkpoint 规则、指标及资源计划经学生确认后分别锁定；两组各 12 类 checkpoint 全部完成并冻结，再开始任一组测试评价。若任何组失败，保留失败记录，不产生完整宏平均。测试结果不用于选择新参数或模型。

## 尚需实现和验证的适配

1. 数据入口：VisA 官方原始布局使用 `Data/Images/Normal` / `Anomaly`、`Data/Masks/Anomaly` 和官方划分 CSV；当前 `stfpm/data.py` 固定 MVTec 类别、`train/good` 及 PNG，不可直接读取。实现显式 VisA 类型和 12 类白名单；训练只访问划分中的正常训练路径，按实际路径检查软链越界、重复身份和稳定排序，支持官方实际图像扩展名，不能把其他划分或标签传入模型。不要通过重命名类别或绕过检查冒充 MVTec。
2. 官方重排脚本会逐行处理测试数据并打开测试 mask；在正式评价前不能直接运行。实现按阶段分离的数据准备或独立读取：训练阶段只使用正常训练记录；测试阶段在锁定及清单冻结后按官方规则将原始多类 mask 的非零值视为异常并保留原尺寸，必要时把官方标注规则记录为数据集专用转换，不能静默放宽 MVTec 的严格 mask 校验。人工 fixture 测试验证分离、图像身份和 mask 对应。
3. `simplenet/trainer.py`、`simplenet/evaluator.py` 绑定 MVTec 数据类；CLI、`simplenet/config.py` 消融校验、`simplenet/locking.py`、`scripts/simplenet_run_all.py` 和 `scripts/simplenet_summarize.py` 均固定 MVTec 类别或 15 类宏平均。需端到端传递数据集身份与类别，并纳入锁定/恢复/清单校验；12 类汇总独立输出，不改变课程已有 MVTec 行为。
4. 人工 fixture 覆盖 PNG/JPEG、不同尺寸、同名路径、官方原始多类 mask 二值化、缺失或重复配对、训练与测试隔离、越界链接、锁定和清单失败、12 类缺项汇总；再运行项目全套测试。真实数据仅在数据集确认及安全下载后做正常训练图 smoke，正式训练与测试之前不得读取真实测试图/掩码调试。
5. 固定环境：启动 Python 前设置并记录 `CUBLAS_WORKSPACE_CONFIG=:4096:8`，用正常训练图 smoke 检查显存、计时及确定性告警；对两个实验使用相同设置。固定独立数据和存储路径后，根据真实训练张数估算 `sum(floor(N_category/16))*40` steps/方法，并单独估算指标 RAM 和原始地图磁盘；不将已有 MVTec 估算当作 VisA 实测。

## 状态和资源

本机 `/home` 可用约 14 GiB、`/` 约 9.4 GiB；`/media/nyans/OS` 为只读，不可作为默认输出目录。tar 约 1.80 GiB（非训练时间），另需解包、两个模型产物、原尺寸地图、指标临时文件和安全余量。未测 VisA 图像尺寸、解包占用或排序峰值，不能确认现有空间足够。禁止清理现有数据或修改只读分区来腾空间。

数据包已下载；本机计算 SHA-256 `2eb8690c803ab37de0324772964100169ec8ba1fa3f7e94291c9ca673f40f362`（不是官方校验值）。已仅提取 candle 的 900 张正常训练图并完成 1 epoch smoke；训练与 fixture 评测读取器已实现，但**正式实验流水线、双组 checkpoint 门禁、12 类汇总及测试数据准备尚未适配**，配置草案仍故意拒绝运行。实验锁定、正式训练和正式评测：`NOT_RUN`。

官方 CSV 仅训练行统计：12 类每轮合计 537 steps（batch 16、drop_last），40 epochs 每方法 21,480 steps。candle smoke 56 steps 计时 7.4826 秒，线性估算单方法约 2,870 秒（48 分钟）、两方法约 96 分钟，不含模型创建、加载、写盘及评价；不同类别 IO 与单轮时间不保证相同。峰值显存 allocated 1,128,188,928 bytes、reserved 1,449,132,032 bytes；本机 `/home` 现在约余 12 GiB，正式原尺寸地图及 AUROC RAM 尚未测算。
