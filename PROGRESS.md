## P-TTA-all15 — Residual TTA 三种变换 15 类全量评测与消融（2026-12-10，`feat/simplenet-tta`）

- 状态：DONE（仅推理，未训练；15 类主评测 + 6 项消融全部真实完成，`lock_check_error: null`；主结果与 90 次消融的 `metrics.json` 均与各自 `subprocess/result.json` 逐位相等；图像计数合计 467 正常 + 1258 异常 = 1725）。
- 新增配置：`configs/simplenet_tta_all15.yaml`（实验 ID `simplenet_tta_all15`）。相对已锁定的 `simplenet_tta15` 只把 `horizontal_flip`、`vertical_flip` 改为 `true`，`alpha=0.5`、`penalty=0.5`、亮度 `[0.95, 1.05]` 原样沿用，因此主实验为 5 视图（原图 + 2 亮度 + 水平翻转 + 垂直翻转）。训练配置哈希仍为 `6a0bfdb9…`，与 `simplenet_base` 一致。
- 预登记消融（全部 15 类，复用同一批基线 checkpoint，仅推理）：`tta_mean`（K=5，α=0, λ=0）、`tta_std`（K=5，α=0, λ=0.5）、`tta_residual`（K=5，α=0.5, λ=0.5），以及变换贡献消融 `brightness_only`（K=3）、`brightness_hflip`（K=4）、`brightness_vflip`（K=4）。全部在首次真实测试集推理前写入锁定文件。
- 执行命令（真实运行；首次 evaluate 误用相对路径 `dataset1` 导致全部类别"数据根目录不存在"且无产物，改为绝对路径后重跑，失败轮次未读取任何测试图）：
  ```bash
  uv run --locked --no-sync python -m scripts.simplenet_run_all --stage plan --config configs/simplenet_tta_all15.yaml --data-root /home/nyans/Desktop/dl-assignment/dataset1 --experiment-id simplenet_tta_all15 --runs-dir /var/tmp/dl-assignment-runs
  uv run --locked --no-sync python -m scripts.simplenet_run_all --stage lock --config configs/simplenet_tta_all15.yaml --data-root /home/nyans/Desktop/dl-assignment/dataset1 --experiment-id simplenet_tta_all15 --runs-dir /var/tmp/dl-assignment-runs --confirm-plan
  uv run --locked --no-sync python -u -m scripts.simplenet_run_all --stage evaluate --config configs/simplenet_tta_all15.yaml --data-root /home/nyans/Desktop/dl-assignment/dataset1 --experiment-id simplenet_tta_all15 --runs-dir /var/tmp/dl-assignment-runs --device cuda
  uv run --locked --no-sync python -u -m scripts.simplenet_run_all --stage ablation --config configs/simplenet_tta_all15.yaml --data-root /home/nyans/Desktop/dl-assignment/dataset1 --experiment-id simplenet_tta_all15 --runs-dir /var/tmp/dl-assignment-runs --device cuda
  uv run --locked --no-sync python -m scripts.simplenet_summarize --experiment-id simplenet_tta_all15 --runs-dir /var/tmp/dl-assignment-runs --baseline-id simplenet_base
  ```
- 主结果（真实产物，6 位小数；课程 `metrics.py`；15 类等权宏平均）：

  | 类别 | 基线 Image | 5 视图 Image | ΔImage | 基线 Pixel | 5 视图 Pixel | ΔPixel |
  |---|---:|---:|---:|---:|---:|---:|
  | carpet | 0.991172 | 0.992376 | +0.001204 | 0.978817 | 0.979681 | +0.000864 |
  | grid | 0.996658 | 0.999165 | +0.002506 | 0.982734 | 0.983487 | +0.000752 |
  | leather | 1.000000 | 1.000000 | +0.000000 | 0.990199 | 0.990167 | -0.000032 |
  | tile | 1.000000 | 1.000000 | +0.000000 | 0.942401 | 0.943905 | +0.001504 |
  | wood | 0.989474 | 0.992982 | +0.003509 | 0.939195 | 0.941463 | +0.002268 |
  | bottle | 0.999206 | 0.998413 | -0.000794 | 0.980062 | 0.980704 | +0.000642 |
  | cable | 0.984258 | 0.986882 | +0.002624 | 0.974370 | 0.974874 | +0.000504 |
  | capsule | 0.969685 | 0.973275 | +0.003590 | 0.987986 | 0.988200 | +0.000214 |
  | hazelnut | 1.000000 | 1.000000 | +0.000000 | 0.982139 | 0.982714 | +0.000575 |
  | metal_nut | 0.998534 | 0.999022 | +0.000489 | 0.989729 | 0.990547 | +0.000817 |
  | pill | 0.959356 | 0.961811 | +0.002455 | 0.979729 | 0.981392 | +0.001663 |
  | screw | 0.903669 | 0.914737 | +0.011068 | 0.981297 | 0.985696 | +0.004399 |
  | toothbrush | 0.861111 | 0.852778 | -0.008333 | 0.969429 | 0.971079 | +0.001650 |
  | transistor | 0.998750 | 0.998750 | +0.000000 | 0.955587 | 0.957824 | +0.002237 |
  | zipper | 0.993172 | 0.996586 | +0.003414 | 0.982732 | 0.983785 | +0.001053 |
  | **宏平均 (15)** | **0.976336** | **0.977785** | **+0.001449** | **0.974427** | **0.975701** | **+0.001274** |

- 消融均值（每项覆盖全部 15 类，类别等权；差值为未舍入逐类差值再平均）：

  | 消融 | K | alpha | penalty | Image AUROC | ΔImage | Pixel AUROC | ΔPixel |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | `tta_mean` | 5 | 0.0 | 0.0 | 0.970643 | -0.005693 | 0.974879 | +0.000452 |
  | `tta_std` | 5 | 0.0 | 0.5 | 0.977087 | +0.000750 | 0.976304 | +0.001877 |
  | `tta_residual` | 5 | 0.5 | 0.5 | 0.977785 | +0.001449 | 0.975701 | +0.001274 |
  | `brightness_only` | 3 | 0.5 | 0.5 | 0.976515 | +0.000179 | 0.974423 | -0.000004 |
  | `brightness_hflip` | 4 | 0.5 | 0.5 | 0.977025 | +0.000689 | 0.975095 | +0.000668 |
  | `brightness_vflip` | 4 | 0.5 | 0.5 | 0.976793 | +0.000457 | 0.975068 | +0.000641 |

- 解释：增益主要来自两种翻转——仅亮度 3 视图 Image +0.000179、Pixel -0.000004，加入翻转后变为 +0.001449 / +0.001274。单开水平翻转（+0.000689）略优于单开垂直翻转（+0.000457），两者合并超过各自单独增益，说明视图互补。增益集中在 screw（+0.0111）与 pill/zipper/wood/capsule/grid（+0.0025～+0.0036）；toothbrush（-0.0083）与 bottle（-0.0008）图像级下降。`tta_mean` 的 Image 明显下降（-0.0057，pill -0.0387、toothbrush -0.0333），但 Pixel 小幅上升；`tta_std` 取得最高 Pixel（0.976304），`tta_residual` 取得最高 Image（0.977785）。方向统计：Image 9 升 / 2 降 / 4 饱和不变，Pixel 14 升 / 1 降。
- 实测开销：15 类主推理 **167.3 s**（3 视图 95.3 s、基线 71.3 s；约 1.76× / 2.35×），子进程课程指标 371.8 s；6 项消融 90 次类别推理合计推理 678.0 s、指标子进程 2294.6 s。逐类峰值 `max_memory_allocated` **523,727,872 bytes（约 499.5 MiB）**、`reserved` 687,865,856 bytes（约 656.0 MiB）。产物 8.0 MiB，`raw_maps_retained: false`。
- 一致性核验：`brightness_only` 与已锁定的 `simplenet_tta15` 主结果参数等价，实测 15 类图像级与像素级 AUROC 全部逐位相等，作为同一推理路径的复现性检查；主结果与消融的 `metrics.json` 均与 `subprocess/result.json` 逐位相等。
- 修改文件：`configs/simplenet_tta_all15.yaml`（新增）、`tests/test_simplenet_config.py`、`tests/test_simplenet_tta.py`、`scripts/simplenet_summarize.py`、`tests/test_simplenet_cli.py`、`PROJECT_README.md`、`docs/EXPERIMENT_PLAN.md`、`PROGRESS.md`。依赖变更：无。
- 锁定后源码快照说明：`scripts/simplenet_summarize.py` 的标签修复发生在锁定与全部推理之后，因此当前 `source_sha256`（`6f9a9fb9…`）已不等于锁定文件里的 `ebcd6e31…`，`verify_lock` 会如实报"项目源码已变化"。这与既有实验的已知行为一致（汇总脚本不属于推理或指标计算路径，修复前后指标未变）；本轮结果是修复前锁定的源码产生的，如需重跑 evaluate/ablation 必须先另建实验并重新锁定。
- 汇总脚本修复：复用实验在全 15 类时，`results.md` 主行原写作 `Macro (15) (15)`（标签已含 `(15)`，又拼了类别数）；改为标签 `Macro`，新增回归测试 `test_tta_reuse_markdown_does_not_double_macro_label`。修复后重新汇总，`results.md` 显示 `Macro (15)`。
- 阻塞/风险：基线位于 NTFS 分区（`/dev/nvme0n1p3`，标签 `OS`），每次运行前需 `udisksctl mount -b /dev/nvme0n1p3 -o ro` 只读挂载；消融中途曾因分区卸载出现一次 `ablation_exit=2`，重新挂载后从已完成类别继续并以 `ablation_exit=0` 结束，未改写基线产物。`save_raw_maps=false` 意味着 15 类像素指标无法从磁盘复算（已用子进程结果文件核验；如需 maps 可用同一锁定 checkpoint 重推理生成，不改变已记录分数）。提升幅度虽为本系列最大，仍属小量且集中于少数类别，不能据此宣称 TTA 普遍优于基线；不得基于本轮结果修改已锁定参数或追加未登记视图/权重。
- 下一项：学生复核结果与措辞 → 决定报告中如何呈现三种变换的增量 → 如需新视图/权重须另建实验 ID 并预先登记。

## P-TTA15-run — Residual TTA 15 类完整评测与消融（2026-12-10，`feat/simplenet-tta`）

- 状态：DONE（仅推理，未训练；15 类主评测与 3 项消融全部真实完成，`lock_check_error: null`；15 类的图像计数合计 467/1258=1725，子进程请求的 labels/scores 重算 Image AUROC 与 `metrics.json` 逐位一致，消融 `subprocess/result.json` 与 `metrics.json` 一致）。
- 新增配置：`configs/simplenet_tta15.yaml`（实验 ID `simplenet_tta15`）。TTA 参数与已锁定的 `simplenet_tta.yaml` **完全相同**（`alpha=0.5`、`penalty=0.5`、亮度 0.95/1.05、双翻转关闭），未根据前 3 类结果改动。由于旧锁定文件不可覆盖，另建独立实验 ID；训练配置哈希仍为 `6a0bfdb9…`，与基线一致。
- 存储决策：`eval.save_raw_maps=false`。15 类原尺寸 float32 异常图约 6.0 GiB，会超出 `/var/tmp` 剩余空间；逐类指标仍由课程 `metrics.py` 在同一子进程中基于完整原尺寸数组计算，指标定义不变。产物仅 4.3 MiB，`summary.json` 记录 `raw_maps_retained: false`。未删除或改写任何既有实验产物。
- 执行命令（真实运行，均在 `/var/tmp/dl-assignment-runs` 下；基线以只读符号链接接入）：
  ```bash
  uv run --locked --no-sync python -m scripts.simplenet_run_all --stage plan --config configs/simplenet_tta15.yaml --data-root dataset1 --experiment-id simplenet_tta15 --runs-dir /var/tmp/dl-assignment-runs
  uv run --locked --no-sync python -m scripts.simplenet_run_all --stage lock --config configs/simplenet_tta15.yaml --data-root dataset1 --experiment-id simplenet_tta15 --runs-dir /var/tmp/dl-assignment-runs --confirm-plan
  uv run --locked --no-sync python -u -m scripts.simplenet_run_all --stage evaluate --config configs/simplenet_tta15.yaml --data-root dataset1 --experiment-id simplenet_tta15 --runs-dir /var/tmp/dl-assignment-runs --device cuda
  uv run --locked --no-sync python -u -m scripts.simplenet_run_all --stage ablation --config configs/simplenet_tta15.yaml --data-root dataset1 --experiment-id simplenet_tta15 --runs-dir /var/tmp/dl-assignment-runs --device cuda
  uv run --locked --no-sync python -m scripts.simplenet_summarize --experiment-id simplenet_tta15 --runs-dir /var/tmp/dl-assignment-runs --baseline-id simplenet_base
  ```
- 主结果（真实产物，6 位小数；课程 `metrics.py`；15 类等权宏平均）：

  | 类别 | 基线 Image | TTA Image | ΔImage | 基线 Pixel | TTA Pixel | ΔPixel |
  |---|---:|---:|---:|---:|---:|---:|
  | carpet | 0.991172 | 0.991172 | +0.000000 | 0.978817 | 0.978779 | -0.000038 |
  | grid | 0.996658 | 0.996658 | +0.000000 | 0.982734 | 0.982745 | +0.000011 |
  | leather | 1.000000 | 1.000000 | +0.000000 | 0.990199 | 0.990205 | +0.000006 |
  | tile | 1.000000 | 1.000000 | +0.000000 | 0.942401 | 0.942271 | -0.000130 |
  | wood | 0.989474 | 0.989474 | +0.000000 | 0.939195 | 0.939093 | -0.000103 |
  | bottle | 0.999206 | 0.999206 | +0.000000 | 0.980062 | 0.979974 | -0.000088 |
  | cable | 0.984258 | 0.984258 | +0.000000 | 0.974370 | 0.974343 | -0.000027 |
  | capsule | 0.969685 | 0.970882 | +0.001197 | 0.987986 | 0.987939 | -0.000047 |
  | hazelnut | 1.000000 | 1.000000 | +0.000000 | 0.982139 | 0.982162 | +0.000024 |
  | metal_nut | 0.998534 | 0.998534 | +0.000000 | 0.989729 | 0.989747 | +0.000018 |
  | pill | 0.959356 | 0.959083 | -0.000273 | 0.979729 | 0.979925 | +0.000195 |
  | screw | 0.903669 | 0.904899 | +0.001230 | 0.981297 | 0.981365 | +0.000067 |
  | toothbrush | 0.861111 | 0.861111 | +0.000000 | 0.969429 | 0.969421 | -0.000009 |
  | transistor | 0.998750 | 0.998750 | +0.000000 | 0.955587 | 0.955812 | +0.000225 |
  | zipper | 0.993172 | 0.993697 | +0.000525 | 0.982732 | 0.982564 | -0.000168 |
  | **宏平均 (15)** | **0.976336** | **0.976515** | +0.000179 | **0.974427** | **0.974423** | -0.000004 |

- 消融均值（每个变体覆盖全部 15 类，等权平均；差值为未舍入值相减）：

  | 消融 | alpha | penalty | Image AUROC | ΔImage | Pixel AUROC | ΔPixel |
  |---|---:|---:|---:|---:|---:|---:|
  | `tta_mean` | 0.0 | 0.0 | 0.976048 | -0.000288 | 0.974088 | -0.000339 |
  | `tta_std` | 0.0 | 0.5 | 0.976747 | +0.000411 | 0.974404 | -0.000023 |
  | `tta_residual` | 0.5 | 0.5 | 0.976515 | +0.000179 | 0.974423 | -0.000004 |

- 解释：15 类下 3 视图 TTA 的 Image AUROC 提升 +0.000179、Pixel AUROC 变化 -0.000004，均远小于类别间差异和排序不确定性，**不能据此宣称 TTA 优于基线**。逐类看，仅 capsule（+0.0012）、screw（+0.0012）、zipper（+0.0005）的图像级有可见正变化，pill 有 -0.0003 的负变化；其余类别在图像级不变（已饱和或排序不变）。定位指标几乎全部在 ±0.0002 内波动。`tta_std` 是本次 Image 均值最高的变体（+0.000411），但 Pixel 略降；`tta_mean` 两项均下降。
- 实测开销：15 类推理合计 TTA **95.28 s** vs 基线 **71.34 s**（约 1.34×）；子进程课程指标逐类完成。未保存原始 map，磁盘占用 4.3 MiB。
- 汇总脚本修复（本轮）：复用基线路径此前把 15 类结果也标为"子集均值（非 15 类宏平均）"，且消融只列逐类数值。现按锁定类别判断：覆盖全部 15 类时输出 `Macro (15)` 与 `MACRO(15)` CSV 行，否则保持 `SUBSET(n)`；新增每项消融的类别等权均值表；新增端到端测试 `test_tta_summarize_full_scope_labels_macro_and_ablation_means`。修复后两套实验重新汇总，3 类实验仍正确显示"子集均值"。
- 修改文件：`configs/simplenet_tta15.yaml`（新增）、`scripts/simplenet_summarize.py`、`tests/test_simplenet_cli.py`、`PROGRESS.md`、`docs/EXPERIMENT_PLAN.md`、`PROJECT_README.md`。依赖变更：无。数据隔离：未训练；测试图仅用于已锁定实验的正式评价，未据此修改参数或 checkpoint。
- 阻塞/风险：基线需先只读挂载 NTFS 分区；`save_raw_maps=false` 意味着无法从磁盘复算 15 类像素指标（本轮已用子进程请求/结果文件核验一致性；如需 `maps/` 可用同一锁定 checkpoint 重推理生成，不改变已记录分数）。不得在看到本轮结果后修改 TTA 参数或追加未登记消融。

## P-TTA-run — Residual TTA 3 类正式评测与消融（2026-12-09，`feat/simplenet-tta`）

- 状态：SUPERSEDED（3 类探索性运行；15 类完整结果见上方 P-TTA15-run 条目，两者参数完全相同）。

- 历史状态：DONE（仅推理，未训练；bottle、carpet、screw 的主评测、3 项评分消融与汇总均真实完成，`lock_check_error: null`；已用课程函数从保存的 `.npy` + mask 逐位复算一致）。
- 基线来源：`simplenet_base`（`configs/simplenet.yaml`，训练配置哈希 `6a0bfdb9…`）。产物位于 NTFS 分区 `/dev/nvme0n1p3`（标签 `OS`），先前未挂载；本轮用 `udisksctl mount -b /dev/nvme0n1p3 -o ro` 以**只读**方式挂载到 `/media/nyans/OS`，未写入或改写任何基线文件。三类 checkpoint 的 SHA-256 与 `checkpoint_manifest.json` 逐一复核一致（bottle/carpet/screw，epoch 40，completed）。
- 存储位置：本轮 TTA 产物写入可写的 `/var/tmp/dl-assignment-runs/simplenet_tta`（`raw_maps_retained: true`，仅 3 类，约 0.3 GiB），并在该目录下创建只读符号链接 `simplenet_base -> /media/nyans/OS/dl-assignment-runs/simplenet_base`，使 `verify_baseline_experiment` 的"同一 runs-dir"约定成立。未复制基线 checkpoint。可用空间：`/var/tmp` 约 14 GiB、`/home` 约 14 GiB、只读 OS 分区 52 GiB。
- 执行命令（真实运行）：
  ```bash
  uv run --locked --no-sync python -m pytest tests/ -q          # 234 passed
  uv run --locked --no-sync python -m scripts.simplenet_run_all --stage plan --config configs/simplenet_tta.yaml --data-root dataset1 --experiment-id simplenet_tta --runs-dir /var/tmp/dl-assignment-runs
  uv run --locked --no-sync python -m scripts.simplenet_run_all --stage lock --config configs/simplenet_tta.yaml --data-root dataset1 --experiment-id simplenet_tta --runs-dir /var/tmp/dl-assignment-runs --confirm-plan
  uv run --locked --no-sync python -u -m scripts.simplenet_run_all --stage evaluate --config configs/simplenet_tta.yaml --data-root dataset1 --experiment-id simplenet_tta --runs-dir /var/tmp/dl-assignment-runs --device cuda
  uv run --locked --no-sync python -u -m scripts.simplenet_run_all --stage ablation --config configs/simplenet_tta.yaml --data-root dataset1 --experiment-id simplenet_tta --runs-dir /var/tmp/dl-assignment-runs --device cuda
  uv run --locked --no-sync python -m scripts.simplenet_summarize --experiment-id simplenet_tta --runs-dir /var/tmp/dl-assignment-runs --baseline-id simplenet_base
  ```
- 主结果（`alpha=0.5`、`penalty=0.5`、亮度 0.95/1.05 共 3 视图，双翻转关闭；课程 `metrics.py`，6 位小数）：

  | 类别 | 基线 Image | TTA Image | ΔImage | 基线 Pixel | TTA Pixel | ΔPixel |
  |---|---:|---:|---:|---:|---:|---:|
  | bottle | 0.999206 | 0.999206 | +0.000000 | 0.980062 | 0.979974 | -0.000088 |
  | carpet | 0.991172 | 0.991172 | +0.000000 | 0.978817 | 0.978779 | -0.000038 |
  | screw | 0.903669 | 0.904899 | +0.001230 | 0.981297 | 0.981365 | +0.000067 |
  | **子集均值 (3)** | **0.964682** | **0.965092** | **+0.000410** | **0.980059** | **0.980039** | **-0.000020** |

- 提前登记的评分消融（同一 baseline checkpoint，只改 `alpha/penalty`；未舍入差值相对基线同类别）：

  | 消融 | alpha | penalty | bottle ΔImg/ΔPix | carpet ΔImg/ΔPix | screw ΔImg/ΔPix |
  |---|---:|---:|---|---|---|
  | `tta_mean` | 0.0 | 0.0 | +0.000000 / -0.001336 | +0.000000 / -0.000016 | +0.001435 / -0.000322 |
  | `tta_std` | 0.0 | 0.5 | +0.000794 / -0.000212 | +0.000000 / -0.000078 | +0.003279 / +0.000118 |
  | `tta_residual` | 0.5 | 0.5 | +0.000000 / -0.000088 | +0.000000 / -0.000038 | +0.001230 / +0.000067 |

- 解释：本次 3 视图 TTA 的变化幅度都很小；Image AUROC 在 screw 上有 `+0.0012`（screw 基线的图像分数本身偏低、波动较大），在 bottle/carpet 上达饱和（已接近 1.0 或排序不变）。Pixel AUROC 基本持平，`tta_mean` 在 bottle 上略有下降。`tta_std` 是本次唯一在 screw 上同时提升两个指标的变体。**子集均值只与基线同子集比较，不与 15 类宏平均直接比较。**
- 实测开销：3 类推理合计 TTA **19.32 s** vs 基线 **14.06 s**（约 1.37×，含数据加载与上采样；纯前向计时约 3×，见计划文档）；每类峰值 `max_memory_allocated` **503,913,472 bytes（约 480.6 MiB）**。子进程课程指标耗时 17.9–51.7 s/类。
- 汇总修复：首轮汇总在复用基线路径上崩溃（`main()` 取 `summary['baseline']['image_auroc_4dp']`，该字段仅全 15 类路径填充），且遗漏了复用实验的消融汇总，并会写出空值的 `MACRO(15)` 行。已修复为：复用路径打印子集均值、`results.csv` 写 `SUBSET(n)` 行而不写 `MACRO(15)`、`summary.json/issues/results.md` 收录 9 条消融记录；新增端到端测试 `test_tta_summarize_main_writes_subset_results_and_ablations`。修复后重跑汇总 exit 0，`lock_check_error: null`。
- 修改文件：`scripts/simplenet_summarize.py`、`tests/test_simplenet_cli.py`、`PROGRESS.md`、`docs/EXPERIMENT_PLAN.md`、`PROJECT_README.md`。
- 依赖变更：无。数据隔离：训练数据未使用；测试图与 mask 仅用于本次已锁定实验的正式评价，未据此修改任何参数或 checkpoint。
- 阻塞/风险：基线位于外接/内置 NTFS 分区，需先只读挂载才能复现；只读挂载期间若需重跑评测，输出目录仍应指向可写的 `/var/tmp`。TTA 的提升很小，不能据此宣称方法优于基线；翻转视图与其他亮度系数未评估，且不得在看到本结果后追加改参。
- 下一项：学生复核结果与表述 → 将 TTA 内容并入报告/展示；如需扩展到全 15 类，须在**未查看**新类别测试结果的前提下另行预登记并锁定配置。

## P-TTA-impl — Residual TTA Stability Scoring 实现（2026-12-09，`feat/simplenet-tta`）

- 状态：SUPERSEDED（实现阶段记录；正式运行见上方 P-TTA-run 条目）。
- 分支：从 `feat/simplenet` 的 `d810053` 创建 `feat/simplenet-tta`。
- 目标：只改推理端评分，不训练、不改网络结构；复用已锁定 `simplenet_base` 的 checkpoint，评估多视图稳定性评分的检测 / 定位影响。
- 修改文件：`simplenet/tta.py`（新增）、`simplenet/config.py`、`simplenet/evaluator.py`、`simplenet/locking.py`、`scripts/simplenet_run_all.py`、`scripts/simplenet_summarize.py`、`configs/simplenet_tta.yaml`（新增）、`tests/test_simplenet_tta.py`（新增）、`tests/test_simplenet_config.py`、`tests/test_simplenet_cli.py`、`tests/test_simplenet_trainer_and_eval.py`、`docs/EXPERIMENT_PLAN.md`、`PROGRESS.md`。
- 实现要点：
  - `simplenet/tta.py`：`TTASpec`（alpha/penalty/brightness_factors/翻转开关，含参数校验）、`build_views`（原图 + 亮度视图 + 翻转视图；亮度在 RGB [0,1] 空间缩放后重新归一化）、`residual_tta_fuse`（沿视图维的总体标准差，`S_final = alpha*S_0 + (1-alpha)*(mu - penalty*sigma)`）、`predict_with_tta`（逐视图推理，翻转视图空间逆映射，形状/有限性校验，FP32 输出）。`alpha=1` 或 `K=1` 严格退化为原始分数图。
  - 配置：`eval.tta` 为可选段，启用时写入 eval 哈希（因此进入 `ablation_config_sha256`），不影响 `training_config_sha256`；未声明时不改变既有配置的任何哈希（`configs/simplenet.yaml` 训练哈希仍为 `6a0bfdb9…`）。新增可选 `baseline` 段声明复用的已锁定实验，TTA 消融必须声明 `baseline` 且 `categories` 与之一致。
  - 锁定：`verify_lock` 校验 `baseline` 与含 `tta` 的消融定义；新增 `verify_baseline_experiment`（基线锁定文件、`metrics.py` 哈希、冻结清单与逐类 checkpoint SHA-256）；`lock` 阶段先生成清单前只读校验基线。仅推理实验拒绝 `train` 与 `seal-checkpoints`。
  - 评测：`evaluate_category` 支持 `tta_spec` / `tta_override`，`metrics.json` 新增 `tta` 与 `checkpoint_experiment_id`、`checkpoint_training_config_sha256`；复用基线 checkpoint 时按基线身份校验，不再误用本实验训练哈希。
  - 汇总：`simplenet_summarize --baseline-id` 生成复用实验的子集均值、与基线同子集差值与 `results.md`；类别子集从锁定文件 `baseline.categories` 读取。
- 执行命令：
  ```bash
  uv run --locked --no-sync python -m pytest tests/ -q
  ```
- 实际输出：**233 passed**（新增 TTA 单元测试 8 项、配置测试 5 项、CLI/评测复用路径 4 项）。`configs/simplenet_tta.yaml` 训练配置哈希 `6a0bfdb9cfa3d57a025a77e4c55194030f512ee00c456640e852c11d1c2a9127`，与 `simplenet_base` 锁定值一致。
- 实测开销（随机权重、仅计时，不代表模型质量）：RTX 4060 Laptop、batch=8、320×320、FP32、`wide_resnet50_2`：原版前向 72.7 ms/batch，TTA（3 视图）218.6 ms/batch（约 3.0×）；`max_memory_allocated` 477.4 MiB、`reserved` 612.0 MiB。CPU 对照：919 ms vs 2865 ms（3.1×）。
- 数据隔离：本次实现与测试全部使用随机张量和 `tmp_path` 人工 fixture；未读取真实测试图或 mask。
- 配置变更及理由：新增 `configs/simplenet_tta.yaml`（alpha=0.5、penalty=0.5、亮度 0.95/1.05、翻转关闭共 3 视图；消融 `tta_mean` / `tta_std` / `tta_residual`），参数为待验证初始值，须在正式测试前锁定。
- 依赖变更：无。
- Git 提交：见本分支提交历史。
- 阻塞/风险：正式运行需要已锁定 `simplenet_base` 产物（本机 `/media/nyans/OS/dl-assignment-runs`，当前该目录在此会话中不存在，可能位于未挂载的移动介质）以及学生确认；本轮未运行真实测试集。锁定后源码快照变化会使旧锁定实验的 `source_sha256` 校验失败（与既有实验相同的已知行为），未绕过。
- 下一项：学生审阅 `docs/EXPERIMENT_PLAN.md` 的 TTA 方案与参数 → `plan` → `lock --confirm-plan` → `evaluate`（复用基线，3 类）→ `ablation` → `simplenet_summarize --baseline-id simplenet_base`。

## SimpleNet 384×384 分辨率对照完整实验（2026-12-07，`feat/simplenet`）

- 状态：DONE（`simplenet_res384` 独立实验的计划锁定、15 类正式训练、checkpoint 清单冻结、15 类子进程课程指标评测、`gaussian_smoothing` 推理消融及汇总均已完成，`lock_check_error: null`）。本实验仅作输入分辨率对照，不覆盖已锁定的 `simplenet_base`（320×320）主结果。
- 存储位置：`--runs-dir /media/nyans/OS/dl-assignment-runs/simplenet_res384`（占 **11 GiB**，保留全部 checkpoints、原尺寸 float32 `.npy` 异常图 `raw_maps_retained: true` 及消融产物）。
- 执行命令（真实运行）：
  ```bash
  uv run --locked --no-sync python -m scripts.simplenet_run_all --stage plan --config configs/simplenet_384.yaml --data-root dataset1 --experiment-id simplenet_res384 --runs-dir /media/nyans/OS/dl-assignment-runs
  uv run --locked --no-sync python -m scripts.simplenet_run_all --stage lock --config configs/simplenet_384.yaml --data-root dataset1 --experiment-id simplenet_res384 --runs-dir /media/nyans/OS/dl-assignment-runs --confirm-plan
  uv run --locked --no-sync python -u -m scripts.simplenet_run_all --stage train --config configs/simplenet_384.yaml --data-root dataset1 --experiment-id simplenet_res384 --runs-dir /media/nyans/OS/dl-assignment-runs --device cuda
  uv run --locked --no-sync python -m scripts.simplenet_run_all --stage seal-checkpoints --config configs/simplenet_384.yaml --data-root dataset1 --experiment-id simplenet_res384 --runs-dir /media/nyans/OS/dl-assignment-runs
  uv run --locked --no-sync python -u -m scripts.simplenet_run_all --stage evaluate --config configs/simplenet_384.yaml --data-root dataset1 --experiment-id simplenet_res384 --runs-dir /media/nyans/OS/dl-assignment-runs --device cuda
  # 注：evaluate 在完成 carpet、grid、leather 后于 tile 发生 CUDA unspecified launch failure（此后新进程报 CUDA unknown error，torch.cuda.is_available()=False）；
  # 由于 eval.amp=false 全程使用 FP32 推理，其余 12 类（toothbrush 及 tile..zipper）与消融改用独立进程 --device cpu 完成：
  uv run --locked --no-sync python -u -m scripts.simplenet_evaluate --config configs/simplenet_384.yaml --data-root dataset1 --category toothbrush --experiment-id simplenet_res384 --runs-dir /media/nyans/OS/dl-assignment-runs --device cpu
  for cat in tile wood bottle cable capsule hazelnut metal_nut pill screw transistor zipper; do
    uv run --locked --no-sync python -u -m scripts.simplenet_evaluate --config configs/simplenet_384.yaml --data-root dataset1 --category "$cat" --experiment-id simplenet_res384 --runs-dir /media/nyans/OS/dl-assignment-runs --device cpu
  done
  uv run --locked --no-sync python -u -m scripts.simplenet_run_all --stage ablation --config configs/simplenet_384.yaml --data-root dataset1 --experiment-id simplenet_res384 --runs-dir /media/nyans/OS/dl-assignment-runs --device cpu
  uv run --locked --no-sync python -m scripts.simplenet_summarize --experiment-id simplenet_res384 --runs-dir /media/nyans/OS/dl-assignment-runs
  ```
- 训练实测统计（15 类，各 40 epochs，384×384，CUDA）：
  - `n_train` 合计 **3,629**；总优化步数 **8,840**，AMP 跳过步数 **0**，总训练耗时 **3074.87 秒**（约 51.2 分钟）。
  - 训练峰值显存：`max_memory_allocated` **1,767,557,120 bytes（约 1.65 GiB）**，`max_memory_reserved` **2,174,746,624 bytes（约 2.03 GiB）**。
- 正式评测与汇总（`n_test_good=467`、`n_test_anomaly=1258`，合计 1,725 张；推理总耗时 **347.44 秒**（3 类 CUDA + 12 类 CPU FP32）、子进程课程指标耗时 **797.27 秒**）：
  - **15 类等权宏平均（先平均后舍入）：Image AUROC = 0.983828（0.9838），Pixel AUROC = 0.974154（0.9742）**。
  - 对比 `simplenet_base`（320×320：Image `0.976336`、Pixel `0.974427`）：Image AUROC 提升 `+0.007492`，Pixel AUROC 变化 `-0.000273`。
  - 逐类主结果表与 `gaussian_smoothing`（`gaussian_sigma=4.0` vs `0.0`）消融结果见 `docs/EXPERIMENT_PLAN.md` 及 `/media/nyans/OS/dl-assignment-runs/simplenet_res384/results.md`。
- 依赖与代码变更：无（锁定后未修改任何 `.py` 源码、`configs/simplenet_384.yaml`、`metrics.py` 或依赖）。

---

## SimpleNet 384×384 分辨率对照配置与冒烟测试（2026-12-07，`feat/simplenet`）

- 状态：DONE（仅完成配置、离线单测与 `bottle/train/good` 1-epoch CUDA 冒烟）；正式 384×384 锁定、训练与评测 `NOT_RUN`（需先经学生确认且不得覆盖已锁定的 `simplenet_base`）。
- 修改/新增文件：
  - 新增配置：[configs/simplenet_384.yaml](configs/simplenet_384.yaml)（`experiment.name: simplenet_res384`、`data.image_size: [384, 384]`，其余参数与 `configs/simplenet.yaml` 一致；原锁定基线配置保持不变）。
  - 补充单测：[tests/test_simplenet_config.py](tests/test_simplenet_config.py)、[tests/test_simplenet_model.py](tests/test_simplenet_model.py)（校验 384×384 配置哈希与基线分离，以及 `wide_resnet50_2` 在 `384×384` 下 `layer2=(B,512,48,48)`、`layer3=(B,1024,24,24)`、聚合输出 `(B,1536,48,48)`）。
- 执行命令与实测结果（真实运行，exit 0）：
  - `uv run --locked --no-sync python -m pytest -q` → **214 passed in 29.39s**
  - `uv run --locked --no-sync python check_metrics.py` → **Ran 8 tests in 0.022s, OK**
  - `uv run --locked --no-sync python -m scripts.simplenet_train --config configs/simplenet_384.yaml --data-root dataset1 --category bottle --experiment-id simplenet_res384_smoke_bottle --smoke --device cuda`
    - 仅读取 `bottle/train/good`（209 张，`batch_size=16`，`drop_last=true` 每轮丢弃 1 张，1 epoch，13 步，0 次跳过），标记 `smoke_only: true`。
    - `training_config_sha256`：`d150805c720c75771c1a90555779eea2d5702dc043d8c3029e5713bc8f55c9d3`。
    - 耗时 **3.42 秒**（`320×320` 同口径冒烟为 2.57 秒）；`final_total_loss = 1.373094`（`true_loss=0.486466`, `fake_loss=0.886628`）。
    - 显存峰值：`max_memory_allocated = 1,480,948,736 bytes`（约 1.38 GiB，较 `320×320` 的 1.00 GiB 增加约 0.38 GiB），`max_memory_reserved = 2,023,751,680 bytes`（约 1.88 GiB），远低于 RTX 4060 Laptop GPU 8 GiB 上限。
- 依赖变更：无。
- 下一步：若需进一步执行 384×384 对照实验，须以独立 `--experiment-id`（如 `simplenet_res384`）和 `--runs-dir /media/nyans/OS/dl-assignment-runs` 先完成 `plan` → `lock --confirm-plan` 后再训练与评测，并注意按防泄漏规范该实验仅作输入分辨率对照研究，不用于替换已锁定主结果。

---

## SimpleNet 正式锁定、15 类训练、评测、消融与汇总（2026-12-07，`feat/simplenet`）

- 状态：DONE（`simplenet_base` 全部 15 类正式训练、checkpoint 清单冻结、子进程课程指标评测、`gaussian_smoothing` 推理消融及汇总均已完成，`lock_check_error: null`）。
- 存储位置：`--runs-dir /media/nyans/OS/dl-assignment-runs`（总占用 **11 GiB**，保留全部 checkpoints、原尺寸 float32 `.npy` 异常图及消融产物）。
- 执行命令（真实运行，exit 0）：
  ```bash
  uv run --locked --no-sync python -m scripts.simplenet_run_all --stage plan --config configs/simplenet.yaml --data-root dataset1 --experiment-id simplenet_base --runs-dir /media/nyans/OS/dl-assignment-runs
  uv run --locked --no-sync python -m scripts.simplenet_run_all --stage lock --config configs/simplenet.yaml --data-root dataset1 --experiment-id simplenet_base --runs-dir /media/nyans/OS/dl-assignment-runs --confirm-plan
  uv run --locked --no-sync python -u -m scripts.simplenet_run_all --stage train --config configs/simplenet.yaml --data-root dataset1 --experiment-id simplenet_base --runs-dir /media/nyans/OS/dl-assignment-runs --device cuda
  uv run --locked --no-sync python -m scripts.simplenet_run_all --stage seal-checkpoints --config configs/simplenet.yaml --data-root dataset1 --experiment-id simplenet_base --runs-dir /media/nyans/OS/dl-assignment-runs
  uv run --locked --no-sync python -u -m scripts.simplenet_run_all --stage evaluate --config configs/simplenet.yaml --data-root dataset1 --experiment-id simplenet_base --runs-dir /media/nyans/OS/dl-assignment-runs --device cuda
  uv run --locked --no-sync python -u -m scripts.simplenet_run_all --stage ablation --config configs/simplenet.yaml --data-root dataset1 --experiment-id simplenet_base --runs-dir /media/nyans/OS/dl-assignment-runs --device cuda
  uv run --locked --no-sync python -m scripts.simplenet_summarize --experiment-id simplenet_base --runs-dir /media/nyans/OS/dl-assignment-runs
  ```
- 训练实测统计（15 类，各 40 epochs）：
  - `n_train` 合计 **3,629**；总优化步数 **8,840**，AMP 跳过步数 **0**，总训练耗时 **2335.85 秒**。
  - 训练峰值显存：`max_memory_allocated` **1,314,600,448 bytes（约 1.22 GiB）**，`max_memory_reserved` **1,551,892,480 bytes（约 1.45 GiB）**。
- 正式评测与汇总（`n_test_good=467`、`n_test_anomaly=1258`，合计 1,725 张；推理总耗时 **71.34 秒**、子进程指标耗时 **536.89 秒**、推理峰值显存 `484,150,272` bytes 约 461.7 MiB）：
  - **15 类等权宏平均（先平均后舍入）：Image AUROC = 0.976336（0.9763），Pixel AUROC = 0.974427（0.9744）**。
  - 逐类主结果表与 `gaussian_smoothing`（`gaussian_sigma=4.0` vs `0.0`）消融结果见 `docs/EXPERIMENT_PLAN.md` 及 `/media/nyans/OS/dl-assignment-runs/simplenet_base/results.md`。
- 依赖与代码变更：无（锁定后未修改任何 `.py` 源码、`configs/simplenet.yaml`、`metrics.py` 或依赖）。

---

## SimpleNet 冒烟与 bottle 正常训练预实验（2026-12-07，`feat/simplenet`）

- 状态：DONE（仅使用 `bottle/train/good`，未读取任何测试集或 mask）；**正式实验尚未锁定**（阻塞于 `/home` 仅余 6.7 GiB 磁盘空间，等待学生确认存储方案与锁定参数）。
- 执行命令（真实运行，exit 0）：
  - `uv run --locked --no-sync python -m scripts.simplenet_train --config configs/simplenet.yaml --data-root dataset1 --category bottle --experiment-id simplenet_smoke_bottle --smoke --device cuda`
  - `uv run --locked --no-sync python -u -m scripts.simplenet_train --config configs/simplenet.yaml --data-root dataset1 --category bottle --experiment-id simplenet_pilot_bottle --device cuda`
- 实测结果：
  - 下载 `wide_resnet50_2-95faca4d.pth` 至 `~/.cache/torch/hub/checkpoints/` 成功。
  - **显存与速度**（`bottle`，209 张 `train/good`，`batch_size=16`，`drop_last=true` 丢弃 1 张/epoch，AMP=true）：
    - 1 epoch 冒烟：13 步、0 次跳过，耗时 **2.57 秒**；`max_memory_allocated` **1,078,119,424 bytes**（约 1.00 GiB），`max_memory_reserved` **1,449,132,032 bytes**（约 1.35 GiB）。
    - 40 轮正常训练预实验（`simplenet_pilot_bottle`，`smoke_only=false`，仅用于收敛诊断）：520 步、0 次跳过，总耗时 **115.69 秒**；总损失从第 1 轮 `1.256931`（`true=0.4702, fake=0.7867`）单调收敛至第 40 轮 `0.071815`（`true=0.0318, fake=0.0400`），第 35–40 轮趋于平台（`0.073838` → `0.071815`）。按 15 类合计 8,840 步外推训练耗时约 33 分钟（仅估算，未计评测）。
- 磁盘与内存实测风险：
  - `runs/simplenet_pilot_bottle`（`save_every=10`，5 个 `.pt` 文件）占 **226 MiB**；15 类全部训练预计需要约 **3.4 GiB** checkpoint 空间；若同时开启 `save_raw_maps=true`（15 类原尺寸 float32 `.npy` 约 6.0 GiB + 3 类平滑消融约 1.37 GiB），总需求约 10.8 GiB，超过当前 `/home` 剩余的 **6.7 GiB**。
  - 当前系统内存 `available` 为 5.7 GiB（Swap 6.9 GiB 空闲），子进程精确 `pixel_auroc` 仍需按类运行并及时归还内存。
- 阻塞/下一步：等待学生确认配置（是否将 `save_every` 调为 `40`、以及 `--runs-dir` / `maps/` 归档或 `save_raw_maps` 方案）并批准后，再执行 `plan` → `lock --confirm-plan` → `train` → `seal-checkpoints` → `evaluate` → `ablation`。

---

## SimpleNet 分支实现与离线测试（2026-12-07，`feat/simplenet`）

- 状态：DONE（代码、配置、单元测试与文档更新完成）；真实数据训练与正式评测 `NOT_RUN`（等待学生确认 `docs/EXPERIMENT_PLAN.md` 中的参数后执行 `--stage lock --confirm-plan`）。
- 新建分支：`feat/simplenet`（切自 `main` `9053b31`）。
- 新增/修改文件：
  - 核心包：`simplenet/__init__.py`、`simplenet/config.py`、`simplenet/model.py`、`simplenet/losses.py`、`simplenet/anomaly_map.py`、`simplenet/locking.py`、`simplenet/trainer.py`、`simplenet/evaluator.py`
  - 配置与脚本：`configs/simplenet.yaml`、`scripts/simplenet_train.py`、`scripts/simplenet_evaluate.py`、`scripts/simplenet_run_all.py`、`scripts/simplenet_summarize.py`；微调 `scripts/visualize.py` 以兼容有符号连续异常图色标
  - 测试：`tests/test_simplenet_config.py`、`tests/test_simplenet_model.py`、`tests/test_simplenet_loss_and_map.py`、`tests/test_simplenet_trainer_and_eval.py`、`tests/test_simplenet_cli.py`
  - 文档：`PROJECT_README.md`、`PROGRESS.md`、`docs/EXPERIMENT_PLAN.md`、`docs/SOURCES.md`、`docs/AI_USAGE.md`、`docs/REPORT_OUTLINE.md`
- 实际命令与验证结果：
  - `uv run --locked --no-sync python -m pytest tests/test_simplenet_*.py -q` → **24 passed in 7.57s**
  - `uv run --locked --no-sync python -m pytest -q` → **212 passed in 27.22s**（包含原有 STFPM 188 项 + SimpleNet 24 项，全部离线/人工 fixture）
  - `uv run --locked --no-sync python check_metrics.py` → **Ran 8 tests, OK**
  - `uv run --locked --no-sync python example_metrics.py` → Image AUROC 1.0000 / Pixel AUROC 0.8000
  - 四个 SimpleNet CLI 脚本 `--help` 均正常退出 0；环境特征形状检查确认 `wide_resnet50_2` 在 `320×320` 下 `layer2` 为 `(B,512,40,40)`、`layer3` 为 `(B,1024,20,20)`，拼接为 1536 维，可训练参数 3,936,256（Adapter 2,359,296 + Discriminator 1,576,960）。
- 依赖变更：无（复用 `pyproject.toml` 与 `uv.lock` 现有依赖，未改 `metrics.py`）。
- 阻塞/待办：
  - `~/.cache/torch/hub/checkpoints/` 目前仅缓存 `resnet18-f37072fd.pth`，尚未下载 `wide_resnet50_2-95faca4d.pth`。
  - 未触碰真实 MVTec AD 测试集或 mask；正式训练与评测前需先由学生审阅并锁定 `configs/simplenet.yaml`（含 `noise_std=0.015`、`gaussian_sigma=0.0` 及 `gaussian_smoothing` 消融）。

---

## P8 — 可视化与交付材料（2026-12-03）

- 状态：IN_PROGRESS；可视化入口、复现说明、来源、AI 使用说明和报告骨架已准备，等待学生核对案例及最终报告。
- 修改：新增 `scripts/visualize.py`、`tests/test_visualize.py`、`PROJECT_README.md`、`docs/REPORT_OUTLINE.md`、`docs/SOURCES.md`、`docs/AI_USAGE.md`；更新本文件及实验计划。未改依赖和评分代码。
- 命令：`uv run --locked --no-sync python -m pytest -q` → 188 passed in 17.31s；`uv run --locked --no-sync python check_metrics.py` → 8 tests OK；`uv run --locked --no-sync python example_metrics.py` → 人工示例 1.0000 / 0.8000。
- 可视化测试仅使用人工 fixture；展示图从已有原始 map 生成，所选样本使用共享色标，缺图提示可能已归档，拒绝覆盖已有展示文件。未重新训练或评测。
- 风险：新增 `scripts/visualize.py` 进一步改变锁定源码快照，源码门禁仍不通过；未重锁或绕过。数据隔离违规历史、资源门槛与权重哈希缺失等限制保留在报告骨架。最终 Word、案例解释及学生复核尚未完成，项目不可宣称整体完成。
- 记录时 `python` 未在 shell PATH 中，改用 `python3` 写入文档；与项目测试环境无关。

## 数据隔离与锁定源码复核（2026-12-03）

- 在正式评测已经完成、学生明确要求审查后，只读比较 bottle 的 209 张 `train/good` 与 83 张 `test` 图：逐文件 SHA-256 完全重复 0 对，解码 RGB 像素 SHA-256 完全重复 0 对，跨集合硬链接 0，对应文件符号链接 0。没有读取 mask、进行模型推理或据结果选择配置；该检查不能排除近重复图、其他类别或历史数据变更。
- 审核历史：P3g 曾在锁定前用 6 类真实 mask 抽样验证像素指标，违反开发阶段数据隔离；P1c 曾枚举真实测试结构及 mask 文件类型。记录未证明这些数据进入训练或影响配置，但也不足以排除人为影响，须在报告中披露。
- 从锁定文件记录的 Git 提交 `daaee27e434c6610864c8a5e1e1250f70e021171` 重建 `stfpm/` 与 `scripts/` 的 Python 快照，SHA-256 为 `07983c31f87adffee015b1898f0fe10ce50d437508f87e767c99683932cb155e`，与锁定文件完全一致。对比当前提交，训练/评测代码、配置、依赖和课程指标无变化；该快照范围内仅新增 `scripts/summarize.py`，其他变化是对应测试和文档。当前快照哈希为 `b42b96ea5a3e31bb27bb2ddf9e94c0c4d6e0ec2f88b005ec4cca039609c9ee42`，故 `verify_lock` 的源码门禁不通过。
- 独立检查全部 15 类：实际 checkpoint 哈希与冻结清单及各 metrics 记录均一致，训练配置哈希一致；清单记录的 lock 哈希与 lock 文件一致；从各类 metrics 重算两个宏平均与 summary 完全一致。汇总脚本的锁定检查仅验证清单与锁定文件的哈希关系，不能代替完整源码或各 checkpoint 校验。
- bottle checkpoint 记录预训练 Teacher 标识，但未记录 Teacher 权重哈希及代码版本；数据文件也没有训练时内容清单，不能独立证明当时权重和数据内容。无源码、实验配置或依赖修改；本次仅修改 `PROGRESS.md`。

## bottle Image AUROC 审查（2026-12-03）

- 审查已有 `prediction_index.csv`、保存的 83 张原始异常图、子进程请求、课程指标、训练及评测代码；未重新推理，也未读取真实测试图或 mask。
- 20 张正常图得分范围 0.003990863915532827–0.01377407368272543；63 张异常图范围 0.015340239740908146–0.16345715522766113。1260 对正常/异常图中逆序 0、并列 0；课程 `image_auroc` 重算为 1.0。83 个 sample_id 唯一，标签与目录相符，保存分数均等于对应 map 的最大值，子进程请求中的标签及分数与索引一致。
- bottle 训练记录：50 epochs、650 次优化器更新、0 次跳过；checkpoint 文件哈希与 metrics 记录一致。静态检查未发现会导致该 1.0 的评分或数据流错误；无法仅凭现有产物证明数据内容完全无泄漏或排除所有历史操作。
- 测试：`uv run --locked --no-sync python -m pytest -q tests/test_data.py tests/test_evaluation.py tests/test_anomaly_map.py tests/test_loss.py tests/test_model.py` → 93 passed。直接调用 `uv run --locked --no-sync pytest ...` 因无法导入项目模块而在收集阶段失败；改用 `python -m pytest` 后通过。
- 既有风险：实验锁定后的源码快照已发生变化，`verify_lock` 源码校验不通过，详见本文件 P7 记录；既有正式评测及锁定前资源门槛的历史问题未因本次审查消除。修改文件：`PROGRESS.md`；未修改实验代码或依赖。

# PROGRESS.md — STFPM 工业异常检测课程项目

## P7 消融与汇总（2026-12-03，本轮）

- 状态：P7 完成（必做消融 + 主结果汇总）。P8 仍缺 `scripts.visualize` 与报告文档。
- 执行命令（真实运行，exit 0）：
  ```bash
  uv run --locked --no-sync python -u -m scripts.run_all --stage ablation --config configs/stfpm.yaml --data-root dataset1 --experiment-id stfpm_base --device cuda
  uv run --locked --no-sync python -m scripts.summarize --experiment-id stfpm_base
  uv run --locked --no-sync python -m pytest -q
  ```
- 消融结果（复用冻结基线 checkpoint，仅推理层改为 `layer2`；变化量 = 消融 − 同类别基线，未舍入）：

  | 类别 | Image AUROC | ΔImage | Pixel AUROC | ΔPixel | 推理 s | 评分 s |
  |---|---:|---:|---:|---:|---:|---:|
  | bottle | 0.989683 | -0.010317 | 0.984309 | -0.001633 | 2.03 | 14.85 |
  | carpet | 0.912119 | -0.004013 | 0.961029 | -0.023673 | 4.16 | 32.04 |
  | screw | 0.767165 | -0.108629 | 0.976026 | -0.010436 | ~3.6 | ~35 |

  三项两指标均下降：本配置下三层乘积融合不劣于仅 layer2。只检验推理端，不能外推到多尺度训练本身。
- 消融复验：三类 `prediction_index.csv` 与基线 sample_id 集合完全一致；用课程函数从保存 `.npy` + mask 重算 image/pixel，**三项逐位相等**；`metrics.json` 的 `layers=[layer2]`、`ablation_config_sha256=cb4a0697…`（与锁定一致），`checkpoint_sha256` 等于清单。
- 汇总产物：新增 `scripts/summarize.py`（只读真实 `metrics.json`，15 类齐全才出宏平均，缺类标 `INCOMPLETE`）与 `tests/test_summarize.py`（6 项）。生成 `runs/stfpm_base/results.csv`、`summary.json`、`results.md`：**宏平均 Image 0.8869 / Pixel 0.9608（4 位）**，`raw_maps_retained=true`、归档 null，锁定清单校验通过。全部测试 **187 passed**。
- 必须记录的副作用：`summarize` 在 `scripts/` 下，而锁定源码快照覆盖整个 `scripts/`，因此现在 `verify_lock` 的**源码检查**会报“源码已变化”（`scripts.evaluate` 因此退出 2）。未为绕过门禁而重新锁定或改哈希逻辑。已核实冻结证据不依赖该哈希：`checkpoint_manifest.lock_sha256` 仍等于当前锁定文件、`metrics.py` 哈希未变、三份消融 checkpoint 哈希与清单一致；`verify_lock(..., check_source=False)` 与三类 `verify_checkpoint_manifest` 均通过。这是本轮新增文件的真实代价，需在报告中说明。
- 磁盘：消融 `maps/` 约 1.37 GiB（bottle 257M / carpet 469M / screw 641M），当前可用约 10 GiB。
- 修改文件：新增 `scripts/summarize.py`、`tests/test_summarize.py`；更新 `PROGRESS.md`、`docs/EXPERIMENT_PLAN.md`。无依赖变更。
- 下一项：实现 `scripts.visualize`（消费已有预测与图），随后进入 P8（报告、来源与 AI 使用说明）。

## P5 / P6 复核与磁盘产物核对（2026-12-03，本轮）

- 状态：P5 DONE，P6 DONE；**磁盘上已存在全部 15 类的正式评价产物，本轮完成独立复核**。此前“未进行正式评价”的记录已被磁盘产物推翻，下文历史条目保留原样。
- 时间线（文件 mtime）：`experiment_lock.json` 12-02 23:19 → 15 类训练 23:23–23:55 → `checkpoint_manifest.json` 12-03 00:33 → 15 类 `metrics.json` 00:36–00:54。即评价发生在清单冻结之后，符合门禁顺序。
- 本轮未重新推理、未读取训练数据像素，只做只读核对：
  - `verify_lock`（含 metrics 哈希、源码快照）通过；15 类 `verify_checkpoint_manifest` 全部通过；15 类 `last.pt` 与清单 SHA-256 一致。
  - 15 类 `prediction_index.csv` 的 sample_id 集合与 `MVTecEvalDataset` 枚举结果**完全一致**（1725 张，正常 467 / 异常 1258），逐条 label、原尺寸、mask 相对路径一致；`maps/**/*.npy` 全部为 float32 且形状等于原尺寸；文件数与索引行数一致。
  - 每类 `metrics.json` 的 `checkpoint_sha256` 等于清单哈希、`n_train` 等于 `train_summary.json`、`n_test_good/anomaly` 等于课程手册值。
  - 用独立脚本从已保存的 `.npy` + 真实 mask 重新调用课程 `metrics.image_auroc/pixel_auroc`，15 类 image 与 pixel **逐位相等**（例如 bottle 1.0/0.9859415095548543，transistor 0.8391666666666666/0.7905931328581726）。课程 `metrics.py` SHA-256 仍为 `23c3f1e9…36d7`，与锁定一致。
  - 从 `prediction_index.csv` 的 image_score 重算 image AUROC：15 类逐位相等；抽查 3 张 `map_max == image_score`（评分取恢复原尺寸后的 max）。
  - 全部 `subprocess/result.json` 的 `image_auroc/pixel_auroc/n_samples` 与 `metrics.json` 一致，`pixel_auroc_backend=course_metrics`；临时 `pixel_maps/`、`pixel_masks/` 已清理。
- 结果（未舍入，先平均后舍入）：**宏平均 Image AUROC = 0.886872，Pixel AUROC = 0.960821**（15 类等权）。逐类结果见 `docs/EXPERIMENT_PLAN.md` 的主结果表。
- P5 收敛证据补齐：对 15 类各固定 8 张 `train/good`（seed 42 抽样），用 epoch 10 / 30 / 50 checkpoint 计算特征差异总和，**15 类全部单调下降**（如 bottle 0.2082→0.1141→0.1057，toothbrush 0.6592→0.3038→0.2723），无 NaN/Inf；`train.csv` 后半程（41–50 轮均值相对 31–40 轮）下降 2.85%–4.60%，无持续振荡。该诊断只用训练数据，未进入指标。
- 产物补充（仅展示，不参与评分）：为每类生成 `figures/loss.png`（来自真实 `train.csv`）；从已保存预测与原图渲染 bottle/carpet/screw 各 4 例的 原图 / GT mask / 原始热图 / 叠加图，热图直接使用未归一化的原始 float32 map 与共享色标。
- 未完成（截至 P5/P6 复核时）：P7 的**必做消融 `single_scale_inference`** 当时尚未执行；`scripts.summarize` 与 `scripts.visualize` 当时尚未实现。上述项已由本文件顶部 P7 条目推进（消融与 summarize 已完成）。原始 map 已本地保留（约 6.1 GiB），耗时/显存逐类数据已复核。
- 修改文件：`PROGRESS.md`、`docs/EXPERIMENT_PLAN.md`；无依赖变更，无源码改动（源码哈希仍与锁定一致）。

## P5 / P6 完成与 checkpoint 清单冻结（2026-12-03）

- 状态：P5 DONE，P6 DONE；正式评测资源仍 BLOCKED。此前 P6 启动和未冻结的条目是历史状态。
- 复核：通过 `load_config`、`verify_lock`、`verify_checkpoint_identity` 及逐类读取 `train_summary.json`、`train.csv`、`checkpoints/last.pt`、`config.resolved.yaml` 和 `env.json`；15 类均完成 50 轮，合计 11,050 次有效更新、0 次跳过，各类训练计时之和 2127.62 秒。
- 命令：`uv run --locked --no-sync python -m scripts.run_all --stage seal-checkpoints --config configs/stfpm.yaml --data-root dataset1 --experiment-id stfpm_base`；随后使用 `verify_checkpoint_manifest` 逐类校验。
- 结果：`runs/stfpm_base/checkpoint_manifest.json` 已冻结，15 类 checkpoint 哈希全部通过；清单 SHA-256 `f748aaeac8fcfc0ffa4e431447d6a6fc9ef1b8100f00d801ff243cab87da20ed`。
- 资源：`free -h` 显示可用内存约 9.7 GiB、`df -h .` 显示可用磁盘约 18 GiB；历史合成压测峰值约 8.19 GiB，仍超过可用内存的 60%，不声称正式评分资源已通过。本次未读取真实测试图或 mask，未进行正式评价。修改 `PROGRESS.md`、`docs/EXPERIMENT_PLAN.md`；无依赖变更。

## P4 / P5 产物复核（2026-12-03）

- P4：DONE。核对 `runs/p4_smoke_b16/bottle/train_summary.json` 与 `runs/p4_smoke_b32/bottle/train_summary.json`：均为仅用正常训练图的 1 epoch、`smoke_only=true`，分别完成 13 和 6 次有效更新，显存和耗时见下方 P4 记录；正式锁定 batch 16。
- P5：按第 12 节阶段门槛 DONE。核对 bottle 预实验 `train_summary.json` 和 `train.csv`：50 轮、650 次有效更新、0 次跳过，loss 从 1.193712 降至 0.107486，后期下降趋缓；这是 bottle 的正常训练损失证据，不代表所有类别或测试表现。既有记录表明学生已要求启动正式训练，方案已锁定。
- 执行：`uv run --locked --no-sync python` 调用 `stfpm.config.load_config` 和 `stfpm.locking.verify_lock` 并读取上述 JSON/CSV。实际输出：lock verification PASS；训练配置 SHA-256 `f759519c8997b85749b7c056fb24c1024b3bb7ca35f37b6916fca9fc9e55e288`，单层推理消融 SHA-256 `cb4a0697817ec644775f3f50035383b60bfbce492921e8e08e316a1984df811a`，二者分离。
- 评测资源仍 BLOCKED：既有合成压测的峰值超过可用内存 60%，须解决后复测；这不改变 P5 锁定已完成的事实。P6 checkpoint 清单尚未冻结，本次不执行 P6/P7，也未读取真实测试图或 mask。修改文件：`PROGRESS.md`；无依赖变更。

## P5 评分内存复测与保存方案

- 状态：压测完成，正式评分资源 BLOCKED。学生选择本地保留 `.npy`；详见 `docs/EXPERIMENT_PLAN.md`。
- 命令：`free -h`、`df -h .`、`uv run --locked --no-sync python -m scripts.memory_bench --json`。
- 实际结果：运行前可用内存约 9.2 GiB，磁盘可用约 18 GiB；合成 160×1024×1024 课程 Pixel AUROC 成功，峰值 RSS 8,797,761,536 bytes（约 8.19 GiB），约占运行前可用内存 89%，超过 60% 门槛。子进程退出后父进程 RSS 下降 22,257,664 bytes。脚本的 84.7% 使用 worker 结束时的可用内存。
- 原始图尚未产生；保留策略为本地原尺寸 float32 `.npy`，不另指定归档。无依赖变更，无真实测试推理。

## P5 收尾与 P6 状态核对（2026-12-03）

- P5 状态：部分完成，评分内存资源 BLOCKED；锁定已发生，详见 `docs/EXPERIMENT_PLAN.md`。本次未读取真实测试图或 mask。
- 命令：`free -h`、`df -h .`，以及使用 `stfpm.locking.verify_lock` 校验 `runs/stfpm_base` 并读取各类 `train_summary.json`。
- 实际结果：锁定校验通过；15 类各完成 50 轮，总计 11,050 次有效更新、0 次跳过，各类训练计时之和 2127.62 秒。当前可用 RAM 约 8.3 GiB，磁盘可用约 18 GiB。
- 历史课程评分函数的 7,878 MiB 峰值超过当前可用 RAM 的 60%，故本次未重复大规模压测，正式评测资源尚未通过。原始 map 长期保存或归档位置待定；checkpoint 清单尚未冻结。
- 修改文件：`PROGRESS.md`、`docs/EXPERIMENT_PLAN.md`；依赖变更：无。下一项：解决评分内存条件、复测课程函数，并明确原始 map 的保存策略。

## P6 — 正式训练启动

- 状态：IN_PROGRESS。学生明确要求检查内存后启动全部类别训练。
- 启动前系统可用 RAM 9.2 GiB，GPU 空闲 7792 MiB，磁盘可用 20 GiB。课程 Pixel AUROC 历史峰值 7878 MiB，超过当前可用内存的 60%；正式评测资源仍需解决和复测。
- 执行 `uv run --locked --no-sync python -m scripts.run_all --stage lock --confirm-plan --config configs/stfpm.yaml --data-root dataset1 --experiment-id stfpm_base`，锁定自检通过。按学生明确要求先启动训练，评分资源复测在锁定后、正式测试前完成。
- 执行 `uv run --locked --no-sync python -u -m scripts.run_all --stage train --config configs/stfpm.yaml --data-root dataset1 --experiment-id stfpm_base --device cuda`。已观察 carpet 第 1/50 epoch，loss 1.156253、17 次更新。其余类别完成状态待核实。

## P5 — bottle 预实验与正式方案准备

- 状态：IN_PROGRESS；评分内存资源 BLOCKED，正式方案尚未确认和锁定。
- 命令：`uv run --locked --no-sync python -m scripts.train --config configs/stfpm.yaml --data-root dataset1 --category bottle --experiment-id p5_pilot_bottle --device cuda`；`uv run --locked --no-sync python -m scripts.run_all --stage plan --config configs/stfpm.yaml --data-root dataset1 --experiment-id stfpm_base`。
- 结果：50 epochs，650 次更新、0 次跳过，116.30 秒，末轮 loss 0.107486；曲线及统计见 `docs/EXPERIMENT_PLAN.md`。生成 `runs/stfpm_base/experiment_plan.json`，未锁定。
- 当前可用 RAM 约 2.9 GiB，历史课程评分函数峰值 7,878 MiB，本次未运行高内存压测。预实验 checkpoint 的 `smoke_only=false`，仅可用于诊断，不可当作正式 checkpoint。
- 下一项：解决评分资源并复测，补齐资源和保存策略，学生审阅完整方案后锁定。

> 本文件记录每个阶段的**实际**执行情况：命令、真实输出、产物、检查结果、阻塞与下一步。
> 未实际运行的内容一律标记 `NOT_RUN`；被阻塞的标记 `BLOCKED`。

## P0 — 阅读材料、仓库审计、环境检查

- 状态：DONE
- 依赖审批：学生已批准 P0 末尾的依赖方案（Python 3.12、torch 2.9.1+cu128、torchvision 0.24.1+cu128 及 PyPI 其余包）。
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

## P1a — 项目环境（uv）

- 状态：DONE
- 修改文件：`pyproject.toml`（新增）、`.python-version`（新增，`3.12`）、`uv.lock`（新增）、`PROGRESS.md`
- 执行命令：
  ```bash
  uv python pin 3.12          # -> .python-version = 3.12（uv 本地已有 3.12.16，无下载）
  uv sync                     # 按 pyproject.toml 解析并安装
  uv run python -c "...torch cuda check..."
  uv run python check_metrics.py
  uv run python example_metrics.py
  uv run python -c "resnet18 前向，核对每层形状"
  du -sh .venv
  ```
- 依赖变更（**学生已批准**）：
  - `torch==2.9.1+cu128`、`torchvision==0.24.1+cu128`，索引 `https://download.pytorch.org/whl/cu128`（`[tool.uv.index]` explicit）
  - `numpy 2.5.5`、`pillow 13.0.0`、`scikit-learn 1.9.1`、`pyyaml 6.0.4`、`matplotlib 3.11.2`、`tqdm 4.70.1`
  - dev：`pytest 9.2.0`
  - 附带解析：`scipy 1.18.1`、`triton 3.5.1`、`nvidia-*cu12 == 12.8.*`、`sympy 1.14.0` 等
- 实际输出与产物：
  - `uv sync` 成功；`.venv/` 实测 **6.9 GiB**（含 CUDA 运行时），`~/.cache/uv` 12 GiB。
  - `uv run python`：Python 3.12.16；torch **2.9.1+cu128**，CUDA runtime **12.8**，`torch.cuda.is_available() -> True`；
    GPU `NVIDIA GeForce RTX 4060 Laptop GPU`，capability `(8, 9)`，`total_memory 7.62 GiB`；一次 GPU 矩阵乘通过。
  - `torchvision 0.24.1+cu128`；`ResNet18_Weights.IMAGENET1K_V1` 的 URL 为
    `https://download.pytorch.org/models/resnet18-f37072fd.pth`（本机权重缓存**尚不存在**，P4 首次训练时自动下载）。
  - 课程自检在项目环境内复跑：`check_metrics.py` 8/8 OK；`example_metrics.py` 输出 1.0000 / 0.8000。
  - 形状契约实测（batch=2，320×320）：conv1→160²、maxpool→80²、`layer1` **(2,64,80,80)**、
    `layer2` **(2,128,40,40)**、`layer3` **(2,256,20,20)**，与 AGENTS.md §3.1 一致。
- 检查结果：环境可重建（`pyproject.toml` + `uv.lock`），未升级驱动/系统 CUDA，未使用 `pip install`。
- 配置变更及理由：无。
- Git 提交：`git log --grep "Set up uv environment with CUDA torch"`（与 `pyproject.toml`、`.python-version`、`uv.lock` 同属一次原子提交；不硬编码哈希，避免后续 amend 失效）
- 阻塞/风险：无。`.venv/` 与缓存已被 `.gitignore` 覆盖。
- 下一项：P1b 数据模块、配置解析、CLI 骨架与数据隔离单元测试。

## P1b — 数据模块、配置、CLI 与数据隔离测试

- 状态：DONE
- 修改文件：
  - 新增 `stfpm/__init__.py`、`stfpm/constants.py`、`stfpm/data.py`、`stfpm/config.py`
  - 新增 `configs/stfpm.yaml`
  - 新增 `scripts/__init__.py`、`scripts/check_data.py`
  - 新增 `tests/test_data.py`、`tests/test_config.py`、`tests/test_cli.py`
- 执行命令：
  ```bash
  uv run python -m pytest tests/ -q
  uv run python check_metrics.py
  uv run python -m scripts.check_data --data-root dataset1 --split train --category bottle
  uv run python -m scripts.check_data --data-root dataset1 --split train --all
  ```
- 实际输出与产物：
  - `pytest`：**48 passed**（数据 24、配置 20、CLI 4）。测试全部用 `tmp_path` 构造，不读真实数据。
  - `check_metrics.py` 仍 8/8 OK（课程评分器未改动）。
  - `check_data --category bottle`：`n_train_good=209`，`sizes={'900x900': 209}`，`tensor=[3, 320, 320]`。
  - `check_data --all`：15 类全部 `[OK]`，逐类数量与课程手册一致（合计 3629）；原尺寸
    1024×1024 / 1000×1000 / 900×900 / 840×840 / 800×800 / 700×700 均按原值报告；
    grid/screw 灰度图读出后张量为 `[3, 320, 320]`。
- 检查结果（对应 AGENTS.md §10）：
  - 数据隔离：训练集只枚举 `train/good`；fixture 中放置 `test/`、`bad_decoy/`、另一类别、非 PNG 文件、越界符号链接，前两者不被读取，后三者报错。
  - 数据身份：不同缺陷目录同名 `000.png` 各自对应独立 mask；正常图 mask 为全零且 `mask_path=None`；缺 mask、孤立 mask、尺寸不符、未知 sample_id 均报错。
  - 原尺寸：非方形 `(7,9)`/`(6,8)` 正确保留 `(H,W)`；灰度图转 3 通道。
  - mask 取值：bool / 0-1 / 0-255 归一为同一 bool 数组；2、51、128、200 等中间灰度被拒；浮点 dtype 被拒。
  - 预处理后端：固定像素回归测试证明 PIL 双线性结果复现、且与 torch 双线性不一致（PIL `[[31,56],[106,131]]` vs torch `[[20,50],[110,140]]`）。
  - 配置：`layer_weights`/`gaussian_sigma`/未知字段报错；训练哈希不含 `eval`/`ablation`，消融哈希含推理规则且逐消融不同；override 先合并后校验与哈希；`effective()` 写出 AdamW 的 `eps=1e-8/amsgrad=False/maximize=False`、CosineAnnealingLR 的 `T_max=epochs/eta_min=min_lr`。
- 配置变更及理由：`configs/stfpm.yaml` 按 AGENTS.md §4.2 建立；`ablation` 写成列表，包含必做消融
  `single_scale_inference`（bottle/carpet/screw，仅 `layer2` 推理，复用基线 checkpoint）。
- 依赖变更：无（P1a 已批准的依赖足够）。
- Git 提交：`git log --grep "Add data module, config validation"`（与本记录同属一次原子提交；不硬编码哈希，避免后续 amend 失效）
- 阻塞/风险：
  - `MVTecEvalDataset` 已实现但尚未接入正式评测门禁（P3）；`drop_last` 丢弃样本数、子进程评测等留待 P3。
  - 配置中 `eval.batch_size=8`、`train.batch_size=16` 仍是待 P4 实测锁定的值。
- 下一项：P2 网络、损失、异常图模块与对应单元测试（CPU 可验证部分）。

## P1c — 评审修复（数据隔离、评测 collate、配置边界、PROGRESS 哈希）

- 状态：DONE（已合入 main：`b92f93e`；评审修复分支与 worktree 已删除）
- 修改文件：`stfpm/data.py`、`stfpm/config.py`、`scripts/check_data.py`、
  `tests/test_data.py`、`tests/test_config.py`、`tests/test_cli.py`、`PROGRESS.md`
- 执行命令：
  ```bash
  uv run python -m pytest tests/ -q
  uv run python -m scripts.check_data --data-root /home/nyans/Desktop/dl-assignment/dataset1 --category grid
  uv run python -m scripts.check_data --data-root /home/nyans/Desktop/dl-assignment/dataset1 --all
  ```
- 实际输出与产物：
  - `pytest`：**67 passed**（数据 35、配置 27、CLI 5；较 P1b 新增 19 项回归测试）。
  - `check_data --category grid`：`image_modes={'L': 264}`，`tensor=[3, 320, 320]`。
  - `check_data --all`：15 类全部 `[OK]`，exit code 0。
  - 合入 main 后复核（主工作树、当前依赖）：`pytest` **67 passed**；`check_metrics.py` 8/8 OK；
    `example_metrics.py` 1.0000 / 0.8000。
  - 真实数据只读核对：15 类 `MVTecEvalDataset` 结构枚举合计 **1725** 张测试样本
    （正常 467 / 异常 1258），与课程手册一致；`find .../ground_truth ... | file` 显示 **1258** 个
    真实 mask 全为 8-bit 灰度（模式 `L`），兼容新收紧的单通道校验；grid/screw/zipper 原图为 `L`，
    其余 12 类为 `RGB`。此轮未解码任何测试图像像素或 mask 像素。
- 修复项（对应评审意见）：
  1. **PROGRESS 哈希**：P1a/P1b 的 `3971290`/`8cb03bd` 来自 amend 前的悬空提交，已改为按主题
     `git log --grep` 检索，不在提交内部硬编码未定稿哈希。
  2. **评测 DataLoader**：新增 `collate_eval_batch`，图像 `torch.stack`、metadata 保留为
     `list[EvalMetadata]`；新增 DataLoader batch=2 测试。默认 collate 的 `TypeError` 不再出现。
  3. **目录级软链接隔离**：新增 `_expect_resolved`，类别目录、`train`、`train/good`、`test`、
     各缺陷目录、单个图像/mask 文件都必须解析到约定位置；只允许数据根目录本身是软链接。
     新增 5 项测试（train/good、train、category、test 软链接 + root 本身为软链接可用）。
  4. **ground_truth 结构**：只允许 test 中存在同名缺陷目录的子目录；拒绝 `good/`、
     非 `*_mask.png` 文件、嵌套子目录、无对应 test 目录的 mask；新增 4 项测试。
  5. **消融层测试**：新增 `test_ablation_layer_must_be_a_trained_layer`（model.layers 少
     layer3 时触发“不在训练层”分支）。
  6. **配置边界**：
     - `apply_overrides` 先为消融条目补齐 `fusion`/`reuse_baseline_checkpoint` 默认值，
       省略字段时 `ablation.0.fusion=mean` 可用。
     - `experiment.seed` 限制为 `[0, 2**32)`；`train.min_lr <= train.learning_rate`。
     - 跨层融合只接受 `product`/`mean`，移除未定义的 `max`。
     - 列表下标校验改为 ASCII 数字，非 ASCII 数字抛 `ConfigError`。
     - `Config` 内部递归冻结（`MappingProxyType` + tuple），属性返回深拷贝；
       `effective()` 返回独立副本。新增不可变性测试。
  7. **其余建议**：`load_mask` 要求单通道（`1`/`L`），拒绝 RGBA 等会被截断的模式；
     `check_data` 报告原始 `image_modes`；新增 `--all` 的 CLI 测试。
- 配置变更及理由：无配置文件改动；`eval.fusion` 可选值收紧为 `product|mean`。
- 依赖变更：无。
- Git 提交：`git log --grep "Harden data isolation and config validation"`（先在 worktree 分支完成，经学生复核后合入 main；不硬编码哈希）
- 阻塞/风险：
  - 评审提到的 `psutil` 尚未加入；P3 内存压测如需它，会先按 §0.2 单独申请依赖审批。
  - `eval.max` 若将来确需跨层 max 融合，应先在 EXPERIMENT_PLAN 登记再扩展配置。
- 下一项：P2 模型/损失/异常图。

## P2a — 模型：ResNet18 trunk、Teacher、Student

- 状态：DONE
- 修改文件：新增 `stfpm/model.py`、`tests/test_model.py`；`PROGRESS.md`
- 执行命令：
  ```bash
  uv run python -m pytest tests/test_model.py -q
  uv run python -m pytest tests/ -q
  ```
- 实际输出与产物：
  - `tests/test_model.py`：**11 passed**。全仓 `pytest`：**78 passed**。
  - 首次运行下载 `resnet18-f37072fd.pth`（46.8 MB）到 `~/.cache/torch/hub/checkpoints/`，
    来源为 torchvision `ResNet18_Weights.IMAGENET1K_V1`。
  - 实测：Teacher 可训练参数 **0**，`eval()` 后即使父模块 `train()` 仍全部 eval；
    Student 可训练参数 **2,782,784**（截断 trunk，小于完整 ResNet18）。
  - 实测 Teacher 的 BN buffer 与完整 ImageNet 模型逐一相等（`bn1.running_mean`、
    `layer3.1.bn2.running_var`），确认预训练权重真实加载而非随机。
  - 320×320、batch=2 前向：`layer1 (2,64,80,80)`、`layer2 (2,128,40,40)`、`layer3 (2,256,20,20)`。
- 检查结果（AGENTS.md §10）：
  - 特征形状、层名、无 layer4/avgpool/fc 均通过；
  - Teacher 冻结：`requires_grad=False`、无梯度图、`model.train()` 后仍 eval；
  - Student 随机初始化（两次构造 conv1 权重不同）且可训练；
  - 预训练 Teacher 拒绝退回随机权重：`Teacher.pretrained()` 下载失败直接抛错；
    随机 Teacher 仅通过 `Teacher.random_for_test()` 构造，`source="random/unit-test-only"`。
- 配置变更及理由：无。
- 依赖变更：无。
- Git 提交：`git log --grep "Add ResNet18 trunk with frozen teacher"`（随本记录提交；不硬编码自身哈希）
- 阻塞/风险：
  - 预训练权重来自网络缓存；训练时若缓存缺失且无网络，会按 §3.1 中止而非退回随机 Teacher。
- 下一项：P2b `losses.py`（逐位置 L2 归一化特征差异 + 逐层分项损失）。

## P2b — 特征匹配损失

- 状态：DONE
- 修改文件：新增 `stfpm/losses.py`、`tests/test_loss.py`；`PROGRESS.md`
- 执行命令：
  ```bash
  uv run python -m pytest tests/test_loss.py -q
  # 真实模型 + 合成输入冒烟（随机 Teacher，仅验证数学与梯度）
  ```
- 实际输出与产物：
  - `tests/test_loss.py`：**12 passed**。
  - 合成输入冒烟（随机 Teacher + 随机 Student，320×320，2 张图，AdamW lr=1e-3）：
    初始总损失 1.7254，5 步后 1.4143；逐层均下降；Teacher 无梯度、Student 已更新。
  - 逐层分项之和与总损失在 tensor 层面**完全相等**（`1.6095638275146484`），
    不是近似相等。Python 浮点求和显示差异只是 `float()` 转换舍入，不是实现问题。
- 检查结果（AGENTS.md §10）：
  - 相同非零特征差异为 0；零向量无 NaN；正交单位向量差异为 1；
  - 与手工「通道 L2 归一化后平方差的一半、通道求和」逐元素一致；
  - 验证未退化为 `MSELoss(reduction="mean")`（后者会额外除以通道数）；
  - `stfpm_loss` 对层顺序不敏感；梯度只到 Student；half 输入在 FP32 计算。
- 配置变更及理由：无。
- 依赖变更：无。
- Git 提交：见 `git log --grep "Add normalised feature matching loss"`（随本记录提交）
- 阻塞/风险：无。
- 下一项：P2c `anomaly_map.py`（逐层插值、乘积融合、原尺寸恢复、max 评分）。

## P2c — 异常图融合、原尺寸恢复与评分

- 状态：DONE
- 修改文件：新增 `stfpm/anomaly_map.py`、`tests/test_anomaly_map.py`；`PROGRESS.md`
- 执行命令：
  ```bash
  uv run python -m pytest tests/test_anomaly_map.py -q
  uv run python -m pytest tests/ -q
  # 真实模型特征上的异常图冒烟（随机 Teacher，仅验证形状/数值链路）
  ```
- 实际输出与产物：
  - `tests/test_anomaly_map.py`：**12 passed**；全仓 **102 passed**。
  - 随机 Teacher/Student、batch=2、320×320：融合图 `(2,1,320,320)` float32；
    恢复 1024²/700²/840²/900² 均返回对应形状的 float32 数组，score 为恢复后 max。
  - 实测（多通道随机特征）两段插值（20²→320²→原尺寸）与一步插值（20²→原尺寸）
    **不等价**：20→320→900 与 20→900 最大绝对差约 0.075；三层在 320² 乘积后恢复
    900² 与各层直插 900² 再乘积最大绝对差约 0.37（最大值 5.05 vs 5.36）。先前用
    C=1、t 全零的常数图得到的“完全相同”结论不成立，已在该阶段的测试修复中纠正。
- 检查结果（AGENTS.md §10）：
  - 常数差异图的乘积结果可手算；三层乘积与手工乘积一致；层序不改变乘积；
  - `fusion="mean"` 为算术平均（仅预登记消融使用），`"max"` 被拒绝；
  - 插值到模型输入尺寸、`align_corners=False` 明确验证；
  - 评分取恢复原尺寸后的 max，且不做 min-max、不截断、不改 float32；
  - 非法形状/NaN/Inf 输入被拒绝；不修改输入张量。
- 配置变更及理由：无。
- 依赖变更：无。
- Git 提交：见 `git log --grep "Add anomaly map fusion and restored scoring"`（P2d/P2e 的后续修复各自独立提交，见对应小节）
- 阻塞/风险：
  - 两段式顺序是项目固定定义，且在真实原尺寸下与一步式有可测差异，报告应说明这一点。
- 下一项：P3 训练器/评测器/CLI（人工 fixture 端到端、子进程 AUROC、内存压测）。

## P2d — 评审修复（插值结论、Teacher 加载、层名校验、死代码）

- 状态：DONE
- 修改文件：`stfpm/model.py`、`stfpm/losses.py`、`stfpm/anomaly_map.py`、
  `tests/test_model.py`、`tests/test_loss.py`、`tests/test_anomaly_map.py`、`PROGRESS.md`
- 执行命令：
  ```bash
  uv run python -m pytest tests/ -q
  # 复核插值差异
  uv run python -c "…两段 vs 一步，20→320→900、三层乘积…"
  uv run python -c "…Teacher.pretrained(check_hash=True, weights_only=True)…"
  ```
- 实际输出与产物：
  - 全仓 `pytest`：P2d 当时 **112 passed**；P2e 完成后 **116 passed**。
  - 插值复核：C=1 且 t 全零时差异图恒为 0.5（`torch.unique(d) == tensor([0.5000])`），
    原测试因此掩盖了差异。改用多通道随机特征后，20→320→900 与 20→900 最大差
    **0.0753**；三层乘积两段式与一步式最大差 **0.3696**（最大值 5.0475 vs 5.3564）。
  - Teacher 加载：`get_state_dict(check_hash=True, weights_only=True)` 正常返回 102 个键；
    构造只含 `conv1.weight` 的假权重时，`Teacher.pretrained()` 抛
    `RuntimeError: ImageNet 权重缺少 trunk 参数：[...]`，并确认拦截发生在调用
    `get_state_dict` 时实际传入了 `check_hash=True`。
- 修复项（对应评审意见）：
  1. 两段插值测试改为多通道非零三层特征 + `(900, 900)` 原尺寸，断言两段式与一步式
     差异 > 1e-3，并严格匹配两段式参考；`PROGRESS.md` 中错误结论已更正。
  2. `Teacher.pretrained()` 使用 `check_hash=True, weights_only=True`；加载前要求除
     `*.num_batches_tracked` 外所有 trunk 键都存在，缺失即报错；新增 monkeypatch 测试。
     （`forward` 的兜底检查在 P2e 进一步收紧为遍历所有子模块。）
  3. 删除损失测试中的死变量与错误对照，改为验证 `ours == C * (0.5 * mse_loss(t̂, ŝ))`
     且 `ours != 0.5 * mse_loss`。
  4. `stfpm_loss` 与 `fuse_anomaly_maps` 均拒绝重复层名；新增测试。
  5. `check_feature_shapes` 复用 `LAYER_INPUT_SHAPES`/`DEFAULT_IMAGE_SIZE`，先把
     `layers` 物化为 tuple（支持生成器），区分未知层/重复层/缺少层错误，并允许
     `model.layers` 子集；新增 batch=16 形状测试、父模块 `train()` 测试、BN buffer 不变测试。
  6. `restore_and_score` 直接取 `float(array.max())`，避免 CUDA 上二次同步；
     校验 `orig_hw`/`input_hw` 为正整数；补测 Inf。
  7. `tests/test_anomaly_map.py` 删除未使用的 `_constant_features`，补多层不同常量差异图
     的乘积/均值手算测试。
- 配置变更及理由：无。
- 依赖变更：无。
- Git 提交：见 `git log --grep "Fix interpolation, teacher loading and layer validation"`
- 阻塞/风险：无新增。
- 下一项：P3 训练器/评测器/CLI。

## P2e — 审查修复（类型契约、Student 联调测试、align_corners 覆盖、兜底检查）

- 状态：DONE
- 修改文件：`stfpm/anomaly_map.py`、`stfpm/model.py`、`tests/test_anomaly_map.py`、
  `tests/test_model.py`、`tests/test_loss.py`、`PROGRESS.md`
- 执行命令：
  ```bash
  uv run python -m pytest tests/ -q
  # 逐项复现：list input_hw、align_corners True/False 差异、bn1.train() 绕过
  ```
- 修复项（对应 Hydrogen 审查，已逐项实测核实）：
  1. `fuse_anomaly_maps` 现在使用 `_check_hw` 的返回值规范化 `input_hw`；此前传
     `list`（如 `config.data["image_size"]`）会因 `torch.Size != list` 误报尺寸不符。
     新增 `test_fusion_accepts_list_input_hw`。
  2. 新增 `test_student_backward_step_changes_weights`：随机 Teacher + Student，
     `stfpm_loss` → `backward` → AdamW `step`，断言 Student 权重真实变化、梯度有限、
     Teacher 参数与 BN buffer 完全不变，且 Teacher/Student 层名与形状一致。
  3. 收紧 `test_pretrained_teacher_rejects_incomplete_state_dict`：用伪造张量，
     不再触发真实权重下载；断言 `check_hash=True`、`weights_only=True` 实际传入。
  4. 新增 `test_first_stage_interpolation_uses_align_corners_false`：用 80/40/20→320
     的金字塔特征，先证明 True/False 差异 > 1e-3，再断言实现匹配 False。
  5. `Teacher.forward` 兜底改为 `any(m.training for m in self.modules())`；此前只查
     `trunk.training`，`trunk.bn1.train()` 可绕过并改写 BN 统计量（已复现）。
  6. `test_stfpm_loss_gradient_reaches_student_only` 中 `t` 改为 `requires_grad_(True)`，
     使 `t.detach()` 契约真正受保护。
- 未采纳：审查报告第 7 条（PROGRESS 提交不存在）是临时审查 worktree 的 detached
  HEAD 假象；真实仓库 P2 的 4 个提交均在 `git log` 中。仅保留 P2c 自身提交引用这一
  格式微调（本记录）。
- 配置变更及理由：无。
- 依赖变更：无。
- Git 提交：见 `git log --grep "Fix anomaly map input size normalisation"` 与
  `git log --grep "Cover student training and interpolation corners in tests"`
- 阻塞/风险：无。
- 下一项：P3 训练器/评测器/CLI。

## P3a — 可复现性、设备与环境记录

- 状态：DONE
- 修改文件：新增 `stfpm/utils.py`、`tests/test_utils.py`；`PROGRESS.md`
- 执行命令：
  ```bash
  uv run python -m pytest tests/test_utils.py -q
  uv run python -c "from stfpm.utils import collect_env; ..."
  ```
- 实际输出与产物：
  - `tests/test_utils.py`：**9 passed**。
  - 真实环境记录（`collect_env(data_root="dataset1")`）：Python 3.12.16、torch 2.9.1+cu128、
    torchvision 0.24.1+cu128、CUDA runtime 12.8；RTX 4060 Laptop，capability (8,9)，
    VRAM 8,186,822,656 B（7.62 GiB），驱动 595.99.02；内存 16,362,532,864 B 总量、
    当前可用 3,077,324,800 B；数据盘剩余 29,284,704,256 B。
- 检查结果：
  - `set_seed` 对 random/numpy/torch 可复现；cuDNN deterministic=True、benchmark=False；
    `use_deterministic_algorithms(warn_only=True)` 实际生效并记录在返回值中。
  - 环境记录只读查询（`/proc/meminfo`、`/etc/os-release`、`nvidia-smi`、`shutil.disk_usage`），
    **未新增 psutil 依赖**。
  - JSON 写出为临时文件 + `os.replace` 原子替换。
- 配置变更及理由：无。
- 依赖变更：无。
- Git 提交：见 `git log --grep "Add reproducibility and environment utilities"`
- 阻塞/风险：可用内存只有约 2.9 GiB（低于 P0 的 4.2 GiB），P3e 内存压测会更紧张，需实测。
- 下一项：P3b 训练器与 `scripts.train`（含 smoke 与 checkpoint/resume）。

## P3b — 训练器与 train CLI

- 状态：DONE
- 修改文件：新增 `stfpm/trainer.py`、`scripts/train.py`、`tests/test_trainer.py`；`PROGRESS.md`
- 执行命令：
  ```bash
  uv run python -m pytest tests/test_trainer.py -q
  uv run python -m pytest tests/ -q
  uv run python -m scripts.train --config configs/stfpm.yaml --data-root dataset1 \
      --category bottle --experiment-id smoke_p3 --runs-dir /tmp/stfpm_smoke --smoke
  ```
- 实际输出与产物：
  - `tests/test_trainer.py`：**7 passed**；全仓 **132 passed**。
  - 真实 bottle 冒烟（batch=16、AMP、320×320、1 epoch）：209 张 / drop_last 丢弃 1 张 →
    **13 步**、13 次优化器更新、**2.26 秒**、最终损失 1.1937（layer1 0.3528 / layer2 0.4763 /
    layer3 0.3646）。产物：`train.csv`、`train_summary.json`、`env.json`、
    `checkpoints/last.pt`、`checkpoints/epoch_001.pt`。
  - checkpoint 记录 `completed=True`、`smoke_only=True`、teacher 来源
    `torchvision/resnet18/ResNet18_Weights.IMAGENET1K_V1`、可训练参数 2,782,784。
- 修复的缺陷（开发中发现，均已加防护）：
  - `torch.load(..., map_location=device)` 会把 checkpoint 里所有张量（含 RNG 状态）搬到 CUDA，
    而 `torch.set_rng_state` 只接受 CPU 张量 → 改为先加载到 CPU、模型状态再显式 `.to(device)`。
  - `torch.get_rng_state()` 在 CUDA 初始化后可能返回设备张量 → 保存前统一转 CPU ByteTensor。
  - 无 CUDA 时 `GradScaler` 行为 → 按 `use_amp` 分支统计真实优化器更新数，避免把 CPU 下的每步都算成 AMP 跳过。
- 检查结果：
  - 优化器只含 Student 参数（测试断言 id 集合完全一致，AdamW `eps=1e-8`）。
  - 每 epoch 记录总损失、逐层损失、lr、step 数、更新数、耗时；损失/梯度非有限时抛错并停止。
  - `--category` 与 `--all` 互斥；已存在 checkpoint 且未加 `--resume` 时拒绝覆盖。
  - resume 校验类别与训练配置哈希；RNG 状态类型不符时拒绝恢复。
- 配置变更及理由：无。
- 依赖变更：无。
- Git 提交：见 `git log --grep "Add single-category trainer with checkpointing"`
- 阻塞/风险：
  - 真实冒烟每步约 0.17 s（13 步 2.26 s，含首步 CUDA 预热），正式 50 epochs/类约需
    `13 × 50 × 0.17 ≈ 110 s`；此为单次冒烟实测外推，不是正式实测。
  - `--smoke` 目前通过 override 把 epochs 设为 1；后续 P5 锁定前需明确 smoke 与正式配置的隔离。
- 下一项：P3c 评测器与 `scripts.evaluate`（子进程 AUROC、按 sample_id 配对 mask）。

## P3c — 评测器与 evaluate CLI

- 状态：DONE
- 修改文件：新增 `stfpm/evaluator.py`、`scripts/metric_worker.py`、`scripts/evaluate.py`、
  `tests/test_evaluation.py`；`stfpm/model.py`（新增 `teacher_from_checkpoint`）；`PROGRESS.md`
- 执行命令：
  ```bash
  uv run python -m pytest tests/test_evaluation.py -q
  uv run python -m pytest tests/ -q
  ```
- 实际输出与产物：
  - `tests/test_evaluation.py`：**6 passed**；全仓 **138 passed**。
  - 端到端 fixture（临时 16×16 数据 + 随机 Teacher checkpoint）：`metrics.json`、
    `prediction_index.csv`（表头 + 2 样本）、`maps/*.npy`（2 个，float32）均正确产出；
    `status=COMPLETED`，`n_test_good=1`、`n_test_anomaly=1`。
- 检查结果：
  - mask 只在 `predict_category` 内按 `sample_id` 调用 `dataset.load_mask`，不进入 DataLoader；
    收集顺序与 metadata 同序，`check_complete` 校验数量与 sample_id 唯一性。
  - 逐样本校验：异常图与 mask 形状 == 原尺寸；异常图 float32；正常图 mask 全零；异常图 mask 非全零。
  - `pixel_auroc` 与 `image_auroc` 在独立子进程 `scripts.metric_worker` 中计算；父进程只读 JSON。
    子进程拒绝非 float32 异常图、非 bool mask、含 NaN/Inf 的数据，失败时返回非零并报错。
  - `load_checkpoint` 拒绝未完成训练（`completed=False`）与 `SMOKE_ONLY` checkpoint。
  - Teacher 通过 `teacher_from_checkpoint` 按 checkpoint 记录的来源重建；仅
    `random/unit-test-only` 使用随机 Teacher，其余强制 ImageNet 权重，避免训练/评测不一致。
- 配置变更及理由：无。
- 依赖变更：无。
- Git 提交：见 `git log --grep "Add evaluator with subprocess pixel AUROC"`
- 阻塞/风险：
  - 子进程指标目前通过写临时 `.npy` 传递数据；单类别 1024² 约 4 MB/张，可接受。
  - 尚未接入锁定门禁（P3d）；`evaluate` 目前不检查 `experiment_lock.json`。
- 下一项：P3d 锁定门禁与 `run_all`（plan/lock/seal-checkpoints/evaluate/ablation）。

## P3d — 锁定门禁与 run_all

- 状态：DONE
- 修改文件：新增 `stfpm/locking.py`、`scripts/run_all.py`、`tests/test_locking.py`、
  `tests/test_run_all.py`；修改 `scripts/train.py`（`--locked`）、`scripts/evaluate.py`
  （`--checkpoint-manifest` 与强制 lock 校验）；`PROGRESS.md`
- 执行命令：
  ```bash
  uv run python -m pytest tests/test_locking.py tests/test_run_all.py -q
  uv run python -m pytest tests/ -q
  ```
- 实际输出与产物：locking 9 项、run_all 4 项通过；全仓 **151 passed**。
- 检查结果（对应 AGENTS.md §8.4 / §10“锁定机制”）：
  - `experiment_lock.json` 记录：实验 ID、seed、训练配置哈希、最终有效配置、`metrics.py` SHA-256、
    源码快照哈希、Git HEAD 与工作区状态、类别清单、checkpoint 规则、评测规则、各消融配置哈希。
  - `lock` 已存在时拒绝覆盖；`--confirm-plan` 未给出时拒绝锁定（防止跳过学生确认）。
  - `verify_lock` 会检测训练配置变更、`metrics.py` 变更、源码变更。
  - `seal-checkpoints` 要求全部类别存在且 `completed=True`；记录每个 checkpoint 的 SHA-256。
  - `evaluate` 无条件要求 lock；加 `--checkpoint-manifest` 时校验 checkpoint 哈希与清单一致，
    清单被篡改（测试中改 epoch 后重存）会被拒绝。
  - `train --locked` 与 `--smoke` 互斥；`run_all --stage train` 在未锁定时返回 2。
  - 消融复用基线 checkpoint，写出 `config.resolved.yaml` 记录基线实验 ID、训练配置哈希、
    消融配置哈希与基线 checkpoint 哈希。
- 配置变更及理由：无。
- 依赖变更：无（`run_all` 用 PyYAML，已在依赖中）。
- Git 提交：见 `git log --grep "Add experiment locks and staged run_all"`
- 阻塞/风险：
  - 源码哈希覆盖 `stfpm/` 与 `scripts/`；修改注释也会使锁定失效，需在 P5 锁定前定稿。
  - `run_all --stage ablation` 的 results 汇总留待 P7。
- 下一项：P3e 内存压测（160×1024×1024）与子进程内存回落验证。

## P3e — 内存压测与子进程回落

- 状态：DONE（压测完成；结论：**必须分块**，分块实现待 P5 锁定前完成）
- 修改文件：新增 `scripts/memory_bench.py`、`tests/test_memory.py`；`PROGRESS.md`
- 执行命令：
  ```bash
  uv run python -m scripts.memory_bench     # 160 x 1024 x 1024
  uv run python -m pytest tests/test_memory.py -q
  ```
- 实际输出与产物：
  - 完整压测：160 x 1024 x 1024，峰值 RSS **7878 MiB**，当时可用 **8253 MiB**，
    peak/available **95.5%**，父进程 RSS 变化 **-19.4 MiB**（子进程退出后回落），
    `chunking_needed=True`。
  - 真实 evaluator 子进程路径（160 张 1024²、正负混合、逐张 .npy 读入）：pixel AUROC
    计算成功，耗时 **85 秒**，父进程峰值 1352 MiB —— 说明内存压力集中在 worker 子进程内部。
  - `tests/test_memory.py`：**2 passed**。
- 检查结果：
  - 父进程在子进程退出后 RSS 回落（`parent_memory_recovered=True`），满足 §4.4 的子进程隔离要求。
  - `sklearn.roc_auc_score` 在 1.68 亿像素上本身约需 7.8 GiB（排序/去重临时量），
    即使预分配 float32+bool 也只有约 0.8 GiB 常驻；因此单纯“改数据结构”无法降低峰值。
  - 原型验证：按分数 uint32 位模式分块统计正/负计数，再按“严格低于 + 并列一半”合并，
    在 20 万像素上与 `sklearn.roc_auc_score` **完全相等**（差异 0.0）；但尚未接入生产路径。
- 配置变更及理由：无。
- 依赖变更：无。
- Git 提交：见 `git log --grep "Add memory benchmark for pixel AUROC"`
- 阻塞/风险（**需学生决定**）：
  - 课程 `metrics.py` 必须原样调用；若改用等价分块合并，需在 `docs/EXPERIMENT_PLAN.md`
    登记、用真实数据验证与课程函数一致、且不改变指标定义，然后才可在正式评测使用。
  - 当前 `scripts.metric_worker` 仍直接调用课程 `pixel_auroc`；15 类逐类子进程运行，
    单类最大约为 160 x 1024² 规模，存在 OOM 风险。计划 P5 前实现分块 worker 并对比验证。
  - 备选：按缺陷类型分块（§4.4 允许的等价做法），或申请增加内存。
- 下一项：P3f 端到端 fixture 冒烟（train -> lock -> seal -> evaluate -> summarize 全链路）。

## P3f — 端到端 fixture 冒烟

- 状态：DONE
- 修改文件：`scripts/run_all.py`、`scripts/train.py`（补齐 `config.resolved.yaml` 与 `env.json`）；
  `PROGRESS.md`
- 执行命令（fixture：临时 32×32 的 bottle 数据，随机 Teacher，1 epoch）：
  ```bash
  # 依次：plan -> lock(无确认，应拒绝) -> lock --confirm-plan -> train -> seal -> evaluate
  ```
- 实际输出与产物：
  - `plan` 返回 0，写出 `experiment_plan.json`（`AWAITING_STUDENT_CONFIRMATION`）。
  - `lock` 无 `--confirm-plan` 返回 **2**（拒绝）；加确认后返回 0 并自检通过。
  - `train` 未锁定前返回 2；锁定后 bottle 训练 1 epoch、3 步完成。
  - `seal-checkpoints` 只冻结 bottle 成功，`verify_checkpoint_manifest` 返回其 SHA-256。
  - `evaluate`（CPU）产出 `metrics.json`、`prediction_index.csv`（表头 + 2 样本）、
    `maps/`、`subprocess/`；`status=COMPLETED`，Image AUROC 0.5（fixture 仅 1 正 1 负）、
    Pixel AUROC 0.8801。
- 检查结果：
  - 发现并修复：`run_all --stage train` 与 `scripts.train` 原先只写 `train.csv`/`train_summary.json`，
    缺少 §7.3 要求的 `config.resolved.yaml` 与 `env.json`；已补齐（仅在缺失时写，避免覆盖降级）。
- 配置变更及理由：无。
- 依赖变更：无。
- Git 提交：见 `git log --grep "Write resolved config and env record for each category"`
- 阻塞/风险：
  - 真正的 15 类正式流程（P5 之后）尚未运行；本阶段只验证门禁与产物链路。
  - 尚未实现 `scripts.summarize` 与 `scripts.visualize`（P7/P8）。
- 下一项：P4 本地 bottle 正式 smoke（真实 209 张、batch 16/32 显存与耗时实测，锁定 batch size）。

## P3g — 评审修复（续跑分流、锁定门禁、评测内存、P2 细节）

> 本小节按 Hydrogren 审查报告逐项修复，分多个原子提交；每条修复都附带实测复现。

### P1-1 续跑分流与统计继承

- 实测复现：先训练 1 epoch（steps=2）后以 `resume_from=last.pt` 续跑**已完成**类别，
  `train_summary.json` 被覆盖为 `steps=0, updates=0, elapsed=0.0`；对未开始类别传 `--resume`
  会因 checkpoint 不存在而报错。
- 修复：
  - `trainer.train_category`：恢复时校验 `experiment_id`、`teacher.source`、`smoke_only`；
    拒绝 `start_epoch >= total_epochs` 的续跑；从 checkpoint 继承 `steps`、`optimizer_updates`、
    `skipped_steps` 与累计耗时；checkpoint 新增记录 `skipped_steps`、`elapsed_seconds`、`n_train`。
  - 恢复时按 history 重写 `train.csv`（`_rewrite_train_csv`），只保留已完成 epoch，避免重复行。
  - `scripts/run_all.py` 与 `scripts/train.py`：按 `last.pt` 存在与否 + `completed` 分流——
    已完成跳过；未完成仅 `--resume` 时续跑；未开始一律全新训练。
- 实测验证：已完成续跑被拒（`checkpoint 已完成 2/2 轮`）；回退到 epoch=1 后续跑，
  `steps=4`、`updates=4`、`elapsed>0`，CSV 为 header + 2 行。
- 新增测试：`test_resume_rejects_completed_checkpoint`、续跑统计断言、`train.csv` 行数断言；
  `test_student_weights_change_and_teacher_does_not` 改为真实比较训练前后参数与 Teacher buffer。

### P1-2 锁定门禁不可绕过

- 实测复现：锁定后把 `eval.fusion` 改成 `mean`、把 `ablation.categories` 改成 `[grid]`，
  `verify_lock` 均**接受**（BYPASS）；`scripts/evaluate` 的清单校验默认关闭；
  `seal_checkpoints` 不校验 lock 存在与 checkpoint 身份。
- 修复：
  - `verify_lock` 比对完整 `eval` 段与 `ablation` 定义（含每个消融的 `ablation_config_sha256`）。
  - `seal_checkpoints` 要求 lock 存在且通过 `verify_lock`；逐类校验 checkpoint 的
    `experiment_id`、`training_config_sha256`、并拒绝 `random/unit-test-only` Teacher；
    清单记录 lock 的 SHA-256。
  - `verify_checkpoint_manifest` 校验清单确由当前 lock 生成。
  - 新增 `verify_checkpoint_identity`，`evaluate_category` 正式路径强制校验 checkpoint 身份
    并拒绝测试用随机 Teacher。
  - `scripts.evaluate` 默认强制清单校验；`--skip-manifest` 仅供内部 fixture，且会打印警告。
  - `run_all` 的 evaluate/ablation 捕获 `LockError` 返回 2；ablation 传入 `ablation_config_sha256`。
- 实测验证：三种改动（eval.fusion、ablation.categories、ablation.inference_layers）现在全部被拒。
- 新增测试：`test_verify_lock_rejects_eval_and_ablation_changes`、
  `test_seal_rejects_foreign_or_random_checkpoint`、`test_evaluate_rejects_random_teacher_checkpoint`。

### P1-3 评测内存与磁盘（方案 A）

- 实测已复现的问题：父进程在子进程运行期间仍持有全类像素；`subprocess/pixel_maps/`
  与 `maps/` 重复且不清理（15 类约多占 7.5 GiB）；worker 全量调用课程函数，
  160×1024² 峰值 7878 MiB（可用 8253 MiB）。
- 修复：
  - 子进程 `subprocess.run(..., cwd=repo_root)`；从仓库外调用不再 ModuleNotFoundError。
  - 临时 `pixel_maps/`、`pixel_masks/` 在 `finally` 中删除；保留 `request.json`、`result.json`。
  - 若 `save_raw_maps=true`，worker 直接复用 `maps/`，父进程在子进程启动前清空内存副本。
  - worker 改用 `stfpm/pixel_auroc.py` 的精确分块实现（方案 A）。
- 实测验证：
  - 等价性：随机/并列/chunk 大小全部逐位相等（`tests/test_pixel_auroc.py` 20 项）；
    真实 mask 抽样 6 类约 48M 像素全部严格相等。
  - 峰值内存：160×1024×1024 从 **7878 MiB → 1435 MiB**（逐张读入），耗时约 72.5 s。
  - 跨目录调用成功；临时像素目录被清理；`request.json`/`result.json` 保留。
- 文档：新增 `docs/EXPERIMENT_PLAN.md`，登记分块实现与等价性验证，指标定义不变。
- 风险：锁定前会用课程 `pixel_auroc` 对真实评测数据再复算一次核对。

### P2/P3 修复（n_train、resume 校验、cwd/LockError、CUDA 峰值、边界）

- `metrics.json` 的 `n_train` 改为从 checkpoint 读取；消融评测传入
  `ablation_config_sha256`，不再硬编码 `null`。
- trainer 恢复校验补充 `experiment_id`、`teacher.source`、`smoke_only`（P1-1 中已加，此处确认）。
- `scripts/evaluate.py` 与 `scripts/run_all.py` 统一校验 `experiment_id`
  （`validate_experiment_id`：拒绝 `..`、`/`、`\`、空白，允许 `exp.v1` 这类合法名称）。
- 训练与评测记录 CUDA 显存峰值（`cuda_memory_stats`）；AMP 整轮零更新时抛错终止，
  不产出 `completed=True` 的假成功。
- `resolve_run_dir` 修正为只拒绝路径穿越；`gpu_info` 防 nvidia-smi 空输出；
  删除死函数 `_subset_dir`；`predict_category` 显式 `.eval()`。
- 新增测试：`test_train_resume_skips_completed_and_starts_unstarted`、
  `test_ablation_stage_reuses_baseline_checkpoint`（消融 metrics 含
  `ablation_config_sha256` 且 `layers==["layer2"]`）。

## P3 复核与 P4 — bottle 正常训练 smoke（2026-12-02）

- 状态：P3 的 fixture、恢复及内存压测门槛已验证；P4 smoke DONE，正式方案待 P5 学生确认。
- 复核发现并修复：正式指标 worker 已恢复直接调用课程 `metrics.pixel_auroc`；移除正式评测入口的 `--skip-manifest` 通用绕过选项。此前 P3g 中 worker 使用直方图及计划锁定前复算真实测试数据的记录已不再适用。
- 数据隔离：历史进度记载曾抽取真实缺陷 mask 做等价性检查，违反开发阶段隔离规则；本次未读取真实测试图或 mask，不将该历史抽样作为验证依据。
- 修改文件：`scripts/metric_worker.py`、`scripts/evaluate.py`、`docs/EXPERIMENT_PLAN.md`、`PROGRESS.md`。
- 执行命令：
  ```bash
  uv run --locked --no-sync python check_metrics.py
  uv run --locked --no-sync python example_metrics.py
  uv run --locked --no-sync python -m pytest tests/test_evaluation.py tests/test_cli.py tests/test_run_all.py -q
  uv run --locked --no-sync python -m pytest tests/ -q
  uv run --locked --no-sync python -m scripts.check_data --data-root dataset1 --split train --category bottle
  uv run --locked --no-sync python -m scripts.train --config configs/stfpm.yaml --data-root dataset1 --category bottle --experiment-id p4_smoke_b16 --smoke --device cuda --override train.batch_size=16
  uv run --locked --no-sync python -m scripts.train --config configs/stfpm.yaml --data-root dataset1 --category bottle --experiment-id p4_smoke_b32 --smoke --device cuda --override train.batch_size=32
  ```
- 实际输出：课程自检 8/8；人工示例 1.0000 / 0.8000；相关测试 20 passed，全套 181 passed。bottle 正常训练图 209 张，900×900；torch 2.9.1+cu128，RTX 4060 Laptop GPU。
- batch 16：1 epoch，13 次有效更新、0 次跳过，丢弃 1 张；loss 1.193712，训练计时 2.587 s；CUDA allocated 峰值 646,977,536 bytes，reserved 峰值 761,266,176 bytes。
- batch 32：1 epoch，6 次有效更新、0 次跳过，丢弃 17 张；loss 1.473040，训练计时 2.250 s；CUDA allocated 峰值 1,224,251,392 bytes，reserved 峰值 1,369,440,256 bytes。两次损失不构成性能比较，单轮计时含启动影响。
- 产物：`runs/p4_smoke_b16/bottle/`、`runs/p4_smoke_b32/bottle/`；两者均为 `SMOKE_ONLY`，不可用于正式评价。每个 Student 有 2,782,784 个可训练参数。
- 配置：P4 选择并维持已有 batch 16，因完整 batch 仅丢弃 1 张；正式配置仍待 P5 确认。依赖变更：无。
- 阻塞/风险：历史课程函数压测峰值 7,878 MiB，超过当时可用 RAM 60%；先前 1,435 MiB 是已移除的替代算法结果，不能当作课程函数结果。正式评测前需解决内存问题且遵守课程统一评分要求。未验证 50 epoch 收敛，不启动正式长训练或锁定正式计划。
- 下一项：基于训练数据补充 P5 收敛证据与资源计划；在正式测试前解决精确课程评分器内存风险，并由学生确认完整方案。
