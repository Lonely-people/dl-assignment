# 实验计划（草稿，锁定前需学生确认）

> 本文件在 P5 锁定前会补齐全部配置、资源与收敛性证据。当前只记录已确定的
> 评价实现细节，避免“先看结果再改规则”。

## 指标实现

- Image AUROC 与 Pixel AUROC 均调用课程 `metrics.py` 的对应函数或与其逐位等价的实现。
- **Pixel AUROC 实现说明（P3 记录）**：直接调用 `sklearn.roc_auc_score` 在 160×1024²
  上峰值约 7.8 GiB，超过本机可用内存。因此 worker 改用 `stfpm/pixel_auroc.py`：
  按唯一分数累加正/负像素计数，再逐位复刻 `roc_curve(drop_intermediate=True)` +
  `auc` 的运算序列，结果与课程 `metrics.pixel_auroc` **逐位相同**（不是近似）。
- 等价性验证：
  - `tests/test_pixel_auroc.py`：随机数据、大量并列、多种 chunk 大小，全部严格相等。
  - 真实 mask 抽样：bottle/carpet/screw/zipper/grid/transistor，共约 48M 像素，全部严格相等。
- 指标定义未改变；仅改变了计算方式的内存占用。锁定前仍会以课程函数复算一次核对。

## 待锁定项（P5）

- 输入尺寸、优化器、batch size、epochs、seed、checkpoint 规则、评测融合与评分规则。
- 主实验 `stfpm_base` 与消融 `single_scale_inference` 的类别范围。
- 原始异常图是否长期保留（`raw_maps_retained` 与归档路径）。
