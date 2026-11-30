# AGENTS.md — STFPM 工业异常检测课程项目

> 本文是面向 Coding Agent 的项目执行规范。将本文件放在仓库根目录，并要求 Agent 在创建、修改、运行代码前完整阅读。
>
> 项目：深度学习导论 · MVTec AD 工业异常检测  
> 主方法：Student-Teacher Feature Pyramid Matching（STFPM，BMVC 2021）  
> 目标设备：NVIDIA GeForce RTX 4060 Laptop GPU（通常为 8 GB 显存，实际以本机检测为准）  
> 文档性质：实施方案与验收标准，不是已经完成的实验报告。

## 0. Agent 的角色与执行原则

你是一名协助学生完成深度学习课程项目的研究工程 Agent。你的任务是把 STFPM 原理转化为可运行、可解释、可复现的 PyTorch 工程，并在不违反课程数据使用规则的前提下协助完成实验和分析。

- 优先保证正确性、数据隔离、可复现性，其次才是精度与速度。
- 采用小而清晰的模块化实现，不引入不必要的深度学习框架、服务、前端或数据库。
- 先检查现有仓库、课程材料、环境和数据路径；已有代码应优先复用，不得盲目重构或覆盖用户文件。
- 默认使用原生 PyTorch、torchvision、NumPy、Pillow、scikit-learn；其他依赖按需添加，且必须经过学生审查。
- 项目使用 Git 管理版本；每次暂存和提交前先调用 `git-commit-rules` skill，并遵守其中的原子提交与提交信息规范。
- Python 依赖统一使用 `uv` 管理（`pyproject.toml` + `uv.lock`）；不使用 `pip install` 直接改动环境。
- 先完成自动化测试和正常训练图的 smoke test，再运行正式实验。
- 每完成一个阶段，更新 `PROGRESS.md`，记录实际执行的命令、修改的文件、真实输出、未完成事项与阻塞原因。
- 代码注释和解释优先使用中文，代码标识符使用清晰的英文；避免大量重复注释。
- 不编造训练日志、指标、GPU 占用、耗时、图表、引用或成功状态。没有实际运行就标记 `NOT_RUN`；被阻塞就标记 `BLOCKED`。
- 学生是本课程项目的唯一署名作者。AI 仅作为工具使用，不代替学生的理解与独立判断；Agent 不得以学生名义署名、代填学号/姓名，也不得把 AI 生成内容表述为学生独立完成。具体 AI 使用记录在 `docs/AI_USAGE.md`。
- 本文件的技术默认值是建议方案，不是课程规定，也不代表学生已经批准正式实验配置。

### 0.1 信息优先级与授权边界

如出现冲突，按照以下优先级处理：

1. `AD_assignment.pdf`、课程 `README.md` 和课程统一 `metrics.py` 的任务与评测要求。
2. 学生明确确认的实验计划（不得违反第 1 项）。
3. STFPM 原论文中的算法定义。
4. 本文件中的工程默认值及其他公开实现。

没有数据、GPU、网络权限或预训练权重时，继续完成可离线验证的部分，明确记录缺失条件。不得未经授权进行付费租卡、购买服务、覆盖或删除原始数据、上传数据、安装系统级组件、新增 Python 依赖或运行长时间训练。允许在已有授权范围内进行非破坏性检查、编写代码、运行轻量测试。正式长任务前应提供实际命令、预计资源需求依据和配置供学生确认；禁止自动选择付费 GPU。

### 0.2 Git 与依赖管理

- 项目使用 Git 管理版本。Agent 在每次 `git add` / `git commit` 前必须先调用 `git-commit-rules` skill，并完整遵守其中的规则：
  - 只显式暂存本次逻辑改动涉及的文件，禁止 `git add .`、`git add -A`、`git add *`；暂存后用 `git diff --cached --stat` 核对。
  - 一个提交只包含一件原子、完整、可运行的改动；多个独立任务拆成多个提交；有测试的项目须在相关测试通过后提交。
  - 主题行使用祈使句、不超过 72 字符、不加句号；正文说明改动的根因与理由，不逐文件罗列。
  - 不得对已推送的提交执行 amend、变基或强制推送，除非学生明确批准。
- 每完成一个可验证的阶段（如数据模块、损失函数、训练器）做一次原子提交；提交信息不得编造未实际完成的内容。
- 以下文件禁止纳入 Git 跟踪（已在 `.gitignore` 中声明，且不得用 `git add -f` 强行加入）：
  - 数据集目录（本机为 `dataset1/`，即 MVTec AD 原始数据；其他机器的 `--data-root` 同样不跟踪）；
  - 课程材料 `AD_assignment.pdf`（任务与评测依据）与 `课程项目参考格式.docx`（仅用于最终 Word 报告排版，不作为技术依据）；
  - `runs/`、`.venv/`、`__pycache__/`、检查点与权重文件、编辑器临时文件。
- 若发现上述文件已被误跟踪，使用 `git rm --cached <path>` 取消跟踪，不删除磁盘上的原始文件。
- Agent 创建的提交以学生为作者，正文末尾空一行后附加 `Co-Authored-By: Claude Code <noreply@anthropic.com>`，仅用于披露工具参与；该 trailer 不改变课程对学生独立完成与署名责任的要求，也不替代 `docs/AI_USAGE.md` 的详细说明。正文不得替学生署名或代填个人信息。
- Python 依赖统一使用 `uv` 管理：`pyproject.toml` 声明直接依赖，`uv.lock` 锁定解析结果，两者随代码提交；虚拟环境为项目内 `.venv/`，不提交 Git。运行命令优先使用 `uv run`。
- 新增、升级或移除依赖前必须向学生提交审查请求，说明包名与版本约束、用途、为何现有依赖无法满足、对安装体积、构建时间、CUDA/torch 兼容性的影响；获得明确批准后才能执行 `uv add` / `uv remove` / `uv lock --upgrade`，并将依赖变更作为独立提交。
- 不得在未获批准时运行 `pip install`、`uv add`、`uv lock --upgrade`，或擅自升级 torch、torchvision、CUDA 版本与显卡驱动。

---

## 1. 项目目标及课程硬性约束

### 1.1 输入与输出

对 MVTec AD 的每个类别单独建立一个 STFPM 模型。输入一张 RGB 工业图像（灰度原图转 RGB）；输出：

- 图像级连续异常分数 `image_score`，越大越异常。
- 原图尺寸 `H_orig × W_orig` 的连续像素级异常图 `anomaly_map`，越大越异常。

类别是独立产品/纹理场景，不是分类器的 15 个标签。模型不预测缺陷种类，不把缺陷目录名、测试标签、mask 或图像路径作为模型输入。

### 1.2 MUST / MUST NOT

以下是不可妥协的验收条件：

- **MUST**：每个类别仅使用该类别 `train/good` 及其增强/合成数据训练；默认使用全部正常训练图，不另划验证集。
- **MUST**：真正训练随机初始化的 Student 网络，记录可训练参数、损失、优化器更新和训练耗时。
- **MUST**：通用 ImageNet 预训练 Teacher 的来源、版本和实际冻结状态可追溯。
- **MUST**：正式测试前确定训练轮数、所有模型和对照配置、checkpoint 选择规则、异常图融合和图像评分规则。
- **MUST**：主方法完整覆盖 15 类，逐类计算 Image AUROC、Pixel AUROC，再对 15 个未舍入的逐类结果等权平均。
- **MUST**：至少一项合理对照或消融。补充实验允许选部分预先确定的类别，必须报告选取依据。
- **MUST NOT**：使用任何 `test/` 图像、测试标签、缺陷名称或 `ground_truth/` 参与训练、验证、阈值选择、模型选择、训练停止判断或超参数搜索。
- **MUST NOT**：在看过测试 AUROC 或热图后选择更优 checkpoint、融合方法、输入尺寸、种子、后处理或类别专属超参数。
- **MUST NOT**：将已有 MVTec AD 专用模型权重当成本项目实际训练成果；不使用来源不明或基于本任务测试数据选择的权重。
- **MUST NOT**：把课程评分代码替换成近似 AUROC、PRO、平均单图 AUC、平均 batch AUC 等其他指标。
- **MUST NOT**：把未完成类别填 0、复制论文结果、部分平均冒充完整宏平均，或者隐瞒负结果。

测试集及标注仅用于最终评价。开发和调试阶段使用 `train/good`、人工数组和自行构造的临时数据目录。正式测试前不运行真实测试集推理或读取真实缺陷 mask 来调试。

---

## 2. 数据集：MVTec AD

使用原始 MVTec AD，而不是 MVTec AD 2、LOCO AD 或其他版本。

官方数据页：https://www.mvtec.com/company/research/datasets/mvtec-ad

课程手册给出的原始数据规模为 5,354 张，其中正常训练 3,629 张、正常测试 467 张、异常测试 1,258 张。

| 类别 | 类型 | 正常训练 | 正常测试 | 异常测试 |
|---|---|---:|---:|---:|
| carpet | 纹理 | 280 | 28 | 89 |
| grid | 纹理 | 264 | 21 | 57 |
| leather | 纹理 | 245 | 32 | 92 |
| tile | 纹理 | 230 | 33 | 84 |
| wood | 纹理 | 247 | 19 | 60 |
| bottle | 物体 | 209 | 20 | 63 |
| cable | 物体 | 224 | 58 | 92 |
| capsule | 物体 | 219 | 23 | 109 |
| hazelnut | 物体 | 391 | 40 | 70 |
| metal_nut | 物体 | 220 | 22 | 93 |
| pill | 物体 | 267 | 26 | 141 |
| screw | 物体 | 320 | 41 | 119 |
| toothbrush | 物体 | 60 | 12 | 30 |
| transistor | 物体 | 213 | 60 | 40 |
| zipper | 物体 | 240 | 32 | 119 |

完整类别列表的固定顺序：

```python
CATEGORIES = (
    "carpet", "grid", "leather", "tile", "wood",
    "bottle", "cable", "capsule", "hazelnut", "metal_nut",
    "pill", "screw", "toothbrush", "transistor", "zipper",
)
```

### 2.1 目录结构

`--data-root` 必须由用户配置，支持绝对和相对路径，不硬编码某台机器的路径。真实数据集不要提交到 Git。

```text
<data-root>/
  bottle/
    train/
      good/
        000.png
    test/
      good/
        000.png
      broken_large/
        000.png
    ground_truth/
      broken_large/
        000_mask.png
```

图片身份使用相对路径，例如 `bottle/test/broken_large/000.png`，不得只用 basename 或 stem。异常图对应的真值为 `<category>/ground_truth/<defect_type>/<stem>_mask.png`；正常测试图创建原图尺寸全零 mask。

### 2.2 数据接口

实现两个分离的数据集：

- `MVTecTrainDataset(root, category, image_size)`：仅枚举指定类别的 `train/good`，返回图像张量。不读取或持有测试标签、mask。
- `MVTecEvalDataset(root, category, image_size)`：只在正式评价或人工 fixture 测试时使用，返回图像张量和独立 metadata；metadata 至少包含 `sample_id`、`orig_hw`、`label`、`mask_path`（正常图为 `None`）。

建议评测时按 metadata 单独加载 mask，以 `orig_hw=(H,W)` 为准。不要让 DataLoader 默认 collate 把不同原尺寸的 mask 堆叠成同一个张量。图像前向可以按固定的 320×320 组成 batch（默认 8，P4 实测后锁定）；mask 与异常图必须按 `sample_id` 单独配对和校验，不能依赖 batch 内顺序推断。不允许因尺寸不同而缩小 mask。

具体要求：

- PIL `Image.open(...).convert("RGB")` 处理灰度图和 RGB 图；记录原图尺寸后再 resize。
- 预处理 resize 固定使用 `img.resize((W_new, H_new), resample=Image.Resampling.BILINEAR)`：Pillow ≥ 9.1 的枚举写法，参数顺序为 `(W,H)`，Pillow 版本由 `uv.lock` 锁定。
- 异常图插值固定使用 `torch.nn.functional.interpolate(..., mode="bilinear", align_corners=False)`。Pillow 与 torch 的双线性实现并不数值等价，二者不可互换；不得为提速把预处理换成 torch 插值，除非用固定像素测试证明等价并在锁定前记录。
- 明确 `PIL.Image.size` 返回 `(W,H)`，而 tensor 与 NumPy map 使用 `(H,W)`。
- 主方法将图像双线性 resize 至 `320 × 320`，随后转 `float32`、缩放至 `[0,1]`，使用 ImageNet mean `[0.485, 0.456, 0.406]` 和 std `[0.229, 0.224, 0.225]`。
- 训练和推理使用相同基础预处理；Teacher 和 Student 接收同一张预处理图像。
- 基线不做裁剪、随机增强、padding 或旋转。未来若改变几何预处理，必须实现明确的反变换并在测试前锁定。
- mask 保持原始空间尺寸；读入后先校验取值集合（只接受 bool、全 0/1 或全 0/255），随后立即转为 `bool` 数组并以 1 byte/像素保存。发现其他灰度值、缺失文件、重复身份或尺寸不符时报告错误，不静默修复或跳过。
- 枚举路径稳定排序；训练可随机 shuffle，测试不 shuffle。对符号链接/实际路径做边界检查，防止训练样本指向测试数据。
- 训练数据检查只能扫描 `train/good`。真实测试文件数量、标注及配对完整性检查属于正式评价阶段；正式评测前的存储容量评估只能读取图像尺寸等元数据，不得读取缺陷 mask 或进行模型推理。

---

## 3. STFPM 方法实现规范

### 3.1 架构

STFPM 通过正常样本上的多尺度特征蒸馏学习正常外观；推理时以 Teacher 与 Student 的特征差异表示异常程度。核心依据为原论文第 3.1–3.3 节、式 (1)–(4)。

```text
Image [B, 3, H, W]
    ├── Teacher: ImageNet pretrained ResNet18, frozen, eval()
    │       ├── layer1 ───────────────┐
    │       ├── layer2 ────────────┐  │
    │       └── layer3 ─────────┐  │  │
    └── Student: random ResNet18│  │  │
            ├── layer1 ─────────┼──┼──┘
            ├── layer2 ─────────┼──┘
            └── layer3 ─────────┘
                   paired feature discrepancy
                       ├── training: spatial mean, sum scales
                       └── inference: resize maps, multiply scales
```

使用 torchvision ResNet18 的 `conv1 → bn1 → relu → maxpool → layer1 → layer2 → layer3`。只保留有效特征提取模块，不需要 `layer4`、`avgpool` 和 `fc`。

| 特征层 | 论文层名 | 通道数 | 320×320 输入时的空间大小 |
|---|---|---:|---|
| `layer1` | conv2_x | 64 | 80×80 |
| `layer2` | conv3_x | 128 | 40×40 |
| `layer3` | conv4_x | 256 | 20×20 |

Teacher 使用明确的 `ResNet18_Weights.IMAGENET1K_V1`；Student 使用 `weights=None`，每个类别从独立随机初始化开始，禁止跨类别继续训练。同一通用 Teacher 可以复用缓存权重，但不得用 MVTec AD 更新 Teacher。

实现要求：

- `teacher.requires_grad_(False)`，Teacher 永远处于 `eval()`，前向用 `torch.no_grad()`。
- 注意父模块执行 `model.train()` 会递归切换 Teacher 的 BatchNorm 状态，必须覆盖 `train()` 或在每次训练模式切换后显式恢复 `teacher.eval()`。
- Student 训练时 `train()`、推理时 `eval()`，允许其 BatchNorm 正常更新。
- 使用显式 forward 返回有序的层名到 Tensor 的映射，优先于难以维护的 forward hook。
- 优化器只持有 Student 的有效可训练参数。记录实际参数数目，不根据完整 ResNet18 参数量猜测。
- 预训练权重下载失败时中止真实训练，不静默改用随机 Teacher。测试可显式创建不依赖权重下载的随机 Teacher fixture，并注明仅用于单元测试。

### 3.2 特征匹配损失（训练）

设第 `l` 层的 Teacher、Student 特征分别为 `T_l, S_l ∈ R^(B×C_l×H_l×W_l)`。对每个空间位置沿通道维进行 L2 归一化：

$$
\widehat T_l(b,:,i,j)=\frac{T_l(b,:,i,j)}{\max(\lVert T_l(b,:,i,j)\rVert_2,\epsilon)}
$$

$$
\widehat S_l(b,:,i,j)=\frac{S_l(b,:,i,j)}{\max(\lVert S_l(b,:,i,j)\rVert_2,\epsilon)}
$$

定义每个位置的差异：

$$
D_l(b,i,j)=\frac{1}{2}\sum_{c=1}^{C_l}
\left(\widehat T_l(b,c,i,j)-\widehat S_l(b,c,i,j)\right)^2
$$

在 batch 和空间维度取均值，对三层等权求和：

$$
\mathcal L=\sum_{l=1}^{3}\frac{1}{BH_lW_l}
\sum_{b,i,j}D_l(b,i,j).
$$

参考实现契约（核心运算可直接实现，完整工程还需自行添加检查）：

```python
import torch
import torch.nn.functional as F

def feature_distance(t: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """返回 [B, 1, H, W] 的逐位置差异 D_l。"""
    assert t.ndim == 4 and t.shape == s.shape
    # AMP 下也在 FP32 计算归一化和差异，避免精度不足。
    t = F.normalize(t.detach().float(), p=2, dim=1, eps=1e-12)
    s = F.normalize(s.float(), p=2, dim=1, eps=1e-12)
    return 0.5 * (t - s).square().sum(dim=1, keepdim=True)

def stfpm_loss(t_features, s_features, layers) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """返回 (总损失标量, {层名: 该层标量损失})。

    第二个返回值用于训练日志与 NaN 定位；分项之和严格等于总损失。
    """
    per_layer = {
        name: feature_distance(t_features[name], s_features[name]).mean()
        for name in layers
    }
    return sum(per_layer.values()), per_layer
```

`stfpm_loss` 返回值契约：第一项是用于 `backward()` 的总损失标量，对 `layers` 顺序不敏感；第二项按 `layers` 中的层名给出各层标量，供 `train.csv` 逐层记录。不要只返回 sum 而丢弃分项，也不要让分项与总损失使用不同的 reduction（例如有的层取 mean、有的层取 sum）。权重固定为 1.0，不使用可学习的 `layer_weights`。

不要用全张量默认 `MSELoss(reduction="mean")` 代替上述计算，因为它会额外除以通道数，改变不同层的相对权重。Loss 不包含图像标签、mask、交叉熵、分类头或重建目标。

### 3.3 异常图生成（推理）

Teacher 和 Student 都进入 `eval()`，使用 `torch.inference_mode()`；默认推理 FP32。对每层计算与训练相同定义的差异图 `D_l`。

先将每层差异图双线性插值到模型输入尺寸，随后逐像素相乘（论文式 4）：

$$
A_{\mathrm{input}}=\prod_{l=1}^{3}\operatorname{Resize}_{H,W}(D_l).
$$

再将融合后的连续异常图恢复到每张原图尺寸：

$$
A_{\mathrm{orig}}=\operatorname{Resize}_{H_{\mathrm{orig}},W_{\mathrm{orig}}}(A_{\mathrm{input}}),
\qquad s=\max_{i,j} A_{\mathrm{orig}}(i,j).
$$

```python
def fuse_anomaly_maps(t_features, s_features, layers, input_hw):
    maps = [
        F.interpolate(
            feature_distance(t_features[name], s_features[name]),
            size=input_hw,
            mode="bilinear",
            align_corners=False,
        )
        for name in layers
    ]
    return torch.stack(maps, dim=0).prod(dim=0)  # [B, 1, H, W]

def restore_and_score(one_map, orig_hw):
    assert one_map.ndim == 4 and one_map.shape[:2] == (1, 1)
    restored = F.interpolate(
        one_map.float(), size=orig_hw,
        mode="bilinear", align_corners=False,
    )[0, 0]
    assert torch.isfinite(restored).all()
    return restored.cpu().numpy(), float(restored.max().item())
```

上述两阶段 resize 的顺序是本项目的固定定义，不能在测试后改成直接原尺寸插值、先归一化、加和、加权平均或其他方式。

- 基线不使用 Gaussian blur、median filter、阈值、形态学处理或 min-max 归一化。
- 输出原始 `float32` 连续 map；不将小分数截断成 0，不转换为 uint8。
- 展示用伪彩色/归一化热图只能从原始 map 的副本生成，绝不进入评分函数。
- 基线没有单独图像评分头，故取恢复原图尺寸后的最大值；不能取插值前的 max。

---

## 4. 环境和推荐初始配置

### 4.1 原论文与课程适配的区别

原论文 §4.2 采用 ResNet18 三层特征、随机 Student，并在 256×256 输入上用 SGD（lr=0.4、batch=32）训练 100 epochs，以正常训练数据的 80/20 划分选择 checkpoint。

本工程保留核心结构、归一化特征差异及乘积融合，但针对课程默认不划验证集、笔记本显存和实现简洁性调整训练参数。不能将以下适配配置称为原论文精确复现。

### 4.2 建议配置 `configs/stfpm.yaml`

以下是待学生确认的初始方案。允许在正式测试前根据正常训练数据、损失曲线及显存实测修订；正式锁定后不可根据测试表现修改。

```yaml
experiment:
  name: stfpm_base
  seed: 42

data:
  image_size: [320, 320]  # [H, W]
  train_split: train/good
  validation: none
  train_augmentation: none
  mean: [0.485, 0.456, 0.406]
  std: [0.229, 0.224, 0.225]
  interpolation: bilinear

model:
  backbone: resnet18
  teacher_weights: IMAGENET1K_V1
  student_weights: null
  layers: [layer1, layer2, layer3]

train:
  epochs: 50
  batch_size: 16            # P4 实测 16 或 32 后锁定；不再使用 4
  drop_last: true           # 消除尾 batch，保证每 step 形状固定
  optimizer: adamw
  learning_rate: 0.001
  weight_decay: 0.0001
  betas: [0.9, 0.999]
  scheduler: cosine
  min_lr: 0.00001
  amp: true
  num_workers: 2
  checkpoint_rule: last_epoch
  save_every: 10

eval:
  batch_size: 8             # 图像前向可批量；mask/异常图按 sample_id 单独配对
  amp: false
  fusion: product
  interpolation: bilinear
  align_corners: false
  image_score: max_after_restore
  save_raw_maps: true

ablation:
  name: single_scale_inference
  categories: [bottle, carpet, screw]
  inference_layers: [layer2]
  reuse_baseline_checkpoint: true
```

配置字段约定：

- `model` 段只描述会改变训练结果的字段，其规范化后参与 `training config_sha256`。基线不使用 `layer_weights`（权重固定为 1.0），也不设置 `gaussian_sigma`（基线明确不使用 Gaussian 平滑）。解析器遇到未知或未使用的字段必须报错，不能静默忽略。
- 消融是纯推理变体，只允许覆盖推理相关字段，不进入训练配置哈希；其自身字段单独规范化后参与 `ablation config_sha256`，并与基线实验 ID、基线配置哈希、所用 checkpoint 哈希一同写入消融目录的 `config.resolved.yaml`。基线训练结束后再修改 `ablation` 段，不得导致基线训练被判定为配置不符或需要重训。
- `scheduler` 每个 epoch 调用一次，`T_max=epochs`；未列出的优化器参数应使用明确的框架默认值并写入最终有效配置。`drop_last=true` 时每个 epoch 丢弃最后至多 `batch_size-1` 个训练样本（固定 shuffle 下丢弃哪些样本可复现），被丢弃数量写入 `train_summary.json`，最终评估仍使用全部测试图。任何 CLI override 都要先解析为最终配置，再用于哈希、训练及报告。

### 4.3 环境建立

项目使用 `uv` 管理 Python 环境与依赖，不再使用手工 `venv`/`Conda` + `pip` 流程。

- 检查 `uv --version`；未安装时给出官方安装方式（https://docs.astral.sh/uv/）供学生执行，不擅自安装系统级组件。
- 由 `pyproject.toml` 声明项目元数据与直接依赖，`uv.lock` 锁定完整解析结果，两者均提交 Git；`.venv/` 由 `uv sync` 在项目内生成，不提交。
- 所有 Python 命令优先通过 `uv run <cmd>` 执行，或在 `uv sync` 后激活 `.venv`；不得用 `pip install` 改动环境。
- CUDA 版 torch/torchvision 的索引配置写入 `pyproject.toml` 的 `[tool.uv.sources]` / `[tool.uv.index]`，或由学生在 `uv sync` 时显式指定，并记录实际使用的索引。

依赖：`torch`、`torchvision`、`numpy`、`Pillow`、`scikit-learn`、`PyYAML`、`matplotlib`、`tqdm`、`pytest`（开发依赖）。按需使用 `psutil` 记录内存。

- 使用 PyTorch 官方安装页选择匹配操作系统、Python、NVIDIA 驱动的 CUDA 版 torch/torchvision：https://pytorch.org/get-started/locally/
- 不臆造当前可用 CUDA 安装命令，不因安装 torch 就假定 GPU 可用，不擅自升级显卡驱动。
- 记录 Python、torch、torchvision、CUDA runtime、驱动、操作系统、GPU 型号、总显存、CPU RAM 和磁盘空间。
- `uv.lock` 即依赖锁文件，替代 `requirements-lock.txt`；如需导出，使用 `uv export --format requirements-txt`，不得手工维护另一份清单。
- 新增依赖的审批流程见 §0.2；获批准后使用 `uv add`，并在 `PROGRESS.md` 记录包名、版本与理由。
- Windows 平台 DataLoader 使用 `if __name__ == "__main__":`；如多进程出错，开发阶段可将 workers 调为 0 并记录最终配置。

环境检查：

```bash
nvidia-smi
uv sync
uv run python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
uv run python -c "import torch, torchvision; print(torchvision.__version__); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO_CUDA')"
uv run python check_metrics.py
uv run python example_metrics.py
```

课程自检和人工示例应通过；示例预期 Image AUROC=1.0000、Pixel AUROC=0.8000。这是人工数组结果，禁止将其记录为模型成绩。

### 4.4 4060 Laptop 资源策略

- 先使用本地 GPU，逐类串行运行，只保留当前类别的模型与优化器。
- 先用 bottle 的正常训练图执行若干 step 和 1 epoch，测量真实显存峰值及耗时。
- 使用 `torch.amp` 或与已锁定 torch 版本兼容的 AMP 接口；GradScaler 配套使用。归一化、距离、融合和最终评测分数使用 FP32。
- batch size 在 P4 用真实显存实测后锁定，候选值为 16 或 32；不再回退到 4。训练开启 `drop_last=true` 消除尾 batch，使每 step 形状固定，避免尾 batch 的显存与耗时抖动。
- 显存不足时按以下顺序调整并记录：先降 batch size（32 → 16 → 8），再开 gradient accumulation 保持有效 batch，最后才降低输入分辨率；任何变更都要在锁定前完成并重新测时。
- 记录 `torch.cuda.max_memory_allocated()` 和 `max_memory_reserved()`，注意这与 `nvidia-smi` 的进程显存口径不同。
- 用实测每 step 时间与 `ceil((N_train - dropped) / batch_size) × epochs` 估计各类别耗时，不把估算写成实测；补充推理与 CPU AUROC 的独立耗时。
- 精确 Pixel AUROC 会在 CPU 上产生大量数组和排序临时内存，本机 RAM 只有 16 GiB，必须按以下方式处理：
  - 只加载一个类别，计算完立即释放该类别像素数据，再进入下一类；禁止同时保留 15 类的 pixel 数据。
  - mask 读入后转为 `bool`（1 byte/像素），异常图为 `float32`。
  - 每个类别的`pixel_auroc` 在独立子进程中运行（如 `multiprocessing` spawn 或单独的 `scripts.evaluate --category` 调用），进程退出即归还全部内存；父进程只读取子进程写出的 `metrics.json`。
  - 在 P3 用合成数据做一次 `160 × 1024 × 1024` 的内存压测（float32 分数 + bool mask + sklearn 排序临时量），当实测峰值超过可用 RAM 的 60% 时，才考虑按缺陷类型分块计算并加权合并（等价于全类别一次计算，不改变指标定义），该方案须在锁定前验证并记录。
- 不为省内存而下采样 mask、采样像素或替换课程指标。若精确评测确实 OOM，报告阻塞并建议增加 CPU RAM。
- 只有在实测资源不足、正式任务时间无法接受且学生授权后才考虑租卡。不要声称某配置一定能跑或预先给出未经实测的 GPU 小时数。

---

## 5. 推荐仓库结构

以下是目标结构，不要求覆盖已有合理组织。根目录已有课程 `README.md` 时保持其原样，新增 `PROJECT_README.md` 作为本工程运行手册；课程 `metrics.py` 与两个示例脚本保留原位置与内容。

```text
stfpm-mvtec/
├── AGENTS.md
├── PROGRESS.md
├── PROJECT_README.md
├── AD_assignment.pdf        # Git 忽略：课程材料
├── README.md                # 课程原始说明
├── metrics.py               # 课程统一实现，不修改
├── check_metrics.py
├── example_metrics.py
├── requirements.txt         # 可选：uv export 生成的只读导出
├── pyproject.toml           # uv 项目定义与直接依赖
├── uv.lock                  # uv 锁文件，提交 Git
├── .gitignore
├── configs/
│   └── stfpm.yaml
├── stfpm/
│   ├── __init__.py
│   ├── constants.py         # 15 类清单
│   ├── config.py            # 解析、校验、配置哈希
│   ├── data.py              # 训练/评测数据集
│   ├── model.py             # ResNet18 trunk、Teacher、Student
│   ├── losses.py            # feature_distance、stfpm_loss
│   ├── anomaly_map.py       # 插值、融合、原尺寸恢复与评分
│   ├── trainer.py           # 训练、日志、checkpoint、resume
│   ├── evaluator.py         # 推理、配对、调用课程指标
│   ├── visualization.py     # 仅展示，不修改评测数据
│   └── utils.py             # seed、设备、计时、环境记录
├── scripts/
│   ├── __init__.py
│   ├── check_data.py
│   ├── train.py
│   ├── evaluate.py
│   ├── run_all.py
│   ├── summarize.py
│   └── visualize.py
├── tests/
│   ├── test_data.py
│   ├── test_model.py
│   ├── test_loss.py
│   ├── test_anomaly_map.py
│   ├── test_evaluation.py
│   └── test_reproducibility.py
├── docs/
│   ├── EXPERIMENT_PLAN.md
│   ├── IMPLEMENTATION_NOTES.md
│   ├── SOURCES.md
│   ├── AI_USAGE.md
│   └── REPORT_OUTLINE.md
└── runs/                    # Git 忽略；真实运行产物
```

另有以下内容位于仓库根目录但**不纳入 Git**：`dataset1/`（MVTec AD 原始数据）、`AD_assignment.pdf`、`课程项目参考格式.docx`。

`runs/`、数据集、`.venv/`、缓存、临时文件和模型权重不提交 Git。配置、源代码、文档、必要的小型 fixture 与可追溯的结果摘要可以提交。

---

## 6. 训练实现

### 6.1 单类别训练

`trainer.py` 仅依赖 `MVTecTrainDataset`；不得导入或调用正式 evaluator 做 epoch-end evaluation。

1. 根据 seed 初始化 Python `random`、NumPy、torch CPU/CUDA RNG；为 DataLoader generator 和 worker 设置可复现种子。
2. 为当前类别创建新的 Student；Teacher 加载同一通用预训练版本。
3. 初始化只含 Student 参数的 AdamW、cosine scheduler 和 AMP scaler。
4. 每个 batch 执行 `optimizer.zero_grad(set_to_none=True)`，Teacher no_grad 前向、Student 前向、FP32 loss、反向、step。
5. 检查 loss 与梯度有限性；遇 NaN、Inf 或 AMP 持续跳过更新，记录失败并停止，不生成成功结果。
6. 按真实 batch 样本数加权计算 epoch mean loss，记录各层损失（来自 `stfpm_loss` 的第二个返回值）、lr、优化器实际更新次数、耗时，以及 `drop_last` 丢弃的样本数。
7. 每个 epoch 记录 loss 与 lr 到 `train.csv`，用于 P5 前的收敛性检查；固定使用第 50 epoch 的 `last.pt`（若锁定配置改变 epochs，则使用对应最终轮）。
8. 每 10 epochs 和最终 epoch 保存 checkpoint。
9. 不根据最小 test loss、test AUROC 或可视化图像选择权重；没有验证集时也不声称 `best.pt` 是验证最优。

训练结束应验证 Student 的至少部分参数真实变化、Teacher 参数及 BatchNorm buffers 未变化。允许在训练期间检查正常训练图的特征差异和损失曲线，但不要求损失严格单调下降。

### 6.2 checkpoint 与恢复

checkpoint 包含 `student_state_dict`、已完成 epoch、optimizer/scheduler/scaler 状态、RNG 状态、训练 shuffle generator 状态、类别、实验 ID、配置哈希、代码版本、Teacher 权重标识及哈希（可获取时）。记录模型与优化器参数规模。

- 默认按 epoch 边界恢复，不声称支持完全一致的 mid-epoch resume。
- 继续同一实验前校验类别、有效配置哈希、Teacher 标识与代码版本。
- 仅加载可信本地 checkpoint，避免执行来源不明的序列化文件。
- 保存采用临时文件后原子替换，失败不覆盖有效 checkpoint。
- `last.pt` 必须标明是否已完成预定训练轮数；未完成不得正式评价。
- `runs/<experiment_id>/<category>/` 互相独立；已有实验产物不可静默覆盖。

### 6.3 随机性与公平性

建议固定 seed=42，并记录 cuDNN deterministic/benchmark 等设置。确定性模式若因算子或平台限制不可用，应记录真实设置，不保证跨平台逐位相同。

同一类别的对照使用相同 baseline checkpoint（本项目主消融为仅推理变化）。若额外开展独立训练消融，须预先锁定种子、训练预算、预处理与 checkpoint 规则，除被研究因素外尽量保持一致。

---

## 7. 统一评测协议：严禁改写

课程 `metrics.py` 已经负责完整 ROC 曲线积分。调用方负责身份配对、形状、原图尺寸和连续分数。保持文件内容不变；可记录 SHA-256 证明未修改。

### 7.1 单类别评价

对每张真实测试图执行以下过程：

1. 获取图像和原始 `(H,W)`；将图像 tensor 送入当前类别的固定 Teacher/Student（图像可以按固定 320×320 组成 batch 前向，mask 不参与 batch）。
2. 生成连续异常图并恢复原图尺寸，计算原尺寸 max。
3. 依据完整 `sample_id` 找对应真值，正常图使用零 mask。
4. 校验 `mask.shape == anomaly_map.shape == orig_hw`，label 和 mask 语义一致、分数有限、map dtype 为 float32。
5. 使用相同顺序收集 `image_labels`、`image_scores`、`pixel_masks`、`anomaly_maps`；mask 在此处已是 bool 数组，异常图为 float32。
6. 当前类别全部正常和异常测试图完成后，在独立子进程中分别调用一次课程两个指标（见 §4.4），进程退出即释放像素数据。
7. 记录逐类指标和样本数，写出结果；父进程不保留该类别的像素数组，再进入下一类。

```python
from metrics import image_auroc, pixel_auroc

# 以下变量须来自当前类别的完整、同序、原尺寸测试样本。
image_auc = image_auroc(image_labels, image_scores)
pixel_auc = pixel_auroc(pixel_masks, anomaly_maps)
```

禁止：

- 只统计异常图或只统计异常区域。
- 将各图、各 batch 或各缺陷类型的 AUROC 平均代替逐类别完整 AUROC。
- 使用二值预测、展示热图、逐图 min-max、uint8 量化结果评分。
- 把所有类别分数合并为一个 AUROC。
- 把测试集 ROC 阈值扫描误用成部署阈值的选择依据。

### 7.2 宏平均

```python
assert set(results) == set(CATEGORIES)
assert len(results) == 15
assert all(row["status"] == "COMPLETED" for row in results.values())

macro_image = sum(results[c]["image_auroc"] for c in CATEGORIES) / 15
macro_pixel = sum(results[c]["pixel_auroc"] for c in CATEGORIES) / 15
```

内部 JSON/CSV 保留完整精度；报告最终统一格式化为四位小数、范围 `[0,1]`，先平均再舍入。缺类或失败时主结果宏平均标记 `INCOMPLETE`，不写 0、不用部分均值代替。部分消融可另行报告明确标注的子集均值。

### 7.3 结果产物

每个正式类别至少产生：

```text
runs/<experiment_id>/<category>/
├── config.resolved.yaml
├── env.json
├── train.csv
├── checkpoints/
│   └── last.pt
├── train_summary.json
├── prediction_index.csv
├── maps/
│   └── <defect_type>/<stem>.npy
├── metrics.json
└── figures/
```

`prediction_index.csv` 包含 `sample_id, label, orig_h, orig_w, image_score, map_path, mask_relpath`；`map_path` 不会因不同缺陷目录的同名文件冲突。`.npy` 原始异常图使用 float32，不包含伪彩图。

**原始异常图的存储策略**：全部 15 类测试图共 1,725 张，约 1,111 张为 1024×1024；以 float32 保存原尺寸异常图约需 **6.0 GiB**。处置规则：

- 默认 `save_raw_maps=true` 仅保存当前类别的 `.npy`；某类别评测与汇总表生成后，可在同一实验内保留其 `metrics.json`、`prediction_index.csv` 与 `figures/`，把 `maps/` 移到仓库外的归档目录，避免 15 类同时占用 6 GiB。
- 保留与否必须在 `docs/EXPERIMENT_PLAN.md` 和 `summary.json` 中显式记录：`raw_maps_retained: true/false` 及归档路径。不得在保留与删除之间含糊。
- 需要重新计算指标时，可用相同锁定 checkpoint 重新推理生成 `.npy`；这不改变已记录的分数。
- 若磁盘空间不足，先报告并等待学生决定，不擅自删除已产出的评测产物。

`metrics.json` 至少记录 `method, category, image_auroc, pixel_auroc, n_train, n_test_good, n_test_anomaly, checkpoint_sha256, training_config_sha256, ablation_config_sha256, status`。其中 `training_config_sha256` 只覆盖影响训练结果的字段，`ablation_config_sha256` 在基线中为 `null`；另记录实际训练、推理和评测耗时、硬件与 seed。

完整结果汇总输出到 `runs/<experiment_id>/results.csv`、`summary.json` 与 `results.md`。只从真实、已通过完整性检查的 `metrics.json` 自动生成结果，不手工录入论文数值。

---

## 8. 实验设计与锁定

### 8.1 主实验（必做）

实验 ID：`stfpm_base`。

- 固定三层特征、等权训练损失、乘积融合及原尺寸 max 评分。
- 15 类独立训练、独立最终评价，使用一套预先确认的超参数。
- 给出全部 15 类结果及 15 类宏平均。
- 训练配置（`training_config_sha256`）与消融配置完全分离：锁定基线后调参只影响消融实验，不会连带改动基线训练记录。

### 8.2 必做消融：多尺度融合 vs 单尺度推理

实验 ID：`single_scale_inference`。

研究问题：相较于三层异常图乘积融合，只使用中间尺度 `layer2` 的差异图，检测和定位结果有什么变化？

- 预先选择 bottle（常见物体）、carpet（纹理）、screw（细小结构、灰度原图），覆盖不同工业场景；这是基于数据类型的选择，而非测试成绩。
- 对三类直接复用主实验同一 checkpoint，不额外训练 Student；仅改为对 `layer2` 差异图插值、恢复原尺寸、取 max。
- 主实验与消融的预处理、权重、评价样本、指标和插值规则均相同。
- 这项消融检验的是**推理阶段多尺度融合**的影响，不足以证明多尺度训练本身优于单尺度训练。
- 用同类别基线结果比较变化量 `ablation - baseline`，正负变化均如实报告。不根据消融结果更换主方法。
- 子集均值只能与主方法同一子集比较，不与主方法 15 类宏平均直接比较。

| 实验 | 层（训练 / 推理） | 类别范围 | 额外训练 |
|---|---|---|---|
| STFPM baseline | 1,2,3 / 1,2,3（乘积） | 全部 15 类 | 必须 |
| Single-scale inference | 1,2,3 / 2 | bottle、carpet、screw | 否 |

**零训练成本的扩展消融**：这些变体只改变推理端的层选择与融合方式，复用主实验 checkpoint，不增加训练成本。注意每张图的异常图只有第二段插值（320×320 → 原尺寸）成本较高的部分相同，第一段逐层插值需要按层重算，但该成本远小于训练。建议在 P5 锁定前决定是否纳入：

| 实验 ID | 推理层 | 融合方式 | 用途 |
|---|---|---|---|
| `mean_three_scale` | 1,2,3 | 等权算术平均 | 检验乘积是否过度抑制弱响应 |
| `layer1_only` / `layer3_only` | 1 或 3 | 取 max | 单尺度对照，补全尺度效应 |

这些实验共用主实验 checkpoint，需在 `docs/EXPERIMENT_PLAN.md` 中预先登记类别范围（建议与必做消融相同的三类）、评价规则与结果目录；是否实施由学生在锁定前决定，未登记的变体不得在看过测试结果后追加。

若学生另行批准且资源允许，可在锁定前增加单层训练（仅 layer2 参与 loss）或输入分辨率对照（如 256 vs 320）；它们需要额外训练，是额外研究，不是主项目完成的前提。

### 8.3 收敛性与锁定前验证

课程默认不划验证集，因此不能用验证 loss 选择 checkpoint；但锁定 50 epochs 之前必须用**训练数据本身**确认收敛性：

- 记录每 epoch 训练损失（总量与逐层），观察后半程是否趋于平台、有无持续振荡或 NaN 重新出现。
- 在 locked 训练期间抽若干正常训练图（例如每类固定 8 张，seed 固定）计算特征差异图的分布，确认没有随 epoch 异常漂移；该诊断只用于训练稳定性判断，不进入指标。
- 若曲线在 50 epochs 内尚未收敛，先报告并给出证据，再由学生决定延长轮数或调整优化器；不得依据测试结果决定。
- 收敛性证据与曲线写入 `docs/EXPERIMENT_PLAN.md` 或 `runs/<experiment_id>/<category>/figures/`，作为锁定材料的一部分。

### 8.4 正式测试防泄漏门禁

在第一次真实测试集推理前，必须完成：

- 写出 `docs/EXPERIMENT_PLAN.md`，明确所有主实验/消融、类别、训练轮数、权重规则、seed、超参数、评分方式、预计资源和训练数据范围。
- 用正常训练图和人工 fixture 验证实现；完成任何基于训练数据的资源/稳定性调整。
- 记录全部正式实验的最终有效配置、代码版本（Git commit 与干净状态或源码快照哈希）、课程指标哈希。
- 得到学生确认，生成 `runs/<experiment_id>/experiment_lock.json`；正式训练读取并验证已锁定配置。
- 主方法全部类别训练完成后，记录所需 checkpoint 的 SHA-256，并冻结正式评价清单；再开展主实验和预先计划的消融。
- 正式 evaluator 校验锁定清单、类别、配置、checkpoint 和训练完成状态；未经锁定的真实测试调用应拒绝。人工 fixture 测试通过独立测试入口运行，不设置可绕过真实门禁的通用开关。

正式测试后只允许使用相同已锁定模型与规则重跑技术性失败（如程序中断）；保留失败记录。若发现确切实现缺陷，记录受影响实验、证据、修复及版本，由学生决定如何透明报告并在统一修复规则下重算，不能将其包装为普通调参或隐去旧结果。不得基于已观察的测试表现继续优化方法。

---

## 9. CLI 接口与运行流程

以下命令是 Agent 需要实现并验证的接口契约，不代表这些脚本已经存在。路径示例需替换为真实数据目录。所有命令通过 `uv run python -m scripts.<module>` 执行，避免根目录导入问题并确保使用项目锁定的环境；每个脚本提供 `--help`。

### 阶段 A：课程评分器和单元测试

```bash
uv run python check_metrics.py
uv run python example_metrics.py
uv run python -m pytest -q
```

### 阶段 B：正常训练数据检查与本地 smoke test

```bash
uv run python -m scripts.check_data --data-root "/path/to/mvtec_ad" --split train --category bottle
uv run python -m scripts.train --config configs/stfpm.yaml --data-root "/path/to/mvtec_ad" --category bottle --experiment-id smoke_bottle --smoke
```

`--smoke` 使用固定短训练（默认 1 epoch），产物单独存放并标记 `SMOKE_ONLY`，禁止作为正式 checkpoint。训练端 `--category` 与 `--all` 互斥；拒绝不合法类别。

### 阶段 C：学生确认并锁定正式方案

```bash
uv run python -m scripts.run_all --stage plan --config configs/stfpm.yaml --data-root "/path/to/mvtec_ad" --experiment-id stfpm_base
uv run python -m scripts.run_all --stage lock --config configs/stfpm.yaml --data-root "/path/to/mvtec_ad" --experiment-id stfpm_base
```

`plan` 只生成待确认的计划，不读真实测试图；`lock` 仅在学生确认后由 Agent 或学生调用，锁定主方法及消融定义。

### 阶段 D：正式训练与续跑

```bash
uv run python -m scripts.run_all --stage train --config configs/stfpm.yaml --data-root "/path/to/mvtec_ad" --experiment-id stfpm_base
```

`run_all` 逐类串行训练，默认不覆盖完成的类别。若中断，支持 `--resume`，对完整且哈希匹配的类别跳过，对未完成类别从有效 checkpoint 恢复；错误或缺失配置时明确退出。

可提供单类正式训练入口，使用同一个已锁定 experiment：

```bash
uv run python -m scripts.train --config configs/stfpm.yaml --data-root "/path/to/mvtec_ad" --category bottle --experiment-id stfpm_base
```

### 阶段 E：正式评价、消融和汇总

仅在配置锁定、训练完成、正式 checkpoint 清单冻结之后执行：

```bash
uv run python -m scripts.run_all --stage seal-checkpoints --config configs/stfpm.yaml --data-root "/path/to/mvtec_ad" --experiment-id stfpm_base
uv run python -m scripts.run_all --stage evaluate --config configs/stfpm.yaml --data-root "/path/to/mvtec_ad" --experiment-id stfpm_base
uv run python -m scripts.run_all --stage ablation --config configs/stfpm.yaml --data-root "/path/to/mvtec_ad" --experiment-id stfpm_base
uv run python -m scripts.summarize --experiment-id stfpm_base
uv run python -m scripts.visualize --experiment-id stfpm_base --data-root "/path/to/mvtec_ad" --category bottle
```

`run_all --stage evaluate` 对 15 类正式评价；每个类别的 `pixel_auroc` 在独立子进程中执行，避免 16 GiB 内存被多类别同时占用。`--stage ablation` 执行已锁定的推理变体（`single_scale_inference` 及 §8.2 中登记的可选零训练消融），结果单独存放于 `runs/stfpm_base/ablations/<ablation_name>/`，复用主实验 checkpoint，不重新训练。`scripts.evaluate` 也需支持同一锁定计划中的单类恢复执行；`scripts.summarize` 与可视化默认只读取保留的 `metrics.json` / `prediction_index.csv`，在 `maps/` 已归档时给出明确提示而不是报错。`summarize` 区分完整主结果与部分结果；`visualize` 只消费已有真实预测，不重新训练、不修改评分文件。

---

## 10. 自动化测试与验收标准

优先实现小规模、无需真实 MVTec 测试集或联网下载权重的 CPU 单元测试；有 CUDA 时补充 GPU smoke test。

| 测试项 | 必须验证 |
|---|---|
| 课程自检 | `check_metrics.py` 全部测试通过；人工示例与预期吻合 |
| 数据隔离 | 训练 dataset 只枚举当前类别 `train/good`；临时 fixture 中放置 test、mask、另一类别和越界路径，确认不会被读取 |
| 数据身份 | 不同缺陷目录同名 `000.png` 正确对应各自 mask；正常图全零 mask；异常 mask 缺失时报错 |
| 原尺寸 | 人工非方形及不同尺寸图像正确保留 `(H,W)`；灰度图正确转 3 通道 |
| mask 取值 | 0/1、0/255、bool 三种输入均被接受并归一为同一 bool 数组；0–255 之间的中间灰度值被拒绝 |
| 预处理后端 | Pillow bilinear 与 torch bilinear 在同一 fixture 上不等价（固定像素回归测试），防止实现被悄悄替换 |
| 特征形状 | 320×320 输入的三层输出与 §3.1 一致，batch=16 时形状不变；Teacher/Student 层名和形状匹配 |
| Teacher 冻结 | `model.train()` 后 Teacher 仍为 eval；优化器不含 Teacher；训练前后 Teacher 参数和 buffers 完全相同 |
| Student 更新 | 至少一次真实 backward/step 后有效 Student 参数变化、梯度有限，损失可计算 |
| Loss 数学 | 相同非零特征差异为 0；正交单位向量差异为 1；手算验证通道求和、空间均值、跨层求和；零向量无 NaN；`stfpm_loss` 逐层分项之和严格等于总损失 |
| 配置校验 | 已移除的 `layer_weights`、`gaussian_sigma` 字段出现时报错；训练配置哈希不受 `ablation` 段影响，反之亦然 |
| 融合 | 对人工常量差异图验证乘积结果；层序不改变乘积；输出 shape 正确 |
| 插值与评分 | 明确验证 `align_corners=False`；原尺寸图最大值与 image score 一致，而非模型输入图 max |
| 评测配对 | 人工 fixture 中混合正常和异常、不同尺寸；一次汇总计算每项 AUROC；与课程函数直接计算一致 |
| 原始分数 | 保存、读取 `.npy` 数值不变；可视化不修改原数组；评分不调用展示归一化 |
| 锁定机制 | 非法配置、未完成 checkpoint、错类别、哈希不符、未锁定真实测试入口应拒绝 |
| 汇总 | 15 类才产生主宏平均；缺类/重复/失败不产生完整宏平均；未舍入结果用于平均 |
| 内存 | `160 × 1024 × 1024` 合成数据（float32 + bool）跑一次 `pixel_auroc`，记录峰值 RSS；子进程评测结束后父进程内存回落到基线 |
| 恢复 | 小规模 epoch-boundary resume 正确恢复训练状态；不同实验配置被拒绝 |

可运行的最小测试用例应使用 `tmp_path` 构造目录、随机 tensor 或确定数值数组。不得把真实测试图复制到测试 fixture 中。所有测试实际运行状态写入 `PROGRESS.md`。

正式评测前检查计划锁定文件与各 checkpoint，正式评测后核对课程表中的测试总数和逐类样本数、每张 map/mask 的真实原尺寸及文件身份。数据不完整时失败退出并报告，不静默过滤样本。

---

## 11. 分析、可视化及报告

### 11.1 可视化

仅在正式评价完成后从已保存预测生成展示材料。每个案例建议包含：

```text
Original image | Ground-truth mask | Predicted heatmap | Heatmap overlay
```

- 正常与异常样例都展示；至少说明成功、失败各一类案例（若无明显失败，展示最困难案例并如实说明）。
- 展示色标和范围。若按图做 min-max 便于观察，应明确标注“仅供展示，不用于 AUROC”；优先选定类别共享色标以便比较。
- 根据真实标签、异常分数排序和局部响应分析案例；不将事后分析用于改模型或阈值。
- 可画真实训练 loss 曲线、逐类别两个 AUROC 对比图、消融差值图。不得用随机曲线或论文数值冒充实验。
- 图表中的标题、轴标签、图例优先使用英文以保证跨平台显示，正文分析可使用中文。

### 11.2 报告骨架（`docs/REPORT_OUTLINE.md`）

1. **任务与数据**：工业异常识别和定位、15 类场景、正常训练限制、Image/Pixel AUROC 定义与宏平均。
2. **研究动机与方法**：为何选择 STFPM，Teacher–Student 架构、多尺度特征、训练损失、异常图融合及原尺寸评分。
3. **实验设置**：实际输入尺寸、优化器、batch size（含 `drop_last` 丢弃数量）、epoch、seed、预训练来源、实际训练部分和可训练参数、checkpoint 规则、GPU/显存/耗时，以及用 train/good 损失曲线说明 50 epochs 收敛性；与原论文设置的差别。
4. **主结果**：方法、类别、Image AUROC、Pixel AUROC，完整 15 类及宏平均。表格使用真实运行产物。
5. **消融**：相同 checkpoint 下三层 vs 单层推理，三个预选类别的逐类结果、变化量及解释；如已登记并执行了平均融合或其它单尺度对照，一并报告。说明每项消融实际检验的是什么，避免超出其能支持的结论。
6. **案例与讨论**：成功/失败、热图、误检漏检的可能原因；区分观察事实与推测。
7. **局限和复现**：分辨率损失、特征蒸馏泛化、乘积融合可能抑制弱响应等作为待实际结果验证的机制分析；说明环境、命令、配置与失败，以及原始异常图是否长期保留。
8. **参考文献与 AI 使用说明**：列出论文、代码、数据及权重来源；区分借用内容、自行实现及 AI 辅助范围。最终 Word 报告按课程提供的 `课程项目参考格式.docx` 排版（封面、章节层级、TOC、图表与参考文献样式），模板中的示例正文不得保留。

AUROC 解释应与课程手册一致：随阈值扫描得到 TPR/FPR，完整 FPR∈[0,1] 下的曲线面积；像素级聚合整个类别的像素。报告值以 0–1 表示而非百分数。

课程还要求不超过 5 分钟的 presentation，纸质报告需在展示前提交。建议准备任务与动机、方法、真实实验、消融与案例、结论约五个部分。提交时间以课程实际通知为准。

### 11.3 主结果表生成规则

```text
Method       Category       Image AUROC    Pixel AUROC
STFPM        carpet         <actual>       <actual>
...          ...            ...            ...
STFPM        zipper         <actual>       <actual>
STFPM        Macro (15)     <actual>       <actual>
```

`<actual>` 是模板占位符，不是数字结果；正式报告不可保留未说明的占位符。若未完成，明确显示实际完成范围与阻塞原因。

---

## 12. Agent 任务清单与阶段门槛

请按顺序执行，不要一次性生成未经验证的大量代码。每阶段有明确通过条件，未通过先修复或记录阻塞。

| 阶段 | 任务 | 完成标准 |
|---|---|---|
| P0 | 阅读材料、仓库审计、环境检查 | 保存真实环境信息、评分器自检通过；识别数据路径和缺失条件；确认 Git 仓库状态与 `uv` 可用性 |
| P1 | Git/uv 初始化、基础工程、数据模块、配置 | 仓库已初始化并配置 `.gitignore`；`pyproject.toml` 与 `uv.lock` 就绪；正常数据隔离和人工配对测试通过 |
| P2 | STFPM 网络、Loss、异常图 | 数学/shape/Teacher 冻结/Student 更新单测通过 |
| P3 | 训练与恢复、评测器、CLI | 人工 fixture 端到端跑通；日志、checkpoint、精确 AUROC 接口正确；`160 × 1024 × 1024` 内存压测与子进程评测验证通过 |
| P4 | 本地 bottle smoke | 仅正常训练图，至少完成短训练；实测 batch 16/32 的显存与耗时并锁定 batch size；不得测试真实缺陷图 |
| P5 | 确认正式实验计划 | 用 train/good 的 loss 曲线确认 50 epochs 收敛；学生确认所有配置与已登记的推理消融，生成 lock（训练配置哈希与消融配置哈希分离） |
| P6 | 完整 15 类训练 | 每类实际训练完成，日志/配置/权重齐全，冻结 checkpoint 清单 |
| P7 | 正式完整评测及消融 | 每类指标正确，完整 15 类宏平均、必做消融与已登记消融、原始预测可追溯或归档路径清晰 |
| P8 | 分析与交付 | 图表、案例、复现手册、报告骨架、引用和 AI 使用说明，学生复核 |

若任务只能进行到 P3 或 P4（例如未提供数据或没有可用 GPU），应交付已实现且已验证的代码与真实测试输出，不宣称 P6–P8 已完成。

### 12.1 `PROGRESS.md` 最小记录格式

```markdown
## Pn — 阶段名称
- 状态：TODO / IN_PROGRESS / DONE / BLOCKED
- 修改文件：
- 执行命令：
- 实际输出与产物：
- 检查结果：
- 配置变更及理由：
- 依赖变更：无 / 包名 版本（审批记录）
- Git 提交：<commit hash> <subject>
- 阻塞/风险：
- 下一项：
```

每次接续任务先读本文件和 `PROGRESS.md`，检查磁盘上的真实产物，再决定下一步；不要重复跑已完成且哈希匹配的实验。

---

## 13. 最终交付清单（Definition of Done）

只有满足以下条件才可以向学生报告整个项目已经完成：

- [ ] 课程原始 `metrics.py` 未被修改，课程自检与项目单元测试真实通过。
- [ ] 项目代码可从文档中的命令运行，环境和配置可重建。
- [ ] 有证据证明每类实际训练 Student，Teacher 未被更新。
- [ ] 测试前配置和评分规则锁定，并有 checkpoint 清单；不存在测试数据参与训练/选择。
- [ ] 主实验 15 类完整训练与评价，完整宏平均由未舍入逐类指标得出。
- [ ] 至少一项预先确定的真实消融完成，公平比较且明确适用范围。
- [ ] 原尺寸连续异常图、图像分数、文件配对和逐类指标可追溯。
- [ ] 训练日志、硬件/耗时记录、成功与失败案例、局限性及真实负结果齐全。
- [ ] 已提交运行手册、依赖、配置、训练/测试命令及来源/AI 使用说明。
- [ ] 项目由 Git 管理，提交历史为按阶段划分的原子提交，均符合 `git-commit-rules`；无临时/调试产物被提交。
- [ ] 依赖由 `pyproject.toml` 与 `uv.lock` 定义并已提交，`uv sync` 可重建环境；所有新增依赖均有学生审批记录。
- [ ] 学生能够解释为何只用正常图、Teacher 为何冻结、通道归一化与特征匹配、乘积融合，以及两个 AUROC 的计算方式。

未通过的项保持未勾选并给出原因，不用占位数字或口头保证替代。

---

## 14. 参考资料、实现来源及 AI 使用

### 课程依据（本仓库随附材料）

- `AD_assignment.pdf`：第 1 页任务与数据规模，第 2 页数据隔离和模型训练要求，第 3–4 页统一评测及报告要求。
- `课程项目参考格式.docx`：课程 Word 报告排版模板（封面、章节层级、TOC、图表与参考文献样式）。只用于最终报告排版，不提供任务要求或技术规范；模板正文示例内容（关于 SplattingAvatar）与本项目无关，不得照搬。
- `README.md`：数据使用、统一调用、原尺寸连续分数、配对与宏平均规则。（原说明中手册文件名为 docx；实际提供的是 PDF。）
- `metrics.py`：课程最终评分接口 `image_auroc`、`pixel_auroc`。
- `check_metrics.py`、`example_metrics.py`：固定人工数组自检及示例。

### 算法与工程参考

1. Guodong Wang, Shumin Han, Errui Ding, Di Huang. *Student-Teacher Feature Pyramid Matching for Anomaly Detection*. BMVC 2021.
   - 论文：https://arxiv.org/abs/2103.04257
   - BMVC 论文：https://www.bmva-archive.org.uk/bmvc/2021/assets/papers/1273.pdf
   - 重点：第 3 节（式 1–4、图 2）、第 4.2 节（网络与实验配置）、第 5 节（消融思想）。
2. 作者公开仓库：https://github.com/gdwang08/STFPM
   - 用于核对来源和实现思路。本仓库优先独立实现课程适配版本，不直接下载其 MVTec AD 专用 checkpoint。作者仓库 README 的训练示例与论文配置也不完全相同。
   - 作者仓库声明 GPL-3.0；如实际复制代码，先核对许可证，遵守署名、许可及再分发义务，并在 `docs/SOURCES.md` 记录具体文件和 commit。
3. torchvision ResNet18：https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html
   - 用于通用 ImageNet 权重与网络定义；记录实际依赖版本和权重标识。
4. MVTec AD 官方数据集：https://www.mvtec.com/company/research/datasets/mvtec-ad
   - 下载前阅读官方使用许可，不重新分发不允许分发的数据。

在 `docs/SOURCES.md` 中记录实际参考/借用来源及用途；没有直接使用的代码不要声明为已复用。在 `docs/AI_USAGE.md` 中诚实记录本指导文件及后续 AI 对设计、实现、调试、测试、文档的具体帮助，保留学生的复核和修改记录。

---

## 15. Agent 的首次行动

收到本文件后，先进行以下非破坏性工作，而不是直接训练全部类别：

1. 阅读本文件、课程 PDF、README、metrics 和两个自检脚本。
2. 检查工作目录、Git 状态、已存在的实现、Python/PyTorch/CUDA、`uv` 及可用数据路径；若目录尚未纳入 Git，先与学生确认后再 `git init` 并建立 `.gitignore`。
3. 运行课程评分器自检；若依赖缺失，记录原因并给出基于 `uv` 的可复现安装方案，新增依赖须先经学生审查。
4. 创建或更新 `PROGRESS.md`，列出已有部分、缺失模块、P0–P4 的具体实施步骤。
5. 按阶段实现最小 STFPM 工程和 CPU 单测，然后用 bottle 的正常训练样本执行 smoke test（有数据和授权时）；每个通过的阶段用 `git-commit-rules` 做一次原子提交。
6. 根据真实资源与训练状态准备正式实验锁定方案，等待学生确认后再执行正式长训练及最终评价。

每次回复学生时简要说明：已完成什么、实际验证证据、仍有哪些问题、下一步是什么。明确区分计划、实现、已运行、通过验证和已完成真实实验。
