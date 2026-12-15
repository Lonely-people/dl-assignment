"""Memory-Augmented SimpleNet 的正常特征记忆库、分位数校准与双分支融合模块。

依据研究设计：
1. 记忆库分支直接共享冻结骨干 + PatchAggregator 输出的局部特征 :math:`F_p`，
   保存当前类别 ``train/good`` 正常特征的 L2 归一化记忆库 :math:`\\mathcal{M}`；
2. 最近邻异常分数为 :math:`A_M(p) = \\min_{m \\in \\mathcal{M}} \\|\\hat F_p - \\hat m\\|_2^2`；
3. 使用 ``train/good`` 计算各自分支的分位数统计量 ``(Q_50, Q_99)``，并在校准检索时
   排除同源训练图像（``source_index == image_index``），避免自检索压低正常分布；
4. 校准分数 :math:`\\widetilde A = (A - Q_{50}) / (Q_{99} - Q_{50} + \\epsilon)`，
   默认等权融合 :math:`\\alpha \\widetilde A_S + (1 - \\alpha) \\widetilde A_M`（\\alpha=0.5）；
5. 支持检测与定位解耦：图像级分数独立使用 :math:`\\max(\\operatorname{Restore}(A_S))`，
   像素级定位使用融合异常图。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from stfpm.data import MVTecTrainDataset
from stfpm.utils import Timer

from .model import SimpleNet

_VALID_SAMPLING = ("coreset", "random")
_VALID_CALIBRATION = ("quantile", "none")
_VALID_PIXEL_FUSIONS = ("average", "consistency")
_VALID_IMAGE_SCORE_MODES = ("legacy", "simplenet_max", "fused_max", "consistent_peak_region")


@dataclass(frozen=True)
class MemoryBank:
    """类别级 L2 归一化正常特征记忆库及特征来源图像索引。"""

    features: torch.Tensor  # [M, D], float32, unit-norm
    source_indices: torch.Tensor  # [M], int64
    feature_dim: int
    sampling: str
    n_train_images: int

    def to(self, device: torch.device) -> "MemoryBank":
        return MemoryBank(
            features=self.features.to(device),
            source_indices=self.source_indices.to(device),
            feature_dim=self.feature_dim,
            sampling=self.sampling,
            n_train_images=self.n_train_images,
        )


@dataclass(frozen=True)
class CalibrationStats:
    """正常训练集上的双分支分位数校准统计量。"""

    q50_s: float
    q99_s: float
    q50_m: float
    q99_m: float
    eps: float
    n_calibration_images: int
    exclude_same_source: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "q50_s": float(self.q50_s),
            "q99_s": float(self.q99_s),
            "q50_m": float(self.q50_m),
            "q99_m": float(self.q99_m),
            "eps": float(self.eps),
            "scale_s": float(self.q99_s - self.q50_s + self.eps),
            "scale_m": float(self.q99_m - self.q50_m + self.eps),
            "n_calibration_images": int(self.n_calibration_images),
            "exclude_same_source": bool(self.exclude_same_source),
        }


def compute_memory_distance(
    query_features: torch.Tensor,
    memory_features: torch.Tensor,
    *,
    source_indices: torch.Tensor | None = None,
    exclude_image_index: int | None = None,
    chunk_size: int = 4096,
) -> torch.Tensor:
    """计算 L2 归一化特征最近邻平方欧氏距离 ``min_m ||q_hat - m_hat||_2^2``。

    支持 ``[B, D, H, W]``（返回 ``[B, 1, H, W]``）或 ``[N, D]``（返回 ``[N]``）。
    当传入 ``exclude_image_index`` 时，强制屏蔽 ``source_indices == exclude_image_index``
    的记忆库条目，防止校准时同源图像检索到自身。
    """
    if memory_features.ndim != 2 or memory_features.shape[0] == 0:
        raise ValueError(f"memory_features 必须是非空二维张量 [M, D]，收到 {tuple(memory_features.shape)}")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size 必须为正整数，收到 {chunk_size!r}")

    is_map = query_features.ndim == 4
    if is_map:
        batch, channels, height, width = query_features.shape
        flat = query_features.permute(0, 2, 3, 1).reshape(batch * height * width, channels)
    elif query_features.ndim == 2:
        flat = query_features
    else:
        raise ValueError(
            f"query_features 必须是 [B, D, H, W] 或 [N, D]，收到 {tuple(query_features.shape)}"
        )

    if flat.shape[1] != memory_features.shape[1]:
        raise ValueError(
            f"查询特征维度 {flat.shape[1]} != 记忆库维度 {memory_features.shape[1]}"
        )
    if not torch.isfinite(flat).all():
        raise ValueError("query_features 含 NaN/Inf")
    if not torch.isfinite(memory_features).all():
        raise ValueError("memory_features 含 NaN/Inf")

    active_memory = memory_features.float()
    if exclude_image_index is not None:
        if source_indices is None:
            raise ValueError("指定 exclude_image_index 时必须同时提供 source_indices")
        if source_indices.shape != (memory_features.shape[0],):
            raise ValueError(
                f"source_indices 形状 {tuple(source_indices.shape)} != ({memory_features.shape[0]},)"
            )
        valid_mask = source_indices != int(exclude_image_index)
        if not bool(valid_mask.any()):
            raise ValueError(
                f"排除图像索引 {exclude_image_index} 后记忆库为空，无法进行非自检索校准"
            )
        active_memory = active_memory[valid_mask]

    m_norm = F.normalize(active_memory, p=2, dim=-1, eps=1e-12)
    m_sq = m_norm.square().sum(dim=-1).unsqueeze(0)  # [1, M_active]
    m_t = m_norm.t()  # [D, M_active]

    min_chunks: list[torch.Tensor] = []
    n_queries = flat.shape[0]
    for start in range(0, n_queries, chunk_size):
        q_chunk = F.normalize(flat[start : start + chunk_size].float(), p=2, dim=-1, eps=1e-12)
        q_sq = q_chunk.square().sum(dim=-1, keepdim=True)
        dist_sq = (q_sq + m_sq - 2.0 * (q_chunk @ m_t)).clamp_min(0.0)
        min_chunks.append(dist_sq.min(dim=-1).values)

    result = torch.cat(min_chunks, dim=0)
    if is_map:
        return result.reshape(batch, height, width, 1).permute(0, 3, 1, 2).contiguous()
    return result


def uniform_random_sample(n_total: int, target_size: int, *, seed: int) -> torch.Tensor:
    """确定性无放回均匀随机采样索引（返回 CPU int64 张量）。"""
    if n_total <= 0:
        raise ValueError(f"n_total 必须为正整数，收到 {n_total!r}")
    if target_size <= 0:
        raise ValueError(f"target_size 必须为正整数，收到 {target_size!r}")
    if target_size >= n_total:
        return torch.arange(n_total, dtype=torch.long)
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    return torch.randperm(n_total, generator=generator)[:target_size].to(torch.long)


def greedy_coreset_sample(
    features: torch.Tensor,
    target_size: int,
    *,
    seed: int,
    proj_dim: int = 128,
) -> torch.Tensor:
    """贪心 k-center coreset 采样，返回选中的行索引（CPU int64）。"""
    if features.ndim != 2 or features.shape[0] == 0:
        raise ValueError(f"features 必须是非空二维张量，收到 {tuple(features.shape)}")
    if target_size <= 0:
        raise ValueError(f"target_size 必须为正整数，收到 {target_size!r}")
    if proj_dim <= 0:
        raise ValueError(f"proj_dim 必须为正整数，收到 {proj_dim!r}")

    n_total, feat_dim = features.shape
    if target_size >= n_total:
        return torch.arange(n_total, dtype=torch.long)

    work = features.float()
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    if feat_dim > proj_dim:
        proj = torch.randn(feat_dim, proj_dim, generator=generator, dtype=torch.float32) / math.sqrt(
            float(proj_dim)
        )
        work = work @ proj.to(work.device)

    work_sq = work.square().sum(dim=-1)
    first_idx = int(torch.randint(0, n_total, (1,), generator=generator).item())
    selected: list[int] = [first_idx]
    selected_mask = torch.zeros(n_total, dtype=torch.bool, device=work.device)
    selected_mask[first_idx] = True

    center = work[first_idx]
    min_dist_sq = (work_sq + work_sq[first_idx] - 2.0 * (work @ center)).clamp_min(0.0)
    min_dist_sq.masked_fill_(selected_mask, -1.0)

    for _ in range(target_size - 1):
        next_idx = int(torch.argmax(min_dist_sq).item())
        selected.append(next_idx)
        selected_mask[next_idx] = True
        center = work[next_idx]
        dist_sq = (work_sq + work_sq[next_idx] - 2.0 * (work @ center)).clamp_min(0.0)
        min_dist_sq = torch.minimum(min_dist_sq, dist_sq)
        min_dist_sq.masked_fill_(selected_mask, -1.0)

    return torch.tensor(selected, dtype=torch.long)


def calibrate_score_map(
    score_map: torch.Tensor,
    q50: float,
    q99: float,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """使用正常训练集分位数进行线性稳健校准：``(A - Q50) / (Q99 - Q50 + eps)``。"""
    if eps <= 0 or not math.isfinite(eps):
        raise ValueError(f"eps 必须为正有限数，收到 {eps!r}")
    denom = float(q99) - float(q50) + float(eps)
    if denom <= 0 or not math.isfinite(denom):
        raise ValueError(f"校准分母非法：q50={q50!r}, q99={q99!r}, eps={eps!r}")
    return (score_map.float() - float(q50)) / denom


def calibrate_dual_branch_maps(
    a_s: torch.Tensor,
    a_m: torch.Tensor,
    stats: CalibrationStats | None,
    *,
    calibration: str = "quantile",
) -> tuple[torch.Tensor, torch.Tensor]:
    """分别校准 SimpleNet 分支 ``a_s`` 与 Memory 分支 ``a_m``，返回 ``(S, M)``。"""
    if a_s.shape != a_m.shape:
        raise ValueError(f"a_s 形状 {tuple(a_s.shape)} != a_m 形状 {tuple(a_m.shape)}")
    if calibration not in _VALID_CALIBRATION:
        raise ValueError(f"calibration 必须是 {list(_VALID_CALIBRATION)} 之一，收到 {calibration!r}")
    if calibration == "quantile":
        if stats is None:
            raise ValueError("calibration='quantile' 时必须提供 CalibrationStats")
        cal_s = calibrate_score_map(a_s, stats.q50_s, stats.q99_s, eps=stats.eps)
        cal_m = calibrate_score_map(a_m, stats.q50_m, stats.q99_m, eps=stats.eps)
    else:
        cal_s = a_s.float()
        cal_m = a_m.float()
    return cal_s, cal_m


def compute_dual_branch_maps(
    a_s: torch.Tensor,
    a_m: torch.Tensor,
    stats: CalibrationStats | None,
    *,
    calibration: str = "quantile",
    fusion_alpha: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """计算校准后的平均响应图 ``F(p)`` 与空间一致性响应图 ``C(p)=min(S(p), M(p))``。"""
    if not 0.0 <= float(fusion_alpha) <= 1.0 or not math.isfinite(fusion_alpha):
        raise ValueError(f"fusion_alpha 必须在 [0, 1] 内，收到 {fusion_alpha!r}")
    cal_s, cal_m = calibrate_dual_branch_maps(a_s, a_m, stats, calibration=calibration)
    alpha = float(fusion_alpha)
    average_map = alpha * cal_s + (1.0 - alpha) * cal_m
    consistency_map = torch.minimum(cal_s, cal_m)
    return average_map, consistency_map


def fuse_calibrated_maps(
    a_s: torch.Tensor,
    a_m: torch.Tensor,
    stats: CalibrationStats | None,
    *,
    calibration: str = "quantile",
    fusion_alpha: float = 0.5,
) -> torch.Tensor:
    """按配置校准并融合 SimpleNet 分支 ``a_s`` 与 Memory 分支 ``a_m``（返回 ``F(p)``）。"""
    average_map, _ = compute_dual_branch_maps(
        a_s, a_m, stats, calibration=calibration, fusion_alpha=fusion_alpha
    )
    return average_map


def resolve_region_topk(
    n_patches: int,
    *,
    topk: int | None = None,
    topk_ratio: float = 0.01,
) -> int:
    """确定 Top-K 区域均值所取的 patch 数量（例如 40×40 的 1% 为 K=16）。"""
    if isinstance(n_patches, bool) or not isinstance(n_patches, int) or n_patches <= 0:
        raise ValueError(f"n_patches 必须是正整数，收到 {n_patches!r}")
    if topk is not None:
        if isinstance(topk, bool) or not isinstance(topk, int) or topk <= 0:
            raise ValueError(f"topk 必须是正整数，收到 {topk!r}")
        return min(int(topk), n_patches)
    ratio = float(topk_ratio)
    if not 0.0 < ratio <= 1.0 or not math.isfinite(ratio):
        raise ValueError(f"topk_ratio 必须在 (0, 1] 内，收到 {topk_ratio!r}")
    return max(1, min(n_patches, int(round(n_patches * ratio))))


def compute_peak_region_scores(
    average_map: torch.Tensor,
    consistency_map: torch.Tensor,
    *,
    peak_weight: float = 0.5,
    topk: int | None = None,
    topk_ratio: float = 0.01,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """计算峰值与 Top-K 区域联合图像异常分数。

    定义：
    - ``s_peak = max_p C(p)``（局部峰值，保留微小缺陷信号并抑制单分支尖峰）
    - ``s_region = mean_{p in TopK(F)} F(p)``（Top-K 区域均值，衡量多 patch 异常响应）
    - ``s_image = peak_weight * s_peak + (1 - peak_weight) * s_region``

    返回 ``(s_image, s_peak, s_region, resolved_k)``。
    """
    if average_map.ndim != 4 or average_map.shape[1] != 1:
        raise ValueError(
            f"average_map 必须是 [B, 1, H, W]，收到 {tuple(average_map.shape)}"
        )
    if consistency_map.shape != average_map.shape:
        raise ValueError(
            f"consistency_map 形状 {tuple(consistency_map.shape)} != average_map 形状 {tuple(average_map.shape)}"
        )
    if not torch.isfinite(average_map).all():
        raise ValueError("average_map 含 NaN/Inf")
    if not torch.isfinite(consistency_map).all():
        raise ValueError("consistency_map 含 NaN/Inf")
    weight = float(peak_weight)
    if not 0.0 <= weight <= 1.0 or not math.isfinite(weight):
        raise ValueError(f"peak_weight 必须在 [0, 1] 内，收到 {peak_weight!r}")

    batch, _, height, width = average_map.shape
    n_patches = height * width
    k = resolve_region_topk(n_patches, topk=topk, topk_ratio=topk_ratio)
    flat_f = average_map.float().reshape(batch, n_patches)
    flat_c = consistency_map.float().reshape(batch, n_patches)

    s_peak = flat_c.max(dim=-1).values
    s_region = torch.topk(flat_f, k=k, dim=-1).values.mean(dim=-1)
    s_image = weight * s_peak + (1.0 - weight) * s_region
    return s_image, s_peak, s_region, k


@torch.inference_mode()
def build_memory_bank_and_calibration(
    model: SimpleNet,
    dataset: MVTecTrainDataset,
    *,
    device: torch.device,
    memory_size: int = 4096,
    sampling: str = "coreset",
    batch_size: int = 8,
    seed: int = 42,
    calibration_eps: float = 1e-6,
    exclude_same_source: bool = True,
    proj_dim: int = 128,
    candidate_pool_size: int = 40960,
) -> tuple[MemoryBank, CalibrationStats, float]:
    """仅读取 ``train/good`` 构建正常记忆库并计算双分支分位数校准统计量。

    采用两遍扫描以严格控制内存与显存：
    1. 第一遍按图像分层抽取候选池（<= ``candidate_pool_size``），再执行
       ``coreset`` 或 ``random`` 采样得到 L2 归一化记忆库 ``[M, D]``；
    2. 第二遍用同一模型计算全部 ``train/good`` 的 ``A_S`` 与排除同源后的 ``A_M``，
       求得精确 ``(Q50, Q99)``。
    """
    if sampling not in _VALID_SAMPLING:
        raise ValueError(f"sampling 必须是 {list(_VALID_SAMPLING)} 之一，收到 {sampling!r}")
    if memory_size <= 0:
        raise ValueError(f"memory_size 必须为正整数，收到 {memory_size!r}")
    if candidate_pool_size <= 0:
        raise ValueError(f"candidate_pool_size 必须为正整数，收到 {candidate_pool_size!r}")
    n_images = len(dataset)
    if exclude_same_source and n_images < 2:
        raise ValueError(f"启用同源图像排除校准时至少需要 2 张训练图，当前只有 {n_images} 张")

    timer = Timer()
    timer.start("memory_build")
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    # 确定候选池每张图的抽样预算，避免在全量 patch 上爆内存。
    pool_feats: list[torch.Tensor] = []
    pool_sources: list[torch.Tensor] = []
    per_image_cap: int | None = None
    feat_dim: int | None = None

    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    img_offset = 0
    for images in loader:
        images = images.to(device)
        aggregated = model.extract_features(images)
        batch, channels, height, width = aggregated.shape
        n_patches = height * width
        if feat_dim is None:
            feat_dim = channels
            total_patches = n_images * n_patches
            effective_pool = max(int(candidate_pool_size), int(memory_size))
            if total_patches > effective_pool:
                per_image_cap = max(1, math.ceil(effective_pool / n_images))

        norm_feats = F.normalize(
            aggregated.permute(0, 2, 3, 1).reshape(batch, n_patches, channels).float(),
            p=2,
            dim=-1,
            eps=1e-12,
        )
        for b in range(batch):
            img_idx = img_offset + b
            img_feats = norm_feats[b]
            if per_image_cap is not None and n_patches > per_image_cap:
                chosen = torch.randperm(n_patches, generator=generator)[:per_image_cap].to(
                    img_feats.device
                )
                img_feats = img_feats[chosen]
            pool_feats.append(img_feats.cpu())
            pool_sources.append(torch.full((img_feats.shape[0],), img_idx, dtype=torch.long))
        img_offset += batch

    assert feat_dim is not None
    all_pool_feats = torch.cat(pool_feats, dim=0)
    all_pool_sources = torch.cat(pool_sources, dim=0)

    if sampling == "coreset":
        selected_idx = greedy_coreset_sample(
            all_pool_feats.to(device), memory_size, seed=seed, proj_dim=proj_dim
        )
    else:
        selected_idx = uniform_random_sample(all_pool_feats.shape[0], memory_size, seed=seed)

    mem_feats = F.normalize(all_pool_feats[selected_idx].float(), p=2, dim=-1, eps=1e-12).to(device)
    mem_sources = all_pool_sources[selected_idx].to(device)
    memory_bank = MemoryBank(
        features=mem_feats,
        source_indices=mem_sources,
        feature_dim=feat_dim,
        sampling=sampling,
        n_train_images=n_images,
    )

    # 第二遍：计算正常训练集上的双分支分数分布（排除同源图像）
    s_scores_list: list[np.ndarray] = []
    m_scores_list: list[np.ndarray] = []
    img_offset = 0
    for images in loader:
        images = images.to(device)
        features, patch_s = model.predict_features_and_patch_scores(images)
        s_scores_list.append(patch_s.cpu().numpy().ravel())
        batch = features.shape[0]
        for b in range(batch):
            img_idx = img_offset + b
            exclude_idx = img_idx if exclude_same_source else None
            patch_m = compute_memory_distance(
                features[b : b + 1],
                memory_bank.features,
                source_indices=memory_bank.source_indices,
                exclude_image_index=exclude_idx,
            )
            m_scores_list.append(patch_m.cpu().numpy().ravel())
        img_offset += batch

    all_s = np.concatenate(s_scores_list).astype(np.float64, copy=False)
    all_m = np.concatenate(m_scores_list).astype(np.float64, copy=False)
    q50_s, q99_s = np.quantile(all_s, [0.50, 0.99])
    q50_m, q99_m = np.quantile(all_m, [0.50, 0.99])

    stats = CalibrationStats(
        q50_s=float(q50_s),
        q99_s=float(q99_s),
        q50_m=float(q50_m),
        q99_m=float(q99_m),
        eps=float(calibration_eps),
        n_calibration_images=n_images,
        exclude_same_source=bool(exclude_same_source),
    )
    elapsed = timer.stop("memory_build")
    return memory_bank, stats, elapsed
