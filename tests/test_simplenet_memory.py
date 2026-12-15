"""Memory-Augmented SimpleNet 与检测定位解耦的单元测试及端到端 fixture 验证。"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
import yaml
from PIL import Image

from scripts.simplenet_run_all import main as run_all_main
from scripts.simplenet_summarize import main as summarize_main
from simplenet.config import load_config
from simplenet.evaluator import evaluate_category
from simplenet.locking import seal_checkpoints, write_lock
from simplenet.memory import (
    CalibrationStats,
    build_memory_bank_and_calibration,
    calibrate_score_map,
    compute_dual_branch_maps,
    compute_memory_distance,
    compute_peak_region_scores,
    fuse_calibrated_maps,
    greedy_coreset_sample,
    resolve_region_topk,
    uniform_random_sample,
)
from simplenet.model import BackboneExtractor, build_simplenet
from simplenet.trainer import train_category
from stfpm.data import MVTecTrainDataset


def _write_png(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)


def _build_synthetic_root(tmp_path: Path, n_train: int = 4) -> Path:
    rng = np.random.default_rng(123)
    root = tmp_path / "data"
    for idx in range(n_train):
        img = rng.integers(90, 140, size=(32, 32, 3), dtype=np.uint8)
        _write_png(root / "bottle" / "train" / "good" / f"{idx:03d}.png", img)

    good_test = rng.integers(90, 140, size=(32, 32, 3), dtype=np.uint8)
    _write_png(root / "bottle" / "test" / "good" / "000.png", good_test)

    anom_test = rng.integers(90, 140, size=(24, 40, 3), dtype=np.uint8)
    anom_test[6:14, 10:22, :] = 240
    _write_png(root / "bottle" / "test" / "broken_large" / "000.png", anom_test)

    mask = np.zeros((24, 40), dtype=np.uint8)
    mask[6:14, 10:22] = 255
    _write_png(root / "bottle" / "ground_truth" / "broken_large" / "000_mask.png", mask)
    return root


def _small_memory_config(tmp_path: Path, *, decouple: bool = True, calibration: str = "quantile", fusion_alpha: float = 0.5) -> tuple:
    raw = yaml.safe_load((Path(__file__).parents[1] / "configs" / "simplenet_memory.yaml").read_text())
    raw["data"]["image_size"] = [32, 32]
    raw["model"].update({"backbone": "resnet18", "adapter_dim": None, "discriminator_hidden_dim": 64})
    raw["train"].update({"epochs": 1, "batch_size": 2, "num_workers": 0, "amp": False})
    raw["eval"]["batch_size"] = 2
    raw["eval"]["save_raw_maps"] = True
    raw["eval"]["memory"].update(
        {
            "memory_size": 16,
            "calibration": calibration,
            "fusion_alpha": fusion_alpha,
            "decouple_image_score": decouple,
            "proj_dim": 16,
            "candidate_pool_size": 64,
        }
    )
    raw["experiment"]["name"] = "sn_mem_test"
    path = tmp_path / f"mem_{decouple}_{calibration}_{fusion_alpha}.yaml"
    path.write_text(yaml.safe_dump(raw))
    return load_config(str(path)), path


def test_memory_distance_math_and_chunking() -> None:
    memory = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    queries = torch.tensor(
        [
            [2.0, 0.0, 0.0],   # 归一化后与 m0 相同 -> dist=0
            [0.0, 0.0, 3.0],   # 与两个记忆向量正交 -> dist=2
            [-5.0, 0.0, 0.0],  # 与 m0 相反，与 m1 正交 -> min dist=2
        ]
    )
    d_unchunked = compute_memory_distance(queries, memory, chunk_size=10)
    d_chunked = compute_memory_distance(queries, memory, chunk_size=1)
    assert torch.allclose(d_unchunked, torch.tensor([0.0, 2.0, 2.0]), atol=1e-6)
    assert torch.allclose(d_chunked, d_unchunked, atol=1e-6)

    # 验证 4D 特征图输入输出形状及与 cdist 等价性
    q_map = torch.randn(2, 8, 3, 4, generator=torch.Generator().manual_seed(7))
    m_rand = torch.randn(10, 8, generator=torch.Generator().manual_seed(8))
    d_map = compute_memory_distance(q_map, m_rand, chunk_size=5)
    assert d_map.shape == (2, 1, 3, 4)
    q_flat = F.normalize(q_map.permute(0, 2, 3, 1).reshape(-1, 8), p=2, dim=-1)
    m_flat = F.normalize(m_rand, p=2, dim=-1)
    ref = torch.cdist(q_flat, m_flat).square().min(dim=-1).values.reshape(2, 3, 4).unsqueeze(1)
    assert torch.allclose(d_map, ref, atol=1e-5)


def test_same_source_exclusion_prevents_self_retrieval() -> None:
    memory = torch.tensor(
        [
            [1.0, 0.0, 0.0],  # 来自图 0
            [0.0, 1.0, 0.0],  # 来自图 1
        ]
    )
    sources = torch.tensor([0, 1], dtype=torch.long)
    query_from_img0 = torch.tensor([[1.0, 0.0, 0.0]])

    d_self = compute_memory_distance(query_from_img0, memory)
    assert d_self.item() == pytest.approx(0.0, abs=1e-6)

    d_excluded = compute_memory_distance(
        query_from_img0, memory, source_indices=sources, exclude_image_index=0
    )
    assert d_excluded.item() == pytest.approx(2.0, abs=1e-6)

    with pytest.raises(ValueError, match="source_indices"):
        compute_memory_distance(query_from_img0, memory, exclude_image_index=0)

    only_img0_sources = torch.tensor([0, 0], dtype=torch.long)
    with pytest.raises(ValueError, match="为空"):
        compute_memory_distance(
            query_from_img0, memory, source_indices=only_img0_sources, exclude_image_index=0
        )


def test_sampling_determinism_and_coreset_coverage() -> None:
    # 构造 4 个分离簇，验证 coreset 能覆盖不同簇且索引无重复
    centers = torch.eye(4)
    feats = centers.repeat_interleave(5, dim=0)
    idx1 = greedy_coreset_sample(feats, 4, seed=42, proj_dim=4)
    idx2 = greedy_coreset_sample(feats, 4, seed=42, proj_dim=4)
    assert torch.equal(idx1, idx2)
    assert len(set(idx1.tolist())) == 4
    chosen_clusters = set((idx1 // 5).tolist())
    assert chosen_clusters == {0, 1, 2, 3}

    r1 = uniform_random_sample(20, 6, seed=42)
    r2 = uniform_random_sample(20, 6, seed=42)
    assert torch.equal(r1, r2)
    assert len(set(r1.tolist())) == 6


def test_calibration_and_fusion_math() -> None:
    s_map = torch.tensor([[[[1.0, 3.0], [5.0, -1.0]]]])
    cal = calibrate_score_map(s_map, q50=1.0, q99=3.0, eps=1e-6)
    expected = torch.tensor([[[[0.0, 1.0], [2.0, -1.0]]]])
    assert torch.allclose(cal, expected, atol=1e-5)

    m_map = torch.tensor([[[[0.2, 0.6], [1.0, 0.2]]]])
    stats = CalibrationStats(
        q50_s=1.0,
        q99_s=3.0,
        q50_m=0.2,
        q99_m=0.6,
        eps=1e-6,
        n_calibration_images=10,
        exclude_same_source=True,
    )
    fused = fuse_calibrated_maps(s_map, m_map, stats, calibration="quantile", fusion_alpha=0.5)
    # cal_m = [[0, 1], [2, 0]]; avg = [[0, 1], [2, -0.5]]
    assert torch.allclose(fused, torch.tensor([[[[0.0, 1.0], [2.0, -0.5]]]]), atol=1e-5)

    raw_fused = fuse_calibrated_maps(s_map, m_map, stats, calibration="none", fusion_alpha=0.5)
    assert torch.allclose(raw_fused, 0.5 * s_map + 0.5 * m_map, atol=1e-6)


def test_build_memory_and_calibration_excludes_same_source(tmp_path: Path) -> None:
    root = _build_synthetic_root(tmp_path, n_train=4)
    dataset = MVTecTrainDataset(root, "bottle", (32, 32))
    backbone = BackboneExtractor.random_for_test("resnet18")
    model = build_simplenet(
        backbone_name="resnet18",
        layers=("layer2", "layer3"),
        discriminator_hidden_dim=64,
        backbone=backbone,
    )

    bank_ex, stats_ex, _ = build_memory_bank_and_calibration(
        model,
        dataset,
        device=torch.device("cpu"),
        memory_size=64,
        sampling="coreset",
        batch_size=2,
        seed=42,
        exclude_same_source=True,
        proj_dim=16,
        candidate_pool_size=64,
    )
    bank_in, stats_in, _ = build_memory_bank_and_calibration(
        model,
        dataset,
        device=torch.device("cpu"),
        memory_size=64,
        sampling="coreset",
        batch_size=2,
        seed=42,
        exclude_same_source=False,
        proj_dim=16,
        candidate_pool_size=64,
    )
    assert bank_ex.features.shape[0] == 64  # 4 张 32x32 图像共 4*16=64 个 patch
    assert stats_in.q50_m == pytest.approx(0.0, abs=1e-5)
    assert stats_ex.q50_m > stats_in.q50_m

    # 单张训练图启用同源排除必须报错
    single_root = _build_synthetic_root(tmp_path / "single", n_train=1)
    single_ds = MVTecTrainDataset(single_root, "bottle", (32, 32))
    with pytest.raises(ValueError, match="至少需要 2 张"):
        build_memory_bank_and_calibration(
            model, single_ds, device=torch.device("cpu"), exclude_same_source=True
        )


def test_decoupled_vs_coupled_and_simplenet_only_equivalence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import simplenet.trainer as trainer

    root = _build_synthetic_root(tmp_path, n_train=4)
    vanilla_raw = yaml.safe_load((Path(__file__).parents[1] / "configs" / "simplenet.yaml").read_text())
    vanilla_raw["data"]["image_size"] = [32, 32]
    vanilla_raw["model"].update({"backbone": "resnet18", "adapter_dim": None, "discriminator_hidden_dim": 64})
    vanilla_raw["train"].update({"epochs": 1, "batch_size": 2, "num_workers": 0, "amp": False})
    vanilla_raw["eval"]["batch_size"] = 2
    vanilla_raw["experiment"]["name"] = "sn_mem_test"
    vanilla_path = tmp_path / "vanilla.yaml"
    vanilla_path.write_text(yaml.safe_dump(vanilla_raw))
    vanilla_cfg = load_config(str(vanilla_path))

    monkeypatch.setattr(
        trainer,
        "build_model_from_config",
        lambda c: build_simplenet(
            backbone_name=c.model["backbone"],
            layers=c.model["layers"],
            patch_size=c.model["patch_size"],
            adapter_dim=c.model["adapter_dim"],
            adapter_bias=c.model["adapter_bias"],
            discriminator_hidden_dim=c.model["discriminator_hidden_dim"],
            noise_std=c.model["noise_std"],
            mix_noise=c.model["mix_noise"],
            backbone=BackboneExtractor.random_for_test("resnet18"),
        ),
    )

    train_dir = tmp_path / "runs" / "sn_mem_test" / "bottle"
    train_category(vanilla_cfg, root, "bottle", train_dir, device="cpu")
    ckpt_path = train_dir / "checkpoints" / "last.pt"
    ckpt = torch.load(ckpt_path, weights_only=False)
    ckpt["backbone"]["source"] = "torchvision/resnet18/ResNet18_Weights.IMAGENET1K_V1"
    torch.save(ckpt, ckpt_path)

    fixed_bb = BackboneExtractor.random_for_test("resnet18")

    # 1. 原版 SimpleNet 评测
    vanilla_eval = tmp_path / "eval_vanilla"
    evaluate_category(vanilla_cfg, root, "bottle", ckpt_path, vanilla_eval, device="cpu", backbone=fixed_bb)

    # 2. fusion_alpha=1.0, calibration=none, decouple=True -> 与原版逐位/数值一致
    sn_only_cfg, _ = _small_memory_config(tmp_path, decouple=True, calibration="none", fusion_alpha=1.0)
    sn_only_eval = tmp_path / "eval_sn_only"
    evaluate_category(sn_only_cfg, root, "bottle", ckpt_path, sn_only_eval, device="cpu", backbone=fixed_bb)

    # 3. 解耦 Memory-Augmented SimpleNet -> image_score 与原版一致，pixel map 不同
    dec_cfg, _ = _small_memory_config(tmp_path, decouple=True, calibration="quantile", fusion_alpha=0.5)
    dec_eval = tmp_path / "eval_decoupled"
    dec_metrics = evaluate_category(dec_cfg, root, "bottle", ckpt_path, dec_eval, device="cpu", backbone=fixed_bb)
    assert (dec_eval / "memory_calibration.json").is_file()
    assert dec_metrics["memory"]["decouple_image_score"] is True

    # 4. 耦合 Memory-Augmented SimpleNet -> pixel map 与解耦完全一致，image_score == max(pixel map)
    coup_cfg, _ = _small_memory_config(tmp_path, decouple=False, calibration="quantile", fusion_alpha=0.5)
    coup_eval = tmp_path / "eval_coupled"
    evaluate_category(coup_cfg, root, "bottle", ckpt_path, coup_eval, device="cpu", backbone=fixed_bb)

    def _scores(run_dir: Path) -> dict[str, float]:
        with open(run_dir / "prediction_index.csv", "r", encoding="utf-8") as handle:
            return {row["sample_id"]: float(row["image_score"]) for row in csv.DictReader(handle)}

    v_scores = _scores(vanilla_eval)
    only_scores = _scores(sn_only_eval)
    dec_scores = _scores(dec_eval)
    coup_scores = _scores(coup_eval)

    for sid, v_val in v_scores.items():
        assert only_scores[sid] == pytest.approx(v_val, abs=1e-6)
        assert dec_scores[sid] == pytest.approx(v_val, abs=1e-6)

    rel = "test/broken_large/000.npy"
    v_map = np.load(vanilla_eval / "maps" / rel)
    only_map = np.load(sn_only_eval / "maps" / rel)
    dec_map = np.load(dec_eval / "maps" / rel)
    coup_map = np.load(coup_eval / "maps" / rel)

    assert np.allclose(only_map, v_map, atol=1e-6)
    assert np.allclose(dec_map, coup_map, atol=1e-6)
    assert not np.allclose(dec_map, v_map)
    assert coup_scores["bottle/test/broken_large/000.png"] == pytest.approx(float(coup_map.max()), abs=1e-6)


def test_baseline_reuse_pipeline_and_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import simplenet.evaluator as evaluator
    import simplenet.trainer as trainer

    root = _build_synthetic_root(tmp_path, n_train=4)
    runs = tmp_path / "runs"
    base_runs = tmp_path / "base_runs"

    # 构造一个已封存的基线目录（仅 bottle）
    base_raw = yaml.safe_load((Path(__file__).parents[1] / "configs" / "simplenet.yaml").read_text())
    base_raw["data"]["image_size"] = [32, 32]
    base_raw["model"].update({"backbone": "resnet18", "adapter_dim": None, "discriminator_hidden_dim": 64})
    base_raw["train"].update({"epochs": 1, "batch_size": 2, "num_workers": 0, "amp": False})
    base_raw["eval"]["batch_size"] = 2
    base_raw["experiment"]["name"] = "simplenet_base"
    base_cfg_path = tmp_path / "base.yaml"
    base_cfg_path.write_text(yaml.safe_dump(base_raw))
    base_cfg = load_config(str(base_cfg_path))

    fixed_bb = BackboneExtractor.random_for_test("resnet18")
    monkeypatch.setattr(
        trainer,
        "build_model_from_config",
        lambda c: build_simplenet(
            backbone_name=c.model["backbone"],
            layers=c.model["layers"],
            patch_size=c.model["patch_size"],
            adapter_dim=c.model["adapter_dim"],
            adapter_bias=c.model["adapter_bias"],
            discriminator_hidden_dim=c.model["discriminator_hidden_dim"],
            noise_std=c.model["noise_std"],
            mix_noise=c.model["mix_noise"],
            backbone=fixed_bb,
        ),
    )
    base_exp = base_runs / "simplenet_base"
    train_category(base_cfg, root, "bottle", base_exp / "bottle", device="cpu")
    ckpt = base_exp / "bottle" / "checkpoints" / "last.pt"
    payload = torch.load(ckpt, weights_only=False)
    payload["backbone"]["source"] = "torchvision/resnet18/ResNet18_Weights.IMAGENET1K_V1"
    torch.save(payload, ckpt)

    repo = Path(__file__).parents[1]
    write_lock(base_cfg, repo, base_exp)
    seal_checkpoints(base_exp, ["bottle"], config=base_cfg, repo_root=repo)

    # 构造复用基线的 memory 配置
    reuse_raw = yaml.safe_load((repo / "configs" / "simplenet_memory_reuse.yaml").read_text())
    reuse_raw["data"]["image_size"] = [32, 32]
    reuse_raw["model"].update({"backbone": "resnet18", "adapter_dim": None, "discriminator_hidden_dim": 64})
    reuse_raw["train"].update({"epochs": 1, "batch_size": 2, "num_workers": 0, "amp": False})
    reuse_raw["eval"]["batch_size"] = 2
    reuse_raw["eval"]["memory"].update({"memory_size": 16, "proj_dim": 16, "candidate_pool_size": 64})
    reuse_raw["baseline"]["categories"] = ["bottle"]
    reuse_raw["ablation"] = [
        {
            "name": "coupled_fusion",
            "categories": ["bottle"],
            "gaussian_sigma": 0.0,
            "reuse_baseline_checkpoint": True,
            "memory": {"decouple_image_score": False},
        }
    ]
    reuse_cfg_path = tmp_path / "reuse.yaml"
    reuse_cfg_path.write_text(yaml.safe_dump(reuse_raw))

    original_eval = evaluator.evaluate_category

    def _patched_eval(*args, **kwargs):
        kwargs.setdefault("backbone", fixed_bb)
        return original_eval(*args, **kwargs)

    monkeypatch.setattr(evaluator, "evaluate_category", _patched_eval)

    assert run_all_main([
        "--stage", "plan", "--config", str(reuse_cfg_path), "--data-root", str(root),
        "--experiment-id", "simplenet_memory_reuse", "--runs-dir", str(runs),
    ]) == 0
    assert run_all_main([
        "--stage", "lock", "--config", str(reuse_cfg_path), "--data-root", str(root),
        "--experiment-id", "simplenet_memory_reuse", "--runs-dir", str(runs), "--confirm-plan",
    ]) == 0
    # baseline 复用配置拒绝 --stage train
    assert run_all_main([
        "--stage", "train", "--config", str(reuse_cfg_path), "--data-root", str(root),
        "--experiment-id", "simplenet_memory_reuse", "--runs-dir", str(runs),
    ]) == 2
    assert run_all_main([
        "--stage", "evaluate", "--config", str(reuse_cfg_path), "--data-root", str(root),
        "--experiment-id", "simplenet_memory_reuse", "--runs-dir", str(runs),
        "--baseline-runs-dir", str(base_runs), "--device", "cpu",
    ]) == 0
    assert run_all_main([
        "--stage", "ablation", "--config", str(reuse_cfg_path), "--data-root", str(root),
        "--experiment-id", "simplenet_memory_reuse", "--runs-dir", str(runs),
        "--baseline-runs-dir", str(base_runs), "--device", "cpu",
    ]) == 0
    assert summarize_main([
        "--experiment-id", "simplenet_memory_reuse", "--runs-dir", str(runs),
    ]) == 0

    mem_exp = runs / "simplenet_memory_reuse"
    summary = json.loads((mem_exp / "summary.json").read_text())
    assert summary["lock_check_error"] is None
    assert summary["ablation_groups"][0]["ablation"] == "coupled_fusion"
    assert summary["ablation_groups"][0]["pixel_delta"] == pytest.approx(0.0, abs=1e-9)
    assert "消融子集均值" in (mem_exp / "results.md").read_text()


def test_dual_branch_consistency_and_peak_region_scoring_math() -> None:
    # 1. 验证研究设计给出的人工构造三类场景：
    #    (10, 0) -> F=5, C=0
    #    (6, 6)  -> F=6, C=6
    #    (8, 4)  -> F=6, C=4
    s_map = torch.tensor([[[[10.0, 6.0], [8.0, 0.0]]]])
    m_map = torch.tensor([[[[0.0, 6.0], [4.0, 0.0]]]])
    avg_map, cons_map = compute_dual_branch_maps(
        s_map, m_map, None, calibration="none", fusion_alpha=0.5
    )
    assert torch.allclose(avg_map, torch.tensor([[[[5.0, 6.0], [6.0, 0.0]]]]))
    assert torch.allclose(cons_map, torch.tensor([[[[0.0, 6.0], [4.0, 0.0]]]]))

    # 2. 验证 40x40 网格最高 1% 对应 K=16，以及 s_peak / s_region / s_image 精确值
    assert resolve_region_topk(40 * 40, topk_ratio=0.01) == 16
    assert resolve_region_topk(4 * 4, topk_ratio=0.01) == 1
    assert resolve_region_topk(4 * 4, topk=64) == 16

    grid_s = torch.zeros((2, 1, 40, 40), dtype=torch.float32)
    grid_m = torch.zeros((2, 1, 40, 40), dtype=torch.float32)
    # 样本 0：单分支尖峰 (S=10, M=0) 在位置 (0,0)，另有一处较小但双分支一致响应 (S=4, M=4)
    grid_s[0, 0, 0, 0] = 10.0
    grid_s[0, 0, 1, 1] = 4.0
    grid_m[0, 0, 1, 1] = 4.0
    # 样本 1：16 个位置构成双分支共同异常区域 (S=6, M=6)
    grid_s[1, 0, 10:14, 10:14] = 6.0
    grid_m[1, 0, 10:14, 10:14] = 6.0

    f_grid, c_grid = compute_dual_branch_maps(
        grid_s, grid_m, None, calibration="none", fusion_alpha=0.5
    )
    s_img, s_peak, s_region, k = compute_peak_region_scores(
        f_grid, c_grid, peak_weight=0.5, topk_ratio=0.01
    )
    assert k == 16
    # 样本 0：C max=4.0（抑制了单分支尖峰 10），F Top16 = [5.0, 4.0, 0*14] -> mean = 9/16 = 0.5625
    assert s_peak[0].item() == pytest.approx(4.0, abs=1e-6)
    assert s_region[0].item() == pytest.approx(9.0 / 16.0, abs=1e-6)
    assert s_img[0].item() == pytest.approx(0.5 * 4.0 + 0.5 * (9.0 / 16.0), abs=1e-6)
    # 样本 1：16 个位置全为 6 -> s_peak=6.0, s_region=6.0, s_image=6.0，远高于样本 0
    assert s_peak[1].item() == pytest.approx(6.0, abs=1e-6)
    assert s_region[1].item() == pytest.approx(6.0, abs=1e-6)
    assert s_img[1].item() == pytest.approx(6.0, abs=1e-6)
    assert s_img[1].item() > s_img[0].item()

    # 3. 验证单峰权重的两个端点：peak_weight=1.0 与 peak_weight=0.0
    only_peak, _, _, _ = compute_peak_region_scores(f_grid, c_grid, peak_weight=1.0, topk=16)
    only_region, _, _, _ = compute_peak_region_scores(f_grid, c_grid, peak_weight=0.0, topk=16)
    assert torch.allclose(only_peak, s_peak, atol=1e-6)
    assert torch.allclose(only_region, s_region, atol=1e-6)


def test_consistent_peak_region_evaluate_and_reuse_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import simplenet.evaluator as evaluator
    import simplenet.trainer as trainer

    root = _build_synthetic_root(tmp_path, n_train=4)
    runs = tmp_path / "runs"
    base_runs = tmp_path / "base_runs"

    # 复用基线 simplenet_memory 的 checkpoint 路径结构
    repo = Path(__file__).parents[1]
    base_raw = yaml.safe_load((repo / "configs" / "simplenet_memory.yaml").read_text())
    base_raw["data"]["image_size"] = [32, 32]
    base_raw["model"].update({"backbone": "resnet18", "adapter_dim": None, "discriminator_hidden_dim": 64})
    base_raw["train"].update({"epochs": 1, "batch_size": 2, "num_workers": 0, "amp": False})
    base_raw["eval"]["batch_size"] = 2
    base_raw["eval"]["memory"].update({"memory_size": 16, "proj_dim": 16, "candidate_pool_size": 64})
    base_cfg_path = tmp_path / "mem_base.yaml"
    base_cfg_path.write_text(yaml.safe_dump(base_raw))
    base_cfg = load_config(str(base_cfg_path))

    fixed_bb = BackboneExtractor.random_for_test("resnet18")
    monkeypatch.setattr(
        trainer,
        "build_model_from_config",
        lambda c: build_simplenet(
            backbone_name=c.model["backbone"],
            layers=c.model["layers"],
            patch_size=c.model["patch_size"],
            adapter_dim=c.model["adapter_dim"],
            adapter_bias=c.model["adapter_bias"],
            discriminator_hidden_dim=c.model["discriminator_hidden_dim"],
            noise_std=c.model["noise_std"],
            mix_noise=c.model["mix_noise"],
            backbone=fixed_bb,
        ),
    )
    base_exp = base_runs / "simplenet_memory"
    train_category(base_cfg, root, "bottle", base_exp / "bottle", device="cpu")
    ckpt = base_exp / "bottle" / "checkpoints" / "last.pt"
    payload = torch.load(ckpt, weights_only=False)
    payload["backbone"]["source"] = "torchvision/resnet18/ResNet18_Weights.IMAGENET1K_V1"
    torch.save(payload, ckpt)
    write_lock(base_cfg, repo, base_exp)
    seal_checkpoints(base_exp, ["bottle"], config=base_cfg, repo_root=repo)

    cons_raw = yaml.safe_load((repo / "configs" / "simplenet_consistent_scoring_reuse.yaml").read_text())
    cons_raw["data"]["image_size"] = [32, 32]
    cons_raw["model"].update({"backbone": "resnet18", "adapter_dim": None, "discriminator_hidden_dim": 64})
    cons_raw["train"].update({"epochs": 1, "batch_size": 2, "num_workers": 0, "amp": False})
    cons_raw["eval"]["batch_size"] = 2
    cons_raw["eval"]["save_raw_maps"] = True
    cons_raw["eval"]["memory"].update(
        {"memory_size": 16, "proj_dim": 16, "candidate_pool_size": 64, "region_topk": 4}
    )
    cons_raw["baseline"]["categories"] = ["bottle"]
    cons_raw["ablation"] = [
        {
            "name": "consistency_peak_only",
            "categories": ["bottle"],
            "gaussian_sigma": 0.0,
            "reuse_baseline_checkpoint": True,
            "memory": {"peak_weight": 1.0},
        },
        {
            "name": "consistency_pixel_map",
            "categories": ["bottle"],
            "gaussian_sigma": 0.0,
            "reuse_baseline_checkpoint": True,
            "memory": {"pixel_fusion": "consistency"},
        },
    ]
    cons_cfg_path = tmp_path / "cons_reuse.yaml"
    cons_cfg_path.write_text(yaml.safe_dump(cons_raw))

    original_eval = evaluator.evaluate_category

    def _patched_eval(*args, **kwargs):
        kwargs.setdefault("backbone", fixed_bb)
        return original_eval(*args, **kwargs)

    monkeypatch.setattr(evaluator, "evaluate_category", _patched_eval)

    assert run_all_main([
        "--stage", "plan", "--config", str(cons_cfg_path), "--data-root", str(root),
        "--experiment-id", "simplenet_consistent_scoring_reuse", "--runs-dir", str(runs),
    ]) == 0
    assert run_all_main([
        "--stage", "lock", "--config", str(cons_cfg_path), "--data-root", str(root),
        "--experiment-id", "simplenet_consistent_scoring_reuse", "--runs-dir", str(runs), "--confirm-plan",
    ]) == 0
    assert run_all_main([
        "--stage", "evaluate", "--config", str(cons_cfg_path), "--data-root", str(root),
        "--experiment-id", "simplenet_consistent_scoring_reuse", "--runs-dir", str(runs),
        "--baseline-runs-dir", str(base_runs), "--device", "cpu",
    ]) == 0
    assert run_all_main([
        "--stage", "ablation", "--config", str(cons_cfg_path), "--data-root", str(root),
        "--experiment-id", "simplenet_consistent_scoring_reuse", "--runs-dir", str(runs),
        "--baseline-runs-dir", str(base_runs), "--device", "cpu",
    ]) == 0
    assert summarize_main([
        "--experiment-id", "simplenet_consistent_scoring_reuse", "--runs-dir", str(runs),
    ]) == 0

    cons_exp = runs / "simplenet_consistent_scoring_reuse"
    metrics_json = json.loads((cons_exp / "bottle" / "metrics.json").read_text())
    assert metrics_json["memory"]["image_score_mode"] == "consistent_peak_region"
    assert metrics_json["memory"]["peak_weight"] == pytest.approx(0.5)
    assert metrics_json["memory"]["region_topk"] == 4

    summary = json.loads((cons_exp / "summary.json").read_text())
    assert summary["lock_check_error"] is None
    assert {g["ablation"] for g in summary["ablation_groups"]} == {
        "consistency_peak_only",
        "consistency_pixel_map",
    }

    # 校验 pixel_fusion='consistency' 产出的像素图 <= pixel_fusion='average' 的像素图（min <= mean）
    avg_map = np.load(cons_exp / "bottle" / "maps" / "test" / "broken_large" / "000.npy")
    cons_map = np.load(
        cons_exp / "ablations" / "consistency_pixel_map" / "bottle" / "maps" / "test" / "broken_large" / "000.npy"
    )
    assert np.all(cons_map <= avg_map + 1e-6)
