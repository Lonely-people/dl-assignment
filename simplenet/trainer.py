"""单类别 SimpleNet 训练器。

约束：
- 仅使用 ``MVTecTrainDataset``（只读 ``train/good``），不做测试集评估；
- 预训练骨干永久冻结且保持 ``eval()``，优化器仅包含 Adapter 与 Discriminator 参数；
- 截断 L1 损失在 FP32 下计算，检查有限性并在异常时立即中止；
- 记录逐轮 ``total_loss``、``true_loss``、``fake_loss``、学习率与耗时到 ``train.csv``。
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from stfpm.data import MVTecTrainDataset
from stfpm.trainer import (
    _rewrite_train_csv,
    _rng_state,
    _save_checkpoint,
    _serialisable_rng,
    _tensor_to_numpy_state,
)
from stfpm.utils import Timer, cuda_memory_stats, make_generator, seed_worker, set_seed, write_json

from .config import Config
from .losses import las_anomaly_loss, simplenet_loss
from .model import SimpleNet, build_simplenet, count_trainable_parameters

CHECKPOINT_VERSION = 1


class TrainingError(RuntimeError):
    """SimpleNet 训练中途出现不可恢复的数值、配置或环境错误。"""


@dataclass
class TrainResult:
    category: str
    epochs_completed: int
    total_epochs: int
    dropped_samples_per_epoch: int
    steps: int
    optimizer_updates: int
    trainable_parameters: int
    adapter_parameters: int
    discriminator_parameters: int
    elapsed_seconds: float
    final_total_loss: float
    final_losses: dict[str, float]
    checkpoint_path: Path
    smoke_only: bool
    history: list[dict[str, Any]] = field(default_factory=list)
    skipped_steps: int = 0


def build_model_from_config(config: Config) -> SimpleNet:
    model_cfg = config.model
    synthesis = config.synthesis
    return build_simplenet(
        backbone_name=model_cfg["backbone"],
        layers=model_cfg["layers"],
        patch_size=model_cfg["patch_size"],
        adapter_dim=model_cfg["adapter_dim"],
        adapter_bias=model_cfg["adapter_bias"],
        discriminator_hidden_dim=model_cfg["discriminator_hidden_dim"],
        discriminator_norm=model_cfg.get("discriminator_norm", "batchnorm"),
        noise_std=model_cfg["noise_std"],
        mix_noise=model_cfg["mix_noise"],
        synthesis_mode=synthesis["mode"],
        gas_steps=synthesis["gas_steps"],
        gas_step_scale=synthesis["gas_step_scale"],
        gas_proj_min=synthesis["gas_proj_min"],
        gas_proj_max=synthesis["gas_proj_max"],
        las_enabled=synthesis["las_enabled"],
        las_area_min=synthesis["las_area_min"],
        las_area_max=synthesis["las_area_max"],
        las_beta_mean=synthesis["las_beta_mean"],
        las_beta_std=synthesis["las_beta_std"],
    )


def build_optimizer_and_scheduler(
    model: SimpleNet, config: Config
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
    train = config.train
    adapter_params = [p for p in model.adapter.parameters() if p.requires_grad]
    disc_params = [p for p in model.discriminator.parameters() if p.requires_grad]
    if not adapter_params or not disc_params:
        raise TrainingError("Adapter 或 Discriminator 缺少可训练参数")
    base_lr = train["learning_rate"]
    disc_lr = base_lr * train["discriminator_lr_mult"]
    optimizer = torch.optim.AdamW(
        [
            {"params": adapter_params, "lr": base_lr},
            {"params": disc_params, "lr": disc_lr},
        ],
        lr=base_lr,
        betas=tuple(train["betas"]),
        weight_decay=train["weight_decay"],
        eps=1e-8,
        amsgrad=False,
        maximize=False,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=train["epochs"], eta_min=train["min_lr"]
    )
    return optimizer, scheduler


def _build_loader(dataset: MVTecTrainDataset, config: Config, generator: torch.Generator) -> DataLoader:
    train = config.train
    return DataLoader(
        dataset,
        batch_size=train["batch_size"],
        shuffle=True,
        drop_last=train["drop_last"],
        num_workers=train["num_workers"],
        generator=generator,
        worker_init_fn=seed_worker,
        persistent_workers=train["num_workers"] > 0,
    )


def train_category(
    config: Config,
    data_root: str | Path,
    category: str,
    run_dir: str | Path,
    *,
    device: str | None = None,
    smoke: bool = False,
    resume_from: str | Path | None = None,
    existing_run: bool = False,
) -> TrainResult:
    from stfpm.utils import resolve_device

    run_path = Path(run_dir)
    run_path.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = run_path / "checkpoints"
    last_path = checkpoint_dir / "last.pt"
    if last_path.exists() and not existing_run:
        raise TrainingError(f"已存在 checkpoint，拒绝静默覆盖：{last_path}")

    torch_device = resolve_device(device)
    if torch_device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(torch_device)
    set_seed(config.seed)

    model = build_model_from_config(config)
    model.to(torch_device)
    if count_trainable_parameters(model.backbone) != 0:
        raise TrainingError("预训练骨干存在可训练参数，违反冻结要求")
    adapter_params = count_trainable_parameters(model.adapter)
    disc_params = count_trainable_parameters(model.discriminator)
    trainable = count_trainable_parameters(model)
    if trainable == 0 or trainable != adapter_params + disc_params:
        raise TrainingError("可训练参数统计异常")

    dataset = MVTecTrainDataset(data_root, category, config.image_size)
    generator = make_generator(config.seed)
    loader = _build_loader(dataset, config, generator)

    optimizer, scheduler = build_optimizer_and_scheduler(model, config)
    use_amp = bool(config.train["amp"]) and torch_device.type == "cuda"
    scaler = torch.amp.GradScaler(torch_device.type, enabled=use_amp)

    total_epochs = config.train["epochs"]
    batch_size = config.train["batch_size"]
    drop_last = config.train["drop_last"]
    n_train = len(dataset)
    dropped = n_train % batch_size if drop_last else 0
    th_plus = float(config.train["th_plus"])
    th_minus = float(config.train["th_minus"])

    start_epoch = 0
    resume_payload: dict[str, Any] | None = None
    if resume_from is not None:
        resume_path = Path(resume_from)
        if not resume_path.exists():
            raise TrainingError(f"恢复用 checkpoint 不存在：{resume_path}")
        resume_payload = torch.load(resume_path, map_location="cpu", weights_only=False)
        if resume_payload.get("method") != "SimpleNet":
            raise TrainingError(f"checkpoint 方法 {resume_payload.get('method')!r} != 'SimpleNet'")
        if resume_payload.get("category") != category:
            raise TrainingError(f"checkpoint 类别 {resume_payload.get('category')!r} != {category!r}")
        if resume_payload.get("training_config_sha256") != config.training_config_sha256:
            raise TrainingError("checkpoint 的训练配置哈希与当前配置不符，拒绝恢复")
        if resume_payload.get("experiment_id") != config.name:
            raise TrainingError(
                f"checkpoint 实验 {resume_payload.get('experiment_id')!r} != 当前实验 {config.name!r}"
            )
        saved_backbone = resume_payload.get("backbone", {})
        if (
            saved_backbone.get("name") != model.backbone.backbone_name
            or saved_backbone.get("source") != model.backbone.source
        ):
            raise TrainingError("checkpoint 骨干来源与当前配置不一致，拒绝恢复")
        if bool(resume_payload.get("smoke_only", False)) != smoke:
            raise TrainingError("checkpoint 的 smoke 标记与本次运行不一致，拒绝恢复")

        model.adapter.load_state_dict(
            {k: v.to(torch_device) for k, v in resume_payload["adapter_state_dict"].items()}
        )
        model.discriminator.load_state_dict(
            {k: v.to(torch_device) for k, v in resume_payload["discriminator_state_dict"].items()}
        )
        optimizer.load_state_dict(resume_payload["optimizer"])
        scheduler.load_state_dict(resume_payload["scheduler"])
        scaler.load_state_dict(resume_payload["scaler"])

        rng_state = resume_payload["rng"]["torch"]
        if not isinstance(rng_state, torch.Tensor) or rng_state.dtype != torch.uint8 or rng_state.device.type != "cpu":
            raise TrainingError("checkpoint 的 torch RNG 状态不是 CPU ByteTensor，拒绝恢复")
        torch.set_rng_state(rng_state)
        __import__("random").setstate(resume_payload["rng"]["python"])
        __import__("numpy").random.set_state(resume_payload["rng"]["numpy"])
        if torch.cuda.is_available() and "cuda" in resume_payload["rng"]:
            cuda_states = resume_payload["rng"]["cuda"]
            if not all(
                isinstance(item, torch.Tensor) and item.dtype == torch.uint8 and item.device.type == "cpu"
                for item in cuda_states
            ):
                raise TrainingError("checkpoint 的 CUDA RNG 状态无效，拒绝恢复")
            torch.cuda.set_rng_state_all(cuda_states)
        saved_generator_state = resume_payload["loader_generator"]
        if not isinstance(saved_generator_state, torch.Tensor):
            raise TrainingError("checkpoint 的 DataLoader generator 状态无效，拒绝恢复")
        generator.set_state(saved_generator_state)
        start_epoch = int(resume_payload["epoch"])
        if start_epoch >= total_epochs:
            raise TrainingError(
                f"checkpoint 已完成 {start_epoch}/{total_epochs} 轮，没有可继续的训练"
            )

    history: list[dict[str, Any]] = list(resume_payload.get("history", [])) if resume_payload else []
    total_steps = int(resume_payload.get("steps", 0)) if resume_payload else 0
    optimizer_updates = int(resume_payload.get("optimizer_updates", 0)) if resume_payload else 0
    skipped_steps = int(resume_payload.get("skipped_steps", 0)) if resume_payload else 0
    elapsed_before = float(resume_payload.get("elapsed_seconds", 0.0)) if resume_payload else 0.0
    timer = Timer()
    timer.totals["epoch"] = elapsed_before

    train_csv = run_path / "train.csv"
    csv_fields = [
        "epoch",
        "total_loss",
        "true_loss",
        "fake_loss",
        "las_loss",
        "adapter_lr",
        "discriminator_lr",
        "steps",
        "optimizer_updates",
        "seconds",
    ]
    if resume_payload is not None:
        completed_epochs = {int(row["epoch"]) for row in history}
        _rewrite_train_csv(train_csv, csv_fields, history, completed_epochs)
    write_header = not train_csv.exists()

    trainable_params = [*model.adapter.parameters(), *model.discriminator.parameters()]

    for epoch in range(start_epoch, total_epochs):
        model.train()  # SimpleNet.train() 会强制将 backbone 保持在 eval()
        timer.start("epoch")
        epoch_loss_sum = 0.0
        epoch_true_sum = 0.0
        epoch_fake_sum = 0.0
        epoch_las_sum = 0.0
        epoch_las_batches = 0
        epoch_samples = 0
        epoch_steps = 0
        epoch_updates = 0

        for batch in loader:
            images = batch.to(torch_device, non_blocking=True)
            model.backbone.eval()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=torch_device.type, enabled=use_amp):
                details = model.forward_train_details(images)
            loss, parts = simplenet_loss(
                details["true_logits"], details["fake_logits"], th_plus=th_plus, th_minus=th_minus
            )
            # LAS 仅在 glass + las_enabled 时存在；其损失为 mask 内 patch 的截断项。
            las_logits = details.get("las_logits")
            if las_logits is not None:
                las_loss = las_anomaly_loss(las_logits, th_minus=th_minus)
                loss = loss + las_loss
                epoch_las_sum += float(las_loss.detach()) * images.shape[0]
                epoch_las_batches += 1
            if not torch.isfinite(loss):
                raise TrainingError(f"epoch {epoch} 出现非有限损失 {loss.item()!r}，停止训练")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            if not use_amp:
                # AMP 模式下由 GradScaler 自行跳过 float16 溢出步并降低缩放因子；
                # 在 scaler.step 之前拦截会阻断该机制，因此只在非 AMP 模式检查梯度有限性。
                for parameter in trainable_params:
                    if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                        raise TrainingError(f"epoch {epoch} 出现非有限梯度，停止训练")
            if use_amp:
                scale_before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= scale_before:
                    epoch_updates += 1
                else:
                    skipped_steps += 1
            else:
                scaler.step(optimizer)
                scaler.update()
                epoch_updates += 1

            batch_samples = images.shape[0]
            epoch_loss_sum += float(loss.detach()) * batch_samples
            epoch_true_sum += float(parts["true_loss"].detach()) * batch_samples
            epoch_fake_sum += float(parts["fake_loss"].detach()) * batch_samples
            epoch_samples += batch_samples
            epoch_steps += 1
            total_steps += 1

        if epoch_samples == 0:
            raise TrainingError("一个 epoch 内没有任何训练样本（drop_last 可能丢弃全部）")
        if use_amp and epoch_updates == 0:
            raise TrainingError(f"epoch {epoch} 内 AMP 未产生任何有效优化器更新，停止训练")

        epoch_loss = epoch_loss_sum / epoch_samples
        epoch_true = epoch_true_sum / epoch_samples
        epoch_fake = epoch_fake_sum / epoch_samples
        # LAS 按 batch 样本数加权平均；无 LAS 分支时记为 0.0，便于 CSV 始终保持同一 schema。
        epoch_las = epoch_las_sum / epoch_samples if epoch_las_batches else 0.0
        scheduler.step()
        adapter_lr = float(optimizer.param_groups[0]["lr"])
        disc_lr = float(optimizer.param_groups[1]["lr"])
        seconds = timer.stop("epoch")
        optimizer_updates += epoch_updates

        row = {
            "epoch": epoch,
            "total_loss": epoch_loss,
            "true_loss": epoch_true,
            "fake_loss": epoch_fake,
            "las_loss": epoch_las,
            "adapter_lr": adapter_lr,
            "discriminator_lr": disc_lr,
            "steps": epoch_steps,
            "optimizer_updates": epoch_updates,
            "seconds": seconds,
        }
        history.append(row)
        with open(train_csv, "a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=csv_fields)
            if write_header:
                writer.writeheader()
                write_header = False
            writer.writerow(row)
        print(
            f"[{category}] epoch {epoch + 1}/{total_epochs} loss={epoch_loss:.6f} "
            f"(true={epoch_true:.4f}, fake={epoch_fake:.4f}, las={epoch_las:.4f}) "
            f"lr={adapter_lr:.2e} updates={epoch_updates} {seconds:.1f}s",
            flush=True,
        )

        epochs_completed = epoch + 1
        completed = epochs_completed >= total_epochs
        payload = {
            "format_version": CHECKPOINT_VERSION,
            "method": "SimpleNet",
            "category": category,
            "epoch": epochs_completed,
            "completed": completed,
            "smoke_only": smoke,
            "adapter_state_dict": model.adapter.state_dict(),
            "discriminator_state_dict": model.discriminator.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "rng": _serialisable_rng(_rng_state()),
            "loader_generator": generator.get_state(),
            "history": history,
            "training_config_sha256": config.training_config_sha256,
            "experiment_id": config.name,
            "backbone": {
                "name": model.backbone.backbone_name,
                "source": model.backbone.source,
            },
            "synthesis": dict(config.synthesis),
            "trainable_parameters": trainable,
            "adapter_parameters": adapter_params,
            "discriminator_parameters": disc_params,
            "optimizer_updates": optimizer_updates,
            "steps": total_steps,
            "skipped_steps": skipped_steps,
            "elapsed_seconds": timer.totals.get("epoch", 0.0),
            "n_train": n_train,
            "dropped_samples_per_epoch": dropped,
        }
        _save_checkpoint(last_path, payload)
        save_every = int(config.train["save_every"])
        if completed or epochs_completed % save_every == 0:
            _save_checkpoint(checkpoint_dir / f"epoch_{epochs_completed:03d}.pt", payload)

    final_losses = (
        {"true_loss": history[-1]["true_loss"], "fake_loss": history[-1]["fake_loss"]}
        if history
        else {}
    )
    summary = {
        "method": "SimpleNet",
        "category": category,
        "epochs_completed": total_epochs,
        "total_epochs": total_epochs,
        "n_train": n_train,
        "dropped_samples_per_epoch": dropped,
        "steps": total_steps,
        "optimizer_updates": optimizer_updates,
        "skipped_steps": skipped_steps,
        "trainable_parameters": trainable,
        "adapter_parameters": adapter_params,
        "discriminator_parameters": disc_params,
        "batch_size": batch_size,
        "drop_last": drop_last,
        "amp": use_amp,
        "device": str(torch_device),
        "backbone": model.backbone.backbone_name,
        "backbone_source": model.backbone.source,
        "noise_std": config.model["noise_std"],
        "synthesis": dict(config.synthesis),
        "training_config_sha256": config.training_config_sha256,
        "smoke_only": smoke,
        "elapsed_seconds": timer.totals.get("epoch", 0.0),
        "final_total_loss": history[-1]["total_loss"] if history else None,
        "final_losses": final_losses,
        "rng_state": _tensor_to_numpy_state(_rng_state()),
        "cuda_memory": cuda_memory_stats(torch_device),
        "resumed_from": str(resume_from) if resume_from is not None else None,
    }
    write_json(run_path / "train_summary.json", summary)

    return TrainResult(
        category=category,
        epochs_completed=total_epochs,
        total_epochs=total_epochs,
        dropped_samples_per_epoch=dropped,
        steps=total_steps,
        optimizer_updates=optimizer_updates,
        trainable_parameters=trainable,
        adapter_parameters=adapter_params,
        discriminator_parameters=disc_params,
        elapsed_seconds=timer.totals.get("epoch", 0.0),
        final_total_loss=history[-1]["total_loss"] if history else float("nan"),
        final_losses=final_losses,
        checkpoint_path=last_path,
        smoke_only=smoke,
        history=history,
        skipped_steps=skipped_steps,
    )
