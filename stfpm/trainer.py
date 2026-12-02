"""单类别 STFPM 训练。

约束（AGENTS.md §6）：

- 只依赖 ``MVTecTrainDataset``（只读 ``train/good``），不做测试集评估。
- Teacher 冻结且始终 eval；优化器只含 Student 可训练参数。
- 损失在 FP32 计算；AMP 只用于前向/反向的显存与速度，GradScaler 配套。
- 每个 epoch 记录总损失与逐层损失、lr；``last.pt`` 标明是否完成预定轮数。
- 检查 loss/梯度有限性；NaN/Inf 或 AMP 持续跳过更新时记录并停止，不产出成功结果。
"""

from __future__ import annotations

import csv
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from .config import Config
from .data import MVTecTrainDataset
from .losses import stfpm_loss
from .model import Student, Teacher, build_teacher_and_student, count_trainable_parameters
from .utils import Timer, cuda_memory_stats, make_generator, seed_worker, set_seed, write_json

CHECKPOINT_VERSION = 1


class TrainingError(RuntimeError):
    """训练中途出现不可恢复的数值或环境问题。"""


@dataclass
class TrainResult:
    category: str
    epochs_completed: int
    total_epochs: int
    dropped_samples_per_epoch: int
    steps: int
    optimizer_updates: int
    trainable_parameters: int
    elapsed_seconds: float
    final_total_loss: float
    final_per_layer: dict[str, float]
    checkpoint_path: Path
    smoke_only: bool
    history: list[dict[str, Any]] = field(default_factory=list)
    skipped_steps: int = 0


def build_optimizer_and_scheduler(
    student: Student, config: Config
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
    train = config.train
    parameters = [p for p in student.parameters() if p.requires_grad]
    if not parameters:
        raise TrainingError("Student 没有可训练参数")
    optimizer = torch.optim.AdamW(
        parameters,
        lr=train["learning_rate"],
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


def _rng_state() -> dict[str, Any]:
    # torch.get_rng_state() 在曾用 CUDA 的进程里可能返回设备张量，
    # 而 torch.set_rng_state() 要求 CPU ByteTensor，因此统一搬到 CPU。
    state: dict[str, Any] = {
        "torch": torch.get_rng_state().cpu(),
        "python": __import__("random").getstate(),
        "numpy": __import__("numpy").random.get_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = [item.cpu() for item in torch.cuda.get_rng_state_all()]
    return state


def _serialisable_rng(state: dict[str, Any]) -> dict[str, Any]:
    """checkpoint 里只保存 CPU ByteTensor；否则 torch.save 可能把设备张量写回原地。

    ``torch.get_rng_state()`` 在 CUDA 初始化后可能返回 ``cuda:0`` 张量，
    ``torch.save`` 会保留其设备，恢复时 ``torch.set_rng_state`` 会拒绝。
    """
    serialised: dict[str, Any] = {
        "torch": state["torch"].detach().cpu().clone(),
        "python": state["python"],
        "numpy": state["numpy"],
    }
    if "cuda" in state:
        serialised["cuda"] = [item.detach().cpu().clone() for item in state["cuda"]]
    return serialised


def _rewrite_train_csv(
    path: Path, fields: list[str], history: list[dict[str, Any]], keep_epochs: set[int]
) -> None:
    """按 history 重写 train.csv，只保留 keep_epochs 中的行。"""
    rows = [row for row in history if int(row["epoch"]) in keep_epochs]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row[field] for field in fields})


def _save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    """临时文件 + 原子替换，失败不覆盖有效 checkpoint。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def _tensor_to_numpy_state(state: dict[str, Any]) -> dict[str, Any]:
    """把 RNG 状态转成可 JSON 记录的摘要（torch.save 路径保留完整状态）。"""
    return {
        "torch_rng_available": "torch" in state,
        "cuda_rng_available": "cuda" in state,
    }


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
    """训练一个类别；``run_dir`` 必须已经确定（调用方负责不覆盖已有产物）。"""
    from .utils import resolve_device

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
    # 每个类别从头开始：重建 Teacher/Student，不复用上类别的权重。
    teacher, student = build_teacher_and_student()
    teacher.to(torch_device)
    student.to(torch_device)
    trainable = count_trainable_parameters(student)
    if trainable == 0:
        raise TrainingError("Student 可训练参数为 0")

    dataset = MVTecTrainDataset(data_root, category, config.image_size)
    generator = make_generator(config.seed)
    loader = _build_loader(dataset, config, generator)

    optimizer, scheduler = build_optimizer_and_scheduler(student, config)
    use_amp = bool(config.train["amp"]) and torch_device.type == "cuda"
    # 无 CUDA 时禁用 scaler；enabled=False 时 step 恒等于真实更新。
    scaler = torch.amp.GradScaler(torch_device.type, enabled=use_amp)

    total_epochs = config.train["epochs"]
    batch_size = config.train["batch_size"]
    drop_last = config.train["drop_last"]
    n_train = len(dataset)
    dropped = n_train % batch_size if drop_last else 0
    steps_per_epoch = len(loader)

    start_epoch = 0
    resume_payload: dict[str, Any] | None = None
    if resume_from is not None:
        resume_path = Path(resume_from)
        if not resume_path.exists():
            raise TrainingError(f"恢复用 checkpoint 不存在：{resume_path}")
        # 先加载到 CPU：map_location 会把 RNG 状态等非模型张量一并搬到设备，
        # 而 torch.set_rng_state 只接受 CPU 张量。模型状态随后再显式搬到设备。
        resume_payload = torch.load(resume_path, map_location="cpu", weights_only=False)
        if resume_payload.get("category") != category:
            raise TrainingError(f"checkpoint 类别 {resume_payload.get('category')!r} != {category!r}")
        if resume_payload.get("training_config_sha256") != config.training_config_sha256:
            raise TrainingError("checkpoint 的训练配置哈希与当前配置不符，拒绝恢复")
        if resume_payload.get("experiment_id") != config.name:
            raise TrainingError(
                f"checkpoint 实验 {resume_payload.get('experiment_id')!r} != 当前实验 {config.name!r}"
            )
        saved_teacher = resume_payload.get("teacher", {}).get("source")
        if saved_teacher != teacher.source:
            raise TrainingError(
                f"checkpoint Teacher 来源 {saved_teacher!r} != 当前 Teacher {teacher.source!r}"
            )
        if bool(resume_payload.get("smoke_only", False)) != smoke:
            raise TrainingError("checkpoint 的 smoke 标记与本次运行不一致，拒绝恢复")
        student.load_state_dict(
            {key: value.to(torch_device) for key, value in resume_payload["student_state_dict"].items()}
        )
        optimizer.load_state_dict(resume_payload["optimizer"])
        scheduler.load_state_dict(resume_payload["scheduler"])
        scaler.load_state_dict(resume_payload["scaler"])
        # torch.save 保留 ByteTensor；若 checkpoint 经过 JSON 往返则必须拒绝。
        rng_state = resume_payload["rng"]["torch"]
        if (
            not isinstance(rng_state, torch.Tensor)
            or rng_state.dtype != torch.uint8
            or rng_state.device.type != "cpu"
        ):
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
        # DataLoader generator 状态须与当前 generator 同类型，否则拒绝。
        saved_generator_state = resume_payload["loader_generator"]
        if not isinstance(saved_generator_state, torch.Tensor):
            raise TrainingError("checkpoint 的 DataLoader generator 状态无效，拒绝恢复")
        generator.set_state(saved_generator_state)
        start_epoch = int(resume_payload["epoch"])
        if start_epoch >= total_epochs:
            raise TrainingError(
                f"checkpoint 已完成 {start_epoch}/{total_epochs} 轮，没有可继续的训练；"
                "如需重训请使用新的实验目录"
            )

    history: list[dict[str, Any]] = list(resume_payload.get("history", [])) if resume_payload else []
    # 恢复时继承已累计的步数、更新数与耗时，避免汇总被清零。
    total_steps = int(resume_payload.get("steps", 0)) if resume_payload else 0
    optimizer_updates = int(resume_payload.get("optimizer_updates", 0)) if resume_payload else 0
    skipped_steps = int(resume_payload.get("skipped_steps", 0)) if resume_payload else 0
    elapsed_before = float(resume_payload.get("elapsed_seconds", 0.0)) if resume_payload else 0.0
    timer = Timer()
    timer.totals["epoch"] = elapsed_before

    train_csv = run_path / "train.csv"
    csv_fields = ["epoch", "total_loss", *config.layers, "lr", "steps", "optimizer_updates", "seconds"]
    if resume_payload is not None:
        # 恢复时截断到已完成的 epoch，避免重复行；若文件缺失则按 history 重建。
        completed_epochs = {int(row["epoch"]) for row in history}
        _rewrite_train_csv(train_csv, csv_fields, history, completed_epochs)
    write_header = not train_csv.exists()

    for epoch in range(start_epoch, total_epochs):
        teacher.eval()
        student.train()
        timer.start("epoch")
        epoch_loss_sum = 0.0
        epoch_samples = 0
        epoch_layer_sum = {name: 0.0 for name in config.layers}
        epoch_steps = 0
        epoch_updates = 0

        for batch in loader:
            images = batch.to(torch_device, non_blocking=True)
            # 父模块 train() 后必须恢复 Teacher 的 eval 状态。
            teacher.eval()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=torch_device.type, enabled=use_amp):
                with torch.no_grad():
                    t_features = teacher(images)
                s_features = student(images)
            # 损失始终在 FP32 计算。
            loss, per_layer = stfpm_loss(
                t_features, s_features, config.layers
            )
            if not torch.isfinite(loss):
                raise TrainingError(
                    f"epoch {epoch} 出现非有限损失 {loss.item()!r}，停止训练且不产出成功结果"
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_ok = True
            for parameter in student.parameters():
                if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                    grad_ok = False
                    break
            if not grad_ok:
                raise TrainingError(f"epoch {epoch} 出现非有限梯度，停止训练")
            if use_amp:
                # AMP 下 GradScaler 可能因 inf/nan 跳过本步更新；只有 scale 未下降才算真实更新。
                scale_before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= scale_before:
                    epoch_updates += 1
                else:
                    skipped_steps += 1
            else:
                scaler.step(optimizer)  # enabled=False 时为普通 optimizer.step()
                scaler.update()
                epoch_updates += 1

            batch_samples = images.shape[0]
            epoch_loss_sum += float(loss.detach()) * batch_samples
            epoch_samples += batch_samples
            for name, value in per_layer.items():
                epoch_layer_sum[name] += float(value.detach()) * batch_samples
            epoch_steps += 1
            total_steps += 1

        if epoch_samples == 0:
            raise TrainingError("一个 epoch 内没有任何训练样本（drop_last 可能丢弃全部）")
        if use_amp and epoch_updates == 0:
            raise TrainingError(
                f"epoch {epoch} 内 AMP 未产生任何有效优化器更新（梯度持续溢出），停止训练"
            )
        epoch_loss = epoch_loss_sum / epoch_samples
        epoch_layers = {name: epoch_layer_sum[name] / epoch_samples for name in config.layers}
        scheduler.step()
        lr = float(optimizer.param_groups[0]["lr"])
        seconds = timer.stop("epoch")
        optimizer_updates += epoch_updates

        row = {
            "epoch": epoch,
            "total_loss": epoch_loss,
            **epoch_layers,
            "lr": lr,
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
            f"lr={lr:.2e} updates={epoch_updates} {seconds:.1f}s",
            flush=True,
        )

        epochs_completed = epoch + 1
        completed = epochs_completed >= total_epochs
        payload = {
            "format_version": CHECKPOINT_VERSION,
            "category": category,
            "epoch": epochs_completed,
            "completed": completed,
            "smoke_only": smoke,
            "student_state_dict": student.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "rng": _serialisable_rng(_rng_state()),
            "loader_generator": generator.get_state(),
            "history": history,
            "training_config_sha256": config.training_config_sha256,
            "experiment_id": config.name,
            "teacher": {"source": teacher.source},
            "trainable_parameters": trainable,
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

    summary = {
        "category": category,
        "epochs_completed": total_epochs,
        "total_epochs": total_epochs,
        "n_train": n_train,
        "dropped_samples_per_epoch": dropped,
        "steps": total_steps,
        "optimizer_updates": optimizer_updates,
        "skipped_steps": skipped_steps,
        "trainable_parameters": trainable,
        "batch_size": batch_size,
        "drop_last": drop_last,
        "amp": use_amp,
        "device": str(torch_device),
        "training_config_sha256": config.training_config_sha256,
        "smoke_only": smoke,
        "elapsed_seconds": timer.totals.get("epoch", 0.0),
        "final_total_loss": history[-1]["total_loss"] if history else None,
        "final_per_layer": {name: history[-1][name] for name in config.layers} if history else {},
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
        elapsed_seconds=timer.totals.get("epoch", 0.0),
        final_total_loss=history[-1]["total_loss"] if history else float("nan"),
        final_per_layer={name: history[-1][name] for name in config.layers} if history else {},
        checkpoint_path=last_path,
        smoke_only=smoke,
        history=history,
        skipped_steps=skipped_steps,
    )


def expected_train_time(
    n_train: int, batch_size: int, drop_last: bool, epochs: int, seconds_per_step: float
) -> float:
    """按实测每步耗时估算总时长；只用于计划，不写进实验结果的实测字段。"""
    dropped = n_train % batch_size if drop_last else 0
    steps = math.ceil((n_train - dropped) / batch_size)
    return steps * epochs * seconds_per_step
