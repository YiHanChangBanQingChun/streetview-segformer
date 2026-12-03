"""执行 SegFormer-B0 微调、验证、计时和按轮续跑。"""

import json
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F

from .checkpoint import load_checkpoint, save_checkpoint, write_history, write_json
from .data import CityscapesDataset, make_loader, require_split, sample_manifest
from .evaluate import evaluate
from .labels import IGNORE_INDEX, get_label_scheme, label_scheme_from_checkpoint
from .model import create_model, model_from_checkpoint, pixel_logits, resolve_device


def train_epoch(model, loader, optimizer, scheduler, scaler, device, use_amp,
                epoch, step_limit=None):
    """跑一轮训练，返回损失和计时。短试跑可限定 batch 数。"""
    use_cuda = device.type == "cuda"
    model.train()
    train_start = time.perf_counter()
    benchmark_start = None
    warmup_batches = 0
    if step_limit is not None:
        warmup_batches = min(10, step_limit - 1)
        if warmup_batches == 0:
            benchmark_start = train_start

    loss_total = torch.zeros((), device=device)
    for batch_number, batch in enumerate(loader, start=1):
        pixel_values, targets = batch
        pixel_values = pixel_values.to(device, non_blocking=use_cuda)
        targets = targets.to(device, non_blocking=use_cuda)
        optimizer.zero_grad(set_to_none=True)

        # 损失只对有效像素求均值。全为 void 的裁剪也能返回有限的零损失。
        with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            logits = pixel_logits(model, pixel_values, targets.shape[-2:])
            loss_sum = F.cross_entropy(logits, targets, ignore_index=IGNORE_INDEX, reduction="sum")
            valid_count = (targets != IGNORE_INDEX).sum().clamp_min(1)
            loss = loss_sum / valid_count

        scaler.scale(loss).backward()
        previous_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()

        # 出现溢出时 GradScaler 会跳过参数更新，学习率调度也等待下一批。
        current_scale = scaler.get_scale()
        if current_scale >= previous_scale:
            scheduler.step()

        loss_total += loss.detach()
        if batch_number == 1 or batch_number % 25 == 0 or batch_number == step_limit:
            print(f"epoch={epoch} batch={batch_number}/{len(loader)} loss={loss.item():.4f}", flush=True)

        if step_limit is not None and batch_number == warmup_batches:
            if use_cuda:
                torch.cuda.synchronize(device)
            benchmark_start = time.perf_counter()
        if batch_number == step_limit:
            break

    if use_cuda:
        torch.cuda.synchronize(device)
    train_end = time.perf_counter()
    average_loss = loss_total.item() / batch_number
    metrics = {
        "train_batches": batch_number,
        "train_loss": average_loss,
        "train_seconds": train_end - train_start,
    }
    if benchmark_start is not None:
        timed_batches = batch_number - warmup_batches
        metrics["benchmark_batches"] = timed_batches
        metrics["benchmark_seconds_per_batch"] = (train_end - benchmark_start) / timed_batches
    return metrics


def run_training(config, output_dir, resume=False, max_steps=None, stop_after_epoch=None):
    """读数据、设置优化器、训练并保存当前轮与验证最优模型。"""
    if max_steps is not None and (resume or stop_after_epoch is not None):
        raise ValueError("--max-steps is for a separate benchmark. Use a fresh output directory.")
    if stop_after_epoch is not None and stop_after_epoch > config["epochs"]:
        raise ValueError("--stop-after-epoch must be within the configured training schedule.")

    label_scheme = get_label_scheme(config["num_classes"])
    data_root = Path(config["data"])
    train_pairs = require_split(data_root, "train")
    val_pairs = require_split(data_root, "val")
    train_data = CityscapesDataset(
        train_pairs, config["height"], crop_width=config["crop_width"],
        limit=config["train_limit"], seed=config["seed"], label_scheme=label_scheme,
    )
    val_data = CityscapesDataset(
        val_pairs, config["height"], limit=config["val_limit"],
        seed=config["seed"], label_scheme=label_scheme,
    )
    manifests = {
        "train": sample_manifest(train_data, data_root),
        "val": sample_manifest(val_data, data_root),
    }
    device = resolve_device(config["device"])
    use_cuda = device.type == "cuda"
    use_amp = use_cuda and not config["fp32"]
    seed = config["seed"]
    random.seed(seed)
    torch.manual_seed(seed)

    train_loader = make_loader(
        train_data, config["batch"], config["workers"], use_cuda,
        shuffle=True, seed=seed, persistent=True,
    )
    val_loader = make_loader(val_data, 1, config["workers"], use_cuda, persistent=True)
    if max_steps is not None and max_steps > len(train_loader):
        raise ValueError("--max-steps must fit in one training epoch.")

    # last.pt 是续跑依据。旧脚本的权重可预测，但缺少续跑所需的优化器状态。
    last_path = output_dir / "last.pt"
    best_path = output_dir / "best.pt"
    next_epoch = 1
    best_miou = -1.0
    history = []
    if resume:
        checkpoint = load_checkpoint(last_path)
        if "training_config" not in checkpoint or checkpoint.get("benchmark"):
            raise ValueError("Resume requires last.pt from a regular training run in this project.")
        saved_scheme = label_scheme_from_checkpoint(checkpoint)
        if saved_scheme.names != label_scheme.names:
            raise ValueError("Resume requires the same class scheme as the checkpoint.")
        saved_config = dict(checkpoint["training_config"])
        # 旧的五类权重已经保存了类名，训练配置中还没有 num_classes 字段。
        saved_config.setdefault("num_classes", len(saved_scheme.names))
        if saved_config != config or checkpoint["sample_manifests"] != manifests:
            raise ValueError("Resume requires the same resolved configuration and data split.")
        model = model_from_checkpoint(checkpoint, device)
        next_epoch = checkpoint["epoch"] + 1
        best_miou = checkpoint["best_miou"]
        history = checkpoint["history"]
        # 先检查 last，再补偿保存 best 时遇到的中断。
        if checkpoint["metrics"]["miou"] == best_miou:
            if not best_path.exists():
                save_checkpoint(best_path, checkpoint)
            else:
                best_checkpoint = load_checkpoint(best_path)
                if best_checkpoint["metrics"]["miou"] < best_miou:
                    save_checkpoint(best_path, checkpoint)
        write_history(output_dir / "metrics.jsonl", history)
    else:
        output_dir.mkdir(parents=True, exist_ok=False)
        model = create_model(config["pretrained"], label_scheme)
        model.to(device)
        run_config = dict(config)
        run_config["train_images"] = len(train_data)
        run_config["val_images"] = len(val_data)
        run_config["max_steps"] = max_steps
        write_json(output_dir / "run.json", run_config)
        write_json(output_dir / "samples.json", manifests)

    # ImageNet 骨干使用较小学习率，新初始化的解码头用十倍学习率。
    learning_rate = config["lr"]
    head_learning_rate = 10 * learning_rate
    optimizer = torch.optim.AdamW(
        [
            {"params": model.segformer.parameters(), "lr": learning_rate},
            {"params": model.decode_head.parameters(), "lr": head_learning_rate},
        ],
        weight_decay=0.01,
    )
    total_batches = config["epochs"] * len(train_loader)
    scheduler = torch.optim.lr_scheduler.PolynomialLR(optimizer, total_iters=total_batches)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    if resume:
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        del checkpoint
    final_epoch = config["epochs"]
    if stop_after_epoch is not None:
        final_epoch = stop_after_epoch
    if next_epoch > final_epoch:
        print(f"Checkpoint already completed epoch {next_epoch - 1}.")
        return

    print(f"device={device} amp={use_amp} train_images={len(train_data)} "
          f"val_images={len(val_data)}", flush=True)
    for epoch in range(next_epoch, final_epoch + 1):
        # 固定每轮的打乱种子，同时保留 Windows loader 的常驻进程。
        train_loader.generator.manual_seed(seed + epoch)
        if use_cuda:
            torch.cuda.reset_peak_memory_stats(device)
        train_metrics = train_epoch(
            model, train_loader, optimizer, scheduler, scaler, device, use_amp, epoch, max_steps,
        )
        val_start = time.perf_counter()
        metrics = evaluate(model, val_loader, device, use_amp, label_scheme)
        metrics["val_seconds"] = time.perf_counter() - val_start
        metrics["epoch"] = epoch
        metrics.update(train_metrics)
        if use_cuda:
            peak_memory = torch.cuda.max_memory_reserved(device)
            metrics["cuda_peak_reserved_mib"] = round(peak_memory / 2**20)
        history.append(metrics)
        improved = metrics["miou"] > best_miou
        if improved:
            best_miou = metrics["miou"]

        state = {
            "model": model.state_dict(),
            "config": model.config.to_dict(),
            "height": config["height"],
            "classes": label_scheme.names,
            "metrics": metrics,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "training_config": config,
            "sample_manifests": manifests,
            "history": history,
            "epoch": epoch,
            "best_miou": best_miou,
            "benchmark": max_steps is not None,
        }
        save_checkpoint(last_path, state)
        if improved:
            save_checkpoint(best_path, state)
        write_history(output_dir / "metrics.jsonl", history)
        print(json.dumps(metrics), flush=True)
        if max_steps is not None:
            break
