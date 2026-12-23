"""[B] Khung huấn luyện chuẩn cho bài toán nhận dạng tiền Việt Nam.

Ví dụ chạy:
    python -m src.training.train --config configs/baseline_cnn.yaml
    python -m src.training.train --config configs/baseline_cnn.yaml --dry-run
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from src.data.constants import CLASSES
from src.data.dataset import get_dataloaders
from src.models.factory import create_model, set_backbone_trainable
from src.training.callbacks import EarlyStopping
from src.training.losses import build_loss
from src.utils.config import load_config
from src.utils.seed import set_seed


def build_optimizer(model: nn.Module, cfg: dict) -> torch.optim.Optimizer:
    t = cfg["train"]
    params = [p for p in model.parameters() if p.requires_grad]
    lr, wd = float(t["lr"]), float(t.get("weight_decay", 1e-4))
    if t.get("optimizer", "adamw").lower() == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=wd)
    return torch.optim.AdamW(params, lr=lr, weight_decay=wd)


def build_scheduler(optimizer, cfg: dict, steps_per_epoch: int):
    t = cfg["train"]
    name = t.get("scheduler", "cosine").lower()
    epochs = int(t["epochs"])
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    if name == "onecycle":
        return torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=float(t["lr"]), epochs=max(epochs, 1), steps_per_epoch=steps_per_epoch
        )
    return None


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.amp.GradScaler | None = None,
    scheduler_per_step=None,
) -> tuple[float, float, float]:
    model.train()
    total_loss = 0.0
    all_preds, all_targets = [], []
    use_amp = scaler is not None and device.type == "cuda"

    for images, targets in tqdm(loader, desc="Train", leave=False):
        images, targets = images.to(device), targets.to(device)
        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, targets)

        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        if scheduler_per_step is not None:
            scheduler_per_step.step()

        total_loss += loss.item() * images.size(0)
        all_preds.extend(logits.argmax(dim=1).detach().cpu().tolist())
        all_targets.extend(targets.detach().cpu().tolist())

    n = max(len(all_targets), 1)
    acc = accuracy_score(all_targets, all_preds)
    macro_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)
    return total_loss / n, float(acc), float(macro_f1)


@torch.no_grad()
def evaluate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, float]:
    model.eval()
    total_loss = 0.0
    all_preds, all_targets = [], []

    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        logits = model(images)
        loss = criterion(logits, targets)
        total_loss += loss.item() * images.size(0)
        all_preds.extend(logits.argmax(dim=1).cpu().tolist())
        all_targets.extend(targets.cpu().tolist())

    n = max(len(all_targets), 1)
    acc = accuracy_score(all_targets, all_preds)
    macro_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)
    return total_loss / n, float(acc), float(macro_f1)


def save_checkpoint(path: Path, model: nn.Module, cfg: dict, epoch: int, val_f1: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_name": cfg["model"]["name"],
            "state_dict": model.state_dict(),
            "classes": CLASSES,
            "img_size": cfg["data"]["img_size"],
            "epoch": epoch,
            "val_macro_f1": val_f1,
            "config": cfg,
        },
        path,
    )


def _get_dry_run_loaders(cfg: dict) -> tuple[DataLoader, DataLoader]:
    img_size = cfg["data"]["img_size"]
    num_classes = cfg["model"].get("num_classes", 9)
    n_samples = 16
    x = torch.randn(n_samples, 3, img_size, img_size)
    y = torch.randint(0, num_classes, (n_samples,))
    ds = TensorDataset(x, y)
    bs = min(cfg["data"]["batch_size"], n_samples)
    return DataLoader(ds, batch_size=bs, shuffle=True), DataLoader(ds, batch_size=bs)


def run_training(cfg: dict, dry_run: bool = False) -> Path:
    from torch.utils.tensorboard import SummaryWriter

    set_seed(cfg.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if dry_run:
        train_loader, val_loader = _get_dry_run_loaders(cfg)
    else:
        train_loader, val_loader, _ = get_dataloaders(cfg)

    model = create_model(cfg).to(device)
    t_cfg = cfg["train"]
    freeze_epochs = int(t_cfg.get("freeze_backbone_epochs", 0))
    if freeze_epochs > 0:
        set_backbone_trainable(model, trainable=False)

    criterion = build_loss(cfg).to(device)
    optimizer = build_optimizer(model, cfg)
    is_onecycle = t_cfg.get("scheduler", "cosine").lower() == "onecycle"
    scheduler = build_scheduler(optimizer, cfg, steps_per_epoch=len(train_loader))
    use_cuda_amp = t_cfg.get("amp", True) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_cuda_amp else None
    patience = int(t_cfg.get("early_stopping_patience", 5))
    early_stopping = EarlyStopping(patience=patience, mode="max")

    exp_name = cfg.get("experiment_name", cfg["model"]["name"])
    log_dir = Path(cfg["output"]["log_dir"]) / exp_name
    log_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = Path(cfg["output"]["checkpoint_dir"]) / f"{exp_name}_best.pt"

    writer = SummaryWriter(log_dir=str(log_dir))
    history = []
    epochs = 2 if dry_run else int(t_cfg["epochs"])
    best_f1 = -1.0

    for epoch in range(1, epochs + 1):
        if freeze_epochs > 0 and epoch == freeze_epochs + 1:
            set_backbone_trainable(model, trainable=True)
            optimizer = build_optimizer(model, cfg)
            scheduler = build_scheduler(optimizer, cfg, steps_per_epoch=len(train_loader))

        tr_loss, tr_acc, tr_f1 = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            scaler=scaler,
            scheduler_per_step=scheduler if is_onecycle else None,
        )
        va_loss, va_acc, va_f1 = evaluate_epoch(model, val_loader, criterion, device)

        if scheduler is not None and not is_onecycle:
            scheduler.step()

        lr_now = optimizer.param_groups[0]["lr"]
        row = {
            "epoch": epoch,
            "lr": lr_now,
            "train_loss": round(tr_loss, 4),
            "train_acc": round(tr_acc, 4),
            "train_f1": round(tr_f1, 4),
            "val_loss": round(va_loss, 4),
            "val_acc": round(va_acc, 4),
            "val_f1": round(va_f1, 4),
        }
        history.append(row)

        writer.add_scalars("Loss", {"train": tr_loss, "val": va_loss}, epoch)
        writer.add_scalars("Accuracy", {"train": tr_acc, "val": va_acc}, epoch)
        writer.add_scalars("MacroF1", {"train": tr_f1, "val": va_f1}, epoch)
        writer.add_scalar("LR", lr_now, epoch)

        print(
            f"[{epoch:02d}/{epochs:02d}] "
            f"tr_loss={tr_loss:.4f} tr_f1={tr_f1:.4f} | "
            f"va_loss={va_loss:.4f} va_acc={va_acc:.4f} va_f1={va_f1:.4f}"
        )

        is_best, should_stop = early_stopping.step(va_f1)
        if is_best:
            best_f1 = va_f1
            save_checkpoint(ckpt_path, model, cfg, epoch, va_f1)

        if should_stop:
            print(f"Early stopping tại epoch {epoch} (best val_macro_f1={best_f1:.4f}).")
            break

    writer.close()

    with (log_dir / "history.csv").open("w", newline="", encoding="utf-8") as f:
        dict_writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        dict_writer.writeheader()
        dict_writer.writerows(history)

    summary = {
        "experiment_name": exp_name,
        "model_name": cfg["model"]["name"],
        "best_val_macro_f1": round(float(best_f1), 4),
        "epochs_ran": len(history),
        "checkpoint": str(ckpt_path),
        "device": str(device),
    }
    with (log_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return ckpt_path


def main():
    parser = argparse.ArgumentParser(description="Huấn luyện mô hình nhận dạng tiền Việt Nam")
    parser.add_argument("--config", type=str, required=True, help="Đường dẫn file YAML config")
    parser.add_argument("--dry-run", action="store_true", help="Chạy thử với dữ liệu giả")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ckpt = run_training(cfg, dry_run=args.dry_run)
    print(f"Hoàn tất! Checkpoint tốt nhất lưu tại: {ckpt}")


if __name__ == "__main__":
    main()
