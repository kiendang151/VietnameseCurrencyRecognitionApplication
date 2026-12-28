"""[C] Huấn luyện model phụ (E2 chuyên gia cặp khó, E3 tái chụp) bằng các khối của B.

`src/training/train.py` của B gắn cứng 9 lớp (CLASS_TO_IDX), nên module này tái sử dụng
`create_model`, `build_optimizer`, `build_scheduler`, `build_loss`, `train_one_epoch`,
`evaluate_epoch`, `EarlyStopping` của B nhưng với **danh sách lớp tùy ý**, và lưu checkpoint
đúng format chung ({"model_name","state_dict","classes","img_size","config"}) để
`Predictor` nạp được trực tiếp.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset


class SubsetDataset(Dataset):
    def __init__(self, df: pd.DataFrame, classes: list[str], transform):
        self.df = df.reset_index(drop=True)
        self.cls2idx = {c: i for i, c in enumerate(classes)}
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = np.array(Image.open(row["filepath"]).convert("RGB"))
        if self.transform is not None:
            img = self.transform(image=img)["image"]
        return img, self.cls2idx[str(row["label"])]


def train_subset_model(
    cfg: dict,
    classes: list[str],
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    ckpt_path: str | Path,
    train_transform=None,
    eval_transform=None,
) -> Path:
    from src.models.factory import create_model, set_backbone_trainable
    from src.training.callbacks import EarlyStopping
    from src.training.losses import build_loss
    from src.training.train import (
        build_optimizer,
        build_scheduler,
        evaluate_epoch,
        train_one_epoch,
    )
    from src.utils.seed import set_seed

    cfg = copy.deepcopy(cfg)
    cfg["model"]["num_classes"] = len(classes)
    set_seed(cfg.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = cfg["data"]
    if train_transform is None or eval_transform is None:
        from src.data.transforms import get_eval_transforms, get_train_transforms

        train_transform = train_transform or get_train_transforms(d["img_size"])
        eval_transform = eval_transform or get_eval_transforms(d["img_size"])

    kw = dict(batch_size=d.get("batch_size", 32), num_workers=d.get("num_workers", 0))
    tl = DataLoader(SubsetDataset(train_df, classes, train_transform), shuffle=True, **kw)
    vl = DataLoader(SubsetDataset(val_df, classes, eval_transform), shuffle=False, **kw)

    model = create_model(cfg).to(device)
    t = cfg["train"]
    freeze = int(t.get("freeze_backbone_epochs", 0))
    if freeze > 0:
        set_backbone_trainable(model, False)
    criterion = build_loss(cfg).to(device)
    opt = build_optimizer(model, cfg)
    sched = build_scheduler(opt, cfg, len(tl))
    stopper = EarlyStopping(patience=int(t.get("early_stopping_patience", 5)), mode="max")
    ckpt_path = Path(ckpt_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, int(t["epochs"]) + 1):
        if freeze > 0 and epoch == freeze + 1:
            set_backbone_trainable(model, True)
            opt = build_optimizer(model, cfg)
            sched = build_scheduler(opt, cfg, len(tl))
        train_one_epoch(model, tl, criterion, opt, device)
        _, va_acc, va_f1 = evaluate_epoch(model, vl, criterion, device)
        if sched is not None:
            sched.step()
        print(f"[{epoch}] val_acc={va_acc:.4f} val_f1={va_f1:.4f}")
        is_best, stop = stopper.step(va_f1)
        if is_best:
            torch.save(
                {
                    "model_name": cfg["model"]["name"],
                    "state_dict": model.state_dict(),
                    "classes": list(classes),
                    "img_size": d["img_size"],
                    "epoch": epoch,
                    "val_macro_f1": va_f1,
                    "config": cfg,
                },
                ckpt_path,
            )
        if stop:
            break
    return ckpt_path
