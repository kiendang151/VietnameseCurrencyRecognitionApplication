"""[A] Dataset & DataLoader.

Định dạng file split (data/splits/{train,val,test}.csv):
    filepath,label,source
    data/processed/20000/img_001.jpg,20000,kaggle
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.data.constants import CLASS_TO_IDX


class CurrencyDataset:
    """Dataset đọc ảnh từ file CSV. `transform` nhận/ trả numpy array (albumentations)."""

    def __init__(self, csv_path: str | Path, transform=None):
        self.df = pd.read_csv(csv_path)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        image = np.array(Image.open(row["filepath"]).convert("RGB"))
        if self.transform is not None:
            image = self.transform(image=image)["image"]
        return image, CLASS_TO_IDX[str(row["label"])]


def get_dataloaders(cfg: dict):
    """Trả về (train_loader, val_loader, test_loader). TODO(A): hoàn thiện transforms."""
    from torch.utils.data import DataLoader

    from src.data.transforms import get_eval_transforms, get_train_transforms

    d = cfg["data"]
    splits = Path(d["splits_dir"])
    train_ds = CurrencyDataset(splits / "train.csv", get_train_transforms(d["img_size"]))
    val_ds = CurrencyDataset(splits / "val.csv", get_eval_transforms(d["img_size"]))
    test_ds = CurrencyDataset(splits / "test.csv", get_eval_transforms(d["img_size"]))

    kw = dict(batch_size=d["batch_size"], num_workers=d["num_workers"], pin_memory=True)
    return (
        DataLoader(train_ds, shuffle=True, **kw),
        DataLoader(val_ds, shuffle=False, **kw),
        DataLoader(test_ds, shuffle=False, **kw),
    )
