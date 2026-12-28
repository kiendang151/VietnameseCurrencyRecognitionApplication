"""[C] Tiện ích dùng chung cho các module đánh giá.

- Nạp model từ checkpoint (đúng format của B) thông qua `Predictor`.
- Dataset đọc file split CSV (định dạng của A: filepath,label[,source]) và áp dụng
  tiền xử lý GIỐNG HỆT `Predictor` (resize PIL + chuẩn hóa ImageNet) để kết quả đánh giá
  phản ánh đúng hành vi lúc suy luận.
- Hàm chạy suy luận hàng loạt trả về logits + nhãn.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.data.constants import CLASSES, IMAGENET_MEAN, IMAGENET_STD

ImageFn = Callable[[np.ndarray], np.ndarray]


def load_model(checkpoint_path: str | Path, device: str = "cpu"):
    """Trả về (model.eval(), classes, img_size) từ checkpoint của B."""
    from src.inference.predictor import Predictor

    pred = Predictor(checkpoint_path, device=device)
    return pred.model, pred.classes, pred.img_size


def to_tensor(img: np.ndarray, img_size: int) -> torch.Tensor:
    """numpy RGB uint8 (H, W, 3) -> tensor chuẩn hóa (3, S, S)."""
    pil = Image.fromarray(img.astype(np.uint8)).convert("RGB")
    pil = pil.resize((img_size, img_size), Image.Resampling.BILINEAR)
    arr = np.asarray(pil, dtype=np.float32) / 255.0
    arr = (arr - np.array(IMAGENET_MEAN, dtype=np.float32)) / np.array(
        IMAGENET_STD, dtype=np.float32
    )
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def denormalize(t: torch.Tensor) -> np.ndarray:
    """tensor (3, S, S) chuẩn hóa -> numpy float [0, 1] (S, S, 3) để vẽ."""
    arr = t.detach().cpu().permute(1, 2, 0).numpy()
    arr = arr * np.array(IMAGENET_STD) + np.array(IMAGENET_MEAN)
    return np.clip(arr, 0, 1)


class SplitDataset(Dataset):
    """Đọc CSV split. `image_fn` (tùy chọn) biến đổi ảnh numpy trước khi tiền xử lý
    (dùng cho robustness benchmark). Nhãn có thể là -1 nếu CSV không có cột label
    (ví dụ tập "không phải tiền")."""

    def __init__(
        self,
        csv_path: str | Path,
        img_size: int,
        classes: list[str] | None = None,
        image_fn: ImageFn | None = None,
        root: str | Path | None = None,
    ):
        self.df = pd.read_csv(csv_path)
        self.img_size = img_size
        self.classes = list(classes or CLASSES)
        self.cls2idx = {c: i for i, c in enumerate(self.classes)}
        self.image_fn = image_fn
        self.root = Path(root) if root else None

    def __len__(self) -> int:
        return len(self.df)

    def _path(self, p: str) -> Path:
        path = Path(p)
        if self.root is not None and not path.is_absolute():
            path = self.root / path
        return path

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img = np.array(Image.open(self._path(row["filepath"])).convert("RGB"))
        if self.image_fn is not None:
            img = self.image_fn(img)
        label = -1
        if "label" in row and str(row["label"]) in self.cls2idx:
            label = self.cls2idx[str(row["label"])]
        return to_tensor(img, self.img_size), label


@torch.no_grad()
def collect_logits(
    model: torch.nn.Module,
    loader: DataLoader,
    device: str | torch.device = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """Chạy model trên loader -> (logits [N, C], labels [N])."""
    model.eval()
    device = torch.device(device)
    all_logits, all_labels = [], []
    for x, y in loader:
        all_logits.append(model(x.to(device)).float().cpu())
        all_labels.append(torch.as_tensor(y))
    return torch.cat(all_logits).numpy(), torch.cat(all_labels).numpy()


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits / float(temperature)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def make_loader(dataset: Dataset, batch_size: int = 32, num_workers: int = 0) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
