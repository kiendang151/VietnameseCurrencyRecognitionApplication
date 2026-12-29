"""[C] Grad-CAM + gallery phân tích lỗi.

Cài đặt Grad-CAM thuần PyTorch (hook forward/backward) để không phụ thuộc phiên bản
`pytorch-grad-cam`. Tự tìm lớp Conv2d cuối cùng làm target layer (hoạt động với
BaselineCNN, ResNet, EfficientNet, MobileNetV3, ConvNeXt của timm).

Ví dụ:
    # Gallery lỗi từ file predictions do evaluate.py sinh ra
    python -m src.evaluation.gradcam --checkpoint models/best_model.pt \
        --preds reports/figures/preds_best_model_test.csv --only-errors --n 16
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image

from src.evaluation.common import load_model, to_tensor


def find_target_layer(model: nn.Module) -> nn.Module:
    last = None
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            last = m
    if last is None:
        raise ValueError("Không tìm thấy lớp Conv2d nào để làm target layer cho Grad-CAM")
    return last


class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module | None = None):
        self.model = model.eval()
        self.target_layer = target_layer or find_target_layer(model)
        self._acts = None
        self._grads = None
        self._h1 = self.target_layer.register_forward_hook(self._save_act)
        self._h2 = self.target_layer.register_full_backward_hook(self._save_grad)

    def _save_act(self, _m, _i, out):
        self._acts = out

    def _save_grad(self, _m, _gi, go):
        self._grads = go[0]

    def remove(self):
        self._h1.remove()
        self._h2.remove()

    def __call__(
        self, x: torch.Tensor, class_idx: int | None = None
    ) -> tuple[np.ndarray, int, np.ndarray]:
        """x: (1, 3, H, W). Trả về (cam [H, W] trong [0,1], class_idx, probs)."""
        x = x.clone().requires_grad_(True)
        with torch.enable_grad():
            logits = self.model(x)
            probs = torch.softmax(logits, 1)[0].detach().cpu().numpy()
            if class_idx is None:
                class_idx = int(logits.argmax(1).item())
            self.model.zero_grad(set_to_none=True)
            logits[0, class_idx].backward()
        weights = self._grads.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * self._acts).sum(1))[0].detach().cpu().numpy()
        cam = cv2.resize(cam, (x.shape[3], x.shape[2]))
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, class_idx, probs


def overlay(img: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """img RGB uint8 (H, W, 3), cam [h, w] -> ảnh chồng heatmap."""
    cam = cv2.resize(cam, (img.shape[1], img.shape[0]))
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return (img * (1 - alpha) + heat * alpha).astype(np.uint8)


def cam_center_ratio(cam: np.ndarray, border: float = 0.15) -> float:
    """Tỉ lệ năng lượng CAM nằm trong vùng trung tâm (bỏ viền `border`).
    Giá trị thấp -> model có thể đang nhìn vào nền thay vì tờ tiền."""
    h, w = cam.shape
    bh, bw = int(h * border), int(w * border)
    total = cam.sum() + 1e-8
    return float(cam[bh : h - bh, bw : w - bw].sum() / total)


def explain_image(
    model: nn.Module,
    img: np.ndarray,
    img_size: int,
    classes: list[str],
    class_idx: int | None = None,
    device: str = "cpu",
) -> dict:
    gc = GradCAM(model)
    try:
        x = to_tensor(img, img_size).unsqueeze(0).to(device)
        cam, idx, probs = gc(x, class_idx)
    finally:
        gc.remove()
    return {
        "cam": cam,
        "pred": classes[idx],
        "confidence": float(probs[idx]),
        "overlay": overlay(cv2.resize(img, (img_size, img_size)), cam),
        "center_ratio": cam_center_ratio(cam),
    }


def make_gallery(
    checkpoint_path: str | Path,
    preds_csv: str | Path,
    out_path: str | Path = "reports/figures/gradcam_gallery.png",
    only_errors: bool = True,
    n: int = 16,
    device: str = "cpu",
    ncols: int = 4,
) -> tuple[Path, pd.DataFrame]:
    """Vẽ gallery Grad-CAM. Trả về (đường dẫn ảnh, DataFrame có thêm center_ratio)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model, classes, img_size = load_model(checkpoint_path, device=device)
    df = pd.read_csv(preds_csv)
    if only_errors and "correct" in df:
        df = df[~df["correct"].astype(bool)]
    df = df.sort_values("confidence", ascending=False).head(n).reset_index(drop=True)
    if df.empty:
        raise ValueError("Không có mẫu nào để vẽ (có thể model không sai mẫu nào)")

    nrows = int(np.ceil(len(df) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 4.3 * nrows), squeeze=False)
    ratios = []
    for ax, (_, row) in zip(axes.flat, df.iterrows()):
        img = np.array(Image.open(row["filepath"]).convert("RGB"))
        r = explain_image(model, img, img_size, classes, device=device)
        ratios.append(r["center_ratio"])
        ax.imshow(r["overlay"])
        ax.set_title(
            f"Thật {row['label']} → {r['pred']} ({r['confidence']:.2f})\n"
            f"center={r['center_ratio']:.2f}",
            fontsize=9,
            color="red" if str(row["label"]) != r["pred"] else "green",
        )
        ax.axis("off")
    for ax in list(axes.flat)[len(df) :]:
        ax.axis("off")
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    df["cam_center_ratio"] = ratios
    return out_path, df


def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(description="[C] Grad-CAM gallery")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--preds", help="CSV predictions từ evaluate.py")
    ap.add_argument("--image", help="1 ảnh đơn lẻ")
    ap.add_argument("--only-errors", action="store_true")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--out", default="reports/figures/gradcam_gallery.png")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)
    if a.image:
        model, classes, img_size = load_model(a.checkpoint, a.device)
        r = explain_image(
            model, np.array(Image.open(a.image).convert("RGB")), img_size, classes, device=a.device
        )
        Image.fromarray(r["overlay"]).save(a.out)
        print(f"{r['pred']} ({r['confidence']:.3f}) -> {a.out}")
        return r
    path, df = make_gallery(a.checkpoint, a.preds, a.out, a.only_errors, a.n, a.device)
    print(f"Đã lưu {path}")
    return df


if __name__ == "__main__":
    main()
