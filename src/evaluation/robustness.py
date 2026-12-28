"""[C] Robustness benchmark: đánh giá model khi ảnh test bị nhiễu ở nhiều mức độ.

Các loại nhiễu (mỗi loại 5 mức, mức 0 = ảnh gốc):
    dark      — làm tối (giảm độ sáng / gamma)
    glare     — lóa (vệt sáng elip trắng chồng lên ảnh)
    blur      — mờ Gaussian
    motion    — mờ chuyển động
    jpeg      — nén JPEG chất lượng thấp
    rotate    — xoay
    occlusion — che 0–40% diện tích bằng hình chữ nhật xám
    perspective — biến dạng phối cảnh
    noise     — nhiễu Gaussian

Ví dụ:
    python -m src.evaluation.robustness --checkpoint models/resnet50.pt models/mobilenet_v3.pt \
        --split data/splits/test.csv
"""

from __future__ import annotations

import argparse
import functools
import io
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.evaluation.common import SplitDataset, collect_logits, load_model, make_loader, softmax_np
from src.evaluation.evaluate import compute_metrics

SEVERITIES = [0, 1, 2, 3, 4, 5]


def _rng(img: np.ndarray, seed: int = 0) -> np.random.Generator:
    # seed cố định theo kích thước ảnh -> tái lập được
    return np.random.default_rng(seed + img.shape[0] * 31 + img.shape[1])


def dark(img: np.ndarray, s: int) -> np.ndarray:
    if s == 0:
        return img
    factor = [1, 0.75, 0.55, 0.4, 0.28, 0.18][s]
    gamma = [1, 1.1, 1.25, 1.4, 1.6, 1.8][s]
    x = (img.astype(np.float32) / 255.0) ** gamma * factor
    return np.clip(x * 255, 0, 255).astype(np.uint8)


def glare(img: np.ndarray, s: int) -> np.ndarray:
    if s == 0:
        return img
    h, w = img.shape[:2]
    rng = _rng(img)
    mask = np.zeros((h, w), np.float32)
    n_spots = 1 + s // 2
    for _ in range(n_spots):
        cx, cy = int(rng.uniform(0.2, 0.8) * w), int(rng.uniform(0.2, 0.8) * h)
        ax = int(w * (0.08 + 0.05 * s))
        ay = int(h * (0.05 + 0.03 * s))
        cv2.ellipse(mask, (cx, cy), (ax, ay), rng.uniform(0, 180), 0, 360, 1.0, -1)
    k = max(3, (min(h, w) // 8) | 1)
    mask = cv2.GaussianBlur(mask, (k, k), 0)[..., None] * (0.5 + 0.1 * s)
    out = img.astype(np.float32) * (1 - mask) + 255 * mask
    return np.clip(out, 0, 255).astype(np.uint8)


def blur(img: np.ndarray, s: int) -> np.ndarray:
    if s == 0:
        return img
    scale = max(img.shape[:2]) / 224
    sigma = [0, 1, 2, 3, 4.5, 6][s] * scale
    return cv2.GaussianBlur(img, (0, 0), sigmaX=sigma)


def motion(img: np.ndarray, s: int) -> np.ndarray:
    if s == 0:
        return img
    scale = max(img.shape[:2]) / 224
    k = max(3, int([0, 5, 9, 13, 19, 25][s] * scale))
    kernel = np.zeros((k, k), np.float32)
    kernel[k // 2, :] = 1.0 / k
    return cv2.filter2D(img, -1, kernel)


def jpeg(img: np.ndarray, s: int) -> np.ndarray:
    if s == 0:
        return img
    q = [100, 40, 25, 15, 10, 5][s]
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=q)
    return np.array(Image.open(buf).convert("RGB"))


def rotate(img: np.ndarray, s: int) -> np.ndarray:
    if s == 0:
        return img
    angle = [0, 10, 20, 30, 45, 60][s]
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)


def occlusion(img: np.ndarray, s: int) -> np.ndarray:
    """Che s*8% diện tích (s=5 -> 40%) bằng 1 hình chữ nhật xám ở vị trí ngẫu nhiên."""
    if s == 0:
        return img
    frac = 0.08 * s
    h, w = img.shape[:2]
    rng = _rng(img)
    ratio = rng.uniform(0.6, 1.6)
    oh = int(min(h, np.sqrt(frac * h * w / ratio)))
    ow = int(min(w, frac * h * w / max(oh, 1)))
    y0, x0 = rng.integers(0, h - oh + 1), rng.integers(0, w - ow + 1)
    out = img.copy()
    out[y0 : y0 + oh, x0 : x0 + ow] = 127
    return out


def perspective(img: np.ndarray, s: int) -> np.ndarray:
    if s == 0:
        return img
    h, w = img.shape[:2]
    d = 0.05 * s
    rng = _rng(img)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    jitter = rng.uniform(0, d, size=(4, 2)) * np.array([w, h])
    dst = np.float32(
        [
            [jitter[0, 0], jitter[0, 1]],
            [w - jitter[1, 0], jitter[1, 1]],
            [w - jitter[2, 0], h - jitter[2, 1]],
            [jitter[3, 0], h - jitter[3, 1]],
        ]
    )
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, M, (w, h), borderMode=cv2.BORDER_CONSTANT)


def noise(img: np.ndarray, s: int) -> np.ndarray:
    if s == 0:
        return img
    sigma = [0, 8, 16, 25, 35, 50][s]
    n = _rng(img).normal(0, sigma, img.shape)
    return np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)


CORRUPTIONS = {
    "dark": dark,
    "glare": glare,
    "blur": blur,
    "motion": motion,
    "jpeg": jpeg,
    "rotate": rotate,
    "occlusion": occlusion,
    "perspective": perspective,
    "noise": noise,
}


def corrupt(img: np.ndarray, name: str, severity: int) -> np.ndarray:
    return CORRUPTIONS[name](img, severity)


def run_benchmark(
    checkpoint_path: str | Path,
    split_csv: str | Path,
    corruptions: list[str] | None = None,
    severities: list[int] | None = None,
    device: str = "cpu",
    batch_size: int = 32,
    max_samples: int | None = None,
) -> pd.DataFrame:
    """Trả về DataFrame: model, corruption, severity, accuracy, macro_f1."""
    model, classes, img_size = load_model(checkpoint_path, device=device)
    corruptions = corruptions or list(CORRUPTIONS)
    severities = severities or SEVERITIES
    rows = []
    clean_cache = None
    for name in corruptions:
        for s in severities:
            if s == 0 and clean_cache is not None:
                acc, f1 = clean_cache
            else:
                fn = functools.partial(corrupt, name=name, severity=s)
                ds = SplitDataset(split_csv, img_size, classes, image_fn=fn)
                if max_samples:
                    ds.df = ds.df.sample(min(max_samples, len(ds.df)), random_state=0)
                logits, labels = collect_logits(model, make_loader(ds, batch_size), device)
                m = compute_metrics(labels, softmax_np(logits), classes)
                acc, f1 = m["accuracy"], m["macro_f1"]
                if s == 0:
                    clean_cache = (acc, f1)
            rows.append(
                {
                    "model": Path(checkpoint_path).stem,
                    "corruption": name,
                    "severity": s,
                    "accuracy": acc,
                    "macro_f1": f1,
                }
            )
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """mCA (mean corruption accuracy, severity 1..5) và relative drop so với ảnh sạch."""
    out = []
    for model, g in df.groupby("model"):
        clean = g[g.severity == 0].accuracy.mean()
        corr = g[g.severity > 0]
        row = {"model": model, "clean_acc": clean, "mCA": corr.accuracy.mean()}
        row["relative_drop"] = (clean - row["mCA"]) / clean if clean > 0 else np.nan
        for name, gg in corr.groupby("corruption"):
            row[f"acc_{name}"] = gg.accuracy.mean()
        out.append(row)
    return pd.DataFrame(out).sort_values("mCA", ascending=False)


def plot_benchmark(df: pd.DataFrame, out_path: str | Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(dict.fromkeys(df.corruption))
    ncol = 3
    nrow = int(np.ceil(len(names) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5 * ncol, 3.6 * nrow), squeeze=False)
    for ax, name in zip(axes.flat, names):
        for model, g in df[df.corruption == name].groupby("model"):
            g = g.sort_values("severity")
            ax.plot(g.severity, g.accuracy, marker="o", label=model)
        ax.set_title(name)
        ax.set_xlabel("Mức nhiễu")
        ax.set_ylabel("Accuracy")
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
    for ax in list(axes.flat)[len(names) :]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=8)
    fig.suptitle("Robustness benchmark — accuracy theo mức nhiễu")
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def save_examples(img: np.ndarray, out_path: str | Path, severity: int = 3) -> Path:
    """Lưu lưới ảnh minh họa các loại nhiễu (dùng cho báo cáo)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = ["original", *CORRUPTIONS]
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    for ax, name in zip(axes.flat, names):
        ax.imshow(img if name == "original" else corrupt(img, name, severity))
        ax.set_title(name if name == "original" else f"{name} (s={severity})")
        ax.axis("off")
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def main(argv: list[str] | None = None) -> pd.DataFrame:
    ap = argparse.ArgumentParser(description="[C] Robustness benchmark")
    ap.add_argument("--checkpoint", nargs="+", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--corruptions", nargs="*", default=None, choices=list(CORRUPTIONS))
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out-dir", default="reports/figures")
    args = ap.parse_args(argv)

    df = pd.concat(
        [
            run_benchmark(
                c, args.split, args.corruptions, device=args.device, max_samples=args.max_samples
            )
            for c in args.checkpoint
        ]
    )
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "robustness_raw.csv", index=False)
    summ = summarize(df)
    summ.to_csv(out / "robustness_summary.csv", index=False)
    plot_benchmark(df, out / "robustness_benchmark.png")
    print(summ.to_string(index=False))
    return df


if __name__ == "__main__":
    main()
