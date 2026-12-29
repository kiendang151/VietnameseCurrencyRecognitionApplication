"""[C] Đánh giá mô hình dùng chung + bảng so sánh mô hình.

Interface chốt tuần 1:
    evaluate(checkpoint_path, split_csv) -> dict   # metrics + lưu figures

Ví dụ:
    # Đánh giá 1 checkpoint trên test set gốc
    python -m src.evaluation.evaluate --checkpoint models/best_model.pt --split data/splits/test.csv

    # Bảng so sánh nhiều model (baseline + transfer learning) trên test gốc và bộ test thực tế
    python -m src.evaluation.evaluate --compare models/*.pt \
        --split data/splits/test.csv --split data/real_world_test/labels.csv
"""

from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    top_k_accuracy_score,
)

from src.evaluation.common import SplitDataset, collect_logits, load_model, make_loader, softmax_np

DEFAULT_FIG_DIR = Path("reports/figures")


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def compute_metrics(y_true: np.ndarray, probs: np.ndarray, classes: list[str], k: int = 3) -> dict:
    """Tính toàn bộ metrics từ nhãn thật và xác suất (chỉ dùng mẫu có nhãn >= 0)."""
    mask = y_true >= 0
    y_true, probs = y_true[mask], probs[mask]
    labels = list(range(len(classes)))
    y_pred = probs.argmax(axis=1)

    p, r, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    per_class = {
        c: {
            "precision": float(p[i]),
            "recall": float(r[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i, c in enumerate(classes)
    }
    k = min(k, len(classes))
    return {
        "n_samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(np.mean(p)),
        "macro_recall": float(np.mean(r)),
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
        ),
        f"top{k}_accuracy": (
            float(top_k_accuracy_score(y_true, probs, k=k, labels=labels)) if len(y_true) else 0.0
        ),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def count_parameters(model: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


@torch.no_grad()
def measure_latency(
    model: torch.nn.Module,
    img_size: int,
    device: str = "cpu",
    batch_size: int = 1,
    n_warmup: int = 3,
    n_runs: int = 20,
) -> float:
    """Thời gian suy luận trung bình (ms / ảnh) với input ngẫu nhiên."""
    dev = torch.device(device)
    model = model.to(dev).eval()
    x = torch.randn(batch_size, 3, img_size, img_size, device=dev)
    for _ in range(n_warmup):
        model(x)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_runs):
        model(x)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / (n_runs * batch_size) * 1000.0


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def plot_confusion_matrix(
    cm: np.ndarray | list, classes: list[str], out_path: str | Path, title: str = ""
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    cm = np.asarray(cm, dtype=float)
    cm_norm = cm / np.clip(cm.sum(axis=1, keepdims=True), 1, None)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
    sns.heatmap(
        cm.astype(int),
        annot=True,
        fmt="d",
        cmap="Blues",
        ax=axes[0],
        xticklabels=classes,
        yticklabels=classes,
    )
    axes[0].set_title("Số lượng")
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        vmin=0,
        vmax=1,
        ax=axes[1],
        xticklabels=classes,
        yticklabels=classes,
    )
    axes[1].set_title("Chuẩn hóa theo hàng (recall)")
    for ax in axes:
        ax.set_xlabel("Dự đoán")
        ax.set_ylabel("Thực tế")
    fig.suptitle(title)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def top_confusions(cm: np.ndarray | list, classes: list[str], n: int = 10) -> list[dict]:
    """Các cặp (thật -> dự đoán) bị nhầm nhiều nhất — đầu vào cho phân tích lỗi."""
    cm = np.asarray(cm)
    pairs = []
    for i in range(len(classes)):
        for j in range(len(classes)):
            if i != j and cm[i, j] > 0:
                pairs.append({"true": classes[i], "pred": classes[j], "count": int(cm[i, j])})
    return sorted(pairs, key=lambda d: -d["count"])[:n]


# ---------------------------------------------------------------------------
# API chính
# ---------------------------------------------------------------------------
def evaluate(
    checkpoint_path: str | Path,
    split_csv: str | Path,
    device: str = "cpu",
    batch_size: int = 32,
    fig_dir: str | Path = DEFAULT_FIG_DIR,
    temperature: float = 1.0,
    save_predictions: bool = True,
    measure_speed: bool = True,
) -> dict:
    """Đánh giá 1 checkpoint trên 1 file split. Trả về dict metrics và lưu:
    - `<fig_dir>/cm_<model>_<split>.png`
    - `<fig_dir>/metrics_<model>_<split>.json`
    - `<fig_dir>/preds_<model>_<split>.csv` (dùng cho phân tích lỗi / Grad-CAM)
    """
    checkpoint_path, split_csv = Path(checkpoint_path), Path(split_csv)
    model, classes, img_size = load_model(checkpoint_path, device=device)
    ds = SplitDataset(split_csv, img_size=img_size, classes=classes)
    logits, labels = collect_logits(model, make_loader(ds, batch_size), device)
    probs = softmax_np(logits, temperature)

    metrics = compute_metrics(labels, probs, classes)
    metrics.update(
        {
            "checkpoint": str(checkpoint_path),
            "model_name": checkpoint_path.stem,
            "split": str(split_csv),
            "img_size": img_size,
            "n_params": count_parameters(model),
            "temperature": float(temperature),
        }
    )
    if measure_speed:
        metrics["latency_ms_per_img"] = measure_latency(model, img_size, device=device)
    metrics["top_confusions"] = top_confusions(metrics["confusion_matrix"], classes)

    tag = f"{checkpoint_path.stem}_{split_csv.stem}"
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    cm_path = plot_confusion_matrix(
        metrics["confusion_matrix"],
        classes,
        fig_dir / f"cm_{tag}.png",
        title=f"{checkpoint_path.stem} — {split_csv.name} "
        f"(acc={metrics['accuracy']:.3f}, macro-F1={metrics['macro_f1']:.3f})",
    )
    metrics["figures"] = {"confusion_matrix": str(cm_path)}

    if save_predictions:
        df = ds.df.copy()
        df["pred"] = [classes[i] for i in probs.argmax(axis=1)]
        df["confidence"] = probs.max(axis=1)
        df["correct"] = df["pred"].astype(str) == df["label"].astype(str)
        pred_path = fig_dir / f"preds_{tag}.csv"
        df.to_csv(pred_path, index=False)
        metrics["figures"]["predictions_csv"] = str(pred_path)

    with open(fig_dir / f"metrics_{tag}.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    return metrics


def compare_models(
    checkpoints: list[str | Path],
    split_csvs: list[str | Path],
    device: str = "cpu",
    fig_dir: str | Path = DEFAULT_FIG_DIR,
    out_csv: str | Path | None = None,
) -> pd.DataFrame:
    """Bảng so sánh mô hình. Nếu có >= 2 split, cột `domain_gap_f1` = macro-F1(split đầu)
    - macro-F1(split sau) (đo domain shift test gốc -> bộ test thực tế)."""
    rows = []
    for ckpt in checkpoints:
        row: dict = {"model": Path(ckpt).stem}
        for i, split in enumerate(split_csvs):
            m = evaluate(ckpt, split, device=device, fig_dir=fig_dir, measure_speed=(i == 0))
            s = Path(split).stem
            row[f"acc_{s}"] = m["accuracy"]
            row[f"macro_f1_{s}"] = m["macro_f1"]
            row[f"top3_{s}"] = m.get("top3_accuracy", np.nan)
            if i == 0:
                row["params_M"] = m["n_params"] / 1e6
                row["latency_ms"] = m["latency_ms_per_img"]
                row["img_size"] = m["img_size"]
        if len(split_csvs) >= 2:
            s0, s1 = Path(split_csvs[0]).stem, Path(split_csvs[1]).stem
            row["domain_gap_f1"] = row[f"macro_f1_{s0}"] - row[f"macro_f1_{s1}"]
        rows.append(row)
    df = pd.DataFrame(rows).sort_values(f"macro_f1_{Path(split_csvs[0]).stem}", ascending=False)
    out_csv = Path(out_csv or Path(fig_dir) / "model_comparison.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    out_csv.with_suffix(".md").write_text(
        (
            df.to_markdown(index=False, floatfmt=".4f")
            if _has_tabulate()
            else df.to_string(index=False)
        ),
        encoding="utf-8",
    )
    return df


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401

        return True
    except ImportError:
        return False


def main(argv: list[str] | None = None) -> dict | pd.DataFrame:
    ap = argparse.ArgumentParser(description="[C] Đánh giá mô hình nhận dạng tiền")
    ap.add_argument("--checkpoint", help="1 checkpoint .pt")
    ap.add_argument("--compare", nargs="+", help="Nhiều checkpoint (hỗ trợ glob) để so sánh")
    ap.add_argument("--split", action="append", required=True, help="CSV split (lặp lại được)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--fig-dir", default=str(DEFAULT_FIG_DIR))
    ap.add_argument("--temperature", type=float, default=1.0)
    args = ap.parse_args(argv)

    if args.compare:
        ckpts = sorted({p for pat in args.compare for p in glob.glob(pat)})
        df = compare_models(ckpts, args.split, device=args.device, fig_dir=args.fig_dir)
        print(df.to_string(index=False))
        return df
    if not args.checkpoint:
        ap.error("Cần --checkpoint hoặc --compare")
    result = {}
    for split in args.split:
        m = evaluate(
            args.checkpoint,
            split,
            device=args.device,
            fig_dir=args.fig_dir,
            temperature=args.temperature,
        )
        print(
            f"[{Path(split).name}] acc={m['accuracy']:.4f} macro-F1={m['macro_f1']:.4f} "
            f"top3={m.get('top3_accuracy', 0):.4f} latency={m['latency_ms_per_img']:.1f}ms "
            f"params={m['n_params'] / 1e6:.2f}M"
        )
        result[split] = m
    return result


if __name__ == "__main__":
    main()
