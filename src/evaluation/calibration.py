"""[C] E1 — Calibration, ngưỡng từ chối và phát hiện ảnh "không phải tiền".

Quy trình:
    1. Thu logits trên tập val -> fit temperature T (tối thiểu NLL).
    2. Đo ECE / MCE / NLL / Brier trước và sau scaling; vẽ reliability diagram.
    3. Chọn ngưỡng từ chối: dùng tập val (tiền thật) + tập "không phải tiền"
       (data/extension/not_currency.csv, cột filepath, label để trống hoặc "other").
       Báo cáo risk–coverage, AUROC phát hiện OOD cho các điểm số: max-softmax (MSP)
       và energy. Ngưỡng được chọn sao cho giữ >= `min_coverage` ảnh tiền thật đúng
       trong khi từ chối nhiều ảnh không phải tiền nhất.
    4. Lưu `models/calibration.json` = {"temperature", "reject_threshold", "score"} để
       `Predictor` dùng.

Ví dụ:
    python -m src.evaluation.calibration --checkpoint models/best_model.pt \
        --val data/splits/val.csv --test data/splits/test.csv \
        --ood data/extension/not_currency.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from src.evaluation.common import SplitDataset, collect_logits, load_model, make_loader, softmax_np


# ---------------------------------------------------------------------------
# Temperature scaling
# ---------------------------------------------------------------------------
def fit_temperature(logits: np.ndarray, labels: np.ndarray, max_iter: int = 200) -> float:
    """Tìm T > 0 tối thiểu NLL trên tập val (LBFGS trên log T)."""
    mask = labels >= 0
    x = torch.as_tensor(logits[mask], dtype=torch.float32)
    y = torch.as_tensor(labels[mask], dtype=torch.long)
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=max_iter, line_search_fn="strong_wolfe")
    nll = torch.nn.CrossEntropyLoss()

    def closure():
        opt.zero_grad()
        loss = nll(x / log_t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp().clamp(0.05, 20.0).item())


# ---------------------------------------------------------------------------
# Calibration metrics
# ---------------------------------------------------------------------------
def calibration_bins(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> dict:
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == labels).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    accs, confs, counts = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        counts.append(int(m.sum()))
        accs.append(float(correct[m].mean()) if m.any() else 0.0)
        confs.append(float(conf[m].mean()) if m.any() else 0.0)
    return {
        "edges": edges,
        "acc": np.array(accs),
        "conf": np.array(confs),
        "count": np.array(counts),
    }


def ece_score(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    b = calibration_bins(probs, labels, n_bins)
    n = max(b["count"].sum(), 1)
    return float(np.sum(b["count"] / n * np.abs(b["acc"] - b["conf"])))


def mce_score(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    b = calibration_bins(probs, labels, n_bins)
    gaps = np.abs(b["acc"] - b["conf"])[b["count"] > 0]
    return float(gaps.max()) if len(gaps) else 0.0


def nll_score(probs: np.ndarray, labels: np.ndarray) -> float:
    return float(-np.mean(np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1))))


def brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    onehot = np.eye(probs.shape[1])[labels]
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def calibration_report(logits: np.ndarray, labels: np.ndarray, temperature: float) -> dict:
    mask = labels >= 0
    logits, labels = logits[mask], labels[mask]
    out = {}
    for tag, t in (("before", 1.0), ("after", temperature)):
        p = softmax_np(logits, t)
        out[tag] = {
            "ece": ece_score(p, labels),
            "mce": mce_score(p, labels),
            "nll": nll_score(p, labels),
            "brier": brier_score(p, labels),
            "accuracy": float((p.argmax(1) == labels).mean()),
        }
    out["temperature"] = temperature
    return out


def plot_reliability(
    logits: np.ndarray,
    labels: np.ndarray,
    temperature: float,
    out_path: str | Path,
    n_bins: int = 15,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mask = labels >= 0
    logits, labels = logits[mask], labels[mask]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, (title, t) in zip(
        axes, (("Trước scaling", 1.0), (f"Sau scaling (T={temperature:.2f})", temperature))
    ):
        p = softmax_np(logits, t)
        b = calibration_bins(p, labels, n_bins)
        centers = (b["edges"][:-1] + b["edges"][1:]) / 2
        width = 1.0 / n_bins
        ax.bar(centers, b["acc"], width=width, edgecolor="k", alpha=0.8, label="Accuracy")
        ax.bar(
            centers,
            b["conf"] - b["acc"],
            bottom=b["acc"],
            width=width,
            color="red",
            alpha=0.3,
            edgecolor="r",
            label="Gap",
        )
        ax.plot([0, 1], [0, 1], "k--", label="Hoàn hảo")
        ax.set_title(f"{title}\nECE={ece_score(p, labels, n_bins):.4f}")
        ax.set_xlabel("Độ tin cậy")
        ax.set_ylabel("Accuracy")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend(loc="upper left")
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Rejection / OOD
# ---------------------------------------------------------------------------
def msp_score(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Max softmax probability — càng cao càng 'giống tiền'."""
    return softmax_np(logits, temperature).max(axis=1)


def energy_score(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Âm năng lượng: T * logsumexp(logits / T) — càng cao càng in-distribution."""
    z = logits / temperature
    m = z.max(axis=1, keepdims=True)
    return temperature * (m.squeeze(1) + np.log(np.exp(z - m).sum(axis=1)))


SCORES = {"msp": msp_score, "energy": energy_score}


def ood_auroc(id_scores: np.ndarray, ood_scores: np.ndarray) -> float:
    y = np.r_[np.ones(len(id_scores)), np.zeros(len(ood_scores))]
    return float(roc_auc_score(y, np.r_[id_scores, ood_scores]))


def fpr_at_tpr(id_scores: np.ndarray, ood_scores: np.ndarray, tpr: float = 0.95) -> float:
    thr = np.quantile(id_scores, 1 - tpr)
    return float((ood_scores >= thr).mean())


def risk_coverage(logits: np.ndarray, labels: np.ndarray, temperature: float = 1.0):
    """Trả về (thresholds, coverage, selective_accuracy) khi chỉ chấp nhận conf >= thr."""
    p = softmax_np(logits, temperature)
    conf, correct = p.max(1), p.argmax(1) == labels
    thrs = np.linspace(0, 1, 101)
    cov = np.array([(conf >= t).mean() for t in thrs])
    acc = np.array([correct[conf >= t].mean() if (conf >= t).any() else 1.0 for t in thrs])
    return thrs, cov, acc


def choose_threshold(
    id_logits: np.ndarray,
    id_labels: np.ndarray,
    ood_logits: np.ndarray | None = None,
    temperature: float = 1.0,
    min_coverage: float = 0.95,
) -> dict:
    """Ngưỡng MSP lớn nhất vẫn giữ >= min_coverage số ảnh tiền thật được dự đoán đúng.
    Nếu có tập OOD: báo cáo tỉ lệ từ chối OOD tại ngưỡng đó."""
    p = softmax_np(id_logits, temperature)
    conf = p.max(1)
    correct = p.argmax(1) == id_labels
    conf_correct = conf[correct] if correct.any() else conf
    thr = float(np.quantile(conf_correct, 1 - min_coverage))
    accepted = conf >= thr
    res = {
        "reject_threshold": thr,
        "id_coverage": float(accepted.mean()),
        "id_selective_accuracy": float(correct[accepted].mean()) if accepted.any() else 0.0,
        "id_accuracy_all": float(correct.mean()),
    }
    if ood_logits is not None and len(ood_logits):
        ood_conf = msp_score(ood_logits, temperature)
        res["ood_rejection_rate"] = float((ood_conf < thr).mean())
    return res


def plot_ood(
    id_logits: np.ndarray,
    ood_logits: np.ndarray,
    temperature: float,
    threshold: float,
    out_path: str | Path,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, (name, fn) in zip(axes, SCORES.items()):
        a, b = fn(id_logits, temperature), fn(ood_logits, temperature)
        bins = np.linspace(min(a.min(), b.min()), max(a.max(), b.max()), 40)
        ax.hist(a, bins=bins, alpha=0.6, density=True, label="Tiền (val)")
        ax.hist(b, bins=bins, alpha=0.6, density=True, label="Không phải tiền")
        if name == "msp":
            ax.axvline(threshold, color="k", ls="--", label=f"Ngưỡng={threshold:.2f}")
        ax.set_title(
            f"{name.upper()} — AUROC={ood_auroc(a, b):.3f}, " f"FPR@95={fpr_at_tpr(a, b):.3f}"
        )
        ax.legend()
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_risk_coverage(logits, labels, temperature, out_path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    thrs, cov, acc = risk_coverage(logits, labels, temperature)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(cov, acc, marker=".")
    ax.set_xlabel("Coverage (tỉ lệ ảnh được chấp nhận)")
    ax.set_ylabel("Selective accuracy")
    ax.set_title("Risk–coverage")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out_path = Path(out_path)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
def run_calibration(
    checkpoint_path: str | Path,
    val_csv: str | Path,
    test_csv: str | Path | None = None,
    ood_csv: str | Path | None = None,
    device: str = "cpu",
    min_coverage: float = 0.95,
    fig_dir: str | Path = "reports/figures",
    out_json: str | Path = "models/calibration.json",
) -> dict:
    model, classes, img_size = load_model(checkpoint_path, device=device)

    def logits_of(csv):
        ds = SplitDataset(csv, img_size, classes)
        return collect_logits(model, make_loader(ds), device)

    val_logits, val_labels = logits_of(val_csv)
    T = fit_temperature(val_logits, val_labels)
    fig_dir = Path(fig_dir)
    result = {
        "checkpoint": str(checkpoint_path),
        "temperature": T,
        "val": calibration_report(val_logits, val_labels, T),
    }
    plot_reliability(val_logits, val_labels, T, fig_dir / "reliability_val.png")

    eval_logits, eval_labels = val_logits, val_labels
    if test_csv:
        eval_logits, eval_labels = logits_of(test_csv)
        result["test"] = calibration_report(eval_logits, eval_labels, T)
        plot_reliability(eval_logits, eval_labels, T, fig_dir / "reliability_test.png")

    ood_logits = None
    if ood_csv:
        ood_logits, _ = logits_of(ood_csv)

    m = val_labels >= 0
    thr = choose_threshold(val_logits[m], val_labels[m], ood_logits, T, min_coverage)
    result["threshold"] = thr
    plot_risk_coverage(
        eval_logits[eval_labels >= 0],
        eval_labels[eval_labels >= 0],
        T,
        fig_dir / "risk_coverage.png",
    )
    if ood_logits is not None:
        id_l = eval_logits[eval_labels >= 0]
        result["ood"] = {
            name: {
                "auroc": ood_auroc(fn(id_l, T), fn(ood_logits, T)),
                "fpr_at_95tpr": fpr_at_tpr(fn(id_l, T), fn(ood_logits, T)),
            }
            for name, fn in SCORES.items()
        }
        plot_ood(id_l, ood_logits, T, thr["reject_threshold"], fig_dir / "ood_scores.png")

    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {"temperature": T, "reject_threshold": thr["reject_threshold"], "score": "msp"},
            f,
            indent=2,
        )
    with open(fig_dir / "calibration_report.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    return result


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description="[C] E1 calibration + ngưỡng từ chối")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--test")
    ap.add_argument("--ood", help="CSV ảnh không phải tiền")
    ap.add_argument("--min-coverage", type=float, default=0.95)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--fig-dir", default="reports/figures")
    ap.add_argument("--out-json", default="models/calibration.json")
    a = ap.parse_args(argv)
    res = run_calibration(
        a.checkpoint, a.val, a.test, a.ood, a.device, a.min_coverage, a.fig_dir, a.out_json
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return res


if __name__ == "__main__":
    main()
