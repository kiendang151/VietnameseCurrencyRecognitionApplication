"""[C+A] E3 — Phát hiện gian lận "tái chụp" (ảnh chụp lại từ màn hình / bản in).

⚠️ Định nghĩa "giả" ở đây là ảnh tái chụp từ màn hình hoặc bản in giấy thường (có ghi
"MẪU", khác kích thước, hủy sau khi chụp). KHÔNG dùng tiền giả thật. Camera RGB không kiểm tra
được mực UV, hình bóng chìm..., nên đây là phát hiện gian lận qua ảnh, không thay thế máy soi tiền.

Hai cách tiếp cận (so sánh trong báo cáo):
  1. **Đặc trưng thủ công + Logistic Regression** (nhẹ, giải thích được):
     - Moiré: năng lượng đỉnh tần số trung–cao trong phổ FFT (lưới điểm ảnh màn hình).
     - Texture: thống kê LBP (bản in/màn hình mất texture polymer).
     - Màu: độ bão hòa, phân bố kênh (màn hình lệch màu xanh, bản in nhạt).
     - Phản xạ: tỉ lệ điểm cháy sáng (glare màn hình).
     - Độ sắc nét: phương sai Laplacian.
  2. **CNN nhị phân** (real vs recapture) train bằng khối huấn luyện của B
     (`src/extension/subset_training.py`).

CSV dữ liệu: data/extension/recapture/{train,val,test}.csv với cột filepath,label
(label ∈ {"real", "recapture"}).

Sử dụng:
    python -m src.extension.recapture_detector train-features --data-dir data/extension/recapture
    python -m src.extension.recapture_detector train-cnn --config configs/recapture_mobilenet.yaml
    python -m src.extension.recapture_detector predict --image x.jpg
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

RECAPTURE_CLASSES = ["real", "recapture"]
FEATURE_NAMES = [
    "fft_mid_ratio",
    "fft_high_ratio",
    "fft_peakiness",
    *[f"lbp_{i}" for i in range(10)],
    "sat_mean",
    "sat_std",
    "b_minus_r",
    "highlight_ratio",
    "lap_var",
    "edge_density",
]


def _load(image) -> np.ndarray:
    if isinstance(image, (str, Path)):
        return np.array(Image.open(image).convert("RGB"))
    if isinstance(image, Image.Image):
        return np.array(image.convert("RGB"))
    return np.asarray(image, dtype=np.uint8)


def _lbp_hist(gray: np.ndarray) -> np.ndarray:
    """LBP 8 lân cận, uniform (gộp thành 10 bin: 0..8 bước chuyển đều + non-uniform)."""
    g = gray.astype(np.int16)
    c = g[1:-1, 1:-1]
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    bits = [
        (g[1 + dy : g.shape[0] - 1 + dy, 1 + dx : g.shape[1] - 1 + dx] >= c).astype(np.uint8)
        for dy, dx in offsets
    ]
    bits = np.stack(bits, 0)
    transitions = np.sum(bits != np.roll(bits, 1, axis=0), axis=0)
    ones = bits.sum(0)
    code = np.where(transitions <= 2, ones, 9)
    hist = np.bincount(code.ravel(), minlength=10).astype(np.float32)
    return hist / hist.sum()


def extract_features(image, size: int = 512) -> np.ndarray:
    img = _load(image)
    h, w = img.shape[:2]
    s = size / max(h, w)
    img = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    # --- FFT (moiré) ---
    f = np.fft.fftshift(np.abs(np.fft.fft2(gray.astype(np.float32) - gray.mean())))
    f = np.log1p(f)
    hh, ww = f.shape
    yy, xx = np.ogrid[:hh, :ww]
    r = np.sqrt((yy - hh / 2) ** 2 + (xx - ww / 2) ** 2) / (min(hh, ww) / 2)
    total = f.sum() + 1e-8
    mid = f[(r > 0.25) & (r <= 0.6)].sum() / total
    high = f[r > 0.6].sum() / total
    ring = f[(r > 0.25) & (r <= 1.0)]
    peakiness = float(ring.max() / (ring.mean() + 1e-8)) if ring.size else 0.0

    # --- texture ---
    lbp = _lbp_hist(gray)

    # --- color / glare / sharpness ---
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    sat = hsv[..., 1].astype(np.float32) / 255
    b_minus_r = float((img[..., 2].astype(np.float32) - img[..., 0]).mean() / 255)
    highlight = float((hsv[..., 2] > 245).mean())
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    edges = float((cv2.Canny(gray, 100, 200) > 0).mean())

    return np.array(
        [
            mid,
            high,
            peakiness,
            *lbp,
            sat.mean(),
            sat.std(),
            b_minus_r,
            highlight,
            np.log1p(lap_var),
            edges,
        ],
        dtype=np.float32,
    )


class FeatureRecaptureDetector:
    """StandardScaler + LogisticRegression trên đặc trưng thủ công."""

    def __init__(self, C: float = 1.0):
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        self.clf = make_pipeline(
            StandardScaler(), LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
        )

    def fit(self, images, labels):
        X = np.stack([extract_features(i) for i in images])
        y = np.array([RECAPTURE_CLASSES.index(str(lbl)) for lbl in labels])
        self.clf.fit(X, y)
        return self

    def predict_proba(self, image) -> float:
        """Xác suất ảnh là tái chụp."""
        return float(self.clf.predict_proba(extract_features(image)[None])[0, 1])

    def feature_importance(self) -> dict[str, float]:
        coef = self.clf[-1].coef_[0]
        return dict(sorted(zip(FEATURE_NAMES, map(float, coef)), key=lambda kv: -abs(kv[1])))

    def save(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.clf, f)

    @classmethod
    def load(cls, path: str | Path) -> FeatureRecaptureDetector:
        obj = cls.__new__(cls)
        with open(path, "rb") as f:
            obj.clf = pickle.load(f)  # noqa: S301 - file nội bộ của nhóm
        return obj


class CNNRecaptureDetector:
    def __init__(self, ckpt: str | Path, device: str = "cpu"):
        from src.inference.predictor import Predictor

        self.pred = Predictor(ckpt, device=device, reject_threshold=0.0)

    def predict_proba(self, image) -> float:
        from src.extension.hard_pair_expert import _full_probs

        return _full_probs(self.pred, _load(image)).get("recapture", 0.0)


def binary_metrics(y_true: np.ndarray, scores: np.ndarray, thr: float = 0.5) -> dict:
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

    pred = (scores >= thr).astype(int)
    real, rec = y_true == 0, y_true == 1
    out = {
        "accuracy": float(accuracy_score(y_true, pred)),
        "f1_recapture": float(f1_score(y_true, pred, zero_division=0)),
        # APCER: tỉ lệ ảnh tái chụp bị chấp nhận là thật; BPCER: ảnh thật bị từ chối
        "APCER": float((pred[rec] == 0).mean()) if rec.any() else float("nan"),
        "BPCER": float((pred[real] == 1).mean()) if real.any() else float("nan"),
    }
    if len(np.unique(y_true)) == 2:
        out["auroc"] = float(roc_auc_score(y_true, scores))
    return out


def train_features(
    data_dir: str | Path = "data/extension/recapture",
    out_path: str | Path = "models/recapture_features.pkl",
) -> dict:
    data_dir = Path(data_dir)
    tr = pd.read_csv(data_dir / "train.csv")
    det = FeatureRecaptureDetector().fit(tr["filepath"], tr["label"])
    det.save(out_path)
    res = {"model": str(out_path), "feature_importance": det.feature_importance()}
    for part in ("val", "test"):
        p = data_dir / f"{part}.csv"
        if p.exists():
            df = pd.read_csv(p)
            y = np.array([RECAPTURE_CLASSES.index(str(lbl)) for lbl in df["label"]])
            s = np.array([det.predict_proba(fp) for fp in df["filepath"]])
            res[part] = binary_metrics(y, s)
    return res


def train_cnn(
    cfg: dict,
    data_dir: str | Path = "data/extension/recapture",
    out_path: str | Path = "models/recapture_cnn.pt",
) -> Path:
    from src.extension.subset_training import train_subset_model

    data_dir = Path(data_dir)
    return train_subset_model(
        cfg,
        RECAPTURE_CLASSES,
        pd.read_csv(data_dir / "train.csv"),
        pd.read_csv(data_dir / "val.csv"),
        out_path,
    )


def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(description="[C] E3 recapture detector")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("train-features")
    f.add_argument("--data-dir", default="data/extension/recapture")
    f.add_argument("--out", default="models/recapture_features.pkl")
    c = sub.add_parser("train-cnn")
    c.add_argument("--config", required=True)
    c.add_argument("--data-dir", default="data/extension/recapture")
    c.add_argument("--out", default="models/recapture_cnn.pt")
    p = sub.add_parser("predict")
    p.add_argument("--image", required=True)
    p.add_argument("--model", default="models/recapture_features.pkl")
    a = ap.parse_args(argv)

    if a.cmd == "train-features":
        out = train_features(a.data_dir, a.out)
    elif a.cmd == "train-cnn":
        from src.utils.config import load_config

        out = str(train_cnn(load_config(a.config), a.data_dir, a.out))
    else:
        det = (
            CNNRecaptureDetector(a.model)
            if a.model.endswith(".pt")
            else FeatureRecaptureDetector.load(a.model)
        )
        out = {"recapture_prob": det.predict_proba(a.image)}
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    main()
