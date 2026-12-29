"""[C+B] E2 — Model chuyên gia cho các cặp mệnh giá dễ nhầm.

Nhóm khó (màu gần giống):
    green : 20000 ↔ 500000
    brown : 10000 ↔ 200000
    small : 1000 ↔ 2000 ↔ 5000

Ý tưởng: model chính đôi khi nhầm giữa các mệnh giá cùng tông màu. Ta huấn luyện mỗi nhóm
một model nhỏ ở **độ phân giải cao (384)**, crop tập trung vào vùng có số mệnh giá/chân dung
(augment ToGray để buộc học hình dạng thay vì màu). Lúc suy luận, nếu top-2 của model chính
rơi vào cùng một nhóm khó và độ chênh top1–top2 < `margin`, ta gọi expert và trộn xác suất.

Sử dụng:
    # 1) Tạo split con cho từng nhóm (data/extension/hard_pairs/<group>_{train,val,test}.csv)
    python -m src.extension.hard_pair_expert prepare --splits-dir data/splits

    # 2) Train expert (dùng khối huấn luyện của B)
    python -m src.extension.hard_pair_expert train --group green --config configs/expert_green.yaml

    # 3) Đánh giá: model chính vs model chính + expert trên test gốc
    python -m src.extension.hard_pair_expert evaluate --main models/best_model.pt \
        --split data/splits/test.csv --experts-dir models/experts
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HARD_GROUPS: dict[str, list[str]] = {
    "green": ["20000", "500000"],
    "brown": ["10000", "200000"],
    "small": ["1000", "2000", "5000"],
}


def group_of(label_a: str, label_b: str) -> str | None:
    for g, members in HARD_GROUPS.items():
        if label_a in members and label_b in members:
            return g
    return None


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def prepare_splits(
    splits_dir: str | Path = "data/splits", out_dir: str | Path = "data/extension/hard_pairs"
) -> dict:
    """Lọc split gốc của A theo từng nhóm khó."""
    splits_dir, out_dir = Path(splits_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {}
    for part in ("train", "val", "test"):
        df = pd.read_csv(splits_dir / f"{part}.csv")
        df["label"] = df["label"].astype(str)
        for g, members in HARD_GROUPS.items():
            sub = df[df["label"].isin(members)]
            sub.to_csv(out_dir / f"{g}_{part}.csv", index=False)
            stats.setdefault(g, {})[part] = sub["label"].value_counts().to_dict()
    return stats


def expert_transforms(img_size: int = 384):
    """Augment cho expert: crop lớn, ToGray xác suất cao để học hình dạng số/chân dung."""
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    from src.data.constants import IMAGENET_MEAN, IMAGENET_STD

    train = A.Compose(
        [
            A.RandomResizedCrop(size=(img_size, img_size), scale=(0.6, 1.0)),
            A.Rotate(limit=15, p=0.5),
            A.RandomRotate90(p=0.3),
            A.ToGray(p=0.5),
            A.RandomBrightnessContrast(p=0.5),
            A.OneOf([A.MotionBlur(), A.GaussianBlur()], p=0.2),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )
    val = A.Compose(
        [
            A.Resize(img_size, img_size),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )
    return train, val


def train_expert(
    group: str,
    cfg: dict,
    data_dir: str | Path = "data/extension/hard_pairs",
    out_dir: str | Path = "models/experts",
) -> Path:
    from src.extension.subset_training import train_subset_model

    data_dir = Path(data_dir)
    classes = HARD_GROUPS[group]
    tr = pd.read_csv(data_dir / f"{group}_train.csv")
    va = pd.read_csv(data_dir / f"{group}_val.csv")
    t_tf, v_tf = expert_transforms(cfg["data"]["img_size"])
    return train_subset_model(
        cfg, classes, tr, va, Path(out_dir) / f"expert_{group}.pt", t_tf, v_tf
    )


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------
class HardPairExpert:
    """Tinh chỉnh kết quả model chính bằng expert khi top-2 rơi vào nhóm khó."""

    def __init__(
        self,
        experts_dir: str | Path = "models/experts",
        device: str = "cpu",
        margin: float = 0.5,
        weight: float = 0.7,
    ):
        from src.inference.predictor import Predictor

        self.margin = margin
        self.weight = weight
        self.experts: dict[str, Predictor] = {}
        for g in HARD_GROUPS:
            p = Path(experts_dir) / f"expert_{g}.pt"
            if p.exists():
                self.experts[g] = Predictor(p, device=device, reject_threshold=0.0)

    def __bool__(self) -> bool:
        return bool(self.experts)

    def should_route(self, top: list[tuple[str, float]]) -> str | None:
        if len(top) < 2:
            return None
        (l1, p1), (l2, p2) = top[0], top[1]
        g = group_of(l1, l2)
        if g is None or g not in self.experts:
            return None
        return g if (p1 - p2) < self.margin else None

    def refine(self, image, probs: dict[str, float]) -> tuple[dict[str, float], str | None]:
        """probs: {label: prob} của model chính. Trả về (probs mới, nhóm đã dùng)."""
        top = sorted(probs.items(), key=lambda kv: -kv[1])
        g = self.should_route(top)
        if g is None:
            return probs, None
        members = HARD_GROUPS[g]
        exp_probs = _full_probs(self.experts[g], image)
        mass = sum(probs[c] for c in members)  # giữ tổng xác suất của nhóm
        new = dict(probs)
        main_in_group = np.array([probs[c] for c in members]) / max(mass, 1e-8)
        mixed = (1 - self.weight) * main_in_group + self.weight * np.array(
            [exp_probs.get(c, 0.0) for c in members]
        )
        for c, v in zip(members, mixed):
            new[c] = float(v * mass)
        return new, g


@torch.no_grad()
def _full_probs(pred, image) -> dict[str, float]:
    pil = pred._to_pil_rgb(image)
    logits = pred.model(pred._preprocess(pil))
    p = torch.softmax(logits, 1)[0].cpu().numpy()
    return {c: float(v) for c, v in zip(pred.classes, p)}


def evaluate_with_experts(
    main_ckpt: str | Path,
    split_csv: str | Path,
    experts_dir: str | Path = "models/experts",
    device: str = "cpu",
    margin: float = 0.5,
    weight: float = 0.7,
    out_json: str | Path = "reports/figures/e2_results.json",
) -> dict:
    from src.evaluation.evaluate import compute_metrics
    from src.inference.predictor import Predictor

    main = Predictor(main_ckpt, device=device)
    expert = HardPairExpert(experts_dir, device, margin, weight)
    df = pd.read_csv(split_csv)
    classes = main.classes
    base_p, new_p, routed = [], [], 0
    for fp in df["filepath"]:
        probs = _full_probs(main, fp)
        refined, g = expert.refine(fp, probs) if expert else (probs, None)
        routed += g is not None
        base_p.append([probs[c] for c in classes])
        new_p.append([refined[c] for c in classes])
    y = np.array([classes.index(str(lbl)) if str(lbl) in classes else -1 for lbl in df["label"]])
    base = compute_metrics(y, np.array(base_p), classes)
    new = compute_metrics(y, np.array(new_p), classes)

    def pair_err(m, a, b):
        cm, ia, ib = np.array(m["confusion_matrix"]), classes.index(a), classes.index(b)
        return int(cm[ia, ib] + cm[ib, ia])

    pairs = [
        ("20000", "500000"),
        ("10000", "200000"),
        ("1000", "2000"),
        ("2000", "5000"),
        ("1000", "5000"),
    ]
    res = {
        "routed_fraction": routed / max(len(df), 1),
        "experts_loaded": list(expert.experts),
        "main": {"accuracy": base["accuracy"], "macro_f1": base["macro_f1"]},
        "main+expert": {"accuracy": new["accuracy"], "macro_f1": new["macro_f1"]},
        "pair_confusions": {
            f"{a}<->{b}": {"main": pair_err(base, a, b), "main+expert": pair_err(new, a, b)}
            for a, b in pairs
        },
    }
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    return res


def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(description="[C] E2 hard-pair expert")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--splits-dir", default="data/splits")
    p.add_argument("--out-dir", default="data/extension/hard_pairs")
    t = sub.add_parser("train")
    t.add_argument("--group", choices=list(HARD_GROUPS), required=True)
    t.add_argument("--config", required=True)
    t.add_argument("--data-dir", default="data/extension/hard_pairs")
    t.add_argument("--out-dir", default="models/experts")
    e = sub.add_parser("evaluate")
    e.add_argument("--main", required=True)
    e.add_argument("--split", required=True)
    e.add_argument("--experts-dir", default="models/experts")
    e.add_argument("--margin", type=float, default=0.5)
    e.add_argument("--weight", type=float, default=0.7)
    e.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)

    if a.cmd == "prepare":
        out = prepare_splits(a.splits_dir, a.out_dir)
    elif a.cmd == "train":
        from src.utils.config import load_config

        out = str(train_expert(a.group, load_config(a.config), a.data_dir, a.out_dir))
    else:
        out = evaluate_with_experts(a.main, a.split, a.experts_dir, a.device, a.margin, a.weight)
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    main()
