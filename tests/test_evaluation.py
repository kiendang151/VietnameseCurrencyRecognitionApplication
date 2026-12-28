"""[C] Test cho src/evaluation và src/extension (chạy trên CPU với dữ liệu giả)."""

import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

torch = pytest.importorskip("torch")

from src.data.constants import CLASSES  # noqa: E402
from src.models.baseline_cnn import BaselineCNN  # noqa: E402
from src.training.train import save_checkpoint  # noqa: E402
from src.utils.config import load_config  # noqa: E402


@pytest.fixture()
def toy(tmp_path):
    cfg = load_config("configs/baseline_cnn.yaml")
    cfg["data"]["img_size"] = 64
    model = BaselineCNN(
        num_classes=len(CLASSES),
        base_channels=cfg["model"]["base_channels"],
        dropout=cfg["model"]["dropout"],
    )
    ckpt = tmp_path / "toy.pt"
    save_checkpoint(ckpt, model, cfg, epoch=1, val_f1=0.5)

    rng = np.random.default_rng(0)
    rows = []
    for i in range(18):
        p = tmp_path / f"img_{i}.jpg"
        Image.fromarray(rng.integers(0, 256, (72, 96, 3), dtype=np.uint8)).save(p)
        rows.append({"filepath": str(p), "label": CLASSES[i % len(CLASSES)]})
    csv = tmp_path / "test.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    return ckpt, csv, tmp_path


def test_evaluate_outputs(toy):
    from src.evaluation.evaluate import evaluate

    ckpt, csv, tmp = toy
    m = evaluate(ckpt, csv, fig_dir=tmp / "figs")
    for k in ("accuracy", "macro_f1", "top3_accuracy", "n_params", "latency_ms_per_img"):
        assert k in m
    assert 0 <= m["macro_f1"] <= 1
    assert np.array(m["confusion_matrix"]).sum() == 18
    assert (tmp / "figs" / "cm_toy_test.png").exists()
    assert (tmp / "figs" / "preds_toy_test.csv").exists()


def test_compare_models(toy):
    from src.evaluation.evaluate import compare_models

    ckpt, csv, tmp = toy
    df = compare_models([ckpt, ckpt], [csv, csv], fig_dir=tmp / "figs")
    assert len(df) == 2 and "domain_gap_f1" in df


def test_corruptions_shape():
    from src.evaluation.robustness import CORRUPTIONS, corrupt

    img = np.random.default_rng(1).integers(0, 256, (80, 120, 3), dtype=np.uint8)
    for name in CORRUPTIONS:
        for s in range(6):
            out = corrupt(img, name, s)
            assert out.shape == img.shape and out.dtype == np.uint8
        assert np.array_equal(corrupt(img, name, 0), img)


def test_robustness_benchmark(toy):
    from src.evaluation.robustness import plot_benchmark, run_benchmark, summarize

    ckpt, csv, tmp = toy
    df = run_benchmark(ckpt, csv, corruptions=["dark", "occlusion"], severities=[0, 3])
    assert len(df) == 4
    assert "mCA" in summarize(df)
    assert plot_benchmark(df, tmp / "rb.png").exists()


def test_temperature_scaling_reduces_nll():
    from src.evaluation.calibration import ece_score, fit_temperature, nll_score
    from src.evaluation.common import softmax_np

    rng = np.random.default_rng(0)
    y = rng.integers(0, 9, 2000)
    logits = rng.normal(0, 1, (2000, 9))
    logits[np.arange(2000), y] += 2.0
    logits *= 4.0  # model quá tự tin
    T = fit_temperature(logits, y)
    assert T > 1.5
    assert nll_score(softmax_np(logits, T), y) < nll_score(softmax_np(logits), y)
    assert ece_score(softmax_np(logits, T), y) < ece_score(softmax_np(logits), y)


def test_threshold_and_ood():
    from src.evaluation.calibration import choose_threshold, energy_score, ood_auroc

    rng = np.random.default_rng(0)
    y = rng.integers(0, 9, 500)
    id_logits = rng.normal(0, 1, (500, 9))
    id_logits[np.arange(500), y] += 6
    ood_logits = rng.normal(0, 1, (300, 9))
    res = choose_threshold(id_logits, y, ood_logits, min_coverage=0.95)
    assert 0 < res["reject_threshold"] < 1
    assert res["ood_rejection_rate"] > 0.8
    assert ood_auroc(energy_score(id_logits), energy_score(ood_logits)) > 0.9


def test_run_calibration_pipeline(toy):
    from src.evaluation.calibration import run_calibration
    ckpt, csv, tmp = toy
    out_json = tmp / "calibration.json"
    run_calibration(ckpt, csv, csv, ood_csv=csv, fig_dir=tmp / "figs", out_json=out_json)
    calib = json.loads(out_json.read_text())
    assert calib["temperature"] > 0
    assert 0 <= calib["reject_threshold"] <= 1


def test_gradcam(toy):
    from src.evaluation.common import load_model
    from src.evaluation.gradcam import explain_image, make_gallery

    ckpt, csv, tmp = toy
    model, classes, size = load_model(ckpt)
    r = explain_image(model, np.full((70, 90, 3), 100, np.uint8), size, classes)
    assert r["cam"].shape == (size, size) and 0 <= r["cam"].min() <= r["cam"].max() <= 1
    df = pd.read_csv(csv)
    df["confidence"], df["correct"] = 0.5, False
    df.to_csv(tmp / "preds.csv", index=False)
    path, out = make_gallery(ckpt, tmp / "preds.csv", tmp / "g.png", n=4)
    assert path.exists() and "cam_center_ratio" in out


def test_hard_pair_expert(toy):
    from src.extension.hard_pair_expert import HARD_GROUPS, HardPairExpert, group_of

    ckpt, _, tmp = toy
    assert group_of("20000", "500000") == "green" and group_of("1000", "500000") is None
    # Tạo expert giả 2 lớp cho nhóm green
    cfg = load_config("configs/baseline_cnn.yaml")
    cfg["data"]["img_size"] = 64
    cfg["model"]["num_classes"] = 2
    m = BaselineCNN(
        num_classes=2, base_channels=cfg["model"]["base_channels"], dropout=cfg["model"]["dropout"]
    )
    (tmp / "experts").mkdir()
    torch.save(
        {
            "model_name": "baseline_cnn",
            "state_dict": m.state_dict(),
            "classes": HARD_GROUPS["green"],
            "img_size": 64,
            "config": cfg,
        },
        tmp / "experts" / "expert_green.pt",
    )
    exp = HardPairExpert(tmp / "experts", margin=0.5)
    probs = {c: 0.0 for c in CLASSES}
    probs.update({"20000": 0.5, "500000": 0.4, "1000": 0.1})
    new, g = exp.refine(np.zeros((64, 64, 3), np.uint8), probs)
    assert g == "green"
    assert sum(new.values()) == pytest.approx(1.0, abs=1e-5)
    assert new["1000"] == pytest.approx(0.1)
    # Không route khi top-2 không cùng nhóm
    probs2 = {c: 0.0 for c in CLASSES}
    probs2.update({"20000": 0.6, "1000": 0.4})
    assert exp.refine(None, probs2)[1] is None


def test_recapture_features():
    from src.extension.recapture_detector import (
        FEATURE_NAMES,
        FeatureRecaptureDetector,
        binary_metrics,
        extract_features,
    )

    rng = np.random.default_rng(0)
    real = [rng.integers(0, 256, (120, 160, 3), dtype=np.uint8) for _ in range(10)]
    # "tái chụp" giả lập: chồng lưới sọc tần số cao (moiré) lên ảnh mờ
    xx = np.arange(160)[None, :, None]
    rec = [np.clip(cv * 0.5 + 60 * np.sin(xx * 1.3), 0, 255).astype(np.uint8) for cv in real]
    assert extract_features(real[0]).shape == (len(FEATURE_NAMES),)
    det = FeatureRecaptureDetector().fit(real + rec, ["real"] * 10 + ["recapture"] * 10)
    scores = np.array([det.predict_proba(i) for i in real + rec])
    m = binary_metrics(np.array([0] * 10 + [1] * 10), scores)
    assert m["accuracy"] >= 0.9
