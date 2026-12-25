import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")

from scripts.predict import main as cli_predict_main  # noqa: E402
from src.data.constants import CLASSES  # noqa: E402
from src.inference.predictor import Predictor  # noqa: E402
from src.models.baseline_cnn import BaselineCNN  # noqa: E402
from src.training.train import save_checkpoint  # noqa: E402
from src.utils.config import load_config  # noqa: E402


def _make_dummy_checkpoint(tmp_path):
    cfg = load_config("configs/baseline_cnn.yaml")
    cfg["data"]["img_size"] = 64
    model = BaselineCNN(
        num_classes=len(CLASSES),
        base_channels=cfg["model"]["base_channels"],
        dropout=cfg["model"]["dropout"],
    )
    ckpt_path = tmp_path / "baseline_test.pt"
    save_checkpoint(ckpt_path, model, cfg, epoch=1, val_f1=0.5)
    return ckpt_path


def test_predictor_numpy_and_pil(tmp_path):
    ckpt_path = _make_dummy_checkpoint(tmp_path)
    predictor = Predictor(ckpt_path, device="cpu", reject_threshold=0.5)

    img_np = np.random.default_rng(0).integers(0, 256, size=(80, 120, 3), dtype=np.uint8)
    res_np = predictor.predict(img_np)
    res_pil = predictor.predict(Image.fromarray(img_np))

    assert res_np["label"] in CLASSES
    assert 0.0 <= res_np["confidence"] <= 1.0
    assert len(res_np["top3"]) == 3
    assert isinstance(res_np["is_uncertain"], bool)
    assert res_np["label"] == res_pil["label"]
    assert abs(res_np["confidence"] - res_pil["confidence"]) < 1e-6


def test_predictor_tta_and_threshold(tmp_path):
    ckpt_path = _make_dummy_checkpoint(tmp_path)
    predictor = Predictor(ckpt_path, device="cpu", reject_threshold=0.99, use_tta=True)

    img_np = np.full((64, 64, 3), 128, dtype=np.uint8)
    res = predictor.predict(img_np)

    assert res["label"] in CLASSES
    assert len(res["top3"]) == 3
    assert res["is_uncertain"] is True


def test_cli_predict_script(tmp_path, capsys):
    ckpt_path = _make_dummy_checkpoint(tmp_path)
    img_path = tmp_path / "sample.jpg"
    Image.fromarray(np.full((64, 96, 3), 180, dtype=np.uint8)).save(img_path)

    res = cli_predict_main(
        [
            "--image",
            str(img_path),
            "--weights",
            str(ckpt_path),
            "--threshold",
            "0.5",
            "--tta",
        ]
    )
    out = capsys.readouterr().out
    assert res["label"] in CLASSES
    assert "Top-3 mệnh giá dự đoán:" in out
    assert "TTA=True" in out
