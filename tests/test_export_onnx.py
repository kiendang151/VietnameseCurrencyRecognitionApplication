import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from scripts.export_onnx import main as export_onnx_main  # noqa: E402
from src.data.constants import CLASSES  # noqa: E402
from src.models.baseline_cnn import BaselineCNN  # noqa: E402
from src.training.train import save_checkpoint  # noqa: E402
from src.utils.config import load_config  # noqa: E402


def test_export_baseline_to_onnx_and_verify(tmp_path):
    cfg = load_config("configs/baseline_cnn.yaml")
    cfg["data"]["img_size"] = 64
    model = BaselineCNN(
        num_classes=len(CLASSES),
        base_channels=cfg["model"]["base_channels"],
        dropout=cfg["model"]["dropout"],
    )
    ckpt_path = tmp_path / "baseline_cnn.pt"
    out_path = tmp_path / "baseline_cnn.onnx"
    save_checkpoint(ckpt_path, model, cfg, epoch=1, val_f1=0.6)

    info = export_onnx_main(["--weights", str(ckpt_path), "--output", str(out_path)])
    assert out_path.exists()
    assert info["model_name"] == "baseline_cnn"
    assert info["max_abs_diff"] is not None
    assert info["max_abs_diff"] < 1e-4
