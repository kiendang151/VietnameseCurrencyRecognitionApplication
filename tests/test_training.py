import torch

from src.data.constants import CLASSES
from src.models.baseline_cnn import BaselineCNN
from src.models.factory import create_model
from src.training.callbacks import EarlyStopping
from src.training.losses import build_loss
from src.training.train import run_training
from src.utils.config import load_config


def test_baseline_cnn_forward():
    model = BaselineCNN(num_classes=9)
    x = torch.randn(2, 3, 224, 224)
    out = model(x)
    assert out.shape == (2, 9)


def test_create_model_baseline():
    cfg = load_config("configs/baseline_cnn.yaml")
    model = create_model(cfg)
    assert isinstance(model, BaselineCNN)


def test_create_timm_models_from_configs():
    configs = [
        "configs/efficientnet_b0.yaml",
        "configs/resnet50.yaml",
        "configs/mobilenet_v3.yaml",
    ]
    for path in configs:
        cfg = load_config(path)
        cfg["model"]["pretrained"] = False
        model = create_model(cfg)
        x = torch.randn(1, 3, cfg["data"]["img_size"], cfg["data"]["img_size"])
        out = model(x)
        assert out.shape == (1, 9)


def test_early_stopping():
    es = EarlyStopping(patience=2, mode="max", min_delta=0.01)
    assert es.step(0.50) == (True, False)
    assert es.step(0.49) == (False, False)
    assert es.step(0.48) == (False, True)


def test_focal_loss():
    loss_fn = build_loss({"train": {"loss": "focal", "focal_gamma": 2.0}})
    logits = torch.randn(4, 9)
    targets = torch.tensor([0, 1, 2, 3])
    loss = loss_fn(logits, targets)
    assert loss.item() > 0


def test_dry_run_training(tmp_path):
    cfg = load_config("configs/baseline_cnn.yaml")
    cfg["data"]["img_size"] = 64
    cfg["output"]["checkpoint_dir"] = str(tmp_path / "models")
    cfg["output"]["log_dir"] = str(tmp_path / "runs")

    ckpt_path = run_training(cfg, dry_run=True)
    assert ckpt_path.exists()
    assert (tmp_path / "runs" / "baseline_cnn" / "history.csv").exists()
    assert (tmp_path / "runs" / "baseline_cnn" / "summary.json").exists()

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert ckpt["model_name"] == "baseline_cnn"
    assert ckpt["classes"] == CLASSES
    assert ckpt["img_size"] == 64
