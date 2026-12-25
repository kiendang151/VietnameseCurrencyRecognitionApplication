import numpy as np
import pytest

from app.components.ui_helpers import (
    MockPredictor,
    format_quality_warnings,
    format_vnd,
    get_denomination_color,
    list_available_models,
)
from src.data.constants import CLASSES
from src.preprocessing.quality_check import check_quality


def test_format_vnd():
    assert format_vnd("20000") == "20.000 VNĐ"
    assert format_vnd("500000") == "500.000 VNĐ"
    assert format_vnd("1000") == "1.000 VNĐ"


def test_denomination_color():
    for label in CLASSES:
        color = get_denomination_color(label)
        assert color.startswith("#") and len(color) == 7


def test_format_quality_warnings():
    msgs = format_quality_warnings(["blurry", "too_dark"])
    assert len(msgs) == 2
    assert all(isinstance(m, str) and len(m) > 5 for m in msgs)


def test_list_available_models(tmp_path):
    (tmp_path / "a.pt").write_bytes(b"1")
    (tmp_path / "b.pth").write_bytes(b"2")
    (tmp_path / "ignore.txt").write_text("x", encoding="utf-8")
    found = [p.name for p in list_available_models(tmp_path)]
    assert found == ["a.pt", "b.pth"]


def test_mock_predictor_contract():
    img = np.full((128, 128, 3), 120, dtype=np.uint8)
    pred = MockPredictor(reject_threshold=0.6).predict(img)
    assert pred["label"] in CLASSES
    assert 0.0 <= pred["confidence"] <= 1.0
    assert len(pred["top3"]) == 3
    assert isinstance(pred["is_uncertain"], bool)


def test_check_quality_dark_and_blurry():
    pytest.importorskip("cv2")
    dark_img = np.zeros((100, 100, 3), dtype=np.uint8)
    res = check_quality(dark_img)
    assert res["ok"] is False
    assert "blurry" in res["issues"]
    assert "too_dark" in res["issues"]
