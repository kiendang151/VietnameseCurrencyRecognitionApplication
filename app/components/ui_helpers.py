"""[B] Hàm tiện ích cho giao diện Streamlit (định dạng tiền tệ, cảnh báo, quản lý model)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from src.data.constants import CLASSES

# Màu đặc trưng gần giống màu tờ tiền Việt Nam thực tế (dùng làm màu nhấn trên UI)
DENOMINATION_COLORS: dict[str, str] = {
    "1000": "#8D6E63",
    "2000": "#78909C",
    "5000": "#1565C0",
    "10000": "#A1887F",
    "20000": "#0288D1",
    "50000": "#D81B60",
    "100000": "#2E7D32",
    "200000": "#C62828",
    "500000": "#00838F",
}

QUALITY_ISSUE_MESSAGES: dict[str, str] = {
    "blurry": "Ảnh bị mờ hoặc rung tay — hãy giữ chắc máy và lấy nét lại.",
    "too_dark": "Ảnh quá tối — hãy chụp ở nơi đủ sáng hơn.",
    "too_bright": "Ảnh quá sáng hoặc bị lóa — hãy tránh ánh đèn chiếu thẳng vào tờ tiền.",
}


def format_vnd(label: str) -> str:
    """Chuyển chuỗi mệnh giá ('20000') sang định dạng đẹp ('20.000 VNĐ')."""
    try:
        value = int(label)
        return f"{value:,} VNĐ".replace(",", ".")
    except (ValueError, TypeError):
        return str(label)


def get_denomination_color(label: str) -> str:
    return DENOMINATION_COLORS.get(str(label), "#1F77B4")


def format_quality_warnings(issues: list[str]) -> list[str]:
    return [QUALITY_ISSUE_MESSAGES.get(code, code) for code in issues]


def list_available_models(models_dir: str | Path = "models") -> list[Path]:
    """Liệt kê các file checkpoint (.pt, .pth) có sẵn trong thư mục models/."""
    base = Path(models_dir)
    if not base.exists():
        return []
    files = sorted(list(base.glob("*.pt")) + list(base.glob("*.pth")))
    return files


class MockPredictor:
    """Bộ dự đoán mô phỏng theo đúng interface Predictor.predict() khi chưa có model thật."""

    def __init__(self, reject_threshold: float = 0.6):
        self.reject_threshold = reject_threshold

    def predict(self, image: np.ndarray) -> dict:
        # Sinh kết quả ổn định theo nội dung ảnh để tiện kiểm thử giao diện
        digest = hashlib.sha256(image[:32, :32].tobytes()).digest()
        seed = int.from_bytes(digest[:4], "little")
        rng = np.random.default_rng(seed)

        logits = rng.normal(loc=0.0, scale=1.2, size=len(CLASSES))
        top_idx = int(rng.integers(0, len(CLASSES)))
        logits[top_idx] += 3.0

        exp_scores = np.exp(logits - np.max(logits))
        probs = exp_scores / exp_scores.sum()

        order = np.argsort(probs)[::-1]
        top3 = [(CLASSES[i], float(probs[i])) for i in order[:3]]
        best_label, best_conf = top3[0]

        return {
            "label": best_label,
            "confidence": best_conf,
            "top3": top3,
            "is_uncertain": best_conf < self.reject_threshold,
            "cam": None,
        }
