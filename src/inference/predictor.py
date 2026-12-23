"""[B] Interface suy luận dùng chung (web app, CLI, evaluation).

Checkpoint format: {"model_name": str, "state_dict": dict, "classes": list[str], "img_size": int}
"""

from __future__ import annotations

import numpy as np


class Predictor:
    def __init__(self, weights_path: str, device: str = "cpu", reject_threshold: float = 0.6):
        self.weights_path = weights_path
        self.device = device
        self.reject_threshold = reject_threshold
        # TODO(B): load checkpoint, tạo model bằng timm, model.eval()

    def predict(self, image: np.ndarray) -> dict:
        """Nhận ảnh RGB (numpy). Trả về:
        {
            "label": "20000",
            "confidence": 0.97,
            "top3": [("20000", 0.97), ("500000", 0.02), ("5000", 0.01)],
            "is_uncertain": False,
        }
        """
        raise NotImplementedError("TODO(B)")
