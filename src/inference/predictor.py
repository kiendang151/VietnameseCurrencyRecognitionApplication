"""[B] Interface suy luận dùng chung (web app, CLI, evaluation).

Checkpoint format hỗ trợ:
    {
        "model_name": str,
        "state_dict": dict,
        "classes": list[str],
        "img_size": int,
        "config": dict (tùy chọn),
    }
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.data.constants import CLASSES, IMAGENET_MEAN, IMAGENET_STD
from src.models.factory import create_model


class Predictor:
    """Nạp checkpoint PyTorch và dự đoán mệnh giá tiền Việt Nam từ ảnh RGB."""

    def __init__(
        self,
        weights_path: str | Path,
        device: str = "cpu",
        reject_threshold: float = 0.6,
        use_tta: bool = False,
    ):
        self.weights_path = Path(weights_path)
        if not self.weights_path.exists():
            raise FileNotFoundError(f"Không tìm thấy file checkpoint: {self.weights_path}")

        self.device = torch.device(device)
        self.reject_threshold = float(reject_threshold)
        self.use_tta = bool(use_tta)

        ckpt = torch.load(self.weights_path, map_location=self.device, weights_only=False)
        self.model_name: str = ckpt["model_name"]
        self.classes: list[str] = list(ckpt.get("classes", CLASSES))
        self.img_size: int = int(ckpt.get("img_size", 224))

        model_cfg = dict(ckpt.get("config", {}).get("model", {}))
        model_cfg["name"] = self.model_name
        model_cfg["num_classes"] = len(self.classes)
        model_cfg["pretrained"] = False

        self.model = create_model({"model": model_cfg}).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

        self._mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=self.device).view(
            1, 3, 1, 1
        )
        self._std = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=self.device).view(
            1, 3, 1, 1
        )

    def _to_pil_rgb(self, image: np.ndarray | Image.Image | str | Path) -> Image.Image:
        if isinstance(image, (str, Path)):
            return Image.open(image).convert("RGB")
        if isinstance(image, Image.Image):
            return image.convert("RGB")
        if isinstance(image, np.ndarray):
            arr = image
            if arr.dtype != np.uint8:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
            return Image.fromarray(arr).convert("RGB")
        raise TypeError(f"Định dạng ảnh không được hỗ trợ: {type(image).__name__}")

    def _preprocess(self, pil_img: Image.Image) -> torch.Tensor:
        """Resize bằng PIL và chuẩn hóa ImageNet thành tensor (1, 3, H, W)."""
        resized = pil_img.resize((self.img_size, self.img_size), Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.device)
        return (tensor - self._mean) / self._std

    def _build_batch(self, pil_img: Image.Image, use_tta: bool) -> torch.Tensor:
        """Tạo batch (1, 3, H, W) hoặc (2, 3, H, W) khi bật TTA (xoay 0° và 180°, không lật)."""
        orig = self._preprocess(pil_img)
        if not use_tta:
            return orig
        rotated_180 = self._preprocess(pil_img.rotate(180))
        return torch.cat([orig, rotated_180], dim=0)

    @torch.no_grad()
    def predict(
        self,
        image: np.ndarray | Image.Image | str | Path,
        use_tta: bool | None = None,
    ) -> dict:
        """Nhận ảnh RGB (numpy, PIL.Image hoặc đường dẫn file). Trả về:
        {
            "label": "20000",
            "confidence": 0.97,
            "top3": [("20000", 0.97), ("500000", 0.02), ("5000", 0.01)],
            "is_uncertain": False,
            "cam": None,
        }
        """
        pil_img = self._to_pil_rgb(image)
        tta_enabled = self.use_tta if use_tta is None else bool(use_tta)
        batch = self._build_batch(pil_img, use_tta=tta_enabled)

        logits = self.model(batch)
        probs = F.softmax(logits, dim=1).mean(dim=0)

        k = min(3, len(self.classes))
        top_probs, top_indices = torch.topk(probs, k=k)
        top3 = [
            (self.classes[int(idx)], float(prob))
            for idx, prob in zip(top_indices.cpu(), top_probs.cpu())
        ]
        best_label, best_conf = top3[0]

        return {
            "label": best_label,
            "confidence": best_conf,
            "top3": top3,
            "is_uncertain": best_conf < self.reject_threshold,
            "cam": None,
        }
