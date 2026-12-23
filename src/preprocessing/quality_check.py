"""[A] Kiểm tra chất lượng ảnh đầu vào."""

from __future__ import annotations

import numpy as np


def blur_score(image_rgb: np.ndarray) -> float:
    """Phương sai Laplacian – càng thấp càng mờ."""
    import cv2

    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def brightness(image_rgb: np.ndarray) -> float:
    """Độ sáng trung bình (0–255)."""
    return float(image_rgb.mean())


def check_quality(
    image_rgb: np.ndarray,
    blur_thresh: float = 100.0,
    dark_thresh: float = 40.0,
    bright_thresh: float = 230.0,
) -> dict:
    """TODO(A): tinh chỉnh ngưỡng dựa trên bộ ảnh thực tế."""
    b, lum = blur_score(image_rgb), brightness(image_rgb)
    issues = []
    if b < blur_thresh:
        issues.append("blurry")
    if lum < dark_thresh:
        issues.append("too_dark")
    if lum > bright_thresh:
        issues.append("too_bright")
    return {"ok": not issues, "issues": issues, "blur_score": b, "brightness": lum}
