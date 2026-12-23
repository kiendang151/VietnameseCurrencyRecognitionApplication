"""[B] Tạo mô hình từ config và hỗ trợ freeze/unfreeze backbone cho transfer learning."""

from __future__ import annotations

import torch.nn as nn

from src.models.baseline_cnn import BaselineCNN


def create_model(cfg: dict) -> nn.Module:
    m = cfg["model"]
    name = m["name"]
    num_classes = m.get("num_classes", 9)

    if name == "baseline_cnn":
        return BaselineCNN(
            num_classes=num_classes,
            base_channels=m.get("base_channels", 32),
            dropout=m.get("dropout", 0.3),
        )

    import timm

    return timm.create_model(
        name,
        pretrained=m.get("pretrained", True),
        num_classes=num_classes,
    )


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    """Đóng băng hoặc mở khóa backbone, luôn giữ phần classifier có thể huấn luyện."""
    if isinstance(model, BaselineCNN):
        for p in model.parameters():
            p.requires_grad = True
        return

    for p in model.parameters():
        p.requires_grad = trainable

    if not trainable and hasattr(model, "get_classifier"):
        head = model.get_classifier()
        if isinstance(head, nn.Module):
            for p in head.parameters():
                p.requires_grad = True
