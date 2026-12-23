"""[B] Hàm mất mát dùng trong huấn luyện."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Focal Loss hỗ trợ lớp mất cân bằng hoặc cặp mệnh giá dễ nhầm."""

    def __init__(self, gamma: float = 2.0, weight: torch.Tensor | None = None):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("weight", weight)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, weight=self.weight, reduction="none")
        pt = torch.exp(-ce)
        return (((1.0 - pt) ** self.gamma) * ce).mean()


def build_loss(cfg: dict, class_weights: torch.Tensor | None = None) -> nn.Module:
    t = cfg.get("train", {})
    loss_name = t.get("loss", "cross_entropy").lower()
    if loss_name == "focal":
        return FocalLoss(gamma=t.get("focal_gamma", 2.0), weight=class_weights)
    return nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=t.get("label_smoothing", 0.0),
    )
