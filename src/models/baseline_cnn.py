"""[B] Baseline CNN 5 block gọn nhẹ làm mốc so sánh."""

from __future__ import annotations

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class BaselineCNN(nn.Module):
    """CNN 5 block: (Conv3x3 -> BN -> ReLU -> MaxPool) x 5 -> GAP -> Dropout -> Linear."""

    def __init__(
        self,
        num_classes: int = 9,
        in_channels: int = 3,
        base_channels: int = 32,
        dropout: float = 0.3,
    ):
        super().__init__()
        c = base_channels
        self.features = nn.Sequential(
            ConvBlock(in_channels, c),
            ConvBlock(c, c * 2),
            ConvBlock(c * 2, c * 4),
            ConvBlock(c * 4, c * 8),
            ConvBlock(c * 8, c * 8),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(c * 8, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)
