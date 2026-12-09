# =============================================================================
# src/segmentation/unet.py
#
# Purpose:
#   Genuine PyTorch U-Net architecture and crack mask quantification helpers
#   for Phase 3 pixel-level segmentation.
#
# Status:
#   CrackUNet-v2-384 is the current candidate model. CrackUNet-v1 remains the
#   retained baseline. Candidate metrics are validation-only, not test metrics.
# =============================================================================

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn


DEFAULT_UNET_CHECKPOINT = (
    Path(__file__).resolve().parents[2]
    / "outputs"
    / "checkpoints"
    / "unet_fresh_concrete_v2_384_best.pth"
)


class DoubleConv(nn.Module):
    """Two consecutive 3x3 Conv -> BatchNorm -> ReLU blocks."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CrackUNet(nn.Module):
    """Standard 4-level encoder-decoder U-Net for binary crack mask segmentation."""

    def __init__(self, in_channels: int = 3, out_channels: int = 1, features: tuple[int, ...] = (64, 128, 256, 512)):
        super().__init__()
        self.downs = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        ch = in_channels
        for feat in features:
            self.downs.append(DoubleConv(ch, feat))
            ch = feat

        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)

        for feat in reversed(features):
            self.ups.append(nn.ConvTranspose2d(feat * 2, feat, kernel_size=2, stride=2))
            self.ups.append(DoubleConv(feat * 2, feat))

        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for down in self.downs:
            x = down(x)
            skips.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)
        skips = skips[::-1]

        for idx in range(0, len(self.ups), 2):
            x = self.ups[idx](x)
            skip = skips[idx // 2]
            if x.shape != skip.shape:
                x = nn.functional.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
            x = torch.cat((skip, x), dim=1)
            x = self.ups[idx + 1](x)

        return self.final_conv(x)


def is_segmentation_available(checkpoint_path: Path | None = None) -> bool:
    """Return True only when a genuine trained U-Net checkpoint file exists."""
    checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else DEFAULT_UNET_CHECKPOINT
    return checkpoint_path.is_file() and checkpoint_path.stat().st_size > 0


from src.segmentation.measurements import quantify_crack_mask  # noqa: F401,E402
