"""Deep Segmentation Architectures v002 (M03-M06), Masked Loss, and Common Watershed Decoder.

Research use only.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import watershed
import torch
import torch.nn as nn
import torch.nn.functional as F

from dl_models_v001 import DoubleConv, MaskedSegmentationLoss, ResUNet, UNet, probs_to_label_map


class AttentionGate(nn.Module):
    """Additive attention gate on skip connections (adapted from POC/src/dl_models.py)."""

    def __init__(self, g_ch: int, x_ch: int, inter_ch: int) -> None:
        super().__init__()
        self.wg = nn.Sequential(nn.Conv2d(g_ch, inter_ch, 1, bias=False), nn.BatchNorm2d(inter_ch))
        self.wx = nn.Sequential(nn.Conv2d(x_ch, inter_ch, 1, bias=False), nn.BatchNorm2d(inter_ch))
        self.psi = nn.Sequential(nn.Conv2d(inter_ch, 1, 1, bias=True), nn.Sigmoid())
        self.act = nn.ReLU(inplace=True)

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        att = self.psi(self.act(self.wg(g) + self.wx(x)))
        return x * att


class AttentionUNet(nn.Module):
    """M05: 4-level U-Net with additive Attention Gates on skip connections."""

    def __init__(self, in_channels: int = 1, num_classes: int = 3, base_channels: int = 16, dropout_p: float = 0.1) -> None:
        super().__init__()
        c1, c2, c3, c4 = base_channels, base_channels * 2, base_channels * 4, base_channels * 8
        self.enc1 = DoubleConv(in_channels, c1, dropout_p=0.0)
        self.enc2 = DoubleConv(c1, c2, dropout_p=dropout_p * 0.5)
        self.enc3 = DoubleConv(c2, c3, dropout_p=dropout_p)
        self.bottleneck = DoubleConv(c3, c4, dropout_p=dropout_p)
        self.pool = nn.MaxPool2d(2)

        self.att3 = AttentionGate(c4, c3, max(4, c3 // 2))
        self.dec3 = DoubleConv(c4 + c3, c3, dropout_p=dropout_p * 0.5)
        self.att2 = AttentionGate(c3, c2, max(4, c2 // 2))
        self.dec2 = DoubleConv(c3 + c2, c2, dropout_p=0.0)
        self.att1 = AttentionGate(c2, c1, max(4, c1 // 2))
        self.dec1 = DoubleConv(c2 + c1, c1, dropout_p=0.0)
        self.head = nn.Conv2d(c1, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))

        u3 = F.interpolate(b, size=e3.shape[2:], mode="bilinear", align_corners=False)
        d3 = self.dec3(torch.cat([u3, self.att3(u3, e3)], dim=1))
        u2 = F.interpolate(d3, size=e2.shape[2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, self.att2(u2, e2)], dim=1))
        u1 = F.interpolate(d2, size=e1.shape[2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, self.att1(u1, e1)], dim=1))
        return self.head(d1)


class UNetPlusPlus(nn.Module):
    """M06: 4-level Nested U-Net++ with dense multi-scale skip pathways."""

    def __init__(self, in_channels: int = 1, num_classes: int = 3, base_channels: int = 14, dropout_p: float = 0.1) -> None:
        super().__init__()
        c0, c1, c2, c3 = base_channels, base_channels * 2, base_channels * 4, base_channels * 8
        self.pool = nn.MaxPool2d(2)

        # Backbone encoder nodes X^{i,0}
        self.x0_0 = DoubleConv(in_channels, c0, dropout_p=0.0)
        self.x1_0 = DoubleConv(c0, c1, dropout_p=dropout_p * 0.5)
        self.x2_0 = DoubleConv(c1, c2, dropout_p=dropout_p)
        self.x3_0 = DoubleConv(c2, c3, dropout_p=dropout_p)

        # Nested dense skip nodes X^{i,j}
        self.x0_1 = DoubleConv(c0 + c1, c0, dropout_p=0.0)
        self.x1_1 = DoubleConv(c1 + c2, c1, dropout_p=0.0)
        self.x2_1 = DoubleConv(c2 + c3, c2, dropout_p=dropout_p * 0.5)

        self.x0_2 = DoubleConv(c0 * 2 + c1, c0, dropout_p=0.0)
        self.x1_2 = DoubleConv(c1 * 2 + c2, c1, dropout_p=0.0)

        self.x0_3 = DoubleConv(c0 * 3 + c1, c0, dropout_p=0.0)
        self.head = nn.Conv2d(c0, num_classes, kernel_size=1)

    @staticmethod
    def _up(src: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        return F.interpolate(src, size=ref.shape[2:], mode="bilinear", align_corners=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0_0 = self.x0_0(x)
        x1_0 = self.x1_0(self.pool(x0_0))
        x0_1 = self.x0_1(torch.cat([x0_0, self._up(x1_0, x0_0)], dim=1))

        x2_0 = self.x2_0(self.pool(x1_0))
        x1_1 = self.x1_1(torch.cat([x1_0, self._up(x2_0, x1_0)], dim=1))
        x0_2 = self.x0_2(torch.cat([x0_0, x0_1, self._up(x1_1, x0_0)], dim=1))

        x3_0 = self.x3_0(self.pool(x2_0))
        x2_1 = self.x2_1(torch.cat([x2_0, self._up(x3_0, x2_0)], dim=1))
        x1_2 = self.x1_2(torch.cat([x1_0, x1_1, self._up(x2_1, x1_0)], dim=1))
        x0_3 = self.x0_3(torch.cat([x0_0, x0_1, x0_2, self._up(x1_2, x0_0)], dim=1))
        return self.head(x0_3)


def build_dl_model(model_cfg: dict[str, Any]) -> nn.Module:
    arch = str(model_cfg["arch"])
    bc = int(model_cfg.get("base_channels", 16))
    dp = float(model_cfg.get("dropout_p", 0.1))
    nc = int(model_cfg.get("num_classes", 3))
    if arch == "unet":
        return UNet(in_channels=1, num_classes=nc, base_channels=bc, dropout_p=dp)
    if arch == "res_unet":
        return ResUNet(in_channels=1, num_classes=nc, base_channels=bc, dropout_p=dp)
    if arch == "attention_unet":
        return AttentionUNet(in_channels=1, num_classes=nc, base_channels=bc, dropout_p=dp)
    if arch == "unet_plusplus":
        return UNetPlusPlus(in_channels=1, num_classes=nc, base_channels=bc, dropout_p=dp)
    raise ValueError(f"Unknown architecture: {arch}")
