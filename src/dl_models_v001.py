"""Deep Segmentation Architectures, Masked Loss, and Common Watershed Decoder.

Research use only.
Includes shared building blocks adapted from POC/src/dl_models.py (read-only)
and new model variants for the Model Comparison Project.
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


class DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout_p: float = 0.0) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        ]
        if dropout_p > 0.0:
            layers.append(nn.Dropout2d(p=dropout_p))
        layers.extend(
            [
                nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.SiLU(inplace=True),
            ]
        )
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout_p: float = 0.0) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)
        self.drop = nn.Dropout2d(dropout_p) if dropout_p > 0.0 else nn.Identity()
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        return self.act(out + self.skip(x))


class UNet(nn.Module):
    """M03: Standard 4-level encoder-decoder U-Net (adapted from POC LightUNet)."""

    def __init__(self, in_channels: int = 1, num_classes: int = 3, base_channels: int = 16, dropout_p: float = 0.1) -> None:
        super().__init__()
        c1, c2, c3, c4 = base_channels, base_channels * 2, base_channels * 4, base_channels * 8
        self.enc1 = DoubleConv(in_channels, c1, dropout_p=0.0)
        self.enc2 = DoubleConv(c1, c2, dropout_p=dropout_p * 0.5)
        self.enc3 = DoubleConv(c2, c3, dropout_p=dropout_p)
        self.bottleneck = DoubleConv(c3, c4, dropout_p=dropout_p)

        self.pool = nn.MaxPool2d(2)
        self.dec3 = DoubleConv(c4 + c3, c3, dropout_p=dropout_p * 0.5)
        self.dec2 = DoubleConv(c3 + c2, c2, dropout_p=0.0)
        self.dec1 = DoubleConv(c2 + c1, c1, dropout_p=0.0)
        self.head = nn.Conv2d(c1, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))

        d3 = F.interpolate(b, size=e3.shape[2:], mode="bilinear", align_corners=False)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))
        d2 = F.interpolate(d3, size=e2.shape[2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = F.interpolate(d2, size=e1.shape[2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))
        return self.head(d1)


class ResUNet(nn.Module):
    """M04: 4-level Residual U-Net with residual blocks in encoder, bottleneck, and decoder."""

    def __init__(self, in_channels: int = 1, num_classes: int = 3, base_channels: int = 16, dropout_p: float = 0.1) -> None:
        super().__init__()
        c1, c2, c3, c4 = base_channels, base_channels * 2, base_channels * 4, base_channels * 8
        self.enc1 = ResConvBlock(in_channels, c1, dropout_p=0.0)
        self.enc2 = ResConvBlock(c1, c2, dropout_p=dropout_p * 0.5)
        self.enc3 = ResConvBlock(c2, c3, dropout_p=dropout_p)
        self.bottleneck = ResConvBlock(c3, c4, dropout_p=dropout_p)

        self.pool = nn.MaxPool2d(2)
        self.dec3 = ResConvBlock(c4 + c3, c3, dropout_p=dropout_p * 0.5)
        self.dec2 = ResConvBlock(c3 + c2, c2, dropout_p=0.0)
        self.dec1 = ResConvBlock(c2 + c1, c1, dropout_p=0.0)
        self.head = nn.Conv2d(c1, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))

        d3 = F.interpolate(b, size=e3.shape[2:], mode="bilinear", align_corners=False)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))
        d2 = F.interpolate(d3, size=e2.shape[2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = F.interpolate(d2, size=e1.shape[2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))
        return self.head(d1)


def build_dl_model(model_cfg: dict[str, Any]) -> nn.Module:
    arch = str(model_cfg["arch"])
    bc = int(model_cfg.get("base_channels", 16))
    dp = float(model_cfg.get("dropout_p", 0.1))
    nc = int(model_cfg.get("num_classes", 3))
    if arch == "unet":
        return UNet(in_channels=1, num_classes=nc, base_channels=bc, dropout_p=dp)
    if arch == "res_unet":
        return ResUNet(in_channels=1, num_classes=nc, base_channels=bc, dropout_p=dp)
    raise ValueError(f"Unknown architecture: {arch}")


class MaskedSegmentationLoss(nn.Module):
    """Combined CrossEntropy + Soft Dice + Border-Class Dice honoring ignore_index."""

    def __init__(
        self,
        num_classes: int = 3,
        ignore_index: int = -100,
        ce_weight: float = 1.0,
        dice_weight: float = 1.0,
        boundary_weight: float = 0.75,
        class_weights: list[float] | None = None,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.boundary_weight = boundary_weight
        if class_weights is not None:
            self.register_buffer("class_weights", torch.tensor(class_weights, dtype=torch.float32))
        else:
            self.class_weights = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        valid = targets != self.ignore_index
        if not torch.any(valid):
            return logits.sum() * 0.0

        ce = F.cross_entropy(logits, targets, weight=self.class_weights, ignore_index=self.ignore_index)
        probs = F.softmax(logits, dim=1)
        safe_targets = torch.where(valid, targets, torch.zeros_like(targets))
        one_hot = F.one_hot(safe_targets, num_classes=self.num_classes).permute(0, 3, 1, 2).float()
        valid_f = valid.unsqueeze(1).float()
        probs_m = probs * valid_f
        one_hot_m = one_hot * valid_f

        inter = (probs_m * one_hot_m).sum(dim=(0, 2, 3))
        denom = (probs_m + one_hot_m).sum(dim=(0, 2, 3))
        dice_per_class = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)
        dice_mean = dice_per_class.mean()
        boundary_dice = dice_per_class[2] if self.num_classes > 2 else dice_mean
        return self.ce_weight * ce + self.dice_weight * dice_mean + self.boundary_weight * boundary_dice


def probs_to_label_map(probs: np.ndarray, post_cfg: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Decode (3, H, W) softmax probabilities into (label_map, ignore_mask).

    Class 0 = background/ungradable, Class 1 = cell_interior, Class 2 = cell_border.
    """
    p_bg, p_int, p_brd = probs[0], probs[1], probs[2]
    bg_thresh = float(post_cfg.get("bg_prob_threshold", 0.50))
    int_thresh = float(post_cfg.get("interior_prob_threshold", 0.35))
    min_dist = int(post_cfg.get("min_peak_distance_px", 9))
    peak_rel = float(post_cfg.get("peak_threshold_rel", 0.20))
    compactness = float(post_cfg.get("compactness", 0.01))
    min_tissue = int(post_cfg.get("min_tissue_pixels", 400))

    tissue_mask = (p_bg < bg_thresh) & ((p_int + p_brd) > (1.0 - bg_thresh))
    ignore_mask = ~tissue_mask
    if int(np.sum(tissue_mask)) < min_tissue:
        return np.zeros_like(p_bg, dtype=np.int32), np.ones_like(tissue_mask, dtype=bool)

    core_mask = (p_int >= int_thresh) & tissue_mask
    dist = ndi.distance_transform_edt(core_mask)
    dist_norm = dist / max(float(np.max(dist)), 1.0)
    seed_surface = 0.65 * p_int + 0.35 * dist_norm
    seed_surface[~tissue_mask] = 0.0

    coords = peak_local_max(
        seed_surface,
        min_distance=min_dist,
        threshold_rel=peak_rel,
        labels=tissue_mask.astype(np.int32),
    )
    if len(coords) == 0:
        return np.zeros_like(p_bg, dtype=np.int32), np.ones_like(tissue_mask, dtype=bool)

    markers = np.zeros_like(p_bg, dtype=np.int32)
    for idx, (r, c) in enumerate(coords, start=1):
        markers[int(r), int(c)] = idx

    surface = np.clip(0.6 * p_brd + 0.4 * (1.0 - p_int), 0.0, 1.0)
    label_map = watershed(
        surface,
        markers=markers,
        mask=tissue_mask,
        compactness=compactness,
        watershed_line=True,
    ).astype(np.int32)
    return label_map, ignore_mask
