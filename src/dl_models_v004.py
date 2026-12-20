"""Deep Segmentation Architectures v004 (M03-M08), Masked Loss, and Common Watershed Decoder.

Research use only.
Wraps smp.FPN with automatic bottom/right reflect-padding to a multiple of 32
so full-image inference (480x272) matches all other models seamlessly.
"""

from __future__ import annotations

from typing import Any

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F

from dl_models_v001 import MaskedSegmentationLoss, ResUNet, UNet, probs_to_label_map
from dl_models_v002 import AttentionUNet, UNetPlusPlus


class PaddedSMPFPN(nn.Module):
    """M07: smp.FPN (mobilenet_v2, trained from scratch) with auto multiple-of-32 padding."""

    def __init__(
        self,
        encoder_name: str = "mobilenet_v2",
        num_classes: int = 3,
        decoder_pyramid_channels: int = 128,
        decoder_segmentation_channels: int = 64,
        dropout_p: float = 0.1,
    ) -> None:
        super().__init__()
        self.fpn = smp.FPN(
            encoder_name=encoder_name,
            encoder_weights=None,
            in_channels=1,
            classes=num_classes,
            decoder_pyramid_channels=decoder_pyramid_channels,
            decoder_segmentation_channels=decoder_segmentation_channels,
            decoder_dropout=dropout_p,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        pad_h = (32 - h % 32) % 32
        pad_w = (32 - w % 32) % 32
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
        out = self.fpn(x)
        return out[:, :, :h, :w]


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
    if arch == "smp_fpn":
        return PaddedSMPFPN(
            encoder_name=str(model_cfg.get("encoder_name", "mobilenet_v2")),
            num_classes=nc,
            decoder_pyramid_channels=int(model_cfg.get("decoder_pyramid_channels", 128)),
            decoder_segmentation_channels=int(model_cfg.get("decoder_segmentation_channels", 64)),
            dropout_p=dp,
        )
    raise ValueError(f"Unknown architecture: {arch}")
