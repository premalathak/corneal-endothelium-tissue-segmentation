"""Deep Segmentation Architectures v003 (M03-M08), Masked Loss, and Common Watershed Decoder.

Research use only.
M07_FPN uses segmentation_models_pytorch.FPN with encoder_weights=None (trained from scratch).
M08_LightUNet uses the exact LightUNet architecture (base_channels=12, 274,659 params)
from D:\\Sankara Eye Hospital\\Corneal\\POC\\src\\dl_models.py (read-only).
"""

from __future__ import annotations

from typing import Any

import segmentation_models_pytorch as smp
import torch.nn as nn

from dl_models_v001 import MaskedSegmentationLoss, ResUNet, UNet, probs_to_label_map
from dl_models_v002 import AttentionUNet, UNetPlusPlus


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
        return smp.FPN(
            encoder_name=str(model_cfg.get("encoder_name", "mobilenet_v2")),
            encoder_weights=None,
            in_channels=1,
            classes=nc,
            decoder_pyramid_channels=int(model_cfg.get("decoder_pyramid_channels", 128)),
            decoder_segmentation_channels=int(model_cfg.get("decoder_segmentation_channels", 64)),
            decoder_dropout=dp,
        )
    raise ValueError(f"Unknown architecture: {arch}")
