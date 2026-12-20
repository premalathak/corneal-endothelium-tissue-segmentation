"""Unit Tests for C3b Deep Models (M05 AttentionUNet & M06 UNetPlusPlus).

Research use only.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

BASE_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = BASE_DIR / "src"
sys.path.insert(0, str(SRC_DIR))

from dl_models_v002 import MaskedSegmentationLoss, build_dl_model


class TestC3bModels(unittest.TestCase):
    def test_m05_and_m06_forward_backward_and_padded_shape(self) -> None:
        loss_fn = MaskedSegmentationLoss(num_classes=3, ignore_index=-100, class_weights=[0.5, 1.0, 2.5])
        for arch, bc in [("attention_unet", 16), ("unet_plusplus", 14)]:
            net = build_dl_model({"arch": arch, "base_channels": bc, "dropout_p": 0.1, "num_classes": 3})
            params = sum(p.numel() for p in net.parameters())
            self.assertGreater(params, 100_000)

            x = torch.randn(2, 1, 160, 160)
            y = torch.randint(0, 3, (2, 160, 160), dtype=torch.long)
            y[:, :16, :] = -100
            out = net(x)
            self.assertEqual(tuple(out.shape), (2, 3, 160, 160))
            loss = loss_fn(out, y)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()

            # Also verify full padded image inference shape (480x272)
            with torch.no_grad():
                out_full = net(torch.randn(1, 1, 480, 272))
            self.assertEqual(tuple(out_full.shape), (1, 3, 480, 272))
            print(f"{arch} (bc={bc}) params={params}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
