"""Unit Tests v002 for C3c Deep Models (M07 FPN & M08 LightUNet).

Research use only.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch
import yaml

BASE_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = BASE_DIR / "src"
sys.path.insert(0, str(SRC_DIR))

from dl_models_v004 import MaskedSegmentationLoss, build_dl_model


class TestC3cModels(unittest.TestCase):
    def test_m07_and_m08_forward_backward_and_padded_shape(self) -> None:
        c3_cfg = yaml.safe_load((BASE_DIR / "configs" / "c3_deep_models_v003.yaml").read_text(encoding="utf-8"))
        loss_fn = MaskedSegmentationLoss(num_classes=3, ignore_index=-100, class_weights=[0.5, 1.0, 2.5])

        for mid in ("M07_FPN", "M08_LightUNet"):
            net = build_dl_model(c3_cfg["models"][mid])
            params = sum(p.numel() for p in net.parameters())
            if mid == "M08_LightUNet":
                self.assertEqual(params, 274659)

            x = torch.randn(2, 1, 160, 160)
            y = torch.randint(0, 3, (2, 160, 160), dtype=torch.long)
            y[:, :16, :] = -100
            out = net(x)
            self.assertEqual(tuple(out.shape), (2, 3, 160, 160))
            loss = loss_fn(out, y)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()

            net.eval()
            with torch.no_grad():
                out_full = net(torch.randn(1, 1, 480, 272))
            self.assertEqual(tuple(out_full.shape), (1, 3, 480, 272))
            print(f"{mid} params={params}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
