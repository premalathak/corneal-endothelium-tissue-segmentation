"""Unit Tests for C3 Deep Models, Loss, Dataset, and Decoder.

Research use only.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

BASE_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = BASE_DIR / "src"
sys.path.insert(0, str(SRC_DIR))

from dl_models_v001 import MaskedSegmentationLoss, build_dl_model, probs_to_label_map
from morphometry_v001 import analyze_label_map


class TestC3DeepModels(unittest.TestCase):
    def test_m03_and_m04_forward_and_loss(self) -> None:
        loss_fn = MaskedSegmentationLoss(num_classes=3, ignore_index=-100, class_weights=[0.5, 1.0, 2.5])
        x = torch.randn(2, 1, 160, 160)
        y = torch.randint(0, 3, (2, 160, 160), dtype=torch.long)
        y[:, :20, :] = -100

        for arch in ("unet", "res_unet"):
            net = build_dl_model({"arch": arch, "base_channels": 16, "dropout_p": 0.1, "num_classes": 3})
            out = net(x)
            self.assertEqual(tuple(out.shape), (2, 3, 160, 160))
            loss = loss_fn(out, y)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()

    def test_probs_to_label_map_and_morphometry(self) -> None:
        h, w = 160, 160
        yy, xx = np.mgrid[0:h, 0:w]
        p1 = np.cos(2.0 * np.pi * xx / 22.0)
        p2 = np.cos(2.0 * np.pi * (0.5 * xx + 0.866 * yy) / 22.0)
        p3 = np.cos(2.0 * np.pi * (-0.5 * xx + 0.866 * yy) / 22.0)
        int_score = np.clip(0.5 + 0.45 * (p1 + p2 + p3) / 3.0, 0.05, 0.90)
        probs = np.zeros((3, h, w), dtype=np.float32)
        probs[1] = int_score
        probs[2] = 1.0 - int_score - 0.02
        probs[0] = 0.02

        lbl, ign = probs_to_label_map(probs, {"min_peak_distance_px": 9, "min_tissue_pixels": 400})
        morph = analyze_label_map(lbl, ignore_mask=ign, min_valid_cells=5)
        self.assertGreater(morph.n_valid, 10)
        self.assertIsNotNone(morph.cv_pct)
        self.assertIsNotNone(morph.hex_pct)


if __name__ == "__main__":
    unittest.main(verbosity=2)
