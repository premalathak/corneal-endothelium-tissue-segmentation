"""Unit tests for C4 hybrid models (H02 DualHeadResUNet, H03 RAG refinement, H04 BoundaryTopoLoss & TTA).

Research use only.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "src"))

from hybrid_models_v001 import (
    BoundaryTopoLoss,
    DualHeadLoss,
    DualHeadResUNet,
    compute_normalized_cell_distance_target,
    dual_head_to_label_map,
    h03_rag_refine,
    predict_4way_tta,
)
from dl_models_v002 import AttentionUNet


class TestC4Hybrids(unittest.TestCase):
    def test_h02_dual_head_forward_loss_and_decode(self) -> None:
        net = DualHeadResUNet(in_channels=1, num_classes=3, base_channels=16, dropout_p=0.10)
        x = torch.randn(2, 1, 96, 96)
        seg_logits, dist_pred = net(x)
        self.assertEqual(tuple(seg_logits.shape), (2, 3, 96, 96))
        self.assertEqual(tuple(dist_pred.shape), (2, 96, 96))
        self.assertGreaterEqual(float(dist_pred.min().item()), 0.0)
        self.assertLessEqual(float(dist_pred.max().item()), 1.0)

        # Synthetic 2-cell target mask with border class 2 and ignore -100
        tgt = np.ones((96, 96), dtype=np.int64)
        tgt[:, 46:50] = 2
        tgt[:4, :] = -100
        dist_np = compute_normalized_cell_distance_target(tgt)
        self.assertEqual(dist_np.shape, (96, 96))
        self.assertGreater(float(dist_np.max()), 0.9)
        self.assertEqual(float(dist_np[0, 0]), 0.0)

        yb = torch.from_numpy(tgt).unsqueeze(0).expand(2, -1, -1).clone()
        db = torch.from_numpy(dist_np).unsqueeze(0).expand(2, -1, -1).clone()
        crit = DualHeadLoss()
        loss = crit(seg_logits, dist_pred, yb, db)
        loss.backward()
        self.assertGreater(float(loss.item()), 0.0)

        probs = torch.softmax(seg_logits[0].detach(), dim=0).numpy()
        lbl, ign = dual_head_to_label_map(
            probs,
            dist_np,
            {"bg_prob_threshold": 0.5, "interior_prob_threshold": 0.35, "min_peak_distance_px": 9, "peak_threshold_rel": 0.2, "compactness": 0.01, "min_tissue_pixels": 100},
            {"seed_int_weight": 0.45, "seed_dist_weight": 0.55, "dist_core_threshold": 0.30},
        )
        self.assertEqual(lbl.shape, (96, 96))
        self.assertEqual(ign.shape, (96, 96))

    def test_h03_rag_merge_and_split(self) -> None:
        h, w = 80, 80
        probs = np.zeros((3, h, w), dtype=np.float32)
        probs[1] = 0.85
        probs[2] = 0.10
        # Draw strong border around y=40 to split top/bottom halves cleanly
        probs[2, 39:41, :] = 0.85
        probs[1, 39:41, :] = 0.10
        pre_u8 = np.full((h, w), 160, dtype=np.uint8)
        pre_u8[39:41, :] = 40

        lbl, ign, fused = h03_rag_refine(
            probs,
            pre_u8,
            {"bg_prob_threshold": 0.5, "interior_prob_threshold": 0.35, "min_peak_distance_px": 9, "peak_threshold_rel": 0.2, "compactness": 0.01, "min_tissue_pixels": 100},
            alpha_ridge=0.25,
            tau_merge=0.20,
            split_area_factor=1.80,
        )
        self.assertEqual(lbl.shape, (h, w))
        self.assertFalse(np.any(ign))
        self.assertGreaterEqual(int(lbl.max()), 1)
        self.assertEqual(fused.shape, (h, w))

    def test_h04_boundary_topo_loss_and_4way_tta(self) -> None:
        net = AttentionUNet(in_channels=1, num_classes=3, base_channels=16, dropout_p=0.10)
        x = torch.randn(2, 1, 96, 96)
        logits = net(x)
        tgt = torch.ones((2, 96, 96), dtype=torch.long)
        tgt[:, 46:49, :] = 2
        tgt[:, :5, :] = -100
        crit = BoundaryTopoLoss()
        loss = crit(logits, tgt)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))

        net.eval()
        tta_p = predict_4way_tta(net, x[:1], 80, 80)
        self.assertEqual(tta_p.shape, (4, 3, 80, 80))
        np.testing.assert_allclose(tta_p.sum(axis=1), np.ones((4, 80, 80), dtype=np.float32), atol=1e-4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
