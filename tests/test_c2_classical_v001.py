"""Unit Tests for C2 Classical Models M01 and M02.

Research use only.
"""

from __future__ import annotations

import csv
import sys
import unittest
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = BASE_DIR / "src"
sys.path.insert(0, str(SRC_DIR))

from classical_models_v001 import (
    build_artifact_ignore_mask,
    run_m01_ridge_watershed,
    run_m02_adaptive_watershed,
)
from morphometry_v001 import analyze_label_map


def make_synthetic_endothelium_image(h: int = 160, w: int = 160) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    # Periodic hexagonal-like bright cell interiors with dark borders
    p1 = np.cos(2.0 * np.pi * xx / 22.0)
    p2 = np.cos(2.0 * np.pi * (0.5 * xx + 0.866 * yy) / 22.0)
    p3 = np.cos(2.0 * np.pi * (-0.5 * xx + 0.866 * yy) / 22.0)
    val = 140.0 + 45.0 * (p1 + p2 + p3) / 3.0
    return np.clip(val, 0, 255).astype(np.uint8)


class TestC2ClassicalModels(unittest.TestCase):
    def test_m01_and_m02_outputs_and_morphometry(self) -> None:
        img = make_synthetic_endothelium_image()
        ign = build_artifact_ignore_mask(img, {"enabled": True})
        out1 = run_m01_ridge_watershed(img, ign, {"ridge_type": "sato", "min_peak_distance_px": 9})
        out2 = run_m02_adaptive_watershed(img, ign, {"adaptive_block_size": 25, "adaptive_offset": -4.0})

        for out in (out1, out2):
            self.assertEqual(out.label_map.shape, img.shape)
            self.assertEqual(out.evidence_map.shape, img.shape)
            self.assertGreaterEqual(float(out.evidence_map.min()), 0.0)
            self.assertLessEqual(float(out.evidence_map.max()), 1.0)
            self.assertFalse(out.uncertainty_available)
            morph = analyze_label_map(out.label_map, ignore_mask=out.ignore_mask, min_valid_cells=5)
            self.assertGreater(morph.n_valid, 10)
            self.assertIsNotNone(morph.cv_pct)
            self.assertIsNotNone(morph.hex_pct)

    def test_c2_tables_contain_no_test_split(self) -> None:
        for fname in ("c2_M01_train_val_v001.csv", "c2_M02_train_val_v001.csv"):
            p = BASE_DIR / "outputs" / "tables" / fname
            if not p.exists():
                self.skipTest(f"{fname} not generated yet")
            with open(p, "r", encoding="utf-8") as f:
                splits = {row["split"] for row in csv.DictReader(f)}
            self.assertEqual(splits, {"train", "val"})
            self.assertNotIn("test", splits)


if __name__ == "__main__":
    unittest.main(verbosity=2)
