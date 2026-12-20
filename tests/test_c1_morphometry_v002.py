"""Unit Tests v002 for C1 Shared Morphometry, Expert Rasterizer, and Split Integrity.

Research use only.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

BASE_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = BASE_DIR / "src"
sys.path.insert(0, str(SRC_DIR))

from expert_labels_v001 import rasterize_expert_voronoi_labels
from morphometry_v001 import analyze_label_map, compute_voronoi_overlap_metrics


def make_hexagonal_mosaic(height: int, width: int, spacing: float, border_gap: float = 0.0) -> np.ndarray:
    dy = spacing * np.sqrt(3.0) / 2.0
    pts = []
    for row in range(-2, int(height / dy) + 3):
        x0 = -spacing + (0.5 * spacing if row % 2 else 0.0)
        for col in range(-2, int(width / spacing) + 3):
            pts.append([x0 + col * spacing, row * dy])
    pts_arr = np.asarray(pts, dtype=np.float64)
    yy, xx = np.mgrid[0:height, 0:width]
    grid = np.column_stack((xx.ravel(), yy.ravel()))
    dists, idxs = cKDTree(pts_arr).query(grid, k=2)
    lbl = (idxs[:, 0] + 1).reshape(height, width).astype(np.int32)
    if border_gap > 0.0:
        lbl[(dists[:, 1] - dists[:, 0]).reshape(height, width) <= border_gap] = 0
    return lbl


def make_jittered_corneal_points(height: int, width: int, spacing: float, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    dy = spacing * np.sqrt(3.0) / 2.0
    pts = []
    for row in range(1, int((height - 15) / dy)):
        x0 = 15.0 + (0.5 * spacing if row % 2 else 0.0)
        for col in range(0, int((width - 30) / spacing)):
            px = x0 + col * spacing + rng.uniform(-0.18 * spacing, 0.18 * spacing)
            py = 15.0 + row * dy + rng.uniform(-0.18 * spacing, 0.18 * spacing)
            pts.append([px, py])
    return np.asarray(pts, dtype=np.float64)


class TestC1MorphometryAndSplits(unittest.TestCase):
    def test_perfect_hexagonal_honeycomb_no_gap_exact_ecd(self) -> None:
        spacing = 24.0
        lbl = make_hexagonal_mosaic(300, 300, spacing=spacing, border_gap=0.0)
        res = analyze_label_map(lbl, pixel_scale_um=1.0, rag_dilation_px=0, min_valid_cells=10)
        theo_area = (np.sqrt(3.0) / 2.0) * (spacing ** 2)
        theo_ecd_mm2 = 1e6 / theo_area
        self.assertGreaterEqual(res.n_valid, 50)
        self.assertAlmostEqual(res.hex_pct, 100.0, places=2)
        self.assertEqual(res.pct_nbr_6, 100.0)
        self.assertLess(res.cv_pct, 3.0)
        rel_err = abs(res.ecd_valid_area_mm2 - theo_ecd_mm2) / theo_ecd_mm2
        self.assertLess(rel_err, 0.01)

    def test_perfect_hexagonal_honeycomb_with_1px_border(self) -> None:
        spacing = 24.0
        lbl = make_hexagonal_mosaic(300, 300, spacing=spacing, border_gap=1.0)
        res = analyze_label_map(lbl, pixel_scale_um=1.0, rag_dilation_px=2, min_valid_cells=10)
        self.assertGreaterEqual(res.n_valid, 50)
        self.assertAlmostEqual(res.hex_pct, 100.0, places=2)
        self.assertEqual(res.pct_nbr_4, 0.0)
        self.assertEqual(res.pct_nbr_5, 0.0)
        self.assertEqual(res.pct_nbr_7, 0.0)
        self.assertEqual(res.pct_nbr_8plus, 0.0)
        self.assertLess(res.cv_pct, 3.0)

    def test_rescaled_honeycomb_invariance(self) -> None:
        spacing = 24.0
        lbl_1x = make_hexagonal_mosaic(300, 300, spacing=spacing, border_gap=0.0)
        lbl_2x = make_hexagonal_mosaic(600, 600, spacing=spacing * 2.0, border_gap=0.0)
        res_1x = analyze_label_map(lbl_1x, pixel_scale_um=1.0, rag_dilation_px=0, border_width_px=1)
        res_2x = analyze_label_map(lbl_2x, pixel_scale_um=0.5, rag_dilation_px=0, border_width_px=2, min_cell_area_px=60)
        self.assertAlmostEqual(res_1x.hex_pct, 100.0, places=2)
        self.assertAlmostEqual(res_2x.hex_pct, 100.0, places=2)
        self.assertLess(abs(res_1x.ecd_valid_area_mm2 - res_2x.ecd_valid_area_mm2) / res_1x.ecd_valid_area_mm2, 0.01)

    def test_jittered_voronoi_and_raster_order(self) -> None:
        pts = make_jittered_corneal_points(300, 300, spacing=22.0, seed=42)
        lbl, ign = rasterize_expert_voronoi_labels(pts, 300, 300, max_radius_factor=1.25)
        res = analyze_label_map(lbl, pixel_scale_um=None, ignore_mask=ign, rag_dilation_px=2)
        self.assertTrue(res.ecd_is_relative)
        self.assertIsNone(res.ecd_valid_area_mm2)
        self.assertGreater(res.n_valid, 50)
        self.assertGreater(res.cv_pct, 0.0)
        self.assertAlmostEqual(
            res.pct_nbr_4 + res.pct_nbr_5 + res.pct_nbr_6 + res.pct_nbr_7 + res.pct_nbr_8plus,
            100.0,
            places=2,
        )
        centroids = [(round(c.centroid_y, 2), round(c.centroid_x, 2)) for c in res.cells]
        self.assertEqual(centroids, sorted(centroids))
        ov = compute_voronoi_overlap_metrics(res.valid_label_map, res.raster_label_map)
        self.assertEqual(ov["dice"], 1.0)
        self.assertEqual(ov["matched_f1"], 1.0)

    def test_ignore_mask_and_border_exclusion(self) -> None:
        lbl = make_hexagonal_mosaic(240, 240, spacing=24.0, border_gap=1.0)
        ign = np.zeros_like(lbl, dtype=bool)
        ign[100:140, 100:140] = True
        res_full = analyze_label_map(lbl, rag_dilation_px=2)
        res_ign = analyze_label_map(lbl, ignore_mask=ign, rag_dilation_px=2)
        self.assertLess(res_ign.n_valid, res_full.n_valid)
        self.assertGreater(res_ign.excluded_cell_count, res_full.excluded_cell_count)

    def test_splits_disjoint_and_counts(self) -> None:
        manifest_path = BASE_DIR / "outputs" / "tables" / "split_manifest_v001.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertTrue(manifest["disjoint_report"]["disjoint_verified"])
        counts = manifest["disjoint_report"]["split_counts"]
        self.assertEqual(counts["train"] + counts["val"] + counts["test"], 385)


if __name__ == "__main__":
    unittest.main(verbosity=2)
