"""Verification unit tests for Phase C6 Explainability outputs.

Research use only.
"""

from __future__ import annotations

import csv
import json
import sys
import unittest
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "src"))

from c5_freeze_and_eval_test_v001 import ALL_MODELS


class TestC6Explainability(unittest.TestCase):
    def test_all_files_exist_and_raster_order_valid(self) -> None:
        sample_sel = json.loads((BASE_DIR / "outputs" / "tables" / "c1_sample_selection_v001.json").read_text(encoding="utf-8"))
        sample_ids = [s["image_id"] for s in sample_sel["selected_samples"]]
        self.assertEqual(sample_ids, ["72033", "72204", "72385"])

        xai_root = BASE_DIR / "outputs" / "explainability"
        comb_dir = xai_root / "_combined"

        # 3 combined PNG + PDF
        for iid in sample_ids:
            png = comb_dir / f"combined_{iid}_v001.png"
            pdf = comb_dir / f"combined_{iid}_v001.pdf"
            self.assertTrue(png.exists() and png.stat().st_size > 10000, f"Missing/empty combined PNG: {png}")
            self.assertTrue(pdf.exists() and pdf.stat().st_size > 10000, f"Missing/empty combined PDF: {pdf}")

        # Deletion table: 12 models x 3 images x 2 fractions = 72 rows
        del_csv = comb_dir / "c6_deletion_test_v001.csv"
        self.assertTrue(del_csv.exists())
        with open(del_csv, "r", encoding="utf-8", newline="") as f:
            del_rows = list(csv.DictReader(f))
        self.assertEqual(len(del_rows), 72)

        # 12 models x 3 images = 36 sets
        for mid in ALL_MODELS:
            mdir = xai_root / mid
            with open(BASE_DIR / "outputs" / "tables" / f"c5_{mid}_test_v001.csv", "r", encoding="utf-8", newline="") as tf:
                t_rows = {r["image_id"]: r for r in csv.DictReader(tf)}
            for iid in sample_ids:
                png = mdir / f"{iid}_xai_v001.png"
                pdf = mdir / f"{iid}_xai_v001.pdf"
                ccsv = mdir / f"{iid}_cells_v001.csv"
                mcsv = mdir / f"{iid}_matching_v001.csv"
                for p in (png, pdf, ccsv, mcsv):
                    self.assertTrue(p.exists() and p.stat().st_size > 0, f"Missing/empty: {p}")

                with open(ccsv, "r", encoding="utf-8", newline="") as cf:
                    crows = list(csv.DictReader(cf))
                ids = [int(r["cell_id"]) for r in crows if r["cell_id"] != ""]
                self.assertEqual(ids, list(range(1, len(ids) + 1)), f"Non-sequential raster IDs in {ccsv}")
                # Check raster monotonicity: non-decreasing (round(y, 2), round(x, 2))
                coords = [(round(float(r["centroid_y"]), 2), round(float(r["centroid_x"]), 2)) for r in crows if r["cell_id"] != ""]
                self.assertEqual(coords, sorted(coords), f"Non-raster ordering in {ccsv}")

                n_valid_csv = sum(1 for r in crows if r["valid"] == "1")
                expected_valid = int(round(float(t_rows[iid]["num_model"]))) if t_rows[iid]["num_model"] != "" else n_valid_csv
                self.assertEqual(n_valid_csv, expected_valid, f"Valid count mismatch {mid} {iid}")

        print(f"VERIFIED C6 OK: 36 model x sample XAI sets + 3 combined PNG/PDFs + 72 deletion rows", flush=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
