"""Read-back Verification of outputs/excel/model_comparison_v001.xlsx vs Saved CSVs.

Research use only.
"""

from __future__ import annotations

import csv
import math
import sys
import unittest
from pathlib import Path

import openpyxl

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "src"))

from c5_freeze_and_eval_test_v001 import ALL_MODELS


class TestC5VerifyExcel(unittest.TestCase):
    def test_excel_matches_csvs_and_selection_counts(self) -> None:
        xlsx_path = BASE_DIR / "outputs" / "excel" / "model_comparison_v001.xlsx"
        self.assertTrue(xlsx_path.exists(), f"Missing Excel: {xlsx_path}")

        wb = openpyxl.load_workbook(xlsx_path, data_only=False)
        expected_tabs = ["README", "Parameters", *ALL_MODELS, "Model_Selection"]
        self.assertEqual(wb.sheetnames, expected_tabs)

        max_abs_diff = 0.0
        tables_dir = BASE_DIR / "outputs" / "tables"

        for mid in ALL_MODELS:
            ws = wb[mid]
            csv_path = tables_dir / f"c5_{mid}_all_v001.csv"
            with open(csv_path, "r", encoding="utf-8", newline="") as f:
                csv_rows = list(csv.DictReader(f))
            self.assertEqual(len(csv_rows), 385)
            cols = list(csv_rows[0].keys())

            # Header at row 8 (1-based), rows 9..393
            xl_headers = [ws.cell(8, c_i + 1).value for c_i in range(len(cols))]
            self.assertEqual(xl_headers, cols, f"Header mismatch on {mid}")

            split_counts = {"test": 0, "val": 0, "train": 0}
            for r_i, crec in enumerate(csv_rows):
                xl_row = 9 + r_i
                split_counts[crec["split"]] += 1
                for c_i, cname in enumerate(cols):
                    xl_val = ws.cell(xl_row, c_i + 1).value
                    c_raw = crec[cname]
                    if c_raw == "" or c_raw is None:
                        self.assertIsNone(xl_val, f"Expected blank in {mid} row {xl_row} col {cname}, got {xl_val}")
                    elif cname in ("model_id", "image_id", "image_filename", "split", "quality_tier", "orig_status", "pred_status", "pred_npz", "ecd_is_relative"):
                        self.assertEqual(str(xl_val), str(c_raw), f"Str mismatch {mid} {xl_row} {cname}")
                    else:
                        diff = abs(float(xl_val) - float(c_raw))
                        if not math.isnan(diff):
                            max_abs_diff = max(max_abs_diff, diff)
                        self.assertLessEqual(diff, 1e-6, f"Num mismatch {mid} {xl_row} {cname}: {xl_val} vs {c_raw}")

            self.assertEqual(split_counts, {"test": 57, "val": 57, "train": 271}, f"Split counts bad for {mid}")

        # Verify Model_Selection recomputed from CSVs
        ws_ms = wb["Model_Selection"]
        with open(tables_dir / "c5_model_selection_test_v001.csv", "r", encoding="utf-8", newline="") as f:
            test_sel_rows = list(csv.DictReader(f))
        self.assertEqual(len(test_sel_rows), 12)

        for idx, trow in enumerate(test_sel_rows):
            xl_r = 6 + idx  # header at row 5 (1-based)
            mid = ws_ms.cell(xl_r, 2).value
            self.assertEqual(mid, trow["model_id"])

            # Fresh recomputation directly from model CSV
            with open(tables_dir / f"c5_{mid}_all_v001.csv", "r", encoding="utf-8", newline="") as mf:
                ok_test = [r for r in csv.DictReader(mf) if r["split"] == "test" and r["orig_status"] == "ok"]
            recomp_all3 = sum(1 for r in ok_test if r["all3_within_std"] == "1")
            recomp_ecd = sum(1 for r in ok_test if r["ecd_within_std"] == "1")
            recomp_cv = sum(1 for r in ok_test if r["cv_within_std"] == "1")
            recomp_hex = sum(1 for r in ok_test if r["hex_within_std"] == "1")
            recomp_num = sum(1 for r in ok_test if r["num_within_std"] == "1")

            self.assertEqual(int(ws_ms.cell(xl_r, 6).value), recomp_all3)
            self.assertEqual(int(ws_ms.cell(xl_r, 9).value), recomp_ecd)
            self.assertEqual(int(ws_ms.cell(xl_r, 12).value), recomp_cv)
            self.assertEqual(int(ws_ms.cell(xl_r, 15).value), recomp_hex)
            self.assertEqual(int(ws_ms.cell(xl_r, 18).value), recomp_num)

        print(f"VERIFIED Excel workbook OK: 15 tabs, 12x385 rows, max_abs_diff={max_abs_diff:.3e}", flush=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
