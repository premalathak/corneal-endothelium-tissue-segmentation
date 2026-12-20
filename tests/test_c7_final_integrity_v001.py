"""Phase C7 Final Integrity Verification Unit Tests.

Research use only.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


class TestC7FinalIntegrity(unittest.TestCase):
    def test_manifest_diff_zero_and_rerun_identical_and_report_present(self) -> None:
        diff_p = BASE_DIR / "reports" / "manifest_diff_v001.json"
        self.assertTrue(diff_p.exists())
        diff = json.loads(diff_p.read_text(encoding="utf-8"))
        self.assertTrue(diff["identical_zero_diff"], f"Existing folder changed: {diff}")
        self.assertEqual(diff["added_count"], 0)
        self.assertEqual(diff["deleted_count"], 0)
        self.assertEqual(diff["changed_count"], 0)
        self.assertEqual(diff["before_total_files"], diff["after_total_files"])

        rr_p = BASE_DIR / "outputs" / "verification_rerun" / "run_v001" / "c7_rerun_verification_v001.json"
        self.assertTrue(rr_p.exists())
        rr = json.loads(rr_p.read_text(encoding="utf-8"))
        self.assertEqual(rr["models_verified"], 12)
        self.assertEqual(rr["test_rows_per_model"], 57)
        self.assertTrue(rr["label_maps_bitwise_identical"])
        self.assertTrue(rr["ranks_and_counts_identical"])
        self.assertEqual(rr["max_numeric_diff_vs_c5_excluding_runtime"], 0.0)

        rep = BASE_DIR / "reports" / "model_comparison_report.md"
        self.assertTrue(rep.exists() and rep.stat().st_size > 2000)
        nf = BASE_DIR / "reports" / "new_files_manifest_v001.csv"
        self.assertTrue(nf.exists() and nf.stat().st_size > 1000)
        print(f"VERIFIED C7 OK: Corneal={diff['after_total_files']} files untouched, 12x57 rerun diff=0.0", flush=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
