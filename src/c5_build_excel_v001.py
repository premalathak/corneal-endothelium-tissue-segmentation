"""C5 Statistical Aggregation, Bootstrap CIs, McNemar Test, and Excel Workbook Builder.

Research use only.
Generates:
  outputs/tables/c5_model_selection_test_v001.csv
  outputs/tables/c5_model_selection_val_v001.csv
  outputs/excel/model_comparison_v001.xlsx (README, Parameters, 12 model tabs, Model_Selection)
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import math
import sys
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest
import xlsxwriter
import yaml

SRC_DIR = Path(__file__).resolve().parent
BASE_DIR = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))

from c3_train_and_eval_v004 import next_exclusive_path, write_csv_exclusive
from c5_freeze_and_eval_test_v001 import ALL_MODELS

RUN_ID = f"c5_excel_{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"

INT_COLS = {
    "excluded_cell_count",
    "num_within_std",
    "num_within_strict",
    "ecd_within_std",
    "ecd_within_strict",
    "cv_within_std",
    "cv_within_strict",
    "hex_within_std",
    "hex_within_strict",
    "all3_within_std",
    "all3_within_strict",
    "gt_cells_support",
    "pred_cells_support",
    "matched_cells",
}
BOOL_COLS = {"ecd_is_relative"}
STR_COLS = {"model_id", "image_id", "image_filename", "split", "quality_tier", "orig_status", "pred_status", "pred_npz"}


def _f(v: Any) -> float | None:
    if v is None or v == "":
        return None
    val = float(v)
    return None if math.isnan(val) else val


def _i(v: Any) -> int | None:
    if v is None or v == "":
        return None
    return int(round(float(v)))


def bootstrap_count_pct_ci(flags: list[int], n_boot: int = 2000, seed: int = 42) -> tuple[int, float, float, float]:
    """Bootstrap 95% CI on pass count and percentage across fixed orig_valid images."""
    n = len(flags)
    if n == 0:
        return 0, 0.0, 0.0, 0.0
    arr = np.asarray(flags, dtype=np.float64)
    cnt = int(np.sum(arr))
    pct = 100.0 * cnt / n
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_pcts = 100.0 * np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(boot_pcts, [2.5, 97.5])
    return cnt, round(pct, 2), round(float(lo), 2), round(float(hi), 2)


def compute_split_leaderboard(
    rows_by_model: dict[str, list[dict[str, Any]]],
    manifest: dict[str, Any],
    split_name: str,
    n_boot: int,
    boot_seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compute Section 6 metrics, CIs, closest-model wins, ranks, and top-2 McNemar for a split."""
    split_orig_ok: dict[str, dict[str, dict[str, Any]]] = {}
    split_all: dict[str, list[dict[str, Any]]] = {}

    for mid in ALL_MODELS:
        sp_rows = [r for r in rows_by_model[mid] if r["split"] == split_name]
        split_all[mid] = sp_rows
        split_orig_ok[mid] = {r["image_id"]: r for r in sp_rows if r["orig_status"] == "ok"}

    orig_ids = sorted(split_orig_ok[ALL_MODELS[0]].keys())
    n_orig_valid = len(orig_ids)
    n_total = len(split_all[ALL_MODELS[0]])

    # Closest-model wins across orig_valid images (ties share 1/k credit)
    closest_wins: dict[str, dict[str, float]] = {
        mid: {"ecd": 0.0, "cv": 0.0, "hex": 0.0, "overall": 0.0} for mid in ALL_MODELS
    }
    metric_col_map = {
        "ecd": "ecd_norm_err_std",
        "cv": "cv_norm_err_std",
        "hex": "hex_norm_err_std",
        "overall": "mean_norm_err_std",
    }
    for iid in orig_ids:
        for wkey, col in metric_col_map.items():
            candidates: list[tuple[str, float]] = []
            for mid in ALL_MODELS:
                val = _f(split_orig_ok[mid][iid].get(col))
                if val is not None:
                    candidates.append((mid, val))
            if not candidates:
                continue
            min_v = min(v for _, v in candidates)
            winners = [m for m, v in candidates if abs(v - min_v) <= 1e-12]
            credit = 1.0 / len(winners)
            for w in winners:
                closest_wins[w][wkey] += credit

    summary_rows: list[dict[str, Any]] = []
    for mid in ALL_MODELS:
        sp_rows = split_all[mid]
        ok_rows = [split_orig_ok[mid][iid] for iid in orig_ids]
        both_rows = [r for r in ok_rows if r.get("all3_within_std") not in (None, "")]

        # Pass flags (1 on pass, 0 on fail or invalid model prediction)
        f_all3_std = [1 if _i(r.get("all3_within_std")) == 1 else 0 for r in ok_rows]
        f_ecd_std = [1 if _i(r.get("ecd_within_std")) == 1 else 0 for r in ok_rows]
        f_cv_std = [1 if _i(r.get("cv_within_std")) == 1 else 0 for r in ok_rows]
        f_hex_std = [1 if _i(r.get("hex_within_std")) == 1 else 0 for r in ok_rows]
        f_num_std = [1 if _i(r.get("num_within_std")) == 1 else 0 for r in ok_rows]

        f_all3_str = [1 if _i(r.get("all3_within_strict")) == 1 else 0 for r in ok_rows]
        f_ecd_str = [1 if _i(r.get("ecd_within_strict")) == 1 else 0 for r in ok_rows]
        f_cv_str = [1 if _i(r.get("cv_within_strict")) == 1 else 0 for r in ok_rows]
        f_hex_str = [1 if _i(r.get("hex_within_strict")) == 1 else 0 for r in ok_rows]
        f_num_str = [1 if _i(r.get("num_within_strict")) == 1 else 0 for r in ok_rows]

        def _err_stats(pkey: str) -> tuple[float | None, float | None, float | None]:
            errs = [_f(r.get(f"{pkey}_err")) for r in ok_rows]
            errs = [e for e in errs if e is not None]
            pcts = [_f(r.get(f"{pkey}_pct_err")) for r in ok_rows]
            pcts = [p for p in pcts if p is not None]
            mae = round(float(np.mean(np.abs(errs))), 4) if errs else None
            mape = round(float(np.mean(np.abs(pcts))), 2) if pcts else None
            bias = round(float(np.mean(errs)), 4) if errs else None
            return mae, mape, bias

        ecd_mae, ecd_mape, ecd_bias = _err_stats("ecd")
        cv_mae, cv_mape, cv_bias = _err_stats("cv")
        hex_mae, hex_mape, hex_bias = _err_stats("hex")

        def _mean_col(col: str, subset: list[dict[str, Any]]) -> float | None:
            vals = [_f(r.get(col)) for r in subset]
            vals = [v for v in vals if v is not None]
            return round(float(np.mean(vals)), 4) if vals else None

        mean_norm_err = _mean_col("mean_norm_err_std", both_rows)
        mean_dice = _mean_col("dice", ok_rows)
        mean_iou = _mean_col("iou", ok_rows)
        mean_bf1 = _mean_col("boundary_f1", ok_rows)
        mean_mf1 = _mean_col("matched_f1", ok_rows)
        mean_rt = _mean_col("runtime_sec", sp_rows)

        c_a3, p_a3, lo_a3, hi_a3 = bootstrap_count_pct_ci(f_all3_std, n_boot, boot_seed)
        c_ecd, p_ecd, lo_ecd, hi_ecd = bootstrap_count_pct_ci(f_ecd_std, n_boot, boot_seed)
        c_cv, p_cv, lo_cv, hi_cv = bootstrap_count_pct_ci(f_cv_std, n_boot, boot_seed)
        c_hex, p_hex, lo_hex, hi_hex = bootstrap_count_pct_ci(f_hex_std, n_boot, boot_seed)
        c_num, p_num, lo_num, hi_num = bootstrap_count_pct_ci(f_num_std, n_boot, boot_seed)

        cs_a3, ps_a3, los_a3, his_a3 = bootstrap_count_pct_ci(f_all3_str, n_boot, boot_seed)
        cs_ecd, ps_ecd, los_ecd, his_ecd = bootstrap_count_pct_ci(f_ecd_str, n_boot, boot_seed)
        cs_cv, ps_cv, los_cv, his_cv = bootstrap_count_pct_ci(f_cv_str, n_boot, boot_seed)
        cs_hex, ps_hex, los_hex, his_hex = bootstrap_count_pct_ci(f_hex_str, n_boot, boot_seed)
        cs_num, ps_num, los_num, his_num = bootstrap_count_pct_ci(f_num_str, n_boot, boot_seed)

        m_info = manifest["models"][mid]
        summary_rows.append(
            {
                "split": split_name,
                "model_id": mid,
                "family": m_info["family"],
                "n_total": n_total,
                "n_orig_valid": n_orig_valid,
                "n_both_valid": len(both_rows),
                "n_all3_std": c_a3,
                "pct_all3_std": p_a3,
                "ci_all3_std": f"[{lo_a3:.2f}, {hi_a3:.2f}]",
                "n_ecd_std": c_ecd,
                "pct_ecd_std": p_ecd,
                "ci_ecd_std": f"[{lo_ecd:.2f}, {hi_ecd:.2f}]",
                "n_cv_std": c_cv,
                "pct_cv_std": p_cv,
                "ci_cv_std": f"[{lo_cv:.2f}, {hi_cv:.2f}]",
                "n_hex_std": c_hex,
                "pct_hex_std": p_hex,
                "ci_hex_std": f"[{lo_hex:.2f}, {hi_hex:.2f}]",
                "n_num_std": c_num,
                "pct_num_std": p_num,
                "ci_num_std": f"[{lo_num:.2f}, {hi_num:.2f}]",
                "n_all3_strict": cs_a3,
                "pct_all3_strict": ps_a3,
                "ci_all3_strict": f"[{los_a3:.2f}, {his_a3:.2f}]",
                "n_ecd_strict": cs_ecd,
                "pct_ecd_strict": ps_ecd,
                "ci_ecd_strict": f"[{los_ecd:.2f}, {his_ecd:.2f}]",
                "n_cv_strict": cs_cv,
                "pct_cv_strict": ps_cv,
                "ci_cv_strict": f"[{los_cv:.2f}, {his_cv:.2f}]",
                "n_hex_strict": cs_hex,
                "pct_hex_strict": ps_hex,
                "ci_hex_strict": f"[{los_hex:.2f}, {his_hex:.2f}]",
                "n_num_strict": cs_num,
                "pct_num_strict": ps_num,
                "ci_num_strict": f"[{los_num:.2f}, {his_num:.2f}]",
                "closest_wins_ecd": round(closest_wins[mid]["ecd"], 2),
                "closest_wins_cv": round(closest_wins[mid]["cv"], 2),
                "closest_wins_hex": round(closest_wins[mid]["hex"], 2),
                "closest_wins_overall": round(closest_wins[mid]["overall"], 2),
                "ecd_mae": ecd_mae,
                "ecd_mape_pct": ecd_mape,
                "ecd_bias": ecd_bias,
                "cv_mae": cv_mae,
                "cv_mape_pct": cv_mape,
                "cv_bias": cv_bias,
                "hex_mae": hex_mae,
                "hex_mape_pct": hex_mape,
                "hex_bias": hex_bias,
                "mean_norm_err_std": mean_norm_err,
                "mean_dice": mean_dice,
                "mean_iou": mean_iou,
                "mean_boundary_f1": mean_bf1,
                "mean_matched_f1": mean_mf1,
                "param_count": int(m_info["param_count"]),
                "total_ckpt_bytes": int(m_info["total_ckpt_bytes"]),
                "mean_runtime_sec": mean_rt,
            }
        )

    # Sort & assign Rank by frozen protocol rule
    summary_rows.sort(
        key=lambda r: (
            -int(r["n_all3_std"]),
            float(r["mean_norm_err_std"]) if r["mean_norm_err_std"] is not None else 1e9,
            float(r["mean_runtime_sec"]) if r["mean_runtime_sec"] is not None else 1e9,
            r["model_id"],
        )
    )
    for rk, r in enumerate(summary_rows, start=1):
        r["rank"] = rk

    # Paired McNemar test between top 2 models on all3_within_std across orig_valid images
    m1 = summary_rows[0]["model_id"]
    m2 = summary_rows[1]["model_id"]
    both_pass = m1_only = m2_only = both_fail = 0
    for iid in orig_ids:
        p1 = _i(split_orig_ok[m1][iid].get("all3_within_std")) == 1
        p2 = _i(split_orig_ok[m2][iid].get("all3_within_std")) == 1
        if p1 and p2:
            both_pass += 1
        elif p1 and not p2:
            m1_only += 1
        elif not p1 and p2:
            m2_only += 1
        else:
            both_fail += 1
    disc = m1_only + m2_only
    p_val = float(binomtest(min(m1_only, m2_only), disc, 0.5, alternative="two-sided").pvalue) if disc > 0 else 1.0
    mcnemar = {
        "split": split_name,
        "rank1_model": m1,
        "rank2_model": m2,
        "n_orig_valid": n_orig_valid,
        "both_pass": both_pass,
        "rank1_only_pass": m1_only,
        "rank2_only_pass": m2_only,
        "both_fail": both_fail,
        "discordant_total": disc,
        "p_value_two_sided": round(p_val, 6),
        "significant_at_0_05": bool(p_val < 0.05),
    }
    return summary_rows, mcnemar


def _write_cell(ws: Any, row: int, col: int, val: Any, col_name: str, fmt_int: Any, fmt_flt: Any, fmt_text: Any) -> None:
    if val is None or val == "":
        return  # Leave Excel cell empty when unavailable
    if col_name in STR_COLS:
        ws.write_string(row, col, str(val), fmt_text)
    elif col_name in BOOL_COLS:
        ws.write_string(row, col, str(val), fmt_text)
    elif col_name in INT_COLS:
        ws.write_number(row, col, int(round(float(val))), fmt_int)
    else:
        try:
            fval = float(val)
            if math.isnan(fval) or math.isinf(fval):
                return
            ws.write_number(row, col, fval, fmt_flt)
        except (TypeError, ValueError):
            ws.write_string(row, col, str(val), fmt_text)


def build_excel_workbook(
    out_xlsx: Path,
    proto_cfg: dict[str, Any],
    manifest: dict[str, Any],
    rows_by_model: dict[str, list[dict[str, Any]]],
    test_lb: list[dict[str, Any]],
    test_mcnemar: dict[str, Any],
    val_lb: list[dict[str, Any]],
    val_mcnemar: dict[str, Any],
) -> None:
    wb = xlsxwriter.Workbook(str(out_xlsx), {"nan_inf_to_errors": True})

    # Shared Formats
    f_title = wb.add_format({"bold": True, "font_size": 13, "font_color": "#0F3D5E"})
    f_warn = wb.add_format({"bold": True, "font_color": "#8B0000", "bg_color": "#FFF0F0"})
    f_hdr = wb.add_format({"bold": True, "bg_color": "#1F4E78", "font_color": "#FFFFFF", "border": 1, "text_wrap": True, "valign": "vcenter"})
    f_subhdr = wb.add_format({"bold": True, "bg_color": "#D9E1F2", "border": 1})
    f_text = wb.add_format({"border": 1, "valign": "vcenter"})
    f_wrap = wb.add_format({"border": 1, "text_wrap": True, "valign": "top"})
    f_int = wb.add_format({"num_format": "#,##0", "border": 1})
    f_flt = wb.add_format({"num_format": "0.0000", "border": 1})
    f_pct = wb.add_format({"num_format": "0.00", "border": 1})
    f_best = wb.add_format({"bold": True, "bg_color": "#E2EFDA", "border": 1})

    # =========================================================================
    # Tab 1: README
    # =========================================================================
    ws_rm = wb.add_worksheet("README")
    ws_rm.set_column("A:A", 32)
    ws_rm.set_column("B:B", 110)

    readme_rows = [
        ("Project", "Corneal Endothelium Cell Segmentation Model Comparison (Research Proof-of-Concept — BIT & Sankara Eye Hospital, Bangalore)"),
        ("Notice", "RESEARCH USE ONLY. Make no clinical claims. Image-based parameters alone are not tissue suitability decisions (donor age, death-to-preservation time, storage duration, serology, slit-lamp exam, and recipient factors are not included)."),
        ("Run ID", RUN_ID),
        ("Freeze Manifest Run ID", manifest["run_id"]),
        ("Dataset Path (Read-Only)", proto_cfg["paths"]["dataset_dir"]),
        ("Dataset Audit & Splits", "385 grayscale specular microscopy images (260x477); 42,147 raw expert center points (tag in {0,1}; 4 out-of-bounds points dropped); 61 zero-cell images. Patient/eye IDs UNKNOWN -> split 70/15/15 by acquisition image_id (seed=42), stratified by quality_tier: train=271 (215 valid), val=57 (40 valid), test=57 (45 valid). Zero overlaps verified."),
        ("ECD Unit Warning", "Pixel calibration (pixel_scale_um) is UNKNOWN in SREP-18-33533B. Therefore AREA is reported in px^2 and ECD in relative units (cells per 1,000 px^2). Never interpret or report as clinical cells/mm^2."),
        ("Morphometry Definitions", "One shared morphometry module (morphometry_v001.py) evaluates expert Voronoi-proxy label maps and every model prediction identically: valid cells exclude border-touching cells (within 1 px of image boundary or ignore mask) and regions <15 px^2; valid morphometry requires >=10 valid cells; SD uses sample ddof=1; adjacency uses 2 px region dilation RAG."),
        ("Expert Original Note", "Original values compare model segmentations against Voronoi-proxy label maps reconstructed from expert centroid points (bounded at 1.25x median NN distance) via the same morphometry module; this evaluates segmentation fidelity, not morphometric formulas."),
        ("Tolerance Sets (Section 6)", "STANDARD: ECD within +-10% (rel), CV within +-10% (rel), HEX within +-5.0 pp (abs). STRICT: ECD within +-5% (rel), CV within +-5% (rel), HEX within +-2.5 pp (abs)."),
        ("Best-Model Rule", "1) Higher count of test images with all 3 parameters (ECD, CV, HEX) within STANDARD tolerance; 2) Lower mean normalised error across (ECD, CV, HEX) on test; 3) Lower mean runtime per image (s)."),
        ("Uncertainty Availability", "Deep models (M03-M08) & trainable hybrids (H02, H04) + H01/H03 provide probability uncertainty maps and per-cell interior confidence; Classical models (M01, M02) have NO uncertainty estimate (evidence map only)."),
    ]
    ws_rm.write(0, 0, "Corneal Endothelium Model Comparison Workbook", f_title)
    ws_rm.write(1, 0, "RESEARCH USE ONLY — NO CLINICAL CLAIMS", f_warn)
    r_idx = 3
    ws_rm.write(r_idx, 0, "Field", f_hdr)
    ws_rm.write(r_idx, 1, "Specification / Value", f_hdr)
    r_idx += 1
    for k, v in readme_rows:
        ws_rm.write(r_idx, 0, k, f_subhdr)
        ws_rm.write(r_idx, 1, v, f_wrap)
        r_idx += 1

    r_idx += 1
    ws_rm.write(r_idx, 0, "Frozen Model Inventory & Hashes", f_hdr)
    ws_rm.write(r_idx, 1, "Params | Checkpoints / Config SHA-256 | Train+Val CSV SHA-256", f_hdr)
    r_idx += 1
    for mid in ALL_MODELS:
        m = manifest["models"][mid]
        if m["checkpoints"]:
            ck_str = "; ".join(f"s{c['seed']}:ep{c['best_epoch']}:{c['sha256'][:16]}..." for c in m["checkpoints"])
        else:
            ck_str = f"cfg:{m.get('config_sha256', '')[:16]}..."
        ws_rm.write(r_idx, 0, mid, f_subhdr)
        ws_rm.write(r_idx, 1, f"family={m['family']} | params={m['param_count']:,} | {ck_str} | tv_csv={m['train_val_csv_sha256'][:16]}...", f_wrap)
        r_idx += 1

    # =========================================================================
    # Tab 2: Parameters
    # =========================================================================
    ws_pm = wb.add_worksheet("Parameters")
    ws_pm.set_column("A:A", 24)
    ws_pm.set_column("B:B", 26)
    ws_pm.set_column("C:C", 22)
    ws_pm.set_column("D:D", 68)
    ws_pm.set_column("E:E", 42)
    ws_pm.write(0, 0, "Morphometric & Segmentation Parameters (Section 3 & Section 6)", f_title)
    p_headers = ["Parameter", "Excel / CSV Key(s)", "Units", "Definition / Formula", "Validity & Edge Cases"]
    for c, h in enumerate(p_headers):
        ws_pm.write(2, c, h, f_hdr)
    param_defs = [
        ("NUM", "num_orig, num_model", "count", "Number of valid interior cells (area >= 15 px^2 and not touching outer image border or ignore mask within 1 px).", "Defined when tissue/valid check runs; morphometry_status='ok' if NUM >= 10."),
        ("AREA", "area_orig, area_model", "px^2", "Sum of pixel areas of all NUM valid cells.", "Empty if calibrated mm^2 unknown (pixel_scale_um=null)."),
        ("ECD", "ecd_orig, ecd_model", "cells / 1,000 px^2", "Endothelial cell density over analysed valid cell area: ECD = (NUM / AREA) * 1000.", "Relative density only (calibration UNKNOWN). Blank when AREA = 0."),
        ("AVE", "ave_orig, ave_model", "px^2", "Mean cell area = AREA / NUM.", "Blank when NUM < 10."),
        ("SD", "sd_orig, sd_model", "px^2", "Sample standard deviation of valid cell areas (ddof = 1): sqrt(sum((A_i - AVE)^2) / (NUM - 1)).", "Blank when NUM < 10."),
        ("CV", "cv_orig, cv_model", "%", "Coefficient of variation (polymegathism) = (SD / AVE) * 100.", "Blank when NUM < 10 or AVE = 0."),
        ("HEX", "hex_orig, hex_model", "%", "Hexagonality (pleomorphism) = percentage of valid cells with exactly 6 RAG neighbours.", "RAG built via 2 px binary dilation across <=2.5 px gaps."),
        ("Neighbour Distribution", "pct_nbr_{4,5,6,7,8plus}", "%", "Percentage of valid cells with 4, 5, 6, 7, or >=8 neighbours in the Region Adjacency Graph.", "Computed over NUM valid cells."),
        ("Area Distribution", "area_{min,p10,p50,p90,max}", "px^2", "Minimum, 10th, 50th (median), 90th percentile, and maximum valid cell area.", "Blank when NUM < 10."),
        ("Excluded Cells", "excluded_cell_count, excluded_area_fraction", "count / fraction", "Count of border-touching or <15 px^2 objects, and their pixel area divided by total foreground area.", "Tracked per image."),
        ("Overlap Quality", "dice, iou, boundary_f1, matched_{precision,recall,f1}", "ratio [0,1]", "Pixel Dice/IoU, contour Boundary F1 (tolerance = 2.0 px), and object-level Matched F1 (cell IoU >= 0.50) vs expert Voronoi proxy.", "Also includes centroid point P/R/F1 vs raw clicks."),
        ("Runtime & Model Size", "runtime_sec, param_count", "seconds / params", "End-to-end CPU wall-clock inference + post-processing + morphometry time per image, and trainable parameter count.", "Measured on single local workstation (4 CPU threads)."),
        ("Error & Normalised Error", "{p}_err, {p}_pct_err, {p}_norm_err_std", "native / % / ratio", "err = model - orig; pct_err = (err / |orig|) * 100; norm_err_std = abs_or_rel_err / standard_tolerance.", "Blank when either orig or model is unavailable."),
        ("Tolerance Flags", "all3_within_std, all3_within_strict", "0 or 1", "1 iff ECD, CV, and HEX are all simultaneously within STANDARD (+-10%, +-10%, +-5 pp) or STRICT (+-5%, +-5%, +-2.5 pp).", "Blank when orig_status != 'ok' or model invalid."),
    ]
    for idx, row_t in enumerate(param_defs, start=3):
        for c, txt in enumerate(row_t):
            ws_pm.write(idx, c, txt, f_wrap)

    # =========================================================================
    # Tabs 3..14: One tab per model (exact names <= 29 chars)
    # =========================================================================
    test_lb_by_id = {r["model_id"]: r for r in test_lb}
    for mid in ALL_MODELS:
        ws = wb.add_worksheet(mid)
        rows = rows_by_model[mid]
        cols = list(rows[0].keys())
        m_summ = test_lb_by_id[mid]

        ws.write(0, 0, f"{mid} — Per-Image Comparison & Test Summary (Research use only)", f_title)
        ws.write(1, 0, f"Family: {m_summ['family']} | Parameters: {m_summ['param_count']:,} | Checkpoint Bytes: {m_summ['total_ckpt_bytes']:,} | Splits: test={m_summ['n_total']}, val=57, train=271 (Total=385)", f_subhdr)

        # Summary block rows 2..5 (0-indexed: row 2 header, row 3..5 metrics)
        sum_hdrs = ["Test Metric (orig_valid)", "MAE", "MAPE (%)", "Bias (model - orig)", "Within STANDARD", "Test Overall", "Value"]
        for c, h in enumerate(sum_hdrs):
            ws.write(2, c, h, f_hdr)
        sum_lines = [
            ("ECD (cells/1,000 px^2)", m_summ["ecd_mae"], m_summ["ecd_mape_pct"], m_summ["ecd_bias"], f"{m_summ['n_ecd_std']}/{m_summ['n_orig_valid']} ({m_summ['pct_ecd_std']:.2f}%)", "All-3 Within STANDARD", f"{m_summ['n_all3_std']}/{m_summ['n_orig_valid']} ({m_summ['pct_all3_std']:.2f}%)"),
            ("CV (%)", m_summ["cv_mae"], m_summ["cv_mape_pct"], m_summ["cv_bias"], f"{m_summ['n_cv_std']}/{m_summ['n_orig_valid']} ({m_summ['pct_cv_std']:.2f}%)", "Mean Norm Err / Dice", f"{m_summ['mean_norm_err_std']} / {m_summ['mean_dice']}"),
            ("HEX (%)", m_summ["hex_mae"], m_summ["hex_mape_pct"], m_summ["hex_bias"], f"{m_summ['n_hex_std']}/{m_summ['n_orig_valid']} ({m_summ['pct_hex_std']:.2f}%)", "Matched F1 / Runtime (s)", f"{m_summ['mean_matched_f1']} / {m_summ['mean_runtime_sec']}"),
        ]
        for r_off, sl in enumerate(sum_lines, start=3):
            ws.write(r_off, 0, sl[0], f_subhdr)
            for c_num in (1, 2, 3):
                if sl[c_num] is not None:
                    ws.write_number(r_off, c_num, float(sl[c_num]), f_flt)
            ws.write(r_off, 4, sl[4], f_text)
            ws.write(r_off, 5, sl[5], f_subhdr)
            ws.write(r_off, 6, str(sl[6]), f_text)

        # Data table header at row index 7 (Excel row 8), rows at index 8..392 (Excel rows 9..393)
        hdr_row = 7
        for c_idx, cname in enumerate(cols):
            ws.write(hdr_row, c_idx, cname, f_hdr)
        ws.freeze_panes(hdr_row + 1, 4)

        for r_off, rec in enumerate(rows):
            r_excel = hdr_row + 1 + r_off
            for c_idx, cname in enumerate(cols):
                _write_cell(ws, r_excel, c_idx, rec.get(cname), cname, f_int, f_flt, f_text)

        ws.set_column(0, 3, 18)
        ws.set_column(4, len(cols) - 1, 13)

    # =========================================================================
    # Last Tab: Model_Selection
    # =========================================================================
    ws_ms = wb.add_worksheet("Model_Selection")
    ws_ms.write(0, 0, "Final Model Selection & Statistical Comparison (Research use only)", f_title)
    ws_ms.write(1, 0, "Ranking Rule: 1) Higher All-3 Within STANDARD on Test (n=45 valid); 2) Lower Mean Normalised Error; 3) Lower Runtime/img. Choice depends on tolerances and dataset.", f_warn)

    ms_cols = [
        ("rank", "Rank", "int"),
        ("model_id", "Model ID", "str"),
        ("family", "Family", "str"),
        ("n_orig_valid", "Orig Valid", "int"),
        ("n_both_valid", "Both Valid", "int"),
        ("n_all3_std", "All-3 Std (N)", "int"),
        ("pct_all3_std", "All-3 Std (%)", "pct"),
        ("ci_all3_std", "All-3 Std 95% CI", "str"),
        ("n_ecd_std", "ECD Std (N)", "int"),
        ("pct_ecd_std", "ECD Std (%)", "pct"),
        ("ci_ecd_std", "ECD Std 95% CI", "str"),
        ("n_cv_std", "CV Std (N)", "int"),
        ("pct_cv_std", "CV Std (%)", "pct"),
        ("ci_cv_std", "CV Std 95% CI", "str"),
        ("n_hex_std", "HEX Std (N)", "int"),
        ("pct_hex_std", "HEX Std (%)", "pct"),
        ("ci_hex_std", "HEX Std 95% CI", "str"),
        ("n_num_std", "NUM Std (N)", "int"),
        ("pct_num_std", "NUM Std (%)", "pct"),
        ("ci_num_std", "NUM Std 95% CI", "str"),
        ("n_all3_strict", "All-3 Strict (N)", "int"),
        ("pct_all3_strict", "All-3 Strict (%)", "pct"),
        ("ci_all3_strict", "All-3 Strict 95% CI", "str"),
        ("n_ecd_strict", "ECD Strict (N)", "int"),
        ("n_cv_strict", "CV Strict (N)", "int"),
        ("n_hex_strict", "HEX Strict (N)", "int"),
        ("closest_wins_ecd", "Closest ECD", "pct"),
        ("closest_wins_cv", "Closest CV", "pct"),
        ("closest_wins_hex", "Closest HEX", "pct"),
        ("closest_wins_overall", "Closest Overall", "pct"),
        ("ecd_mae", "ECD MAE", "flt"),
        ("ecd_mape_pct", "ECD MAPE %", "pct"),
        ("ecd_bias", "ECD Bias", "flt"),
        ("cv_mae", "CV MAE", "flt"),
        ("cv_mape_pct", "CV MAPE %", "pct"),
        ("cv_bias", "CV Bias", "flt"),
        ("hex_mae", "HEX MAE", "flt"),
        ("hex_bias", "HEX Bias", "flt"),
        ("mean_norm_err_std", "Mean Norm Err", "flt"),
        ("mean_dice", "Mean Dice", "flt"),
        ("mean_iou", "Mean IoU", "flt"),
        ("mean_boundary_f1", "Boundary F1", "flt"),
        ("mean_matched_f1", "Matched F1", "flt"),
        ("param_count", "Params", "int"),
        ("mean_runtime_sec", "Runtime/img (s)", "flt"),
    ]

    def _write_leaderboard_block(start_row: int, title: str, lb: list[dict[str, Any]], mcn: dict[str, Any]) -> int:
        ws_ms.write(start_row, 0, title, f_title)
        h_r = start_row + 1
        for c_i, (_, label, _) in enumerate(ms_cols):
            ws_ms.write(h_r, c_i, label, f_hdr)
        for i, row_d in enumerate(lb):
            rr = h_r + 1 + i
            for c_i, (key, _, typ) in enumerate(ms_cols):
                v = row_d.get(key)
                if v is None:
                    continue
                fmt = f_best if (row_d["rank"] == 1 and key in ("rank", "model_id")) else (
                    f_int if typ == "int" else (f_pct if typ == "pct" else (f_flt if typ == "flt" else f_text))
                )
                if typ == "int":
                    ws_ms.write_number(rr, c_i, int(v), fmt)
                elif typ in ("pct", "flt"):
                    ws_ms.write_number(rr, c_i, float(v), fmt)
                else:
                    ws_ms.write_string(rr, c_i, str(v), fmt)

        # McNemar sub-table
        mc_row = h_r + 1 + len(lb) + 1
        ws_ms.write(mc_row, 0, f"Paired McNemar Exact Test (#1 vs #2 on All-3 Within STANDARD, {mcn['split']})", f_subhdr)
        mc_hdrs = ["Rank 1", "Rank 2", "Orig Valid", "Both Pass", "Rank1 Only", "Rank2 Only", "Both Fail", "Exact p-value (2-sided)", "Statistically Meaningful (p<0.05)?"]
        for c_i, txt in enumerate(mc_hdrs):
            ws_ms.write(mc_row + 1, c_i, txt, f_hdr)
        mc_vals = [
            mcn["rank1_model"],
            mcn["rank2_model"],
            mcn["n_orig_valid"],
            mcn["both_pass"],
            mcn["rank1_only_pass"],
            mcn["rank2_only_pass"],
            mcn["both_fail"],
            mcn["p_value_two_sided"],
            "YES" if mcn["significant_at_0_05"] else "NO (not statistically significant)",
        ]
        for c_i, val in enumerate(mc_vals):
            if isinstance(val, int):
                ws_ms.write_number(mc_row + 2, c_i, val, f_int)
            elif isinstance(val, float):
                ws_ms.write_number(mc_row + 2, c_i, val, f_flt)
            else:
                ws_ms.write_string(mc_row + 2, c_i, str(val), f_text)
        return mc_row + 4

    next_r = _write_leaderboard_block(
        3,
        "TEST Split Model Comparison (n=57 images; n=45 expert-valid; Bootstrap 95% CI = 2,000 resamples)",
        test_lb,
        test_mcnemar,
    )

    # Recommendation block
    top1 = test_lb[0]
    top2 = test_lb[1]
    sig_str = "statistically significant (p < 0.05)" if test_mcnemar["significant_at_0_05"] else f"NOT statistically significant (exact two-sided p = {test_mcnemar['p_value_two_sided']:.4f})"
    best_norm = min(test_lb, key=lambda r: float(r["mean_norm_err_std"]))
    rec_text = (
        f"Recommended Model (by frozen rule): {top1['model_id']} (Rank #1 on test: "
        f"All-3 Within STANDARD = {top1['n_all3_std']}/{top1['n_orig_valid']} [{top1['pct_all3_std']:.2f}%, 95% CI {top1['ci_all3_std']}], "
        f"Mean Normalised Error = {top1['mean_norm_err_std']:.4f}, Mean Dice = {top1['mean_dice']:.4f}, Runtime = {top1['mean_runtime_sec']:.3f}s/img). "
        f"Paired McNemar comparison vs Rank #2 ({top2['model_id']}: {top2['n_all3_std']}/{top2['n_orig_valid']} [{top2['pct_all3_std']:.2f}%], norm_err={top2['mean_norm_err_std']:.4f}) "
        f"shows {sig_str} across discordant images ({test_mcnemar['rank1_only_pass']} vs {test_mcnemar['rank2_only_pass']}). "
        f"Note: Lowest overall parameter error & highest closest-model win share belong to {best_norm['model_id']} (norm_err={best_norm['mean_norm_err_std']:.4f}, closest_overall={best_norm['closest_wins_overall']}). "
        f"Caveats: All models show positive CV% bias because partial cell/border splits inflate area SD; counts depend on chosen tolerances (+-10% ECD/CV, +-5 pp HEX) and this uncalibrated public dataset (px units)."
    )
    ws_ms.write(next_r, 0, "Recommendation & Caveats", f_subhdr)
    ws_ms.merge_range(next_r, 1, next_r + 2, 12, rec_text, f_wrap)

    # Embedded Bar Chart (plots All-3 Std %, ECD Std %, HEX Std % for Test split)
    chart_row = next_r + 4
    chart = wb.add_chart({"type": "column"})
    # Categories = model_id col B (idx 1), test rows 5..16 (0-indexed rows 5..16 -> Excel rows 6..17)
    chart.add_series(
        {
            "name": ["Model_Selection", 4, 6],
            "categories": ["Model_Selection", 5, 1, 16, 1],
            "values": ["Model_Selection", 5, 6, 16, 6],
        }
    )
    chart.add_series(
        {
            "name": ["Model_Selection", 4, 9],
            "categories": ["Model_Selection", 5, 1, 16, 1],
            "values": ["Model_Selection", 5, 9, 16, 9],
        }
    )
    chart.add_series(
        {
            "name": ["Model_Selection", 4, 15],
            "categories": ["Model_Selection", 5, 1, 16, 1],
            "values": ["Model_Selection", 5, 15, 16, 15],
        }
    )
    chart.set_title({"name": "Test Split Within-STANDARD Tolerance (%) — Research use only"})
    chart.set_x_axis({"name": "Model (Test Rank Order)", "num_font": {"rotation": -35}})
    chart.set_y_axis({"name": "% of Expert-Valid Test Images (n=45)", "min": 0, "max": 100})
    chart.set_size({"width": 980, "height": 340})
    ws_ms.insert_chart(chart_row, 0, chart)

    val_start_row = chart_row + 19
    _write_leaderboard_block(
        val_start_row,
        "VALIDATION Split Comparison (n=57 images; n=40 expert-valid; Bootstrap 95% CI = 2,000 resamples)",
        val_lb,
        val_mcnemar,
    )
    ws_ms.set_column(0, 0, 10)
    ws_ms.set_column(1, 1, 30)
    ws_ms.set_column(2, 44, 15)
    wb.close()


def main() -> None:
    proto_cfg = yaml.safe_load((BASE_DIR / "configs" / "protocol_v001.yaml").read_text(encoding="utf-8"))
    manifest = json.loads((BASE_DIR / "models" / "frozen_models_manifest_v001.json").read_text(encoding="utf-8"))
    tables_dir = BASE_DIR / "outputs" / "tables"

    rows_by_model: dict[str, list[dict[str, Any]]] = {}
    for mid in ALL_MODELS:
        csv_p = tables_dir / f"c5_{mid}_all_v001.csv"
        if not csv_p.exists():
            raise FileNotFoundError(f"Missing merged CSV: {csv_p}")
        with open(csv_p, "r", encoding="utf-8", newline="") as f:
            rows_by_model[mid] = list(csv.DictReader(f))

    tol_cfg = proto_cfg["tolerances"]
    n_boot = int(tol_cfg.get("bootstrap_resamples", 2000))
    boot_seed = int(tol_cfg.get("bootstrap_seed", 42))

    test_lb, test_mcnemar = compute_split_leaderboard(rows_by_model, manifest, "test", n_boot, boot_seed)
    val_lb, val_mcnemar = compute_split_leaderboard(rows_by_model, manifest, "val", n_boot, boot_seed)

    test_csv = next_exclusive_path(tables_dir / "c5_model_selection_test_v001.csv")
    val_csv = next_exclusive_path(tables_dir / "c5_model_selection_val_v001.csv")
    write_csv_exclusive(test_csv, test_lb)
    write_csv_exclusive(val_csv, val_lb)

    mcn_json = next_exclusive_path(tables_dir / "c5_mcnemar_summary_v001.json")
    with open(mcn_json, "x", encoding="utf-8") as f:
        json.dump({"test": test_mcnemar, "val": val_mcnemar}, f, indent=2)

    out_xlsx = next_exclusive_path(BASE_DIR / "outputs" / "excel" / "model_comparison_v001.xlsx")
    out_xlsx.parent.mkdir(parents=True, exist_ok=True)
    build_excel_workbook(out_xlsx, proto_cfg, manifest, rows_by_model, test_lb, test_mcnemar, val_lb, val_mcnemar)

    print(f"Wrote Excel workbook -> {out_xlsx}", flush=True)
    print(f"Wrote Test selection -> {test_csv}", flush=True)
    print(f"Wrote Val selection  -> {val_csv}", flush=True)
    print("Top-3 on Test:", json.dumps(test_lb[:3], indent=2), flush=True)
    print("McNemar (Test):", json.dumps(test_mcnemar, indent=2), flush=True)


if __name__ == "__main__":
    main()
