"""Shared Per-Image Evaluation & Tolerance Scoring Helper.

Research use only.
Used identically by all models (M01-M08, H01-H04) to compute per-image
Section 3 parameters, error vs expert original values, STANDARD/STRICT
within-tolerance flags, normalised errors, and segmentation overlap metrics.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from data_adapter_v001 import ImageSample
from morphometry_v001 import (
    MorphometryResult,
    compute_centroid_point_matching,
    compute_voronoi_overlap_metrics,
)

# Morphometric parameters compared between original and model
COMPARED_PARAMS: list[tuple[str, str]] = [
    ("num", "n_valid"),
    ("area", "valid_cells_area_px2"),
    ("ecd", "ecd_valid_area_per_1000px2"),
    ("ave", "mean_cell_area_px2"),
    ("sd", "std_cell_area_px2"),
    ("cv", "cv_pct"),
    ("hex", "hex_pct"),
    ("pct_nbr_4", "pct_nbr_4"),
    ("pct_nbr_5", "pct_nbr_5"),
    ("pct_nbr_6", "pct_nbr_6"),
    ("pct_nbr_7", "pct_nbr_7"),
    ("pct_nbr_8plus", "pct_nbr_8plus"),
    ("area_min", "area_min_px2"),
    ("area_p10", "area_p10_px2"),
    ("area_p50", "area_p50_px2"),
    ("area_p90", "area_p90_px2"),
    ("area_max", "area_max_px2"),
]

# Mapping from row CSV original column names to parameter key
ORIG_COL_MAP: dict[str, str] = {
    "num": "orig_num_valid",
    "area": "orig_area_valid_px2",
    "ecd": "orig_ecd_per_1000px2",
    "ave": "orig_ave_px2",
    "sd": "orig_sd_px2",
    "cv": "orig_cv_pct",
    "hex": "orig_hex_pct",
    "pct_nbr_4": "orig_pct_nbr_4",
    "pct_nbr_5": "orig_pct_nbr_5",
    "pct_nbr_6": "orig_pct_nbr_6",
    "pct_nbr_7": "orig_pct_nbr_7",
    "pct_nbr_8plus": "orig_pct_nbr_8plus",
    "area_min": "orig_area_min_px2",
    "area_p10": "orig_area_p10_px2",
    "area_p50": "orig_area_p50_px2",
    "area_p90": "orig_area_p90_px2",
    "area_max": "orig_area_max_px2",
}


def _to_float_or_none(v: Any) -> float | None:
    if v is None or v == "":
        return None
    try:
        f = float(v)
        return None if np.isnan(f) else f
    except (TypeError, ValueError):
        return None


def _within_tol(
    orig_val: float | None,
    pred_val: float | None,
    tol_val: float,
    mode: str,
) -> bool | None:
    """Return True/False if both values exist, else None (unavailable)."""
    if orig_val is None or pred_val is None:
        return None
    err = abs(pred_val - orig_val)
    if mode == "rel_pct":
        if abs(orig_val) <= 1e-12:
            return None
        return (err / abs(orig_val)) * 100.0 <= tol_val
    if mode == "abs":
        return err <= tol_val
    raise ValueError(f"Unknown tolerance mode: {mode}")


def _norm_err(
    orig_val: float | None,
    pred_val: float | None,
    tol_val: float,
    mode: str,
) -> float | None:
    if orig_val is None or pred_val is None:
        return None
    err = abs(pred_val - orig_val)
    if mode == "rel_pct":
        if abs(orig_val) <= 1e-12:
            return None
        return ((err / abs(orig_val)) * 100.0) / tol_val
    if mode == "abs":
        return err / tol_val
    raise ValueError(f"Unknown tolerance mode: {mode}")


def evaluate_image_prediction(
    model_id: str,
    sample: ImageSample,
    split_name: str,
    ref_row: dict[str, Any],
    gt_valid_labels: np.ndarray,
    pred_morph: MorphometryResult,
    runtime_sec: float,
    tol_cfg: dict[str, Any],
    morph_cfg: dict[str, Any],
    mean_cell_confidence: float | None = None,
) -> dict[str, Any]:
    """Build complete per-image evaluation dict for CSV and Excel export."""
    row: dict[str, Any] = {
        "model_id": model_id,
        "image_id": sample.image_id,
        "image_filename": ref_row.get("image_filename", f"{sample.image_id}.tiff"),
        "split": split_name,
        "quality_tier": ref_row.get("quality_tier", ""),
        "orig_status": ref_row.get("orig_morphometry_status", ""),
        "pred_status": pred_morph.morphometry_status,
        "ecd_is_relative": pred_morph.ecd_is_relative,
        "excluded_cell_count": pred_morph.excluded_cell_count,
        "excluded_area_fraction": round(pred_morph.excluded_area_fraction, 6)
        if pred_morph.excluded_area_fraction is not None
        else None,
        "mean_cell_confidence": round(mean_cell_confidence, 4) if mean_cell_confidence is not None else None,
        "runtime_sec": round(float(runtime_sec), 5),
    }

    std_tol = tol_cfg["standard"]
    str_tol = tol_cfg["strict"]

    for pkey, attr in COMPARED_PARAMS:
        orig_v = _to_float_or_none(ref_row.get(ORIG_COL_MAP[pkey]))
        pred_v = _to_float_or_none(getattr(pred_morph, attr))
        # When orig_status != 'ok', orig cv/hex/nbrs are None; keep pred if valid or keep exact
        err_v = (pred_v - orig_v) if (orig_v is not None and pred_v is not None) else None
        pct_v = (
            ((pred_v - orig_v) / abs(orig_v)) * 100.0
            if (orig_v is not None and pred_v is not None and abs(orig_v) > 1e-12)
            else None
        )
        row[f"{pkey}_orig"] = round(orig_v, 4) if orig_v is not None else None
        row[f"{pkey}_model"] = round(pred_v, 4) if pred_v is not None else None
        row[f"{pkey}_err"] = round(err_v, 4) if err_v is not None else None
        row[f"{pkey}_pct_err"] = round(pct_v, 4) if pct_v is not None else None

    # Tolerance flags for ECD, CV, HEX, and NUM (STANDARD and STRICT)
    tol_specs = [
        ("num", "rel_pct", float(std_tol["ecd_rel_pct"]), float(str_tol["ecd_rel_pct"])),
        ("ecd", "rel_pct", float(std_tol["ecd_rel_pct"]), float(str_tol["ecd_rel_pct"])),
        ("cv", "rel_pct", float(std_tol["cv_rel_pct"]), float(str_tol["cv_rel_pct"])),
        ("hex", "abs", float(std_tol["hex_abs_pp"]), float(str_tol["hex_abs_pp"])),
    ]
    for pkey, mode, t_std, t_str in tol_specs:
        ov = row[f"{pkey}_orig"]
        mv = row[f"{pkey}_model"]
        w_std = _within_tol(ov, mv, t_std, mode)
        w_str = _within_tol(ov, mv, t_str, mode)
        row[f"{pkey}_within_std"] = int(w_std) if w_std is not None else None
        row[f"{pkey}_within_strict"] = int(w_str) if w_str is not None else None
        if pkey in ("ecd", "cv", "hex"):
            ne_std = _norm_err(ov, mv, t_std, mode)
            row[f"{pkey}_norm_err_std"] = round(ne_std, 6) if ne_std is not None else None

    # All-3 within tolerance (only defined when all 3 flags exist, i.e., both orig and model valid)
    flags_std = [row["ecd_within_std"], row["cv_within_std"], row["hex_within_std"]]
    flags_str = [row["ecd_within_strict"], row["cv_within_strict"], row["hex_within_strict"]]
    row["all3_within_std"] = int(all(f == 1 for f in flags_std)) if all(f is not None for f in flags_std) else None
    row["all3_within_strict"] = int(all(f == 1 for f in flags_str)) if all(f is not None for f in flags_str) else None

    norm_errs = [row["ecd_norm_err_std"], row["cv_norm_err_std"], row["hex_norm_err_std"]]
    row["mean_norm_err_std"] = (
        round(float(np.mean(norm_errs)), 6) if all(x is not None for x in norm_errs) else None
    )

    # Segmentation quality vs expert Voronoi-proxy valid cells & raw centroid points
    pred_lbl = pred_morph.raster_label_map if pred_morph.raster_label_map is not None else np.zeros_like(gt_valid_labels)
    ov = compute_voronoi_overlap_metrics(
        gt_valid_labels,
        pred_lbl,
        iou_thresh=float(morph_cfg["matched_iou_threshold"]),
        boundary_tol_px=float(morph_cfg["boundary_tolerance_px"]),
    )
    pt_m = compute_centroid_point_matching(
        sample.points_xy,
        pred_morph,
        match_factor=float(morph_cfg["centroid_match_factor"]),
    )
    row.update(
        {
            "dice": ov["dice"],
            "iou": ov["iou"],
            "boundary_f1": ov["boundary_f1"],
            "matched_precision": ov["matched_precision"],
            "matched_recall": ov["matched_recall"],
            "matched_f1": ov["matched_f1"],
            "gt_cells_support": ov["gt_cells"],
            "pred_cells_support": ov["pred_cells_in_support"],
            "matched_cells": ov["matched_cells"],
            "point_precision": pt_m["point_precision"],
            "point_recall": pt_m["point_recall"],
            "point_f1": pt_m["point_f1"],
        }
    )
    return row


def summarize_split_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize tolerance counts, mean normalised error, Dice, and runtime for a split."""
    valid_both = [r for r in rows if r["all3_within_std"] is not None]
    orig_ok = [r for r in rows if r["orig_status"] == "ok"]
    n_orig_ok = len(orig_ok)
    n_both = len(valid_both)

    def _cnt(col: str) -> int:
        return sum(1 for r in orig_ok if r.get(col) == 1)

    def _mean(col: str, subset: list[dict[str, Any]]) -> float | None:
        vals = [float(r[col]) for r in subset if r.get(col) is not None]
        return round(float(np.mean(vals)), 4) if vals else None

    return {
        "n_total": len(rows),
        "n_orig_valid": n_orig_ok,
        "n_both_valid": n_both,
        "n_all3_std": _cnt("all3_within_std"),
        "pct_all3_std_of_orig_valid": round(100.0 * _cnt("all3_within_std") / n_orig_ok, 2) if n_orig_ok else 0.0,
        "n_all3_strict": _cnt("all3_within_strict"),
        "n_ecd_std": _cnt("ecd_within_std"),
        "n_cv_std": _cnt("cv_within_std"),
        "n_hex_std": _cnt("hex_within_std"),
        "n_num_std": _cnt("num_within_std"),
        "mean_norm_err_std": _mean("mean_norm_err_std", valid_both),
        "mean_dice": _mean("dice", orig_ok),
        "mean_boundary_f1": _mean("boundary_f1", orig_ok),
        "mean_matched_f1": _mean("matched_f1", orig_ok),
        "mean_runtime_sec": _mean("runtime_sec", rows),
    }
