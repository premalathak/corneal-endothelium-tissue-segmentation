"""C6 Explainable-AI Samples Generator (300 dpi PNG + Vector PDF + Cell & Matching CSVs).

Research use only. Uses frozen C5 test predictions and C1-selected sample images.
Pixel saliency maps (e.g., Seg-Grad-CAM) are NOT used.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
from scipy.optimize import linear_sum_assignment
from skimage.segmentation import find_boundaries
import yaml

SRC_DIR = Path(__file__).resolve().parent
BASE_DIR = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))

from c3_train_and_eval_v004 import load_split_rows, next_exclusive_path, write_csv_exclusive
from c5_freeze_and_eval_test_v001 import ALL_MODELS
from data_adapter_v001 import SrepPointAdapter
from morphometry_v001 import CellRecord, analyze_label_map, relabel_raster_order

RUN_ID = f"c6_{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"


def _pairwise_intersections(gt_lbl: np.ndarray, pred_lbl: np.ndarray) -> tuple[np.ndarray, dict[int, int], dict[int, int]]:
    """Fast bincount intersection counts between >0 labels of gt_lbl and pred_lbl."""
    g_ids, g_cnts = np.unique(gt_lbl[gt_lbl > 0], return_counts=True)
    p_ids, p_cnts = np.unique(pred_lbl[pred_lbl > 0], return_counts=True)
    g_area = {int(k): int(v) for k, v in zip(g_ids, g_cnts)}
    p_area = {int(k): int(v) for k, v in zip(p_ids, p_cnts)}
    if not g_area or not p_area:
        return np.zeros((0, 0), dtype=np.int64), g_area, p_area

    max_p = int(max(p_area.keys()))
    max_g = int(max(g_area.keys()))
    valid = (gt_lbl > 0) & (pred_lbl > 0)
    if not np.any(valid):
        return np.zeros((max_g + 1, max_p + 1), dtype=np.int64), g_area, p_area

    keys = gt_lbl[valid].astype(np.int64) * (max_p + 1) + pred_lbl[valid].astype(np.int64)
    bc = np.bincount(keys, minlength=(max_g + 1) * (max_p + 1))
    return bc.reshape((max_g + 1, max_p + 1)), g_area, p_area


def _compute_matching_and_errors(
    gt_valid: np.ndarray,
    pred_valid: np.ndarray,
    iou_thresh: float = 0.50,
) -> dict[str, Any]:
    inter, g_area, p_area = _pairwise_intersections(gt_valid, pred_valid)
    g_list = sorted(g_area.keys())
    p_list = sorted(p_area.keys())

    matched_p_to_g: dict[int, tuple[int, float]] = {}
    matched_g_to_p: dict[int, tuple[int, float]] = {}

    if g_list and p_list and inter.size > 0:
        iou_mat = np.zeros((len(g_list), len(p_list)), dtype=np.float64)
        for gi, g_id in enumerate(g_list):
            ga = g_area[g_id]
            for pi, p_id in enumerate(p_list):
                ov = int(inter[g_id, p_id])
                if ov > 0:
                    iou_mat[gi, pi] = ov / float(ga + p_area[p_id] - ov)
        row_ind, col_ind = linear_sum_assignment(-iou_mat)
        for r, c in zip(row_ind, col_ind):
            score = float(iou_mat[r, c])
            if score >= iou_thresh:
                gid, pid = g_list[r], p_list[c]
                matched_p_to_g[pid] = (gid, round(score, 4))
                matched_g_to_p[gid] = (pid, round(score, 4))

    # Merge / split diagnosis (>= 20% overlap attribution)
    merged_preds: set[int] = set()
    split_preds: set[int] = set()
    split_gts: set[int] = set()
    if g_list and p_list and inter.size > 0:
        for p_id in p_list:
            hit_gts = [g_id for g_id in g_list if inter[g_id, p_id] >= 0.20 * g_area[g_id]]
            if len(hit_gts) >= 2:
                merged_preds.add(p_id)
        for g_id in g_list:
            hit_preds = [p_id for p_id in p_list if inter[g_id, p_id] >= 0.20 * p_area[p_id]]
            if len(hit_preds) >= 2:
                split_gts.add(g_id)
                split_preds.update(hit_preds)

    p_status: dict[int, str] = {}
    for p_id in p_list:
        if p_id in matched_p_to_g:
            p_status[p_id] = "matched"
        elif p_id in merged_preds:
            p_status[p_id] = "merged"
        elif p_id in split_preds:
            p_status[p_id] = "split"
        else:
            p_status[p_id] = "extra"

    g_status: dict[int, str] = {}
    for g_id in g_list:
        if g_id in matched_g_to_p:
            g_status[g_id] = "matched"
        elif g_id in split_gts:
            g_status[g_id] = "split_missed"
        else:
            g_status[g_id] = "missed"

    return {
        "g_ids": g_list,
        "p_ids": p_list,
        "g_area": g_area,
        "p_area": p_area,
        "matched_p_to_g": matched_p_to_g,
        "matched_g_to_p": matched_g_to_p,
        "p_status": p_status,
        "g_status": g_status,
    }


def _recompute_subset_stats(cells_kept: list[CellRecord], ddof: int = 1) -> dict[str, Any]:
    n = len(cells_kept)
    if n < 2:
        return {"n": n, "ecd": None, "cv": None, "hex": None}
    areas = np.asarray([c.area_px2 for c in cells_kept], dtype=np.float64)
    tot_area = float(np.sum(areas))
    ave = float(np.mean(areas))
    sd = float(np.std(areas, ddof=ddof)) if n > 1 else 0.0
    cv = (sd / ave) * 100.0 if ave > 0 else None
    ecd = (n / tot_area) * 1000.0 if tot_area > 0 else None
    hx = 100.0 * sum(1 for c in cells_kept if c.neighbour_count == 6) / n
    return {
        "n": n,
        "ecd": round(ecd, 4) if ecd is not None else None,
        "cv": round(cv, 4) if cv is not None else None,
        "hex": round(hx, 4),
    }


def _run_deletion_test(
    model_id: str,
    image_id: str,
    valid_cells: list[CellRecord],
    conf_by_id: dict[int, float | None],
    uncertainty_available: bool,
    base_ecd: float | None,
    base_cv: float | None,
    base_hex: float | None,
) -> list[dict[str, Any]]:
    rows = []
    for frac in (0.10, 0.20):
        if (not uncertainty_available) or len(valid_cells) < 4:
            rows.append(
                {
                    "model_id": model_id,
                    "image_id": image_id,
                    "drop_fraction": frac,
                    "status": "N/A (no per-cell confidence)" if not uncertainty_available else "insufficient_valid_cells",
                    "n_valid_before": len(valid_cells),
                    "n_dropped": 0,
                    "n_valid_after": len(valid_cells),
                    "ecd_before": base_ecd,
                    "ecd_after": None,
                    "delta_ecd": None,
                    "cv_before": base_cv,
                    "cv_after": None,
                    "delta_cv": None,
                    "hex_before": base_hex,
                    "hex_after": None,
                    "delta_hex": None,
                }
            )
            continue

        ranked = sorted(valid_cells, key=lambda c: (float(conf_by_id[c.cell_id] or 0.0), c.cell_id))
        k_drop = max(1, int(round(frac * len(valid_cells))))
        k_drop = min(k_drop, len(valid_cells) - 2)
        kept = ranked[k_drop:]
        sub = _recompute_subset_stats(kept)
        d_ecd = round(sub["ecd"] - base_ecd, 4) if (sub["ecd"] is not None and base_ecd is not None) else None
        d_cv = round(sub["cv"] - base_cv, 4) if (sub["cv"] is not None and base_cv is not None) else None
        d_hex = round(sub["hex"] - base_hex, 4) if (sub["hex"] is not None and base_hex is not None) else None
        rows.append(
            {
                "model_id": model_id,
                "image_id": image_id,
                "drop_fraction": frac,
                "status": "ok",
                "n_valid_before": len(valid_cells),
                "n_dropped": k_drop,
                "n_valid_after": sub["n"],
                "ecd_before": base_ecd,
                "ecd_after": sub["ecd"],
                "delta_ecd": d_ecd,
                "cv_before": base_cv,
                "cv_after": sub["cv"],
                "delta_cv": d_cv,
                "hex_before": base_hex,
                "hex_after": sub["hex"],
                "delta_hex": d_hex,
            }
        )
    return rows


def _draw_cell_numbers(
    ax: Any,
    cells: list[tuple[int, float, float]],
    fontsize: float,
    color: str = "#FFFFFF",
    bg_alpha: float = 0.45,
) -> None:
    for cid, cx, cy in cells:
        ax.text(
            cx,
            cy,
            str(cid),
            color=color,
            fontsize=fontsize,
            fontweight="bold",
            ha="center",
            va="center",
            bbox={"boxstyle": "round,pad=0.08", "facecolor": "#000000", "alpha": bg_alpha, "edgecolor": "none"},
        )


def _render_model_overlay(
    ax: Any,
    raw_u8: np.ndarray,
    label_map: np.ndarray,
    cells: list[CellRecord],
    ignore_mask: np.ndarray,
    title: str,
    dense_font: float,
    show_legend: bool = True,
) -> None:
    ax.imshow(raw_u8, cmap="gray", vmin=0, vmax=255)
    h, w = raw_u8.shape
    rgba = np.zeros((h, w, 4), dtype=np.float32)

    valid_cells = [c for c in cells if c.valid]
    excl_cells = [c for c in cells if not c.valid]
    valid_ids = {c.cell_id for c in valid_cells}
    hex_ids = {c.cell_id for c in valid_cells if c.neighbour_count == 6}
    excl_ids = {c.cell_id for c in excl_cells}

    areas = [c.area_px2 for c in valid_cells]
    vmin = float(np.percentile(areas, 5)) if areas else 50.0
    vmax = max(float(np.percentile(areas, 95)), vmin + 1.0) if areas else 500.0
    norm = Normalize(vmin=vmin, vmax=vmax, clip=True)
    cmap = matplotlib.colormaps.get_cmap("viridis")

    # Color valid cells by area
    for c in valid_cells:
        col = cmap(norm(c.area_px2))
        mask = label_map == c.cell_id
        rgba[mask, 0] = col[0]
        rgba[mask, 1] = col[1]
        rgba[mask, 2] = col[2]
        rgba[mask, 3] = 0.48

    # Excluded cells in grey
    if excl_ids:
        excl_mask = np.isin(label_map, list(excl_ids))
        rgba[excl_mask] = [0.55, 0.55, 0.55, 0.58]

    # Dim ignore ROI slightly
    if np.any(ignore_mask):
        ign_only = ignore_mask & (label_map == 0)
        rgba[ign_only] = [0.15, 0.15, 0.20, 0.40]

    # Cell boundaries
    bnd_all = find_boundaries(label_map, mode="inner") & (label_map > 0)
    rgba[bnd_all] = [0.92, 0.92, 0.92, 0.75]

    # Highlight 6-neighbour valid cells with crisp gold contour
    if hex_ids:
        hex_lbl = np.where(np.isin(label_map, list(hex_ids)), label_map, 0)
        bnd_hex = find_boundaries(hex_lbl, mode="inner") & (hex_lbl > 0)
        rgba[bnd_hex] = [1.0, 0.84, 0.0, 0.95]

    ax.imshow(rgba)
    pts = [(c.cell_id, c.centroid_x, c.centroid_y) for c in cells]
    _draw_cell_numbers(ax, pts, fontsize=dense_font, color="#FFFFFF", bg_alpha=0.45)

    ax.set_title(title, fontsize=9.5, fontweight="bold")
    ax.axis("off")

    if show_legend:
        handles = [
            mpatches.Patch(color=cmap(0.65), label="Valid (coloured by area)"),
            mpatches.Patch(edgecolor="#FFD700", facecolor="none", linewidth=2.0, label="6-neighbour (gold ring)"),
            mpatches.Patch(color="#8C8C8C", label="Excluded (border / small)"),
        ]
        ax.legend(handles=handles, loc="lower right", fontsize=6.5, framealpha=0.85)


def _fmt_num(v: Any, digits: int = 2) -> str:
    if v is None or v == "":
        return "N/A"
    return f"{float(v):.{digits}f}"


def generate_single_xai(
    model_id: str,
    samp: Any,
    gt_valid: np.ndarray,
    pred_npz: dict[str, Any],
    test_row: dict[str, Any],
    uncertainty_available: bool,
    m_cfg: dict[str, Any],
    out_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    iid = samp.image_id
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = next_exclusive_path(out_dir / f"{iid}_xai_v001.png")
    pdf_path = next_exclusive_path(out_dir / f"{iid}_xai_v001.pdf")
    cells_csv = next_exclusive_path(out_dir / f"{iid}_cells_v001.csv")
    match_csv = next_exclusive_path(out_dir / f"{iid}_matching_v001.csv")

    raw = samp.image
    lbl = pred_npz["label_map"].astype(np.int32)
    ign = pred_npz["ignore_mask"].astype(bool)
    evidence = pred_npz["evidence_map"].astype(np.float32)
    p_int = pred_npz["interior_prob"].astype(np.float32) if "interior_prob" in pred_npz else None
    unc = pred_npz["uncertainty_map"].astype(np.float32) if "uncertainty_map" in pred_npz else None

    morph = analyze_label_map(
        lbl,
        pixel_scale_um=m_cfg["pixel_scale_um"],
        ignore_mask=ign,
        min_cell_area_px=int(m_cfg["min_cell_area_px"]),
        border_width_px=int(m_cfg["border_width_px"]),
        rag_dilation_px=int(m_cfg["rag_dilation_px"]),
        max_border_gap_px=float(m_cfg["max_border_gap_px"]),
        min_valid_cells=int(m_cfg["min_valid_cells"]),
        ddof=int(m_cfg["ddof"]),
        raster_order=True,
    )
    lbl = morph.raster_label_map if morph.raster_label_map is not None else lbl
    valid_lbl = morph.valid_label_map if morph.valid_label_map is not None else np.zeros_like(lbl)

    gt_raster = relabel_raster_order(gt_valid)
    gt_morph_pts: list[tuple[int, float, float]] = []
    from skimage.measure import regionprops
    for pr in regionprops(gt_raster):
        gt_morph_pts.append((int(pr.label), float(pr.centroid[1]), float(pr.centroid[0])))

    match_info = _compute_matching_and_errors(gt_raster, valid_lbl, iou_thresh=float(m_cfg["matched_iou_threshold"]))

    # Per-cell confidence
    conf_by_id: dict[int, float | None] = {}
    for c in morph.cells:
        if p_int is not None:
            mk = lbl == c.cell_id
            conf_by_id[c.cell_id] = round(float(np.mean(p_int[mk])), 4) if np.any(mk) else None
        else:
            conf_by_id[c.cell_id] = None

    # Save cells CSV
    cell_rows = []
    for c in morph.cells:
        m_pair = match_info["matched_p_to_g"].get(c.cell_id)
        err_cat = "excluded" if not c.valid else match_info["p_status"].get(c.cell_id, "extra")
        cell_rows.append(
            {
                "model_id": model_id,
                "image_id": iid,
                "cell_id": c.cell_id,
                "centroid_x": round(c.centroid_x, 2),
                "centroid_y": round(c.centroid_y, 2),
                "area_px2": c.area_px2,
                "neighbour_count": c.neighbour_count,
                "is_hexagonal": int(c.valid and c.neighbour_count == 6),
                "valid": int(c.valid),
                "exclusion_reason": c.exclusion_reason,
                "cell_confidence": conf_by_id[c.cell_id] if conf_by_id[c.cell_id] is not None else "",
                "matched_gt_cell_id": m_pair[0] if m_pair else "",
                "matched_iou": m_pair[1] if m_pair else "",
                "error_category": err_cat,
            }
        )
    if cell_rows:
        write_csv_exclusive(cells_csv, cell_rows)
    else:
        write_csv_exclusive(
            cells_csv,
            [{"model_id": model_id, "image_id": iid, "cell_id": "", "centroid_x": "", "centroid_y": "", "area_px2": "", "neighbour_count": "", "is_hexagonal": "", "valid": "", "exclusion_reason": "no_cells", "cell_confidence": "", "matched_gt_cell_id": "", "matched_iou": "", "error_category": ""}],
        )

    # Save matching CSV
    match_rows = []
    for pid in match_info["p_ids"]:
        m_pair = match_info["matched_p_to_g"].get(pid)
        match_rows.append(
            {
                "model_id": model_id,
                "image_id": iid,
                "model_cell_id": pid,
                "model_area_px2": match_info["p_area"][pid],
                "expert_cell_id": m_pair[0] if m_pair else "",
                "expert_area_px2": match_info["g_area"][m_pair[0]] if m_pair else "",
                "iou": m_pair[1] if m_pair else 0.0,
                "status": match_info["p_status"][pid],
            }
        )
    for gid in match_info["g_ids"]:
        if gid not in match_info["matched_g_to_p"]:
            match_rows.append(
                {
                    "model_id": model_id,
                    "image_id": iid,
                    "model_cell_id": "",
                    "model_area_px2": "",
                    "expert_cell_id": gid,
                    "expert_area_px2": match_info["g_area"][gid],
                    "iou": 0.0,
                    "status": match_info["g_status"][gid],
                }
            )
    write_csv_exclusive(match_csv, match_rows)

    # Deletion test
    valid_cells = [c for c in morph.cells if c.valid]
    del_rows = _run_deletion_test(
        model_id,
        iid,
        valid_cells,
        conf_by_id,
        uncertainty_available and (p_int is not None),
        morph.ecd_valid_area_per_1000px2,
        morph.cv_pct,
        morph.hex_pct,
    )

    # Dense image font scaling (72033 has ~250 cells!)
    n_cells_max = max(len(morph.cells), len(gt_morph_pts), 1)
    dense_font = 3.6 if n_cells_max > 150 else (4.8 if n_cells_max > 60 else 6.5)

    # =========================================================================
    # Build 6-panel XAI Figure (300 dpi PNG + Vector PDF)
    # =========================================================================
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 10.6))
    fig.patch.set_facecolor("#FAFAFA")

    # Panel 1: Original + Expert Numbered
    ax1 = axes[0, 0]
    ax1.imshow(raw, cmap="gray", vmin=0, vmax=255)
    gt_bnd = find_boundaries(gt_raster, mode="inner") & (gt_raster > 0)
    gt_rgba = np.zeros((*raw.shape, 4), dtype=np.float32)
    gt_rgba[gt_bnd] = [0.0, 0.85, 1.0, 0.90]
    ax1.imshow(gt_rgba)
    _draw_cell_numbers(ax1, gt_morph_pts, fontsize=dense_font, color="#00F0FF", bg_alpha=0.50)
    ax1.set_title(f"1. Original + Expert Cells (K={len(gt_morph_pts)})", fontsize=9.5, fontweight="bold")
    ax1.axis("off")

    # Panel 2: Model Overlay (Raster 1..N)
    _render_model_overlay(
        axes[0, 1],
        raw,
        lbl,
        morph.cells,
        ign,
        f"2. Model Overlay (N_tot={len(morph.cells)}, N_valid={morph.n_valid})",
        dense_font=dense_font,
        show_legend=True,
    )

    # Panel 3: Evidence / Border Probability Map
    ax3 = axes[0, 2]
    im3 = ax3.imshow(evidence, cmap="inferno", vmin=0.0, vmax=1.0)
    fig.colorbar(im3, ax=ax3, fraction=0.046, pad=0.03)
    ev_lbl = "Border Probability" if uncertainty_available else "Classical Ridge / Wall Evidence"
    ax3.set_title(f"3. {ev_lbl}", fontsize=9.5, fontweight="bold")
    ax3.axis("off")

    # Panel 4: Uncertainty Map & Per-Cell Confidence
    ax4 = axes[1, 0]
    if uncertainty_available and unc is not None:
        umax = max(float(np.percentile(unc, 99)), 0.05)
        im4 = ax4.imshow(unc, cmap="magma", vmin=0.0, vmax=umax)
        fig.colorbar(im4, ax=ax4, fraction=0.046, pad=0.03)
        confs_v = [conf_by_id[c.cell_id] for c in valid_cells if conf_by_id[c.cell_id] is not None]
        mean_c = f"{np.mean(confs_v):.3f}" if confs_v else "N/A"
        ax4.set_title(f"4. Uncertainty Map (mean cell conf={mean_c})", fontsize=9.5, fontweight="bold")
    else:
        ax4.imshow(raw * 0.35, cmap="gray", vmin=0, vmax=255)
        ax4.text(
            0.5,
            0.5,
            "UNCERTAINTY NOT AVAILABLE\n(Deterministic classical model;\nsee Panel 3 for evidence map)",
            transform=ax4.transAxes,
            ha="center",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            color="#FFFFFF",
            bbox={"boxstyle": "round,pad=0.6", "facecolor": "#444444", "alpha": 0.9},
        )
        ax4.set_title("4. Predictive Uncertainty (N/A)", fontsize=9.5, fontweight="bold")
    ax4.axis("off")

    # Panel 5: Error Map vs Expert Labels
    ax5 = axes[1, 1]
    ax5.imshow(raw * 0.45, cmap="gray", vmin=0, vmax=255)
    err_rgba = np.zeros((*raw.shape, 4), dtype=np.float32)
    color_lut = {
        "matched": [0.18, 0.78, 0.32, 0.55],  # green
        "extra": [0.00, 0.78, 0.95, 0.62],    # cyan
        "merged": [0.68, 0.25, 0.85, 0.68],   # purple
        "split": [1.00, 0.58, 0.10, 0.68],    # orange
    }
    for pid in match_info["p_ids"]:
        st = match_info["p_status"][pid]
        err_rgba[valid_lbl == pid] = color_lut[st]
    for gid in match_info["g_ids"]:
        if gid not in match_info["matched_g_to_p"]:
            # missed or split_missed GT contour & fill tint where pred didn't match
            gm = gt_raster == gid
            gb = find_boundaries(gm.astype(np.int32), mode="inner") & gm
            err_rgba[gm & (err_rgba[:, :, 3] == 0)] = [0.92, 0.18, 0.18, 0.45]
            err_rgba[gb] = [1.0, 0.10, 0.10, 0.95]
    ax5.imshow(err_rgba)
    n_m = sum(1 for v in match_info["p_status"].values() if v == "matched")
    n_miss = sum(1 for g in match_info["g_ids"] if g not in match_info["matched_g_to_p"])
    n_ext = sum(1 for v in match_info["p_status"].values() if v == "extra")
    n_mrg = sum(1 for v in match_info["p_status"].values() if v == "merged")
    n_spl = sum(1 for v in match_info["p_status"].values() if v == "split")
    err_handles = [
        mpatches.Patch(color="#2EC752", label=f"Matched (IoU>=0.5): {n_m}"),
        mpatches.Patch(color="#EB2E2E", label=f"Missed GT: {n_miss}"),
        mpatches.Patch(color="#00C7F2", label=f"Extra Pred: {n_ext}"),
        mpatches.Patch(color="#AD40D9", label=f"Merged Pred: {n_mrg}"),
        mpatches.Patch(color="#FF941A", label=f"Split Pred: {n_spl}"),
    ]
    ax5.legend(handles=err_handles, loc="lower right", fontsize=6.5, framealpha=0.88)
    ax5.set_title("5. Spatial Error Map vs Expert", fontsize=9.5, fontweight="bold")
    ax5.axis("off")

    # Panel 6: Working Card (Actual Numbers + Diffs + Deletion Check)
    ax6 = axes[1, 2]
    ax6.axis("off")
    n6_orig = int(round(float(test_row["pct_nbr_6_orig"]) * float(test_row["num_orig"]) / 100.0)) if test_row["pct_nbr_6_orig"] not in ("", None) and test_row["num_orig"] not in ("", None) else None
    n6_pred = sum(1 for c in valid_cells if c.neighbour_count == 6)

    del10 = del_rows[0]
    del20 = del_rows[1]
    if del10["status"] == "ok":
        del_str = (
            f"Deletion Test (drop lowest-conf valid cells):\n"
            f"  -10% ({del10['n_dropped']} cells): dECD={del10['delta_ecd']:+.3f}, dCV={del10['delta_cv']:+.2f}, dHEX={del10['delta_hex']:+.2f}\n"
            f"  -20% ({del20['n_dropped']} cells): dECD={del20['delta_ecd']:+.3f}, dCV={del20['delta_cv']:+.2f}, dHEX={del20['delta_hex']:+.2f}"
        )
    else:
        del_str = "Deletion Test: N/A (no per-cell confidence for classical model)"

    lines = [
        f"6. Working Card | {model_id} | img {iid}",
        "-" * 58,
        f"{'Param':<11} {'Expert':>10} {'Model':>10} {'Diff':>10}",
        f"{'NUM':<11} {_fmt_num(test_row['num_orig'],0):>10} {_fmt_num(test_row['num_model'],0):>10} {_fmt_num(test_row['num_err'],0):>10}",
        f"{'AREA(px2)':<11} {_fmt_num(test_row['area_orig'],0):>10} {_fmt_num(test_row['area_model'],0):>10} {_fmt_num(test_row['area_err'],0):>10}",
        f"{'ECD(/1k)':<11} {_fmt_num(test_row['ecd_orig'],3):>10} {_fmt_num(test_row['ecd_model'],3):>10} {_fmt_num(test_row['ecd_err'],3):>10}",
        f"{'AVE(px2)':<11} {_fmt_num(test_row['ave_orig'],1):>10} {_fmt_num(test_row['ave_model'],1):>10} {_fmt_num(test_row['ave_err'],1):>10}",
        f"{'SD(px2)':<11} {_fmt_num(test_row['sd_orig'],1):>10} {_fmt_num(test_row['sd_model'],1):>10} {_fmt_num(test_row['sd_err'],1):>10}",
        f"{'CV(%)':<11} {_fmt_num(test_row['cv_orig'],2):>10} {_fmt_num(test_row['cv_model'],2):>10} {_fmt_num(test_row['cv_err'],2):>10}",
        f"{'6-Nbr N':<11} {str(n6_orig if n6_orig is not None else 'N/A'):>10} {str(n6_pred):>10} {str((n6_pred - n6_orig) if n6_orig is not None else 'N/A'):>10}",
        f"{'HEX(%)':<11} {_fmt_num(test_row['hex_orig'],2):>10} {_fmt_num(test_row['hex_model'],2):>10} {_fmt_num(test_row['hex_err'],2):>10}",
        "-" * 58,
        f"Dice={test_row['dice']} | BndF1={test_row['boundary_f1']} | MatchF1={test_row['matched_f1']}",
        f"Excluded cells={test_row['excluded_cell_count']} | Runtime={test_row['runtime_sec']}s",
        del_str,
        "Saliency maps (Seg-Grad-CAM) NOT used. | Research use only.",
    ]
    ax6.text(
        0.02,
        0.96,
        "\n".join(lines),
        transform=ax6.transAxes,
        va="top",
        ha="left",
        family="monospace",
        fontsize=7.6,
        bbox={"boxstyle": "round,pad=0.5", "facecolor": "#FFFFFF", "edgecolor": "#1F4E78", "linewidth": 1.2},
    )

    fig.suptitle(
        f"{model_id} — Test Image {iid} (Expert N={test_row['num_orig']}, Tier={test_row['quality_tier']}) | Research use only",
        fontsize=11.5,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    summary_rec = {
        "model_id": model_id,
        "image_id": iid,
        "png_path": str(png_path),
        "pdf_path": str(pdf_path),
        "cells_csv": str(cells_csv),
        "matching_csv": str(match_csv),
        "n_total_cells": len(morph.cells),
        "n_valid": morph.n_valid,
    }
    return del_rows, summary_rec


def generate_combined_figure(
    sample: Any,
    gt_valid: np.ndarray,
    preds_by_model: dict[str, dict[str, Any]],
    test_rows_by_model: dict[str, dict[str, str]],
    m_cfg: dict[str, Any],
    comb_dir: Path,
) -> tuple[Path, Path]:
    iid = sample.image_id
    raw = sample.image
    gt_raster = relabel_raster_order(gt_valid)
    from skimage.measure import regionprops
    gt_pts = [(int(pr.label), float(pr.centroid[1]), float(pr.centroid[0])) for pr in regionprops(gt_raster)]
    n_cells_ref = max(len(gt_pts), 1)
    dense_font = 2.8 if n_cells_ref > 150 else (3.8 if n_cells_ref > 60 else 5.2)

    fig, axes = plt.subplots(3, 5, figsize=(21.0, 15.0))
    fig.patch.set_facecolor("#FAFAFA")
    axes_flat = axes.ravel()

    # Slot 0: Expert
    ax0 = axes_flat[0]
    ax0.imshow(raw, cmap="gray", vmin=0, vmax=255)
    gt_bnd = find_boundaries(gt_raster, mode="inner") & (gt_raster > 0)
    gt_rgba = np.zeros((*raw.shape, 4), dtype=np.float32)
    gt_rgba[gt_bnd] = [0.0, 0.85, 1.0, 0.90]
    ax0.imshow(gt_rgba)
    _draw_cell_numbers(ax0, gt_pts, fontsize=dense_font, color="#00F0FF", bg_alpha=0.50)
    ax0.set_title(f"EXPERT (Original)\nN={len(gt_pts)}", fontsize=9, fontweight="bold")
    ax0.axis("off")

    # Slots 1..12: Models
    for idx, mid in enumerate(ALL_MODELS, start=1):
        ax = axes_flat[idx]
        pnpz = preds_by_model[mid]
        lbl = pnpz["label_map"].astype(np.int32)
        ign = pnpz["ignore_mask"].astype(bool)
        morph = analyze_label_map(
            lbl,
            pixel_scale_um=m_cfg["pixel_scale_um"],
            ignore_mask=ign,
            min_cell_area_px=int(m_cfg["min_cell_area_px"]),
            border_width_px=int(m_cfg["border_width_px"]),
            rag_dilation_px=int(m_cfg["rag_dilation_px"]),
            max_border_gap_px=float(m_cfg["max_border_gap_px"]),
            min_valid_cells=int(m_cfg["min_valid_cells"]),
            ddof=int(m_cfg["ddof"]),
            raster_order=True,
        )
        lbl_r = morph.raster_label_map if morph.raster_label_map is not None else lbl
        tr = test_rows_by_model[mid]
        t_str = (
            f"{mid}\n"
            f"N={tr['num_model']} ECD={_fmt_num(tr['ecd_model'],2)} CV={_fmt_num(tr['cv_model'],1)} "
            f"HEX={_fmt_num(tr['hex_model'],1)} mF1={_fmt_num(tr['matched_f1'],3)}"
        )
        _render_model_overlay(ax, raw, lbl_r, morph.cells, ign, t_str, dense_font=dense_font, show_legend=False)

    # Slots 13..14: Legend & Metadata
    axes_flat[13].axis("off")
    handles = [
        mpatches.Patch(color=matplotlib.colormaps.get_cmap("viridis")(0.65), label="Valid cells (coloured by area)"),
        mpatches.Patch(edgecolor="#FFD700", facecolor="none", linewidth=2.2, label="Six-neighbour cells (gold contour)"),
        mpatches.Patch(color="#8C8C8C", label="Excluded cells (border or <15 px^2)"),
        mpatches.Patch(color="#00D9FF", label="Expert reference boundary (panel 0)"),
    ]
    axes_flat[13].legend(handles=handles, loc="center", fontsize=9.5, title="Overlay Key (Raster IDs 1..N)", title_fontsize=10.5)

    axes_flat[14].axis("off")
    note = (
        f"Combined Comparison | Image {iid}\n\n"
        "• Cell numbers 1..N ordered top-to-bottom, left-to-right.\n"
        "• Uncalibrated units: ECD per 1,000 px^2.\n"
        "• Saliency maps (Seg-Grad-CAM) NOT used.\n"
        "• Research use only — no clinical claims."
    )
    axes_flat[14].text(
        0.5,
        0.5,
        note,
        ha="center",
        va="center",
        fontsize=9.5,
        bbox={"boxstyle": "round,pad=0.6", "facecolor": "#FFFDF5", "edgecolor": "#1F4E78"},
    )

    fig.suptitle(
        f"All 12 Models Side-by-Side Comparison — Test Sample {iid} (Expert Valid N={len(gt_pts)}) | Research use only",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    png_p = next_exclusive_path(comb_dir / f"combined_{iid}_v001.png")
    pdf_p = next_exclusive_path(comb_dir / f"combined_{iid}_v001.pdf")
    fig.savefig(png_p, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_p, bbox_inches="tight")
    plt.close(fig)
    return png_p, pdf_p


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=ALL_MODELS)
    parser.add_argument("--skip-combined", action="store_true")
    args = parser.parse_args()

    proto_cfg = yaml.safe_load((BASE_DIR / "configs" / "protocol_v001.yaml").read_text(encoding="utf-8"))
    manifest = json.loads((BASE_DIR / "models" / "frozen_models_manifest_v001.json").read_text(encoding="utf-8"))
    sample_sel = json.loads((BASE_DIR / "outputs" / "tables" / "c1_sample_selection_v001.json").read_text(encoding="utf-8"))
    sample_ids = [s["image_id"] for s in sample_sel["selected_samples"]]

    adapter = SrepPointAdapter(Path(proto_cfg["paths"]["dataset_dir"]), proto_cfg["data"])
    records_by_id = {r["image_id"]: r for r in adapter.discover_records()}
    samples_by_id = {iid: adapter.load_sample(records_by_id[iid]) for iid in sample_ids}

    gt_dir = BASE_DIR / "outputs" / "predictions" / "_expert_gt"
    gt_by_id = {iid: np.load(gt_dir / f"{iid}_v001.npz")["gt_valid"] for iid in sample_ids}

    m_cfg = proto_cfg["morphometry"]
    xai_root = BASE_DIR / "outputs" / "explainability"
    comb_dir = xai_root / "_combined"
    comb_dir.mkdir(parents=True, exist_ok=True)

    all_del_rows: list[dict[str, Any]] = []
    manifest_records: list[dict[str, Any]] = []

    for mid in args.models:
        t_m0 = time.perf_counter()
        unc_avail = bool(manifest["models"][mid]["uncertainty_available"])
        test_csv = BASE_DIR / "outputs" / "tables" / f"c5_{mid}_test_v001.csv"
        with open(test_csv, "r", encoding="utf-8", newline="") as f:
            test_rows = {r["image_id"]: r for r in csv.DictReader(f)}

        for iid in sample_ids:
            pnpz = np.load(BASE_DIR / "outputs" / "predictions" / mid / f"{iid}_v001.npz")
            del_rows, s_rec = generate_single_xai(
                mid,
                samples_by_id[iid],
                gt_by_id[iid],
                pnpz,
                test_rows[iid],
                unc_avail,
                m_cfg,
                xai_root / mid,
            )
            all_del_rows.extend(del_rows)
            manifest_records.append(s_rec)
        print(f"[C6 {mid}] rendered 3 samples in {time.perf_counter() - t_m0:.1f}s", flush=True)

    # Save deletion test & manifest when running full set or append-safe unique version
    if all_del_rows:
        del_csv = next_exclusive_path(comb_dir / "c6_deletion_test_v001.csv")
        write_csv_exclusive(del_csv, all_del_rows)
        print(f"Saved deletion test table -> {del_csv}", flush=True)

    if not args.skip_combined:
        comb_records = []
        for iid in sample_ids:
            t_c0 = time.perf_counter()
            preds_by_model = {mid: np.load(BASE_DIR / "outputs" / "predictions" / mid / f"{iid}_v001.npz") for mid in ALL_MODELS}
            tr_by_model = {}
            for mid in ALL_MODELS:
                with open(BASE_DIR / "outputs" / "tables" / f"c5_{mid}_test_v001.csv", "r", encoding="utf-8", newline="") as f:
                    for r in csv.DictReader(f):
                        if r["image_id"] == iid:
                            tr_by_model[mid] = r
                            break
            png_p, pdf_p = generate_combined_figure(samples_by_id[iid], gt_by_id[iid], preds_by_model, tr_by_model, m_cfg, comb_dir)
            comb_records.append({"image_id": iid, "png": str(png_p), "pdf": str(pdf_p)})
            print(f"[C6 combined {iid}] rendered PNG+PDF in {time.perf_counter() - t_c0:.1f}s", flush=True)

        m_json = next_exclusive_path(comb_dir / "c6_explainability_manifest_v001.json")
        with open(m_json, "x", encoding="utf-8") as f:
            json.dump({"run_id": RUN_ID, "saliency_used": False, "samples": sample_ids, "individual": manifest_records, "combined": comb_records}, f, indent=2)
        print(f"Saved C6 manifest -> {m_json}", flush=True)


if __name__ == "__main__":
    main()
