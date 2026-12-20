"""Shared Morphometry & Segmentation Comparison Module.

Research use only.
Copied and extended from D:\\Sankara Eye Hospital\\Corneal\\POC\\src\\morphometry.py
and D:\\Sankara Eye Hospital\\Corneal\\POC\\src\\phase2_evaluate.py (read-only).

All models and the expert Voronoi-proxy reference maps use this single module
to guarantee identical parameter definitions across the entire comparison.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from skimage.measure import regionprops
from skimage.segmentation import expand_labels, find_boundaries


@dataclass
class CellRecord:
    """Single-cell morphometric record for traceability."""

    cell_id: int
    centroid_x: float
    centroid_y: float
    area_px2: int
    area_um2: float | None
    neighbour_count: int
    valid: bool
    exclusion_reason: str


@dataclass
class MorphometryResult:
    """Image-level morphometry summary (all Section 3 parameters) plus cell trace."""

    n_total_cells: int
    n_non_ignored_cells: int
    n_valid: int  # NUM
    excluded_cell_count: int
    excluded_area_fraction: float | None
    pixel_scale_um: float | None
    ecd_is_relative: bool
    valid_cells_area_px2: float  # AREA (valid)
    analysed_roi_area_px2: float  # AREA (ROI)
    ecd_valid_area_px2: float | None
    ecd_valid_area_per_1000px2: float | None  # Primary ECD (RELATIVE when uncalibrated)
    ecd_valid_area_mm2: float | None
    ecd_roi_area_px2: float | None
    ecd_roi_area_per_1000px2: float | None
    ecd_roi_area_mm2: float | None
    mean_cell_area_px2: float | None  # AVE
    std_cell_area_px2: float | None  # SD
    mean_cell_area_um2: float | None
    std_cell_area_um2: float | None
    cv_pct: float | None  # CV (%)
    hex_pct: float | None  # HEX (%)
    # Neighbour-count distribution (% of valid cells)
    pct_nbr_4: float | None
    pct_nbr_5: float | None
    pct_nbr_6: float | None
    pct_nbr_7: float | None
    pct_nbr_8plus: float | None
    # Cell area distribution (px^2)
    area_min_px2: float | None
    area_p10_px2: float | None
    area_p50_px2: float | None
    area_p90_px2: float | None
    area_max_px2: float | None
    morphometry_status: str
    cells: list[CellRecord] = field(default_factory=list)
    rag_edges: list[tuple[int, int]] = field(default_factory=list)
    valid_label_map: np.ndarray | None = None
    raster_label_map: np.ndarray | None = None


def relabel_raster_order(label_map: np.ndarray) -> np.ndarray:
    """Relabel non-zero regions 1..K in raster order (top to bottom, left to right)."""
    if not np.any(label_map > 0):
        return np.zeros_like(label_map, dtype=np.int32)
    props = regionprops(label_map.astype(np.int32, copy=False))
    props_sorted = sorted(props, key=lambda p: (round(float(p.centroid[0]), 2), round(float(p.centroid[1]), 2)))
    max_lbl = int(np.max(label_map))
    lut = np.zeros(max_lbl + 1, dtype=np.int32)
    for new_id, p in enumerate(props_sorted, start=1):
        lut[int(p.label)] = new_id
    return lut[label_map]


def build_rag_neighbours(label_map: np.ndarray, rag_dilation_px: int = 2) -> tuple[dict[int, set[int]], list[tuple[int, int]]]:
    """Build 4-connected Region Adjacency Graph after closing thin cell borders."""
    expanded = expand_labels(label_map, distance=rag_dilation_px) if rag_dilation_px > 0 else label_map
    edges: set[tuple[int, int]] = set()

    a = expanded[:, :-1]
    b = expanded[:, 1:]
    mask_h = (a > 0) & (b > 0) & (a != b)
    if np.any(mask_h):
        pairs = np.column_stack((a[mask_h], b[mask_h]))
        for u, v in pairs:
            u_i, v_i = int(u), int(v)
            edges.add((min(u_i, v_i), max(u_i, v_i)))

    a = expanded[:-1, :]
    b = expanded[1:, :]
    mask_v = (a > 0) & (b > 0) & (a != b)
    if np.any(mask_v):
        pairs = np.column_stack((a[mask_v], b[mask_v]))
        for u, v in pairs:
            u_i, v_i = int(u), int(v)
            edges.add((min(u_i, v_i), max(u_i, v_i)))

    neighbours: dict[int, set[int]] = {}
    for u, v in edges:
        neighbours.setdefault(u, set()).add(v)
        neighbours.setdefault(v, set()).add(u)

    return neighbours, sorted(edges)


def analyze_label_map(
    label_map: np.ndarray,
    pixel_scale_um: float | None = None,
    ignore_mask: np.ndarray | None = None,
    min_cell_area_px: int = 15,
    border_width_px: int = 1,
    rag_dilation_px: int = 2,
    max_border_gap_px: float = 2.5,
    min_valid_cells: int = 10,
    ddof: int = 1,
    raster_order: bool = True,
    treat_outer_void_as_border: bool = True,
) -> MorphometryResult:
    """Compute all Section 3 morphometry parameters from a 2D labelled cell map."""
    if label_map.ndim != 2:
        raise ValueError(f"Expected 2D label_map, got shape {label_map.shape}")

    h, w = label_map.shape
    labels = relabel_raster_order(label_map) if raster_order else label_map.astype(np.int32, copy=False)

    if ignore_mask is None:
        ign = np.zeros((h, w), dtype=bool)
    else:
        if ignore_mask.shape != (h, w):
            raise ValueError(f"ignore_mask shape {ignore_mask.shape} != label_map shape {(h, w)}")
        ign = ignore_mask.astype(bool, copy=False)

    expanded = expand_labels(labels, distance=rag_dilation_px) if rag_dilation_px > 0 else labels

    border_mask = np.zeros((h, w), dtype=bool)
    bw = max(1, int(border_width_px))
    border_mask[:bw, :] = True
    border_mask[-bw:, :] = True
    border_mask[:, :bw] = True
    border_mask[:, -bw:] = True
    border_touching_ids = set(int(x) for x in np.unique(expanded[border_mask]) if x > 0)

    ignore_touching_ids: set[int] = set()
    if np.any(ign):
        k = max(3, 2 * int(rag_dilation_px) + 1)
        ign_dil = cv2.dilate(ign.astype(np.uint8), np.ones((k, k), dtype=np.uint8)) > 0
        ignore_touching_ids = set(int(x) for x in np.unique(expanded[ign_dil]) if x > 0)

    void_touching_ids: set[int] = set()
    if treat_outer_void_as_border:
        zero_mask = (labels == 0).astype(np.uint8)
        if np.any(zero_mask) and np.any(labels > 0):
            dist_to_cell = cv2.distanceTransform(zero_mask, cv2.DIST_L2, 5)
            void_core = (dist_to_cell > float(max_border_gap_px)) & (~ign)
            if np.any(void_core):
                rad = int(np.ceil(float(max_border_gap_px))) + 1
                k_void = 2 * rad + 1
                void_dil = cv2.dilate(void_core.astype(np.uint8), np.ones((k_void, k_void), dtype=np.uint8)) > 0
                void_touching_ids = set(int(x) for x in np.unique(expanded[void_dil]) if x > 0)

    neighbours, rag_edges = build_rag_neighbours(labels, rag_dilation_px=rag_dilation_px)
    props = regionprops(labels)

    px_to_um2 = float(pixel_scale_um) ** 2 if (pixel_scale_um is not None and pixel_scale_um > 0.0) else None
    px_to_mm2 = (float(pixel_scale_um) / 1000.0) ** 2 if (pixel_scale_um is not None and pixel_scale_um > 0.0) else None

    cells: list[CellRecord] = []
    valid_ids: set[int] = set()
    valid_areas_px: list[float] = []
    valid_nbr_counts: list[int] = []
    total_segmented_area = 0
    n_non_ignored = 0

    for prop in props:
        cid = int(prop.label)
        area_px = int(prop.area)
        total_segmented_area += area_px
        cy, cx = float(prop.centroid[0]), float(prop.centroid[1])
        nbr_count = len(neighbours.get(cid, set()))
        area_um2 = float(area_px * px_to_um2) if px_to_um2 is not None else None

        if area_px < min_cell_area_px:
            valid = False
            reason = "too_small"
        else:
            if cid not in ignore_touching_ids:
                n_non_ignored += 1
            if cid in border_touching_ids:
                valid = False
                reason = "touches_image_border"
            elif cid in ignore_touching_ids:
                valid = False
                reason = "touches_ignore_region"
            elif cid in void_touching_ids:
                valid = False
                reason = "touches_void"
            else:
                valid = True
                reason = "valid"
                valid_ids.add(cid)
                valid_areas_px.append(float(area_px))
                valid_nbr_counts.append(nbr_count)

        cells.append(
            CellRecord(
                cell_id=cid,
                centroid_x=cx,
                centroid_y=cy,
                area_px2=area_px,
                area_um2=area_um2,
                neighbour_count=nbr_count,
                valid=valid,
                exclusion_reason=reason,
            )
        )

    n_total = len(props)
    n_valid = len(valid_ids)
    excluded_count = n_total - n_valid
    valid_area_px2 = float(sum(valid_areas_px))
    excluded_area_fraction = (
        float((total_segmented_area - valid_area_px2) / total_segmented_area)
        if total_segmented_area > 0
        else None
    )
    analysed_roi_area_px2 = float(np.sum(~ign))

    ecd_valid_px2 = (n_valid / valid_area_px2) if valid_area_px2 > 0.0 else None
    ecd_valid_1k = (ecd_valid_px2 * 1000.0) if ecd_valid_px2 is not None else None
    ecd_roi_px2 = (n_non_ignored / analysed_roi_area_px2) if analysed_roi_area_px2 > 0.0 else None
    ecd_roi_1k = (ecd_roi_px2 * 1000.0) if ecd_roi_px2 is not None else None

    ecd_valid_mm2 = (n_valid / (valid_area_px2 * px_to_mm2)) if (px_to_mm2 and valid_area_px2 > 0.0) else None
    ecd_roi_mm2 = (n_non_ignored / (analysed_roi_area_px2 * px_to_mm2)) if (px_to_mm2 and analysed_roi_area_px2 > 0.0) else None

    valid_label_map = (
        np.where(np.isin(labels, list(valid_ids)), labels, 0).astype(np.int32)
        if valid_ids
        else np.zeros_like(labels)
    )

    if n_valid == 0:
        status = "zero_valid_cells"
        mean_px = std_px = mean_um2 = std_um2 = cv_pct = hex_pct = None
        pct_n4 = pct_n5 = pct_n6 = pct_n7 = pct_n8p = None
        a_min = a_p10 = a_p50 = a_p90 = a_max = None
    else:
        arr = np.asarray(valid_areas_px, dtype=np.float64)
        mean_px = float(np.mean(arr))
        std_px = float(np.std(arr, ddof=ddof)) if n_valid > ddof else 0.0
        mean_um2 = mean_px * px_to_um2 if px_to_um2 is not None else None
        std_um2 = std_px * px_to_um2 if px_to_um2 is not None else None
        a_min = float(np.min(arr))
        a_p10, a_p50, a_p90 = [float(v) for v in np.percentile(arr, [10.0, 50.0, 90.0])]
        a_max = float(np.max(arr))

        if n_valid < min_valid_cells:
            status = "insufficient_valid_cells"
            cv_pct = hex_pct = None
            pct_n4 = pct_n5 = pct_n6 = pct_n7 = pct_n8p = None
        else:
            status = "ok"
            cv_pct = float(100.0 * std_px / mean_px) if mean_px > 0.0 else None
            pct_n4 = float(100.0 * sum(1 for d in valid_nbr_counts if d == 4) / n_valid)
            pct_n5 = float(100.0 * sum(1 for d in valid_nbr_counts if d == 5) / n_valid)
            pct_n6 = float(100.0 * sum(1 for d in valid_nbr_counts if d == 6) / n_valid)
            pct_n7 = float(100.0 * sum(1 for d in valid_nbr_counts if d == 7) / n_valid)
            pct_n8p = float(100.0 * sum(1 for d in valid_nbr_counts if d >= 8) / n_valid)
            hex_pct = pct_n6

    return MorphometryResult(
        n_total_cells=n_total,
        n_non_ignored_cells=n_non_ignored,
        n_valid=n_valid,
        excluded_cell_count=excluded_count,
        excluded_area_fraction=excluded_area_fraction,
        pixel_scale_um=float(pixel_scale_um) if pixel_scale_um is not None else None,
        ecd_is_relative=(px_to_mm2 is None),
        valid_cells_area_px2=valid_area_px2,
        analysed_roi_area_px2=analysed_roi_area_px2,
        ecd_valid_area_px2=ecd_valid_px2,
        ecd_valid_area_per_1000px2=ecd_valid_1k,
        ecd_valid_area_mm2=ecd_valid_mm2,
        ecd_roi_area_px2=ecd_roi_px2,
        ecd_roi_area_per_1000px2=ecd_roi_1k,
        ecd_roi_area_mm2=ecd_roi_mm2,
        mean_cell_area_px2=mean_px,
        std_cell_area_px2=std_px,
        mean_cell_area_um2=mean_um2,
        std_cell_area_um2=std_um2,
        cv_pct=cv_pct,
        hex_pct=hex_pct,
        pct_nbr_4=pct_n4,
        pct_nbr_5=pct_n5,
        pct_nbr_6=pct_n6,
        pct_nbr_7=pct_n7,
        pct_nbr_8plus=pct_n8p,
        area_min_px2=a_min,
        area_p10_px2=a_p10,
        area_p50_px2=a_p50,
        area_p90_px2=a_p90,
        area_max_px2=a_max,
        morphometry_status=status,
        cells=cells,
        rag_edges=rag_edges,
        valid_label_map=valid_label_map,
        raster_label_map=labels,
    )


def compute_boundary_f1(gt_labels: np.ndarray, pred_labels: np.ndarray, tolerance_px: float = 2.0) -> float | None:
    """Compute cell-boundary F1 score within tolerance_px."""
    gt_fg = gt_labels > 0
    pr_fg = pred_labels > 0
    if not np.any(gt_fg) and not np.any(pr_fg):
        return 1.0
    if not np.any(gt_fg) or not np.any(pr_fg):
        return 0.0

    gt_b = find_boundaries(gt_labels, mode="thick")
    pr_b = find_boundaries(pred_labels, mode="thick")
    if not np.any(gt_b) or not np.any(pr_b):
        return 0.0

    dist_to_gt = cv2.distanceTransform((~gt_b).astype(np.uint8), cv2.DIST_L2, 5)
    dist_to_pr = cv2.distanceTransform((~pr_b).astype(np.uint8), cv2.DIST_L2, 5)

    prec = float(np.mean(dist_to_gt[pr_b] <= tolerance_px))
    rec = float(np.mean(dist_to_pr[gt_b] <= tolerance_px))
    if prec + rec == 0.0:
        return 0.0
    return float(2.0 * prec * rec / (prec + rec))


def compute_voronoi_overlap_metrics(
    gt_voronoi: np.ndarray,
    pred_labels: np.ndarray,
    iou_thresh: float = 0.5,
    boundary_tol_px: float = 2.0,
) -> dict[str, Any]:
    """Compute Dice, IoU, Boundary F1, and 1-to-1 Hungarian matched-cell P/R/F1 (IoU >= 0.5)."""
    gt_fg = gt_voronoi > 0
    if not np.any(gt_fg):
        return {
            "dice": None,
            "iou": None,
            "boundary_f1": None,
            "matched_precision": None,
            "matched_recall": None,
            "matched_f1": None,
            "gt_cells": 0,
            "pred_cells_in_support": 0,
            "matched_cells": 0,
            "matched_pairs": [],
        }

    overlapping_pred_ids = sorted(set(int(x) for x in np.unique(pred_labels[gt_fg]) if x > 0))
    pred_fg = np.isin(pred_labels, overlapping_pred_ids) if overlapping_pred_ids else np.zeros_like(gt_fg)
    pred_masked_labels = np.where(pred_fg, pred_labels, 0)

    inter = float(np.sum(gt_fg & pred_fg))
    union = float(np.sum(gt_fg | pred_fg))
    denom_dice = float(np.sum(gt_fg) + np.sum(pred_fg))
    dice = (2.0 * inter / denom_dice) if denom_dice > 0.0 else 0.0
    iou = (inter / union) if union > 0.0 else 0.0
    bf1 = compute_boundary_f1(gt_voronoi, pred_masked_labels, tolerance_px=boundary_tol_px)

    gt_ids = [int(x) for x in np.unique(gt_voronoi) if x > 0]
    pr_ids = overlapping_pred_ids
    matched_pairs: list[tuple[int, int, float]] = []
    if gt_ids and pr_ids:
        gt_idx_map = {gid: i for i, gid in enumerate(gt_ids)}
        pr_idx_map = {pid: j for j, pid in enumerate(pr_ids)}
        iou_mat = np.zeros((len(gt_ids), len(pr_ids)), dtype=np.float64)
        gt_areas = {gid: int(np.sum(gt_voronoi == gid)) for gid in gt_ids}
        pr_areas = {pid: int(np.sum(pred_labels == pid)) for pid in pr_ids}

        both = (gt_voronoi > 0) & pred_fg
        if np.any(both):
            pair_counts = Counter(zip(gt_voronoi[both].tolist(), pred_labels[both].tolist()))
            for (gid, pid), inter_cnt in pair_counts.items():
                u = gt_areas[gid] + pr_areas[pid] - inter_cnt
                if u > 0:
                    iou_mat[gt_idx_map[gid], pr_idx_map[pid]] = inter_cnt / float(u)

        r_ind, c_ind = linear_sum_assignment(-iou_mat)
        for r, c in zip(r_ind, c_ind):
            score = float(iou_mat[r, c])
            if score >= iou_thresh:
                matched_pairs.append((pr_ids[c], gt_ids[r], round(score, 4)))

    matched = len(matched_pairs)
    prec = (matched / len(pr_ids)) if pr_ids else 0.0
    rec = (matched / len(gt_ids)) if gt_ids else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0

    return {
        "dice": round(dice, 4),
        "iou": round(iou, 4),
        "boundary_f1": round(bf1, 4) if bf1 is not None else None,
        "matched_precision": round(prec, 4),
        "matched_recall": round(rec, 4),
        "matched_f1": round(f1, 4),
        "gt_cells": len(gt_ids),
        "pred_cells_in_support": len(pr_ids),
        "matched_cells": matched,
        "matched_pairs": matched_pairs,
    }


def compute_centroid_point_matching(
    gt_points_xy: np.ndarray,
    pred_morph: MorphometryResult,
    match_factor: float = 0.5,
) -> dict[str, Any]:
    """Direct 1-to-1 matching of predicted cell centroids against raw expert points."""
    n_gt = int(len(gt_points_xy))
    pred_pts = np.array(
        [[c.centroid_x, c.centroid_y] for c in pred_morph.cells if c.exclusion_reason != "too_small"],
        dtype=np.float64,
    )
    n_pred = int(len(pred_pts))

    if n_gt == 0:
        return {
            "point_precision": 1.0 if n_pred == 0 else 0.0,
            "point_recall": None,
            "point_f1": None,
            "point_matched": 0,
            "point_gt_count": 0,
            "point_pred_count": n_pred,
        }
    if n_pred == 0 or n_gt < 2:
        return {
            "point_precision": 0.0,
            "point_recall": 0.0,
            "point_f1": 0.0,
            "point_matched": 0,
            "point_gt_count": n_gt,
            "point_pred_count": n_pred,
        }

    nn_dists, _ = cKDTree(gt_points_xy).query(gt_points_xy, k=2)
    med_nn = float(np.median(nn_dists[:, 1]))
    max_dist = max(4.0, match_factor * med_nn)

    diff = gt_points_xy[:, None, :] - pred_pts[None, :, :]
    dist_mat = np.linalg.norm(diff, axis=2)
    r_ind, c_ind = linear_sum_assignment(dist_mat)
    matched = sum(1 for r, c in zip(r_ind, c_ind) if dist_mat[r, c] <= max_dist)

    prec = matched / n_pred
    rec = matched / n_gt
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    return {
        "point_precision": round(prec, 4),
        "point_recall": round(rec, 4),
        "point_f1": round(f1, 4),
        "point_matched": matched,
        "point_gt_count": n_gt,
        "point_pred_count": n_pred,
    }
