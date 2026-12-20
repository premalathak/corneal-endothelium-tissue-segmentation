"""Classical Segmentation Models M01 and M02.

Research use only.
M01: Ridge-filter (Sato or Frangi) + seeded watershed (adapted from POC/src/classical_segmenter.py).
M02: Adaptive Gaussian threshold + morphological cleaning + distance-seeded watershed.
Neither classical model produces predictive uncertainty (uncertainty_map = None).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.filters import frangi, sato
from skimage.morphology import remove_small_objects
from skimage.segmentation import watershed


@dataclass
class ClassicalOutput:
    """Standardized output of classical segmentation models."""

    label_map: np.ndarray
    ignore_mask: np.ndarray
    evidence_map: np.ndarray  # [0, 1] border/ridge response map
    uncertainty_available: bool = False


def build_artifact_ignore_mask(raw: np.ndarray, am_cfg: dict[str, Any]) -> np.ndarray:
    """Detect dark scan borders and saturated specular reflection stripes."""
    h, w = raw.shape
    if not am_cfg.get("enabled", True):
        return np.zeros((h, w), dtype=bool)

    dark_thresh = float(am_cfg.get("dark_border_thresh", 12))
    glare_min = float(am_cfg.get("glare_min_intensity", 175.0))
    glare_sigma = float(am_cfg.get("glare_smooth_sigma", 4.0))
    close_rad = int(am_cfg.get("morph_close_radius", 3))

    dark_mask = raw <= dark_thresh
    smoothed = cv2.GaussianBlur(raw.astype(np.float32), (0, 0), sigmaX=glare_sigma, sigmaY=glare_sigma)
    glare_mask = smoothed >= glare_min
    ignore = dark_mask | glare_mask

    if close_rad > 0:
        k = 2 * close_rad + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        ignore = cv2.morphologyEx(ignore.astype(np.uint8), cv2.MORPH_CLOSE, kernel) > 0

    min_roi_frac = float(am_cfg.get("min_roi_fraction", 0.05))
    if float(np.mean(~ignore)) < min_roi_frac:
        return np.zeros((h, w), dtype=bool)
    return ignore


def _seeded_watershed_from_surfaces(
    border_score: np.ndarray,
    seed_surface: np.ndarray,
    ignore_mask: np.ndarray,
    min_peak_distance_px: int,
    peak_threshold_rel: float,
    compactness: float,
    watershed_line: bool,
) -> np.ndarray:
    """Shared seeded watershed cell extraction from border score and interior seed surface."""
    valid_roi = ~ignore_mask
    if not np.any(valid_roi):
        return np.zeros_like(border_score, dtype=np.int32)

    coords = peak_local_max(
        seed_surface,
        min_distance=int(min_peak_distance_px),
        threshold_rel=float(peak_threshold_rel),
        labels=valid_roi.astype(np.int32),
    )
    if len(coords) == 0:
        return np.zeros_like(border_score, dtype=np.int32)

    markers = np.zeros(border_score.shape, dtype=np.int32)
    for idx, (r, c) in enumerate(coords, start=1):
        markers[int(r), int(c)] = idx

    return watershed(
        border_score,
        markers=markers,
        mask=valid_roi,
        compactness=float(compactness),
        watershed_line=bool(watershed_line),
    ).astype(np.int32)


def compute_ridge_response(
    inv_norm: np.ndarray,
    ridge_type: str,
    sigmas: list[float],
) -> np.ndarray:
    """Compute normalized [0, 1] Sato or Frangi ridge response on inverted image."""
    if ridge_type == "sato":
        resp = sato(inv_norm, sigmas=sigmas, black_ridges=False, mode="reflect")
    elif ridge_type == "frangi":
        resp = frangi(inv_norm, sigmas=sigmas, black_ridges=False, mode="reflect")
    else:
        raise ValueError(f"Unknown ridge_type: {ridge_type}")

    rmax = float(np.percentile(resp, 99.5)) if np.any(resp > 0) else 1.0
    return np.clip(resp / max(rmax, 1e-6), 0.0, 1.0).astype(np.float32)


def run_m01_ridge_watershed(
    preprocessed: np.ndarray,
    ignore_mask: np.ndarray,
    cfg: dict[str, Any],
    cached_ridge: np.ndarray | None = None,
) -> ClassicalOutput:
    """M01: Ridge-filter (Sato/Frangi) + seeded watershed."""
    pre_u8 = np.clip(preprocessed, 0, 255).astype(np.uint8)
    gs_sigma = float(cfg.get("gaussian_smooth_sigma", 1.0))
    smooth = cv2.GaussianBlur(pre_u8.astype(np.float32), (0, 0), sigmaX=gs_sigma, sigmaY=gs_sigma)
    inv = np.clip((255.0 - smooth) / 255.0, 0.0, 1.0)

    if cached_ridge is None:
        sigmas = [float(s) for s in cfg.get("sato_sigmas", [1.0, 2.0, 3.0])]
        ridge_norm = compute_ridge_response(inv, str(cfg.get("ridge_type", "sato")), sigmas)
    else:
        ridge_norm = cached_ridge

    w_ridge = float(cfg.get("weight_ridge", 0.45))
    w_inv = 1.0 - w_ridge
    border_score = np.clip(w_inv * inv + w_ridge * ridge_norm, 0.0, 1.0).astype(np.float32)

    inv_u8 = np.clip(inv * 255.0, 0, 255).astype(np.uint8)
    borders_bin = (
        cv2.adaptiveThreshold(inv_u8, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 25, -4.0) > 0
    ) & (~ignore_mask)

    core_score = np.clip(1.0 - border_score, 0.0, 1.0)
    dist = ndi.distance_transform_edt((~borders_bin) & (~ignore_mask))
    dist_norm = dist / max(float(np.max(dist)), 1.0)
    seed_surface = 0.5 * core_score + 0.5 * dist_norm
    seed_surface[ignore_mask] = 0.0

    lbl = _seeded_watershed_from_surfaces(
        border_score=border_score,
        seed_surface=seed_surface,
        ignore_mask=ignore_mask,
        min_peak_distance_px=int(cfg.get("min_peak_distance_px", 9)),
        peak_threshold_rel=float(cfg.get("peak_threshold_rel", 0.15)),
        compactness=float(cfg.get("compactness", 0.01)),
        watershed_line=bool(cfg.get("watershed_line", True)),
    )
    return ClassicalOutput(label_map=lbl, ignore_mask=ignore_mask, evidence_map=border_score)


def run_m02_adaptive_watershed(
    preprocessed: np.ndarray,
    ignore_mask: np.ndarray,
    cfg: dict[str, Any],
) -> ClassicalOutput:
    """M02: Adaptive Gaussian threshold + morphological cleaning + seeded watershed."""
    pre_u8 = np.clip(preprocessed, 0, 255).astype(np.uint8)
    gs_sigma = float(cfg.get("gaussian_smooth_sigma", 1.0))
    smooth = cv2.GaussianBlur(pre_u8.astype(np.float32), (0, 0), sigmaX=gs_sigma, sigmaY=gs_sigma)
    smooth_u8 = np.clip(smooth, 0, 255).astype(np.uint8)

    block_size = int(cfg.get("adaptive_block_size", 25))
    if block_size % 2 == 0:
        block_size += 1
    offset = float(cfg.get("adaptive_offset", -4.0))

    # Bright cell interiors above local adaptive threshold
    fg_raw = (
        cv2.adaptiveThreshold(
            smooth_u8,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            block_size,
            offset,
        )
        > 0
    ) & (~ignore_mask)

    k = int(cfg.get("morph_kernel_size", 3))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    fg_clean = cv2.morphologyEx(fg_raw.astype(np.uint8), cv2.MORPH_OPEN, kernel)
    fg_clean = cv2.morphologyEx(fg_clean, cv2.MORPH_CLOSE, kernel) > 0
    fg_clean = remove_small_objects(fg_clean, max_size=12)

    dist = ndi.distance_transform_edt(fg_clean & (~ignore_mask))
    dist_norm = (dist / max(float(np.max(dist)), 1.0)).astype(np.float32)

    # Evidence map: inverted smooth + binary wall mask (higher = stronger border evidence)
    inv = np.clip((255.0 - smooth) / 255.0, 0.0, 1.0)
    wall_bin = (~fg_clean).astype(np.float32)
    evidence = np.clip(0.5 * inv + 0.5 * wall_bin, 0.0, 1.0).astype(np.float32)

    seed_surface = dist_norm.copy()
    seed_surface[ignore_mask] = 0.0

    lbl = _seeded_watershed_from_surfaces(
        border_score=evidence,
        seed_surface=seed_surface,
        ignore_mask=ignore_mask,
        min_peak_distance_px=int(cfg.get("min_peak_distance_px", 9)),
        peak_threshold_rel=float(cfg.get("peak_threshold_rel", 0.15)),
        compactness=float(cfg.get("compactness", 0.01)),
        watershed_line=bool(cfg.get("watershed_line", True)),
    )
    return ClassicalOutput(label_map=lbl, ignore_mask=ignore_mask, evidence_map=evidence)
