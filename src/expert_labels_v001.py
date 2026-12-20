"""Expert Point-to-Label-Map Rasterizer for Shared Morphometry.

Research use only.
Converts SREP-18-33533B 2D cell-center coordinates into a 2D Voronoi integer label
map (0 = 1-px borders & unannotated void, 1..K = cells) so that the exact same
morphometry_v001.analyze_label_map() engine computes all "original" parameters.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def rasterize_expert_voronoi_labels(
    points_xy: np.ndarray,
    width: int,
    height: int,
    max_radius_factor: float = 1.25,
    border_half_width_px: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize 2D cell centers into (label_map, ignore_mask) via bounded Voronoi.

    Returns:
        label_map: (H, W) int32, 0 = border/unannotated void, 1..K = cell regions.
        ignore_mask: (H, W) bool, True outside the bounded cell-point support.
    """
    if len(points_xy) == 0:
        return np.zeros((height, width), dtype=np.int32), np.ones((height, width), dtype=bool)

    _, unique_idx = np.unique(np.round(points_xy, 6), axis=0, return_index=True)
    pts = points_xy[np.sort(unique_idx)]
    if len(pts) < 2:
        return np.zeros((height, width), dtype=np.int32), np.ones((height, width), dtype=bool)

    nn_dists, _ = cKDTree(pts).query(pts, k=2)
    median_nn = float(np.median(nn_dists[:, 1]))
    max_r = max_radius_factor * median_nn if median_nn > 0.0 else float(max(width, height))

    yy, xx = np.mgrid[0:height, 0:width]
    grid = np.column_stack((xx.ravel(), yy.ravel()))
    dists, idxs = cKDTree(pts).query(grid, k=2)

    d1 = dists[:, 0].reshape(height, width)
    d2 = dists[:, 1].reshape(height, width)
    nearest = (idxs[:, 0] + 1).reshape(height, width).astype(np.int32)

    support = d1 <= max_r
    border = (d2 - d1) <= (2.0 * border_half_width_px)

    label_map = np.where(support & (~border), nearest, 0).astype(np.int32)
    ignore_mask = ~support
    return label_map, ignore_mask
