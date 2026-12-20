"""Reference Standard Computation (Voronoi Tessellation from Expert Points).

Research use only.
Copied and adapted from D:\\Sankara Eye Hospital\\Corneal\\POC\\src\\reference_standard.py (read-only).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.spatial import ConvexHull, QhullError, Voronoi, cKDTree


@dataclass
class ReferenceMetrics:
    """Per-image continuous Voronoi reference metrics and interior polygons."""

    cell_count: int
    unique_point_count: int
    duplicate_points_removed: int
    image_area_px2: float
    hull_area_px2: float | None
    relative_ecd_px2: float
    relative_ecd_hull_px2: float | None
    ecd_cells_per_mm2: float | None
    ecd_is_relative: bool
    interior_cell_count: int
    excluded_boundary_count: int
    cv_pct: float | None
    hex_pct: float | None
    mean_cell_area_px2: float | None
    std_cell_area_px2: float | None
    morphometry_status: str
    interior_indices: list[int] = field(default_factory=list)
    interior_areas_px2: list[float] = field(default_factory=list)
    interior_neighbour_counts: list[int] = field(default_factory=list)
    interior_polygons: list[np.ndarray] = field(default_factory=list)


def polygon_area(vertices: np.ndarray) -> float:
    x = vertices[:, 0]
    y = vertices[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def compute_reference_metrics(
    points_xy: np.ndarray,
    width: int,
    height: int,
    pixel_scale_um: float | None = None,
    min_interior_cells: int = 10,
    min_hull_cells: int = 3,
    max_vertex_dist_factor: float | None = 1.25,
    edge_length_eps: float = 1e-9,
) -> ReferenceMetrics:
    """Compute bounded interior Voronoi tessellation and polygon geometry from 2D cell centers."""
    raw_count = int(len(points_xy))
    image_area_px2 = float(width * height)

    if raw_count == 0:
        return ReferenceMetrics(
            cell_count=0,
            unique_point_count=0,
            duplicate_points_removed=0,
            image_area_px2=image_area_px2,
            hull_area_px2=None,
            relative_ecd_px2=0.0,
            relative_ecd_hull_px2=None,
            ecd_cells_per_mm2=0.0 if pixel_scale_um else None,
            ecd_is_relative=pixel_scale_um is None,
            interior_cell_count=0,
            excluded_boundary_count=0,
            cv_pct=None,
            hex_pct=None,
            mean_cell_area_px2=None,
            std_cell_area_px2=None,
            morphometry_status="zero_cells",
        )

    _, unique_idx = np.unique(np.round(points_xy, 6), axis=0, return_index=True)
    unique_idx_sorted = np.sort(unique_idx)
    pts = points_xy[unique_idx_sorted]
    unique_count = int(len(pts))
    dup_removed = raw_count - unique_count

    rel_ecd_px2 = unique_count / image_area_px2
    ecd_mm2: float | None = None
    ecd_is_relative = True
    if pixel_scale_um is not None and pixel_scale_um > 0.0:
        px_area_mm2 = (float(pixel_scale_um) / 1000.0) ** 2
        ecd_mm2 = unique_count / (image_area_px2 * px_area_mm2)
        ecd_is_relative = False

    hull_area_px2: float | None = None
    rel_ecd_hull_px2: float | None = None
    hull_vertices_set: set[int] = set()

    if unique_count >= min_hull_cells:
        try:
            hull = ConvexHull(pts)
            hull_area_px2 = float(hull.volume)
            hull_vertices_set = set(int(i) for i in hull.vertices)
            if hull_area_px2 > 0.0:
                rel_ecd_hull_px2 = unique_count / hull_area_px2
        except QhullError:
            hull_area_px2 = None

    if unique_count < 4 or hull_area_px2 is None or hull_area_px2 <= 1e-6:
        return ReferenceMetrics(
            cell_count=raw_count,
            unique_point_count=unique_count,
            duplicate_points_removed=dup_removed,
            image_area_px2=image_area_px2,
            hull_area_px2=hull_area_px2,
            relative_ecd_px2=rel_ecd_px2,
            relative_ecd_hull_px2=rel_ecd_hull_px2,
            ecd_cells_per_mm2=ecd_mm2,
            ecd_is_relative=ecd_is_relative,
            interior_cell_count=0,
            excluded_boundary_count=unique_count,
            cv_pct=None,
            hex_pct=None,
            mean_cell_area_px2=None,
            std_cell_area_px2=None,
            morphometry_status="too_few_or_collinear_points",
        )

    try:
        vor = Voronoi(pts)
    except QhullError:
        return ReferenceMetrics(
            cell_count=raw_count,
            unique_point_count=unique_count,
            duplicate_points_removed=dup_removed,
            image_area_px2=image_area_px2,
            hull_area_px2=hull_area_px2,
            relative_ecd_px2=rel_ecd_px2,
            relative_ecd_hull_px2=rel_ecd_hull_px2,
            ecd_cells_per_mm2=ecd_mm2,
            ecd_is_relative=ecd_is_relative,
            interior_cell_count=0,
            excluded_boundary_count=unique_count,
            cv_pct=None,
            hex_pct=None,
            mean_cell_area_px2=None,
            std_cell_area_px2=None,
            morphometry_status="voronoi_failed",
        )

    neighbours: list[set[int]] = [set() for _ in range(unique_count)]
    for (p1, p2), rv in zip(vor.ridge_points, vor.ridge_vertices):
        if -1 in rv or len(rv) < 2:
            continue
        seg = vor.vertices[rv[0]] - vor.vertices[rv[1]]
        if float(np.hypot(seg[0], seg[1])) > edge_length_eps:
            neighbours[int(p1)].add(int(p2))
            neighbours[int(p2)].add(int(p1))

    nn_dists, _ = cKDTree(pts).query(pts, k=2)
    median_nn_dist = float(np.median(nn_dists[:, 1]))
    max_allowed_radius = (
        float(max_vertex_dist_factor) * median_nn_dist
        if (max_vertex_dist_factor is not None and median_nn_dist > 0.0)
        else None
    )

    interior_indices: list[int] = []
    interior_areas: list[float] = []
    interior_neighbours: list[int] = []
    interior_polygons: list[np.ndarray] = []

    for i in range(unique_count):
        if i in hull_vertices_set:
            continue
        reg_idx = vor.point_region[i]
        v_idxs = vor.regions[reg_idx]
        if not v_idxs or -1 in v_idxs or len(v_idxs) < 3:
            continue
        poly = vor.vertices[v_idxs]
        if (
            np.any(poly[:, 0] < 0.0)
            or np.any(poly[:, 0] >= float(width))
            or np.any(poly[:, 1] < 0.0)
            or np.any(poly[:, 1] >= float(height))
        ):
            continue
        if max_allowed_radius is not None:
            max_r = float(np.max(np.linalg.norm(poly - pts[i], axis=1)))
            if max_r > max_allowed_radius:
                continue

        area = polygon_area(poly)
        if area <= 0.0:
            continue

        interior_indices.append(i)
        interior_areas.append(area)
        interior_neighbours.append(len(neighbours[i]))
        interior_polygons.append(poly)

    n_int = len(interior_indices)
    n_excl = unique_count - n_int

    if n_int < min_interior_cells:
        return ReferenceMetrics(
            cell_count=raw_count,
            unique_point_count=unique_count,
            duplicate_points_removed=dup_removed,
            image_area_px2=image_area_px2,
            hull_area_px2=hull_area_px2,
            relative_ecd_px2=rel_ecd_px2,
            relative_ecd_hull_px2=rel_ecd_hull_px2,
            ecd_cells_per_mm2=ecd_mm2,
            ecd_is_relative=ecd_is_relative,
            interior_cell_count=n_int,
            excluded_boundary_count=n_excl,
            cv_pct=None,
            hex_pct=None,
            mean_cell_area_px2=float(np.mean(interior_areas)) if n_int > 0 else None,
            std_cell_area_px2=float(np.std(interior_areas, ddof=1)) if n_int > 1 else None,
            morphometry_status="insufficient_interior_cells",
            interior_indices=interior_indices,
            interior_areas_px2=interior_areas,
            interior_neighbour_counts=interior_neighbours,
            interior_polygons=interior_polygons,
        )

    areas_arr = np.asarray(interior_areas, dtype=np.float64)
    mean_area = float(np.mean(areas_arr))
    std_area = float(np.std(areas_arr, ddof=1)) if n_int > 1 else 0.0
    cv_pct = float(100.0 * std_area / mean_area) if mean_area > 0.0 else None
    hex_count = sum(1 for deg in interior_neighbours if deg == 6)
    hex_pct = float(100.0 * hex_count / n_int)

    return ReferenceMetrics(
        cell_count=raw_count,
        unique_point_count=unique_count,
        duplicate_points_removed=dup_removed,
        image_area_px2=image_area_px2,
        hull_area_px2=hull_area_px2,
        relative_ecd_px2=rel_ecd_px2,
        relative_ecd_hull_px2=rel_ecd_hull_px2,
        ecd_cells_per_mm2=ecd_mm2,
        ecd_is_relative=ecd_is_relative,
        interior_cell_count=n_int,
        excluded_boundary_count=n_excl,
        cv_pct=cv_pct,
        hex_pct=hex_pct,
        mean_cell_area_px2=mean_area,
        std_cell_area_px2=std_area,
        morphometry_status="ok",
        interior_indices=interior_indices,
        interior_areas_px2=interior_areas,
        interior_neighbour_counts=interior_neighbours,
        interior_polygons=interior_polygons,
    )


def rasterize_voronoi_proxy_mask(ref: ReferenceMetrics, width: int, height: int) -> np.ndarray:
    """Rasterize valid interior Voronoi polygons into an integer label map (1-px borders = 0).

    Adapted from POC/src/phase2_evaluate.py (read-only).
    """
    canvas = np.zeros((height, width), dtype=np.int32)
    if not ref.interior_polygons:
        return canvas
    for idx, poly in enumerate(ref.interior_polygons, start=1):
        pts_int = np.round(poly).astype(np.int32).reshape((-1, 1, 2))
        cv2.fillPoly(canvas, [pts_int], color=int(idx))
    for poly in ref.interior_polygons:
        pts_int = np.round(poly).astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(canvas, [pts_int], isClosed=True, color=0, thickness=1)
    return canvas
