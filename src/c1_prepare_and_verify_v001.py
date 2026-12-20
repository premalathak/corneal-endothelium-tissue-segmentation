"""C1 Pipeline: Splits, Reference Values (via Shared Morphometry), and Sample Selection.

Research use only.
Creates (exclusive-create mode, versioned v001):
- outputs/tables/dataset_reference_all_v001.csv (385 rows)
- outputs/tables/split_train_v001.csv (271 rows)
- outputs/tables/split_val_v001.csv (57 rows)
- outputs/tables/split_test_v001.csv (57 rows)
- outputs/tables/split_manifest_v001.json
- outputs/tables/c1_sample_selection_v001.json
- logs/c1_run_v001.log (append-only)
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import random
import sys
import uuid
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

SRC_DIR = Path(__file__).resolve().parent
BASE_DIR = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))

from data_adapter_v001 import ImageSample, SrepPointAdapter
from expert_labels_v001 import rasterize_expert_voronoi_labels
from morphometry_v001 import analyze_label_map
from reference_standard_v001 import compute_reference_metrics

RUN_ID = f"c1_{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"


def log_line(log_path: Path, msg: str) -> None:
    ts = dt.datetime.now(dt.timezone.utc).isoformat()
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"[{ts}] [{RUN_ID}] {msg}\n")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def compute_proxy_quality(img: np.ndarray, qp_cfg: dict[str, Any]) -> float:
    lap_var = float(cv2.Laplacian(img, cv2.CV_64F).var())
    rms_contrast = float(np.std(img.astype(np.float64)))
    w_lap = float(qp_cfg["laplacian_weight"])
    w_con = float(qp_cfg["contrast_weight"])
    cap_lap = float(qp_cfg["laplacian_norm_cap"])
    cap_con = float(qp_cfg["contrast_norm_cap"])
    return round(w_lap * min(1.0, lap_var / cap_lap) + w_con * min(1.0, rms_contrast / cap_con), 6)


def assign_stratified_splits(
    rows: list[dict[str, Any]],
    ratios: dict[str, float],
    group_col: str,
    strat_col: str,
    seed: int,
) -> dict[str, list[dict[str, Any]]]:
    """Deterministically assign groups to train/val/test stratified by quality_tier (adapted from POC)."""
    rng = random.Random(seed)
    groups_by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups_by_id[str(r[group_col])].append(r)

    groups_by_stratum: dict[str, list[str]] = defaultdict(list)
    for gid in sorted(groups_by_id):
        stratum = str(groups_by_id[gid][0][strat_col])
        groups_by_stratum[stratum].append(gid)

    split_names = ["train", "val", "test"]
    ratio_vals = [float(ratios[s]) for s in split_names]
    assigned: dict[str, list[dict[str, Any]]] = {s: [] for s in split_names}

    for stratum in sorted(groups_by_stratum):
        gids = list(groups_by_stratum[stratum])
        rng.shuffle(gids)
        n = len(gids)
        exact = [n * r for r in ratio_vals]
        counts = [int(np.floor(x)) for x in exact]
        rem = n - sum(counts)
        order = sorted(range(len(split_names)), key=lambda i: (exact[i] - counts[i], -i), reverse=True)
        for i in order[:rem]:
            counts[i] += 1

        idx = 0
        for s_name, cnt in zip(split_names, counts):
            for gid in gids[idx : idx + cnt]:
                for r in groups_by_id[gid]:
                    row_copy = dict(r)
                    row_copy["split"] = s_name
                    assigned[s_name].append(row_copy)
            idx += cnt

    for s_name in split_names:
        assigned[s_name].sort(key=lambda x: str(x["image_id"]))
    return assigned


def verify_splits_disjoint(splits: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    checks = ["image_id", "group_id", "file_sha256", "pixel_sha256"]
    overlaps: dict[str, dict[str, int]] = {}
    pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    for col in checks:
        overlaps[col] = {}
        for a, b in pairs:
            sa = {str(r[col]) for r in splits[a]}
            sb = {str(r[col]) for r in splits[b]}
            inter = sa & sb
            overlaps[col][f"{a}_vs_{b}"] = len(inter)
            if inter:
                raise AssertionError(f"Leakage detected on {col} between {a} and {b}: {inter}")
    return {
        "total_rows": sum(len(v) for v in splits.values()),
        "split_counts": {k: len(v) for k, v in splits.items()},
        "overlaps": overlaps,
        "disjoint_verified": True,
    }


def write_csv_exclusive(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with open(path, "x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k) for k in fieldnames})


def _r(val: float | None, ndigits: int = 4) -> float | None:
    return round(float(val), ndigits) if val is not None else None


def main() -> None:
    cfg = yaml.safe_load((BASE_DIR / "configs" / "protocol_v001.yaml").read_text(encoding="utf-8"))
    log_path = BASE_DIR / "logs" / "c1_run_v001.log"
    log_line(log_path, "=== START C1 DATA, REFERENCE & PROTOCOL VERIFICATION ===")

    dataset_dir = Path(cfg["paths"]["dataset_dir"])
    adapter = SrepPointAdapter(dataset_dir, cfg["data"])
    records = adapter.discover_records()
    log_line(log_path, f"Discovered {len(records)} records")

    qp_cfg = cfg["quality_proxy"]
    ref_cfg = cfg["reference_voronoi"]
    m_cfg = cfg["morphometry"]

    samples: list[ImageSample] = []
    raw_rows: list[dict[str, Any]] = []
    nonzero_scores: list[float] = []

    for rec in records:
        samp = adapter.load_sample(rec)
        samples.append(samp)
        score = compute_proxy_quality(samp.image, qp_cfg)
        if len(samp.points_xy) > 0:
            nonzero_scores.append(score)

        file_hash = sha256_file(samp.image_path)
        pixel_hash = hashlib.sha256(samp.image.tobytes()).hexdigest()

        # Expert label map -> shared morphometry_v001 engine
        exp_lbl, exp_ign = rasterize_expert_voronoi_labels(
            samp.points_xy,
            samp.width,
            samp.height,
            max_radius_factor=float(ref_cfg["max_vertex_dist_factor"]),
        )
        exp_morph = analyze_label_map(
            exp_lbl,
            pixel_scale_um=m_cfg["pixel_scale_um"],
            ignore_mask=exp_ign,
            min_cell_area_px=int(m_cfg["min_cell_area_px"]),
            border_width_px=int(m_cfg["border_width_px"]),
            rag_dilation_px=int(m_cfg["rag_dilation_px"]),
            max_border_gap_px=float(m_cfg["max_border_gap_px"]),
            min_valid_cells=int(m_cfg["min_valid_cells"]),
            ddof=int(m_cfg["ddof"]),
            raster_order=True,
            treat_outer_void_as_border=True,
        )

        # Also retain continuous Voronoi reference for transparency
        cont_ref = compute_reference_metrics(
            samp.points_xy,
            samp.width,
            samp.height,
            pixel_scale_um=m_cfg["pixel_scale_um"],
            min_interior_cells=int(ref_cfg["min_interior_cells"]),
            min_hull_cells=int(ref_cfg["min_hull_cells"]),
            max_vertex_dist_factor=float(ref_cfg["max_vertex_dist_factor"]),
        )

        raw_rows.append(
            {
                "image_id": samp.image_id,
                "group_id": samp.group_id,
                "image_filename": samp.image_path.name,
                "width": samp.width,
                "height": samp.height,
                "file_sha256": file_hash,
                "pixel_sha256": pixel_hash,
                "raw_point_count": len(samp.points_xy),
                "dropped_oob_count": samp.dropped_oob_count,
                "proxy_quality_score": score,
                "quality_tier": "",
                "intensity_mean": round(float(np.mean(samp.image)), 4),
                "intensity_std": round(float(np.std(samp.image)), 4),
                # Shared morphometry outputs on expert labels ("original" values)
                "orig_num_valid": exp_morph.n_valid,
                "orig_n_total_cells": exp_morph.n_total_cells,
                "orig_excluded_cell_count": exp_morph.excluded_cell_count,
                "orig_excluded_area_fraction": _r(exp_morph.excluded_area_fraction, 6),
                "orig_area_valid_px2": round(exp_morph.valid_cells_area_px2, 2),
                "orig_area_roi_px2": round(exp_morph.analysed_roi_area_px2, 2),
                "orig_ecd_per_1000px2": _r(exp_morph.ecd_valid_area_per_1000px2, 4),
                "orig_ecd_roi_per_1000px2": _r(exp_morph.ecd_roi_area_per_1000px2, 4),
                "orig_ecd_is_relative": exp_morph.ecd_is_relative,
                "orig_ave_px2": _r(exp_morph.mean_cell_area_px2, 4),
                "orig_sd_px2": _r(exp_morph.std_cell_area_px2, 4),
                "orig_cv_pct": _r(exp_morph.cv_pct, 4),
                "orig_hex_pct": _r(exp_morph.hex_pct, 4),
                "orig_pct_nbr_4": _r(exp_morph.pct_nbr_4, 4),
                "orig_pct_nbr_5": _r(exp_morph.pct_nbr_5, 4),
                "orig_pct_nbr_6": _r(exp_morph.pct_nbr_6, 4),
                "orig_pct_nbr_7": _r(exp_morph.pct_nbr_7, 4),
                "orig_pct_nbr_8plus": _r(exp_morph.pct_nbr_8plus, 4),
                "orig_area_min_px2": _r(exp_morph.area_min_px2, 2),
                "orig_area_p10_px2": _r(exp_morph.area_p10_px2, 2),
                "orig_area_p50_px2": _r(exp_morph.area_p50_px2, 2),
                "orig_area_p90_px2": _r(exp_morph.area_p90_px2, 2),
                "orig_area_max_px2": _r(exp_morph.area_max_px2, 2),
                "orig_morphometry_status": exp_morph.morphometry_status,
                # Continuous polygon Voronoi reference (auxiliary audit)
                "voronoi_poly_n_int": cont_ref.interior_cell_count,
                "voronoi_poly_cv_pct": _r(cont_ref.cv_pct, 4),
                "voronoi_poly_hex_pct": _r(cont_ref.hex_pct, 4),
                "voronoi_poly_status": cont_ref.morphometry_status,
            }
        )

    t1, t2 = [float(x) for x in np.quantile(nonzero_scores, [1.0 / 3.0, 2.0 / 3.0])]
    for r in raw_rows:
        if r["raw_point_count"] == 0:
            r["quality_tier"] = qp_cfg["zero_cell_tier_name"]
        elif r["proxy_quality_score"] <= t1:
            r["quality_tier"] = "low"
        elif r["proxy_quality_score"] <= t2:
            r["quality_tier"] = "medium"
        else:
            r["quality_tier"] = "high"

    splits = assign_stratified_splits(
        raw_rows,
        cfg["data"]["split_ratios"],
        group_col=cfg["data"]["group_column"],
        strat_col=cfg["data"]["stratify_column"],
        seed=int(cfg["project"]["seed"]),
    )
    disjoint_report = verify_splits_disjoint(splits)
    log_line(log_path, f"Splits verified disjoint: {json.dumps(disjoint_report['split_counts'])}")

    all_rows = sorted(
        splits["train"] + splits["val"] + splits["test"],
        key=lambda x: str(x["image_id"]),
    )
    fieldnames = list(all_rows[0].keys())

    write_csv_exclusive(BASE_DIR / cfg["paths"]["splits"]["all_reference_csv"], all_rows, fieldnames)
    write_csv_exclusive(BASE_DIR / cfg["paths"]["splits"]["train_csv"], splits["train"], fieldnames)
    write_csv_exclusive(BASE_DIR / cfg["paths"]["splits"]["val_csv"], splits["val"], fieldnames)
    write_csv_exclusive(BASE_DIR / cfg["paths"]["splits"]["test_csv"], splits["test"], fieldnames)

    # Select 3 test sample images deterministically by approved rule (metadata/reference only)
    valid_test = [r for r in splits["test"] if r["orig_morphometry_status"] == "ok"]
    by_num = sorted(valid_test, key=lambda r: (r["orig_num_valid"], r["image_id"]))
    by_qual = sorted(valid_test, key=lambda r: (r["proxy_quality_score"], r["image_id"]))

    highest_row = by_num[-1]
    median_row = by_num[len(by_num) // 2]
    lowest_q_row = by_qual[0]
    # Ensure 3 distinct images if lowest_q collided with highest/median
    for cand in by_qual:
        if cand["image_id"] not in {highest_row["image_id"], median_row["image_id"]}:
            lowest_q_row = cand
            break

    sample_sel = {
        "run_id": RUN_ID,
        "rule": cfg["explainability_sample_rule"],
        "valid_test_count": len(valid_test),
        "selected_samples": [
            {
                "category": "highest_valid_cell_count",
                "image_id": highest_row["image_id"],
                "orig_num_valid": highest_row["orig_num_valid"],
                "proxy_quality_score": highest_row["proxy_quality_score"],
                "quality_tier": highest_row["quality_tier"],
            },
            {
                "category": "median_valid_cell_count",
                "image_id": median_row["image_id"],
                "orig_num_valid": median_row["orig_num_valid"],
                "proxy_quality_score": median_row["proxy_quality_score"],
                "quality_tier": median_row["quality_tier"],
            },
            {
                "category": "lowest_proxy_quality_score",
                "image_id": lowest_q_row["image_id"],
                "orig_num_valid": lowest_q_row["orig_num_valid"],
                "proxy_quality_score": lowest_q_row["proxy_quality_score"],
                "quality_tier": lowest_q_row["quality_tier"],
            },
        ],
    }

    split_manifest = {
        "run_id": RUN_ID,
        "seed": int(cfg["project"]["seed"]),
        "quality_tertile_cutoffs": {"low_med": t1, "med_high": t2},
        "disjoint_report": disjoint_report,
        "tier_distribution": {
            sp: dict(Counter(r["quality_tier"] for r in rows)) for sp, rows in splits.items()
        },
        "valid_morphometry_counts": {
            sp: sum(1 for r in rows if r["orig_morphometry_status"] == "ok") for sp, rows in splits.items()
        },
        "csv_sha256": {
            "all_reference": sha256_file(BASE_DIR / cfg["paths"]["splits"]["all_reference_csv"]),
            "train": sha256_file(BASE_DIR / cfg["paths"]["splits"]["train_csv"]),
            "val": sha256_file(BASE_DIR / cfg["paths"]["splits"]["val_csv"]),
            "test": sha256_file(BASE_DIR / cfg["paths"]["splits"]["test_csv"]),
        },
    }

    with open(BASE_DIR / cfg["paths"]["splits"]["split_manifest_json"], "x", encoding="utf-8") as f:
        json.dump(split_manifest, f, indent=2)
    with open(BASE_DIR / "outputs" / "tables" / "c1_sample_selection_v001.json", "x", encoding="utf-8") as f:
        json.dump(sample_sel, f, indent=2)

    # Summary stats on valid original reference images
    valid_all = [r for r in all_rows if r["orig_morphometry_status"] == "ok"]
    summary = {
        "run_id": RUN_ID,
        "total_images": len(all_rows),
        "valid_morphometry_images": len(valid_all),
        "split_counts": disjoint_report["split_counts"],
        "valid_morphometry_by_split": split_manifest["valid_morphometry_counts"],
        "tier_distribution": split_manifest["tier_distribution"],
        "orig_num_valid_range": [min(r["orig_num_valid"] for r in valid_all), max(r["orig_num_valid"] for r in valid_all)],
        "orig_ecd_1k_median": round(float(np.median([r["orig_ecd_per_1000px2"] for r in valid_all])), 4),
        "orig_cv_pct_median": round(float(np.median([r["orig_cv_pct"] for r in valid_all])), 4),
        "orig_hex_pct_median": round(float(np.median([r["orig_hex_pct"] for r in valid_all])), 4),
        "selected_test_samples": sample_sel["selected_samples"],
    }
    log_line(log_path, f"C1 summary: {json.dumps(summary)}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
