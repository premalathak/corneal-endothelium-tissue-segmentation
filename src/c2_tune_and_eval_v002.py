"""C2 Pipeline v002: Fast Resumable Validation Tuning & Train+Val Export for M01 & M02.

Research use only.
Never accesses split_test_v001.csv.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import itertools
import json
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

SRC_DIR = Path(__file__).resolve().parent
BASE_DIR = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))

from classical_models_v001 import (
    build_artifact_ignore_mask,
    compute_ridge_response,
    run_m01_ridge_watershed,
    run_m02_adaptive_watershed,
)
from data_adapter_v001 import SrepPointAdapter
from eval_metrics_v001 import (
    _norm_err,
    _to_float_or_none,
    _within_tol,
    evaluate_image_prediction,
    summarize_split_rows,
)
from expert_labels_v001 import rasterize_expert_voronoi_labels
from morphometry_v001 import analyze_label_map
from preprocessing_v001 import PreprocessingPipeline

RUN_ID = f"c2_{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"


def log_line(log_path: Path, msg: str) -> None:
    ts = dt.datetime.now(dt.timezone.utc).isoformat()
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"[{ts}] [{RUN_ID}] {msg}\n")


def load_split_rows(csv_path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            out[row["image_id"]] = dict(row)
    return out


def write_csv_exclusive(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    fieldnames = list(rows[0].keys())
    with open(path, "x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def fast_morph_trial_score(
    ref_row: dict[str, Any],
    morph: Any,
    tol_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Fast validation trial scoring (morphometry agreement only, skipping pixel overlap)."""
    std = tol_cfg["standard"]
    o_ecd = _to_float_or_none(ref_row.get("orig_ecd_per_1000px2"))
    o_cv = _to_float_or_none(ref_row.get("orig_cv_pct"))
    o_hex = _to_float_or_none(ref_row.get("orig_hex_pct"))

    m_ecd = morph.ecd_valid_area_per_1000px2
    m_cv = morph.cv_pct
    m_hex = morph.hex_pct

    w_ecd = _within_tol(o_ecd, m_ecd, float(std["ecd_rel_pct"]), "rel_pct")
    w_cv = _within_tol(o_cv, m_cv, float(std["cv_rel_pct"]), "rel_pct")
    w_hex = _within_tol(o_hex, m_hex, float(std["hex_abs_pp"]), "abs")

    all3 = (
        int(bool(w_ecd) and bool(w_cv) and bool(w_hex))
        if (w_ecd is not None and w_cv is not None and w_hex is not None)
        else None
    )
    ne_list = [
        _norm_err(o_ecd, m_ecd, float(std["ecd_rel_pct"]), "rel_pct"),
        _norm_err(o_cv, m_cv, float(std["cv_rel_pct"]), "rel_pct"),
        _norm_err(o_hex, m_hex, float(std["hex_abs_pp"]), "abs"),
    ]
    mean_ne = float(np.mean(ne_list)) if all(x is not None for x in ne_list) else None
    return {
        "orig_ok": ref_row.get("orig_morphometry_status") == "ok",
        "w_ecd": int(w_ecd) if w_ecd is not None else None,
        "w_cv": int(w_cv) if w_cv is not None else None,
        "w_hex": int(w_hex) if w_hex is not None else None,
        "all3": all3,
        "mean_ne": mean_ne,
    }


def summarize_fast_trials(recs: list[dict[str, Any]], runtime_mean: float) -> dict[str, Any]:
    orig_ok = [r for r in recs if r["orig_ok"]]
    both_ok = [r for r in orig_ok if r["all3"] is not None]
    n_orig = len(orig_ok)
    n_all3 = sum(1 for r in orig_ok if r["all3"] == 1)
    return {
        "n_total": len(recs),
        "n_orig_valid": n_orig,
        "n_both_valid": len(both_ok),
        "n_all3_std": n_all3,
        "pct_all3_std_of_orig_valid": round(100.0 * n_all3 / n_orig, 2) if n_orig else 0.0,
        "n_ecd_std": sum(1 for r in orig_ok if r["w_ecd"] == 1),
        "n_cv_std": sum(1 for r in orig_ok if r["w_cv"] == 1),
        "n_hex_std": sum(1 for r in orig_ok if r["w_hex"] == 1),
        "mean_norm_err_std": round(float(np.mean([r["mean_ne"] for r in both_ok])), 6) if both_ok else None,
        "mean_runtime_sec": round(runtime_mean, 5),
    }


def select_best_trial(trials: list[dict[str, Any]]) -> dict[str, Any]:
    return sorted(
        trials,
        key=lambda t: (
            -int(t["n_all3_std"]),
            float(t["mean_norm_err_std"]) if t["mean_norm_err_std"] is not None else 1e9,
            float(t["mean_runtime_sec"]) if t["mean_runtime_sec"] is not None else 1e9,
        ),
    )[0]


def stage_tune(proto_cfg: dict[str, Any], search_cfg: dict[str, Any], log_path: Path) -> None:
    log_line(log_path, "=== C2 STAGE TUNE v002 (VAL ONLY, FAST SCORING) ===")
    dataset_dir = Path(proto_cfg["paths"]["dataset_dir"])
    adapter = SrepPointAdapter(dataset_dir, proto_cfg["data"])
    records_by_id = {r["image_id"]: r for r in adapter.discover_records()}
    val_rows = load_split_rows(BASE_DIR / proto_cfg["paths"]["splits"]["val_csv"])

    prep = PreprocessingPipeline(proto_cfg["preprocessing"])
    if not proto_cfg["preprocessing"].get("corpus_scaler", {}).get("enabled", False):
        prep.fit([], split_name="train")

    val_ids = sorted(val_rows.keys())
    val_cache: dict[str, dict[str, Any]] = {}
    for iid in val_ids:
        samp = adapter.load_sample(records_by_id[iid])
        val_cache[iid] = {
            "pre": prep.transform(samp.image),
            "ign": build_artifact_ignore_mask(samp.image, search_cfg["artifact_mask"]),
            "ref_row": val_rows[iid],
        }
    print(f"Prepared {len(val_ids)} validation images.", flush=True)

    m_cfg = proto_cfg["morphometry"]
    tol_cfg = proto_cfg["tolerances"]

    m01_grid = search_cfg["m01_search"]
    ridge_cache: dict[str, dict[str, np.ndarray]] = {}
    sigma = float(m01_grid["gaussian_smooth_sigma"][0])
    sigmas = [float(s) for s in m01_grid["sato_sigmas"][0]]
    for rtype in m01_grid["ridge_type"]:
        ridge_cache[rtype] = {}
        for iid in val_ids:
            smooth = cv2.GaussianBlur(val_cache[iid]["pre"].astype(np.float32), (0, 0), sigmaX=sigma, sigmaY=sigma)
            inv = np.clip((255.0 - smooth) / 255.0, 0.0, 1.0)
            ridge_cache[rtype][iid] = compute_ridge_response(inv, rtype, sigmas)
        print(f"Precomputed {rtype} ridge responses for {len(val_ids)} val images.", flush=True)

    all_trials: list[dict[str, Any]] = []

    m01_combos = list(
        itertools.product(
            m01_grid["ridge_type"],
            m01_grid["weight_ridge"],
            m01_grid["min_peak_distance_px"],
            m01_grid["peak_threshold_rel"],
        )
    )
    m01_trials: list[dict[str, Any]] = []
    for idx, (rtype, w_ridge, mdist, prel) in enumerate(m01_combos, start=1):
        cfg_i = {
            "ridge_type": rtype,
            "gaussian_smooth_sigma": sigma,
            "sato_sigmas": sigmas,
            "weight_ridge": float(w_ridge),
            "min_peak_distance_px": int(mdist),
            "peak_threshold_rel": float(prel),
            "compactness": float(m01_grid["compactness"]),
            "watershed_line": bool(m01_grid["watershed_line"]),
        }
        recs = []
        rts = []
        for iid in val_ids:
            item = val_cache[iid]
            t0 = time.perf_counter()
            out = run_m01_ridge_watershed(item["pre"], item["ign"], cfg_i, cached_ridge=ridge_cache[rtype][iid])
            morph = analyze_label_map(
                out.label_map,
                pixel_scale_um=m_cfg["pixel_scale_um"],
                ignore_mask=out.ignore_mask,
                min_cell_area_px=int(m_cfg["min_cell_area_px"]),
                border_width_px=int(m_cfg["border_width_px"]),
                rag_dilation_px=int(m_cfg["rag_dilation_px"]),
                max_border_gap_px=float(m_cfg["max_border_gap_px"]),
                min_valid_cells=int(m_cfg["min_valid_cells"]),
                ddof=int(m_cfg["ddof"]),
                raster_order=False,
            )
            rts.append(time.perf_counter() - t0)
            recs.append(fast_morph_trial_score(item["ref_row"], morph, tol_cfg))
        summ = summarize_fast_trials(recs, float(np.mean(rts)))
        trial = {"model": "M01_Ridge_Watershed", "trial_idx": idx, "params_json": json.dumps(cfg_i), **summ}
        m01_trials.append(trial)
        all_trials.append(trial)
        print(f"[M01 {idx}/{len(m01_combos)}] {rtype} w={w_ridge} d={mdist} rel={prel} -> all3={summ['n_all3_std']}/{summ['n_orig_valid']} ne={summ['mean_norm_err_std']}", flush=True)

    m02_grid = search_cfg["m02_search"]
    m02_combos = list(
        itertools.product(
            m02_grid["adaptive_block_size"],
            m02_grid["adaptive_offset"],
            m02_grid["morph_kernel_size"],
            m02_grid["min_peak_distance_px"],
        )
    )
    m02_trials: list[dict[str, Any]] = []
    for idx, (bsize, offset, ksize, mdist) in enumerate(m02_combos, start=1):
        cfg_i = {
            "gaussian_smooth_sigma": float(m02_grid["gaussian_smooth_sigma"][0]),
            "adaptive_block_size": int(bsize),
            "adaptive_offset": float(offset),
            "morph_kernel_size": int(ksize),
            "min_peak_distance_px": int(mdist),
            "peak_threshold_rel": float(m02_grid["peak_threshold_rel"][0]),
            "compactness": float(m02_grid["compactness"]),
            "watershed_line": bool(m02_grid["watershed_line"]),
        }
        recs = []
        rts = []
        for iid in val_ids:
            item = val_cache[iid]
            t0 = time.perf_counter()
            out = run_m02_adaptive_watershed(item["pre"], item["ign"], cfg_i)
            morph = analyze_label_map(
                out.label_map,
                pixel_scale_um=m_cfg["pixel_scale_um"],
                ignore_mask=out.ignore_mask,
                min_cell_area_px=int(m_cfg["min_cell_area_px"]),
                border_width_px=int(m_cfg["border_width_px"]),
                rag_dilation_px=int(m_cfg["rag_dilation_px"]),
                max_border_gap_px=float(m_cfg["max_border_gap_px"]),
                min_valid_cells=int(m_cfg["min_valid_cells"]),
                ddof=int(m_cfg["ddof"]),
                raster_order=False,
            )
            rts.append(time.perf_counter() - t0)
            recs.append(fast_morph_trial_score(item["ref_row"], morph, tol_cfg))
        summ = summarize_fast_trials(recs, float(np.mean(rts)))
        trial = {"model": "M02_Adaptive_Watershed", "trial_idx": idx, "params_json": json.dumps(cfg_i), **summ}
        m02_trials.append(trial)
        all_trials.append(trial)
        print(f"[M02 {idx}/{len(m02_combos)}] blk={bsize} off={offset} k={ksize} d={mdist} -> all3={summ['n_all3_std']}/{summ['n_orig_valid']} ne={summ['mean_norm_err_std']}", flush=True)

    best_m01 = select_best_trial(m01_trials)
    best_m02 = select_best_trial(m02_trials)

    trials_csv = BASE_DIR / "outputs" / "tables" / "c2_val_tuning_trials_v001.csv"
    write_csv_exclusive(trials_csv, all_trials)

    frozen_cfg = {
        "run_id": RUN_ID,
        "seed": int(proto_cfg["project"]["seed"]),
        "tuned_on": "val_only",
        "artifact_mask": search_cfg["artifact_mask"],
        "M01_Ridge_Watershed": {
            "params": json.loads(best_m01["params_json"]),
            "val_tune_summary": {k: v for k, v in best_m01.items() if k != "params_json"},
        },
        "M02_Adaptive_Watershed": {
            "params": json.loads(best_m02["params_json"]),
            "val_tune_summary": {k: v for k, v in best_m02.items() if k != "params_json"},
        },
    }
    frozen_path = BASE_DIR / "configs" / "classical_frozen_v001.yaml"
    with open(frozen_path, "x", encoding="utf-8") as f:
        yaml.safe_dump(frozen_cfg, f, sort_keys=False)

    log_line(log_path, f"Saved {trials_csv} and {frozen_path}")
    print(json.dumps({"best_m01": frozen_cfg["M01_Ridge_Watershed"], "best_m02": frozen_cfg["M02_Adaptive_Watershed"]}, indent=2))


def stage_export(proto_cfg: dict[str, Any], log_path: Path, model_filter: str | None = None) -> None:
    log_line(log_path, f"=== C2 STAGE EXPORT v002 (TRAIN + VAL ONLY; filter={model_filter}) ===")
    frozen_cfg = yaml.safe_load((BASE_DIR / "configs" / "classical_frozen_v001.yaml").read_text(encoding="utf-8"))
    dataset_dir = Path(proto_cfg["paths"]["dataset_dir"])
    adapter = SrepPointAdapter(dataset_dir, proto_cfg["data"])
    records_by_id = {r["image_id"]: r for r in adapter.discover_records()}

    train_rows = load_split_rows(BASE_DIR / proto_cfg["paths"]["splits"]["train_csv"])
    val_rows = load_split_rows(BASE_DIR / proto_cfg["paths"]["splits"]["val_csv"])

    prep = PreprocessingPipeline(proto_cfg["preprocessing"])
    if not proto_cfg["preprocessing"].get("corpus_scaler", {}).get("enabled", False):
        prep.fit([], split_name="train")

    m_cfg = proto_cfg["morphometry"]
    tol_cfg = proto_cfg["tolerances"]
    ref_cfg = proto_cfg["reference_voronoi"]
    am_cfg = frozen_cfg["artifact_mask"]

    models_spec = [
        ("M01_Ridge_Watershed", frozen_cfg["M01_Ridge_Watershed"]["params"], run_m01_ridge_watershed),
        ("M02_Adaptive_Watershed", frozen_cfg["M02_Adaptive_Watershed"]["params"], run_m02_adaptive_watershed),
    ]
    if model_filter:
        models_spec = [m for m in models_spec if m[0].startswith(model_filter)]

    summary_report: dict[str, Any] = {"run_id": RUN_ID, "models": {}}

    for model_id, m_params, fn in models_spec:
        pred_dir = BASE_DIR / "outputs" / "predictions" / model_id
        pred_dir.mkdir(parents=True, exist_ok=True)
        model_rows: list[dict[str, Any]] = []
        val_only_rows: list[dict[str, Any]] = []

        for sp_name, sp_dict in [("train", train_rows), ("val", val_rows)]:
            ids = sorted(sp_dict.keys())
            for idx, iid in enumerate(ids, start=1):
                samp = adapter.load_sample(records_by_id[iid])
                pre = prep.transform(samp.image)
                ign = build_artifact_ignore_mask(samp.image, am_cfg)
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
                    raster_order=False,
                )
                gt_valid = exp_morph.valid_label_map if exp_morph.valid_label_map is not None else np.zeros_like(exp_lbl)

                t0 = time.perf_counter()
                out = fn(pre, ign, m_params)
                morph = analyze_label_map(
                    out.label_map,
                    pixel_scale_um=m_cfg["pixel_scale_um"],
                    ignore_mask=out.ignore_mask,
                    min_cell_area_px=int(m_cfg["min_cell_area_px"]),
                    border_width_px=int(m_cfg["border_width_px"]),
                    rag_dilation_px=int(m_cfg["rag_dilation_px"]),
                    max_border_gap_px=float(m_cfg["max_border_gap_px"]),
                    min_valid_cells=int(m_cfg["min_valid_cells"]),
                    ddof=int(m_cfg["ddof"]),
                    raster_order=True,
                )
                rt = time.perf_counter() - t0
                raster_lbl = morph.raster_label_map if morph.raster_label_map is not None else out.label_map
                npz_path = pred_dir / f"{iid}_v001.npz"
                with open(npz_path, "xb") as f:
                    np.savez_compressed(
                        f,
                        label_map=raster_lbl.astype(np.int32),
                        ignore_mask=out.ignore_mask.astype(bool),
                        evidence_map=out.evidence_map.astype(np.float32),
                    )
                row = evaluate_image_prediction(
                    model_id,
                    samp,
                    sp_name,
                    sp_dict[iid],
                    gt_valid,
                    morph,
                    rt,
                    tol_cfg,
                    m_cfg,
                )
                model_rows.append(row)
                if sp_name == "val":
                    val_only_rows.append(row)
                if idx % 50 == 0 or idx == len(ids):
                    print(f"[{model_id}] {sp_name} {idx}/{len(ids)}", flush=True)

        csv_path = BASE_DIR / "outputs" / "tables" / f"c2_{model_id}_train_val_v001.csv"
        write_csv_exclusive(csv_path, model_rows)
        val_sum = summarize_split_rows(val_only_rows)
        summary_report["models"][model_id] = {
            "csv_path": str(csv_path),
            "csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
            "val_summary": val_sum,
            "uncertainty_available": False,
        }
        log_line(log_path, f"Exported {model_id} train+val ({len(model_rows)} rows): val={json.dumps(val_sum)}")

    sum_name = f"c2_val_summary_{model_filter}_v001.json" if model_filter else "c2_val_summary_v001.json"
    sum_path = BASE_DIR / "outputs" / "tables" / sum_name
    with open(sum_path, "x", encoding="utf-8") as f:
        json.dump(summary_report, f, indent=2)
    print(json.dumps(summary_report, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["tune", "export"], required=True)
    parser.add_argument("--model", default=None)
    args = parser.parse_args()

    proto_cfg = yaml.safe_load((BASE_DIR / "configs" / "protocol_v001.yaml").read_text(encoding="utf-8"))
    search_cfg = yaml.safe_load((BASE_DIR / "configs" / "c2_classical_search_v001.yaml").read_text(encoding="utf-8"))
    log_path = BASE_DIR / "logs" / "c2_run_v001.log"

    if args.stage == "tune":
        stage_tune(proto_cfg, search_cfg, log_path)
    else:
        stage_export(proto_cfg, log_path, model_filter=args.model)


if __name__ == "__main__":
    main()
