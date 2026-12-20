"""C2 Pipeline: Tune M01 and M02 on Validation Only, Freeze Configs, Export Train+Val.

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
from data_adapter_v001 import ImageSample, SrepPointAdapter
from eval_metrics_v001 import evaluate_image_prediction, summarize_split_rows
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


def prepare_cached_samples(
    ids: list[str],
    records_by_id: dict[str, dict[str, Any]],
    ref_rows: dict[str, dict[str, Any]],
    adapter: SrepPointAdapter,
    prep: PreprocessingPipeline,
    proto_cfg: dict[str, Any],
    am_cfg: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    ref_cfg = proto_cfg["reference_voronoi"]
    m_cfg = proto_cfg["morphometry"]
    cache: dict[str, dict[str, Any]] = {}

    for iid in ids:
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
        )
        gt_valid = exp_morph.valid_label_map if exp_morph.valid_label_map is not None else np.zeros_like(exp_lbl)
        cache[iid] = {
            "sample": samp,
            "preprocessed": pre,
            "ignore_mask": ign,
            "gt_valid": gt_valid,
            "ref_row": ref_rows[iid],
        }
    return cache


def write_csv_exclusive(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    fieldnames = list(rows[0].keys())
    with open(path, "x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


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
    log_line(log_path, "=== C2 STAGE TUNE (VAL ONLY) ===")
    dataset_dir = Path(proto_cfg["paths"]["dataset_dir"])
    adapter = SrepPointAdapter(dataset_dir, proto_cfg["data"])
    records_by_id = {r["image_id"]: r for r in adapter.discover_records()}

    train_rows = load_split_rows(BASE_DIR / proto_cfg["paths"]["splits"]["train_csv"])
    val_rows = load_split_rows(BASE_DIR / proto_cfg["paths"]["splits"]["val_csv"])

    prep = PreprocessingPipeline(proto_cfg["preprocessing"])
    train_imgs = [adapter.load_sample(records_by_id[iid]).image for iid in sorted(train_rows)]
    prep.fit(train_imgs, split_name="train")

    val_ids = sorted(val_rows.keys())
    val_cache = prepare_cached_samples(
        val_ids,
        records_by_id,
        val_rows,
        adapter,
        prep,
        proto_cfg,
        search_cfg["artifact_mask"],
    )
    m_cfg = proto_cfg["morphometry"]
    tol_cfg = proto_cfg["tolerances"]

    # Precompute ridge maps on val for speed
    m01_grid = search_cfg["m01_search"]
    ridge_cache: dict[str, dict[str, np.ndarray]] = {}
    for rtype in m01_grid["ridge_type"]:
        ridge_cache[rtype] = {}
        sigma = float(m01_grid["gaussian_smooth_sigma"][0])
        sigmas = [float(s) for s in m01_grid["sato_sigmas"][0]]
        for iid in val_ids:
            pre_u8 = val_cache[iid]["preprocessed"]
            smooth = cv2.GaussianBlur(pre_u8.astype(np.float32), (0, 0), sigmaX=sigma, sigmaY=sigma)
            inv = np.clip((255.0 - smooth) / 255.0, 0.0, 1.0)
            ridge_cache[rtype][iid] = compute_ridge_response(inv, rtype, sigmas)

    all_trials: list[dict[str, Any]] = []

    # 1. Tune M01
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
            "gaussian_smooth_sigma": float(m01_grid["gaussian_smooth_sigma"][0]),
            "sato_sigmas": list(m01_grid["sato_sigmas"][0]),
            "weight_ridge": float(w_ridge),
            "min_peak_distance_px": int(mdist),
            "peak_threshold_rel": float(prel),
            "compactness": float(m01_grid["compactness"]),
            "watershed_line": bool(m01_grid["watershed_line"]),
        }
        eval_rows = []
        for iid in val_ids:
            item = val_cache[iid]
            t0 = time.perf_counter()
            out = run_m01_ridge_watershed(
                item["preprocessed"], item["ignore_mask"], cfg_i, cached_ridge=ridge_cache[rtype][iid]
            )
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
            )
            rt = time.perf_counter() - t0
            eval_rows.append(
                evaluate_image_prediction(
                    "M01_Ridge_Watershed",
                    item["sample"],
                    "val",
                    item["ref_row"],
                    item["gt_valid"],
                    morph,
                    rt,
                    tol_cfg,
                    m_cfg,
                )
            )
        summ = summarize_split_rows(eval_rows)
        trial = {"model": "M01_Ridge_Watershed", "trial_idx": idx, "params_json": json.dumps(cfg_i), **summ}
        m01_trials.append(trial)
        all_trials.append(trial)
        if idx % 9 == 0 or idx == len(m01_combos):
            print(f"[M01 val tune {idx}/{len(m01_combos)}] all3={summ['n_all3_std']}/{summ['n_orig_valid']} norm_err={summ['mean_norm_err_std']}", flush=True)

    # 2. Tune M02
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
        eval_rows = []
        for iid in val_ids:
            item = val_cache[iid]
            t0 = time.perf_counter()
            out = run_m02_adaptive_watershed(item["preprocessed"], item["ignore_mask"], cfg_i)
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
            )
            rt = time.perf_counter() - t0
            eval_rows.append(
                evaluate_image_prediction(
                    "M02_Adaptive_Watershed",
                    item["sample"],
                    "val",
                    item["ref_row"],
                    item["gt_valid"],
                    morph,
                    rt,
                    tol_cfg,
                    m_cfg,
                )
            )
        summ = summarize_split_rows(eval_rows)
        trial = {"model": "M02_Adaptive_Watershed", "trial_idx": idx, "params_json": json.dumps(cfg_i), **summ}
        m02_trials.append(trial)
        all_trials.append(trial)
        if idx % 9 == 0 or idx == len(m02_combos):
            print(f"[M02 val tune {idx}/{len(m02_combos)}] all3={summ['n_all3_std']}/{summ['n_orig_valid']} norm_err={summ['mean_norm_err_std']}", flush=True)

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
            "val_summary": {k: v for k, v in best_m01.items() if k != "params_json"},
        },
        "M02_Adaptive_Watershed": {
            "params": json.loads(best_m02["params_json"]),
            "val_summary": {k: v for k, v in best_m02.items() if k != "params_json"},
        },
    }
    frozen_path = BASE_DIR / "configs" / "classical_frozen_v001.yaml"
    with open(frozen_path, "x", encoding="utf-8") as f:
        yaml.safe_dump(frozen_cfg, f, sort_keys=False)

    log_line(log_path, f"Saved {trials_csv} and frozen {frozen_path}")
    print(json.dumps({"best_m01": frozen_cfg["M01_Ridge_Watershed"], "best_m02": frozen_cfg["M02_Adaptive_Watershed"]}, indent=2))


def stage_export(proto_cfg: dict[str, Any], log_path: Path) -> None:
    log_line(log_path, "=== C2 STAGE EXPORT (TRAIN + VAL ONLY; TEST UNTOUCHED) ===")
    frozen_cfg = yaml.safe_load((BASE_DIR / "configs" / "classical_frozen_v001.yaml").read_text(encoding="utf-8"))
    dataset_dir = Path(proto_cfg["paths"]["dataset_dir"])
    adapter = SrepPointAdapter(dataset_dir, proto_cfg["data"])
    records_by_id = {r["image_id"]: r for r in adapter.discover_records()}

    train_rows = load_split_rows(BASE_DIR / proto_cfg["paths"]["splits"]["train_csv"])
    val_rows = load_split_rows(BASE_DIR / proto_cfg["paths"]["splits"]["val_csv"])

    prep = PreprocessingPipeline(proto_cfg["preprocessing"])
    prep.fit([adapter.load_sample(records_by_id[iid]).image for iid in sorted(train_rows)], split_name="train")

    m_cfg = proto_cfg["morphometry"]
    tol_cfg = proto_cfg["tolerances"]
    am_cfg = frozen_cfg["artifact_mask"]

    models_spec = [
        ("M01_Ridge_Watershed", frozen_cfg["M01_Ridge_Watershed"]["params"], run_m01_ridge_watershed),
        ("M02_Adaptive_Watershed", frozen_cfg["M02_Adaptive_Watershed"]["params"], run_m02_adaptive_watershed),
    ]

    split_items = [("train", train_rows), ("val", val_rows)]
    summary_report: dict[str, Any] = {"run_id": RUN_ID, "models": {}}

    for model_id, m_params, fn in models_spec:
        pred_dir = BASE_DIR / "outputs" / "predictions" / model_id
        pred_dir.mkdir(parents=True, exist_ok=True)
        model_rows: list[dict[str, Any]] = []
        val_only_rows: list[dict[str, Any]] = []

        for sp_name, sp_dict in split_items:
            ids = sorted(sp_dict.keys())
            cache = prepare_cached_samples(ids, records_by_id, sp_dict, adapter, prep, proto_cfg, am_cfg)
            for idx, iid in enumerate(ids, start=1):
                item = cache[iid]
                t0 = time.perf_counter()
                out = fn(item["preprocessed"], item["ignore_mask"], m_params)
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
                    item["sample"],
                    sp_name,
                    item["ref_row"],
                    item["gt_valid"],
                    morph,
                    rt,
                    tol_cfg,
                    m_cfg,
                )
                model_rows.append(row)
                if sp_name == "val":
                    val_only_rows.append(row)
            print(f"[{model_id}] exported {sp_name} ({len(ids)} images)", flush=True)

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

    sum_path = BASE_DIR / "outputs" / "tables" / "c2_val_summary_v001.json"
    with open(sum_path, "x", encoding="utf-8") as f:
        json.dump(summary_report, f, indent=2)
    print(json.dumps(summary_report, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["tune", "export"], required=True)
    args = parser.parse_args()

    proto_cfg = yaml.safe_load((BASE_DIR / "configs" / "protocol_v001.yaml").read_text(encoding="utf-8"))
    search_cfg = yaml.safe_load((BASE_DIR / "configs" / "c2_classical_search_v001.yaml").read_text(encoding="utf-8"))
    log_path = BASE_DIR / "logs" / "c2_run_v001.log"

    if args.stage == "tune":
        stage_tune(proto_cfg, search_cfg, log_path)
    else:
        stage_export(proto_cfg, log_path)


if __name__ == "__main__":
    main()
