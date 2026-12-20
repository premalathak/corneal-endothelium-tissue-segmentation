"""C7 Verification Rerun, Tolerance Confusion Analysis, and Before/After Manifest Audit.

Research use only.
Stages:
  --stage rerun_test --model <ID> [--chunk-size 60]
      Re-runs test-split evaluation from scratch into outputs/verification_rerun/run_v001/
      and asserts identical label_map and morphometry/tolerance values vs C5.
  --stage compare_rerun
      Recomputes C7 rerun Model_Selection & McNemar stats, compares with C5, and
      generates STANDARD vs STRICT tolerance confusion table (c7_tolerance_confusion_v001.csv).
  --stage manifests
      Builds reports/manifest_after_v001.csv across D:\\Sankara Eye Hospital\\Corneal\\,
      diffs against reports/manifest_before_v001.csv -> reports/manifest_diff_v001.json,
      and records all new project files + SHA-256 hashes in reports/new_files_manifest_v001.csv.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

SRC_DIR = Path(__file__).resolve().parent
BASE_DIR = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))

from c0_manifest_and_audit_v001 import CORNEAL_DIR, IMAGE_EXTS, POC_DIR, sha256_file as c0_sha256
from c3_train_and_eval_v004 import load_split_rows, next_exclusive_path, write_csv_exclusive
from c5_build_excel_v001 import compute_split_leaderboard
from c5_freeze_and_eval_test_v001 import (
    ALL_MODELS,
    TRAIN_VAL_CSV_MAP,
    _compute_mean_cell_conf,
    _load_ensemble_nets,
    sha256_file,
)
from classical_models_v002 import (
    build_artifact_ignore_mask,
    run_m01_ridge_watershed,
    run_m02_adaptive_watershed,
)
from data_adapter_v001 import SrepPointAdapter
from dl_dataset_v001 import pad_to_multiple
from dl_models_v001 import probs_to_label_map
from eval_metrics_v001 import evaluate_image_prediction, summarize_split_rows
from hybrid_models_v001 import dual_head_to_label_map, h03_rag_refine, predict_4way_tta
from morphometry_v001 import analyze_label_map
from preprocessing_v001 import PreprocessingPipeline

RUN_ID = f"c7_{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
RERUN_ROOT = BASE_DIR / "outputs" / "verification_rerun" / "run_v001"


def log_line(log_path: Path, msg: str) -> None:
    ts = dt.datetime.now(dt.timezone.utc).isoformat()
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"[{ts}] [{RUN_ID}] {msg}\n")


def stage_rerun_test(
    proto_cfg: dict[str, Any],
    c3_cfg: dict[str, Any],
    c4_cfg: dict[str, Any],
    model_id: str,
    chunk_size: int,
    log_path: Path,
) -> None:
    torch.set_num_threads(4)
    manifest = json.loads((BASE_DIR / "models" / "frozen_models_manifest_v001.json").read_text(encoding="utf-8"))
    classical_cfg = yaml.safe_load((BASE_DIR / "configs" / "classical_frozen_v001.yaml").read_text(encoding="utf-8"))
    h03_frozen = yaml.safe_load((BASE_DIR / "configs" / "h03_frozen_v001.yaml").read_text(encoding="utf-8"))

    if model_id == "H01_Ensemble_Fusion":
        src_models = list(c4_cfg["models"][model_id]["source_models"])
        weights = np.asarray(c4_cfg["models"][model_id]["weights"], dtype=np.float32)
        weights = weights / np.sum(weights)
        nets_by_id = _load_ensemble_nets(manifest["models"], c3_cfg, src_models, hybrid=False)
    elif model_id == "H03_Deep_RAG_Refinement":
        nets_by_id = _load_ensemble_nets(manifest["models"], c3_cfg, ["M04_ResUNet"], hybrid=False)
    elif model_id in ("H02_DualHead_ResUNet", "H04_AttnUNet_BoundaryTopo_TTA"):
        nets_by_id = _load_ensemble_nets(manifest["models"], c4_cfg, [model_id], hybrid=True)
    elif model_id.startswith("M0") and model_id not in ("M01_Ridge_Watershed", "M02_Adaptive_Watershed"):
        nets_by_id = _load_ensemble_nets(manifest["models"], c3_cfg, [model_id], hybrid=False)
    else:
        nets_by_id = {}

    adapter = SrepPointAdapter(Path(proto_cfg["paths"]["dataset_dir"]), proto_cfg["data"])
    records_by_id = {r["image_id"]: r for r in adapter.discover_records()}
    test_rows = load_split_rows(BASE_DIR / proto_cfg["paths"]["splits"]["test_csv"])

    prep = PreprocessingPipeline(proto_cfg["preprocessing"])
    if not proto_cfg["preprocessing"].get("corpus_scaler", {}).get("enabled", False):
        prep.fit([], split_name="train")

    dl_cfg = proto_cfg["deep_training_protocol"]
    pad_h, pad_w = int(dl_cfg["pad_height"]), int(dl_cfg["pad_width"])
    post_cfg = dl_cfg["postprocessing"]
    m_cfg = proto_cfg["morphometry"]
    tol_cfg = proto_cfg["tolerances"]
    gt_dir = BASE_DIR / "outputs" / "predictions" / "_expert_gt"

    pred_dir = RERUN_ROOT / "predictions" / model_id
    tbl_dir = RERUN_ROOT / "tables"
    pred_dir.mkdir(parents=True, exist_ok=True)
    tbl_dir.mkdir(parents=True, exist_ok=True)

    rerun_csv = tbl_dir / f"c7_rerun_{model_id}_test_v001.csv"
    if rerun_csv.exists():
        print(f"[C7 rerun {model_id}] Already exists: {rerun_csv}", flush=True)
        return

    todo = [iid for iid in sorted(test_rows.keys()) if not (pred_dir / f"{iid}_row_v001.json").exists()]
    print(f"[C7 rerun {model_id}] Remaining test images: {len(todo)} / {len(test_rows)}", flush=True)
    log_line(log_path, f"=== C7 RERUN ({model_id}, remaining={len(todo)}, chunk_size={chunk_size}) ===")

    done_now = 0
    for iid in todo[:chunk_size]:
        ref_row = test_rows[iid]
        samp = adapter.load_sample(records_by_id[iid])
        gt_valid = np.load(gt_dir / f"{iid}_v001.npz")["gt_valid"]

        t0 = time.perf_counter()
        mean_cell_conf: float | None = None
        uncertainty_map: np.ndarray | None = None
        mean_probs: np.ndarray | None = None

        if model_id in ("M01_Ridge_Watershed", "M02_Adaptive_Watershed"):
            ignore_mask = build_artifact_ignore_mask(samp.image, classical_cfg["artifact_mask"])
            pre = prep.transform(samp.image)
            if model_id == "M01_Ridge_Watershed":
                cout = run_m01_ridge_watershed(pre, ignore_mask, classical_cfg[model_id]["params"])
            else:
                cout = run_m02_adaptive_watershed(pre, ignore_mask, classical_cfg[model_id]["params"])
            label_map = cout.label_map
            evidence_map = cout.evidence_map
        else:
            pre_u8 = np.clip(prep.transform(samp.image), 0, 255).astype(np.uint8)
            img_pad, _ = pad_to_multiple(pre_u8, None, pad_h, pad_w)
            x = torch.from_numpy(img_pad.astype(np.float32) / 255.0).unsqueeze(0).unsqueeze(0)

            if model_id == "H01_Ensemble_Fusion":
                model_probs, all_9 = [], []
                with torch.no_grad():
                    for src_mid in c4_cfg["models"][model_id]["source_models"]:
                        sp = []
                        for net in nets_by_id[src_mid]:
                            pr = torch.softmax(net(x), dim=1)[0, :, : samp.height, : samp.width].numpy()
                            sp.append(pr)
                            all_9.append(pr)
                        model_probs.append(np.mean(np.stack(sp, axis=0), axis=0))
                mean_probs = np.tensordot(weights, np.stack(model_probs, axis=0), axes=([0], [0])).astype(np.float32)
                uncertainty_map = np.mean(np.std(np.stack(all_9, axis=0), axis=0), axis=0).astype(np.float32)
                label_map, ignore_mask = probs_to_label_map(mean_probs, post_cfg)
                evidence_map = mean_probs[2]
            elif model_id == "H02_DualHead_ResUNet":
                s_probs, s_dists = [], []
                with torch.no_grad():
                    for net in nets_by_id[model_id]:
                        s_log, d_hat = net(x)
                        s_probs.append(torch.softmax(s_log, dim=1)[0, :, : samp.height, : samp.width].numpy())
                        s_dists.append(d_hat[0, : samp.height, : samp.width].numpy())
                p_stack = np.stack(s_probs, axis=0)
                mean_probs = np.mean(p_stack, axis=0)
                mean_dist = np.mean(np.stack(s_dists, axis=0), axis=0).astype(np.float32)
                uncertainty_map = np.mean(np.std(p_stack, axis=0), axis=0).astype(np.float32)
                label_map, ignore_mask = dual_head_to_label_map(mean_probs, mean_dist, post_cfg, c4_cfg["models"][model_id])
                evidence_map = mean_probs[2]
            elif model_id == "H03_Deep_RAG_Refinement":
                s_probs = []
                with torch.no_grad():
                    for net in nets_by_id["M04_ResUNet"]:
                        s_probs.append(torch.softmax(net(x), dim=1)[0, :, : samp.height, : samp.width].numpy())
                p_stack = np.stack(s_probs, axis=0)
                raw_probs = np.mean(p_stack, axis=0)
                uncertainty_map = np.mean(np.std(p_stack, axis=0), axis=0).astype(np.float32)
                bp = h03_frozen["best_params"]
                label_map, ignore_mask, fused_brd = h03_rag_refine(
                    mean_probs=raw_probs,
                    pre_u8=pre_u8,
                    post_cfg=post_cfg,
                    alpha_ridge=float(bp["alpha_ridge"]),
                    tau_merge=float(bp["tau_merge"]),
                    split_area_factor=float(bp["split_area_factor"]),
                    max_merge_area_factor=float(h03_frozen.get("max_merge_area_factor", 1.60)),
                )
                mean_probs = raw_probs.copy()
                mean_probs[2] = fused_brd
                evidence_map = fused_brd
            elif model_id == "H04_AttnUNet_BoundaryTopo_TTA":
                all_tta = [predict_4way_tta(net, x, samp.height, samp.width) for net in nets_by_id[model_id]]
                flat = np.concatenate(all_tta, axis=0)
                mean_probs = np.mean(flat, axis=0)
                uncertainty_map = np.mean(np.std(flat, axis=0), axis=0).astype(np.float32)
                label_map, ignore_mask = probs_to_label_map(mean_probs, post_cfg)
                evidence_map = mean_probs[2]
            else:
                s_probs = []
                with torch.no_grad():
                    for net in nets_by_id[model_id]:
                        s_probs.append(torch.softmax(net(x), dim=1)[0, :, : samp.height, : samp.width].numpy())
                p_stack = np.stack(s_probs, axis=0)
                mean_probs = np.mean(p_stack, axis=0)
                uncertainty_map = np.mean(np.std(p_stack, axis=0), axis=0).astype(np.float32)
                label_map, ignore_mask = probs_to_label_map(mean_probs, post_cfg)
                evidence_map = mean_probs[2]

        morph = analyze_label_map(
            label_map,
            pixel_scale_um=m_cfg["pixel_scale_um"],
            ignore_mask=ignore_mask,
            min_cell_area_px=int(m_cfg["min_cell_area_px"]),
            border_width_px=int(m_cfg["border_width_px"]),
            rag_dilation_px=int(m_cfg["rag_dilation_px"]),
            max_border_gap_px=float(m_cfg["max_border_gap_px"]),
            min_valid_cells=int(m_cfg["min_valid_cells"]),
            ddof=int(m_cfg["ddof"]),
            raster_order=True,
        )
        rt = time.perf_counter() - t0
        raster_lbl = morph.raster_label_map if morph.raster_label_map is not None else label_map
        if mean_probs is not None:
            mean_cell_conf = _compute_mean_cell_conf(morph, raster_lbl, mean_probs[1])

        npz_path = next_exclusive_path(pred_dir / f"{iid}_v001.npz")
        with open(npz_path, "xb") as f:
            np.savez_compressed(f, label_map=raster_lbl.astype(np.int32), ignore_mask=ignore_mask.astype(bool), evidence_map=evidence_map.astype(np.float32))

        # Check bitwise label_map equality against C5 prediction
        c5_lbl = np.load(BASE_DIR / "outputs" / "predictions" / model_id / f"{iid}_v001.npz")["label_map"]
        if not np.array_equal(raster_lbl.astype(np.int32), c5_lbl.astype(np.int32)):
            raise RuntimeError(f"Rerun label_map mismatch for {model_id} {iid}")

        row = evaluate_image_prediction(model_id, samp, "test", ref_row, gt_valid, morph, rt, tol_cfg, m_cfg, mean_cell_confidence=mean_cell_conf)
        row["pred_npz"] = npz_path.name
        with open(pred_dir / f"{iid}_row_v001.json", "x", encoding="utf-8") as f:
            json.dump(row, f)

        done_now += 1
        if done_now % 20 == 0 or done_now == min(len(todo), chunk_size):
            print(f"[C7 rerun {model_id}] progress {done_now}/{min(len(todo), chunk_size)} ({iid}, bitwise label match OK)", flush=True)

    rows_done, missing = [], 0
    for iid in sorted(test_rows.keys()):
        rj = pred_dir / f"{iid}_row_v001.json"
        if rj.exists():
            rows_done.append(json.loads(rj.read_text(encoding="utf-8")))
        else:
            missing += 1

    if missing > 0:
        print(f"[C7 rerun {model_id}] Chunk complete. Remaining: {missing}.", flush=True)
        return

    write_csv_exclusive(rerun_csv, rows_done)
    print(f"[C7 rerun {model_id}] Complete -> {rerun_csv} (all 57 test label_maps identical to C5)", flush=True)


def stage_compare_rerun(proto_cfg: dict[str, Any], log_path: Path) -> None:
    manifest = json.loads((BASE_DIR / "models" / "frozen_models_manifest_v001.json").read_text(encoding="utf-8"))
    c5_tbl_dir = BASE_DIR / "outputs" / "tables"
    rr_tbl_dir = RERUN_ROOT / "tables"

    max_csv_diff = 0.0
    rerun_rows_by_model: dict[str, list[dict[str, Any]]] = {}
    conf_rows: list[dict[str, Any]] = []

    pooled = {"std1_str1": 0, "std1_str0": 0, "std0_str0": 0, "std0_str1": 0, "invalid": 0}

    for mid in ALL_MODELS:
        with open(c5_tbl_dir / f"c5_{mid}_test_v001.csv", "r", encoding="utf-8", newline="") as f:
            c5_rows = {r["image_id"]: r for r in csv.DictReader(f)}
        with open(rr_tbl_dir / f"c7_rerun_{mid}_test_v001.csv", "r", encoding="utf-8", newline="") as f:
            rr_list = list(csv.DictReader(f))
        rr_rows = {r["image_id"]: r for r in rr_list}
        if set(c5_rows.keys()) != set(rr_rows.keys()):
            raise RuntimeError(f"ID mismatch for {mid}")

        cols = list(rr_list[0].keys())
        for iid, rr in rr_rows.items():
            c5r = c5_rows[iid]
            for c in cols:
                if c in ("runtime_sec", "pred_npz"):
                    continue
                if rr[c] == "" and c5r[c] == "":
                    continue
                if c in ("model_id", "image_id", "image_filename", "split", "quality_tier", "orig_status", "pred_status", "ecd_is_relative"):
                    if rr[c] != c5r[c]:
                        raise RuntimeError(f"Mismatch {mid} {iid} {c}: {rr[c]} vs {c5r[c]}")
                else:
                    d = abs(float(rr[c]) - float(c5r[c]))
                    max_csv_diff = max(max_csv_diff, d)
                    if d > 1e-12:
                        raise RuntimeError(f"Num mismatch {mid} {iid} {c}: {rr[c]} vs {c5r[c]}")

        # Assemble combined rows for leaderboard recomputation
        with open(c5_tbl_dir / TRAIN_VAL_CSV_MAP[mid], "r", encoding="utf-8", newline="") as f:
            tv_rows = list(csv.DictReader(f))
        rerun_rows_by_model[mid] = rr_list + tv_rows

        # Compute STANDARD vs STRICT confusion on orig_valid=45 test images
        ok_rr = [r for r in rr_list if r["orig_status"] == "ok"]
        m_counts = {"std1_str1": 0, "std1_str0": 0, "std0_str0": 0, "std0_str1": 0, "invalid": 0}
        for r in ok_rr:
            if r["all3_within_std"] == "":
                m_counts["invalid"] += 1
                pooled["invalid"] += 1
                continue
            s_std = int(r["all3_within_std"]) == 1
            s_str = int(r["all3_within_strict"]) == 1
            if s_std and s_str:
                m_counts["std1_str1"] += 1
                pooled["std1_str1"] += 1
            elif s_std and not s_str:
                m_counts["std1_str0"] += 1
                pooled["std1_str0"] += 1
            elif (not s_std) and (not s_str):
                m_counts["std0_str0"] += 1
                pooled["std0_str0"] += 1
            else:
                m_counts["std0_str1"] += 1
                pooled["std0_str1"] += 1
        conf_rows.append({"model_id": mid, "n_orig_valid": len(ok_rr), **m_counts})

    conf_rows.append({"model_id": "POOLED_12_MODELS", "n_orig_valid": 540, **pooled})

    tol_cfg = proto_cfg["tolerances"]
    rr_lb, rr_mcn = compute_split_leaderboard(rerun_rows_by_model, manifest, "test", int(tol_cfg["bootstrap_resamples"]), int(tol_cfg["bootstrap_seed"]))

    with open(c5_tbl_dir / "c5_model_selection_test_v001.csv", "r", encoding="utf-8", newline="") as f:
        c5_lb = list(csv.DictReader(f))
    for r_rr, r_c5 in zip(rr_lb, c5_lb):
        if r_rr["model_id"] != r_c5["model_id"] or int(r_rr["rank"]) != int(r_c5["rank"]) or int(r_rr["n_all3_std"]) != int(r_c5["n_all3_std"]):
            raise RuntimeError(f"Selection rank mismatch: {r_rr['model_id']} vs {r_c5['model_id']}")

    rr_sel_csv = next_exclusive_path(rr_tbl_dir / "c7_rerun_model_selection_test_v001.csv")
    write_csv_exclusive(rr_sel_csv, rr_lb)

    conf_csv = next_exclusive_path(BASE_DIR / "outputs" / "tables" / "c7_tolerance_confusion_v001.csv")
    write_csv_exclusive(conf_csv, conf_rows)

    summary = {
        "run_id": RUN_ID,
        "models_verified": len(ALL_MODELS),
        "test_rows_per_model": 57,
        "max_numeric_diff_vs_c5_excluding_runtime": max_csv_diff,
        "label_maps_bitwise_identical": True,
        "ranks_and_counts_identical": True,
        "top_model": rr_lb[0]["model_id"],
        "rerun_mcnemar_p": rr_mcn["p_value_two_sided"],
        "confusion_csv": str(conf_csv),
    }
    sum_json = next_exclusive_path(RERUN_ROOT / "c7_rerun_verification_v001.json")
    with open(sum_json, "x", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    log_line(log_path, f"Rerun comparison PASSED: {json.dumps(summary)}")
    print(json.dumps(summary, indent=2), flush=True)


def stage_manifests(log_path: Path) -> None:
    before_csv = BASE_DIR / "reports" / "manifest_before_v001.csv"
    after_csv = next_exclusive_path(BASE_DIR / "reports" / "manifest_after_v001.csv")

    rows = []
    for root, dirs, files in os.walk(CORNEAL_DIR):
        root_path = Path(root)
        dirs[:] = sorted(d for d in dirs if (root_path / d) != BASE_DIR)
        for fname in sorted(files):
            fpath = root_path / fname
            stat = fpath.stat()
            ext = fpath.suffix.lower()
            is_img = ext in IMAGE_EXTS
            digest = "" if is_img else c0_sha256(fpath)
            rows.append(
                {
                    "in_poc": str(POC_DIR in fpath.parents),
                    "rel_path_from_corneal": str(fpath.relative_to(CORNEAL_DIR)),
                    "full_path": str(fpath),
                    "size_bytes": str(stat.st_size),
                    "mtime_ns": str(stat.st_mtime_ns),
                    "mtime_utc": dt.datetime.fromtimestamp(stat.st_mtime, tz=dt.timezone.utc).isoformat(),
                    "is_image": str(is_img),
                    "sha256": digest,
                }
            )
    write_csv_exclusive(after_csv, rows)

    with open(before_csv, "r", encoding="utf-8", newline="") as f:
        b_map = {r["rel_path_from_corneal"]: r for r in csv.DictReader(f)}
    a_map = {r["rel_path_from_corneal"]: r for r in rows}

    added = sorted(set(a_map) - set(b_map))
    deleted = sorted(set(b_map) - set(a_map))
    changed = []
    for k in sorted(set(a_map) & set(b_map)):
        br, ar = b_map[k], a_map[k]
        for fld in ("size_bytes", "mtime_ns", "sha256"):
            if br[fld] != ar[fld]:
                changed.append({"rel_path": k, "field": fld, "before": br[fld], "after": ar[fld]})

    diff_summary = {
        "run_id": RUN_ID,
        "before_total_files": len(b_map),
        "after_total_files": len(a_map),
        "before_poc_files": sum(1 for r in b_map.values() if r["in_poc"] == "True"),
        "after_poc_files": sum(1 for r in a_map.values() if r["in_poc"] == "True"),
        "added_count": len(added),
        "deleted_count": len(deleted),
        "changed_count": len(changed),
        "identical_zero_diff": (len(added) == 0 and len(deleted) == 0 and len(changed) == 0),
    }
    diff_json = next_exclusive_path(BASE_DIR / "reports" / "manifest_diff_v001.json")
    with open(diff_json, "x", encoding="utf-8") as f:
        json.dump(diff_summary, f, indent=2)

    # New files manifest inside Corneal_Model_Comparison (excluding .venv internals, summarized)
    new_rows = []
    venv_files, venv_bytes = 0, 0
    for root, dirs, files in os.walk(BASE_DIR):
        root_path = Path(root)
        dirs[:] = sorted(dirs)
        rel_dir = root_path.relative_to(BASE_DIR)
        if str(rel_dir) == ".venv" or str(rel_dir).startswith(".venv" + os.sep):
            for fname in files:
                venv_files += 1
                venv_bytes += (root_path / fname).stat().st_size
            continue
        for fname in sorted(files):
            fp = root_path / fname
            if fp.name.startswith("new_files_manifest_"):
                continue
            new_rows.append(
                {
                    "rel_path": str(fp.relative_to(BASE_DIR)),
                    "size_bytes": fp.stat().st_size,
                    "sha256": sha256_file(fp),
                }
            )
    new_csv = next_exclusive_path(BASE_DIR / "reports" / "new_files_manifest_v001.csv")
    write_csv_exclusive(new_csv, new_rows)
    log_line(log_path, f"Manifests built: diff={json.dumps(diff_summary)}, new_files={len(new_rows)}, venv_files={venv_files}")
    print(json.dumps({"diff": diff_summary, "new_project_files": len(new_rows), "venv_files": venv_files, "venv_bytes": venv_bytes, "new_files_csv": str(new_csv)}, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["rerun_test", "compare_rerun", "manifests"], required=True)
    parser.add_argument("--model", default="")
    parser.add_argument("--chunk-size", type=int, default=60)
    args = parser.parse_args()

    proto_cfg = yaml.safe_load((BASE_DIR / "configs" / "protocol_v001.yaml").read_text(encoding="utf-8"))
    c3_cfg = yaml.safe_load((BASE_DIR / "configs" / "c3_deep_models_v003.yaml").read_text(encoding="utf-8"))
    c4_cfg = yaml.safe_load((BASE_DIR / "configs" / "c4_hybrid_models_v001.yaml").read_text(encoding="utf-8"))
    log_path = BASE_DIR / "logs" / "c7_run_v001.log"

    if args.stage == "rerun_test":
        if not args.model:
            raise ValueError("--model required for --stage rerun_test")
        stage_rerun_test(proto_cfg, c3_cfg, c4_cfg, args.model, args.chunk_size, log_path)
    elif args.stage == "compare_rerun":
        stage_compare_rerun(proto_cfg, log_path)
    else:
        stage_manifests(log_path)


if __name__ == "__main__":
    main()
