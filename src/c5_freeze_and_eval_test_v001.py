"""C5 Pre-Test Model Freezing and Single Held-Out Test Split Evaluation.

Research use only.
1. --stage freeze: records frozen_models_manifest_v001.json (all configs, registries,
   checkpoint SHA-256 hashes, train+val CSV hashes) and caches 57 expert test GT masks.
2. --stage eval_test --model <ID>: verifies frozen hashes against disk, evaluates
   held-out split_test_v001.csv (57 images) ONCE, saves predictions to
   outputs/predictions/<ModelID>/<iid>_v001.npz, and writes
   outputs/tables/c5_<ModelID>_test_v001.csv and c5_<ModelID>_all_v001.csv.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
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

from c3_train_and_eval_v004 import load_split_rows, next_exclusive_path, write_csv_exclusive
from classical_models_v002 import (
    build_artifact_ignore_mask,
    run_m01_ridge_watershed,
    run_m02_adaptive_watershed,
)
from data_adapter_v001 import SrepPointAdapter
from dl_dataset_v001 import pad_to_multiple
from dl_models_v001 import probs_to_label_map
from dl_models_v004 import build_dl_model
from eval_metrics_v001 import evaluate_image_prediction, summarize_split_rows
from expert_labels_v001 import rasterize_expert_voronoi_labels
from hybrid_models_v001 import (
    build_hybrid_dl_model,
    dual_head_to_label_map,
    h03_rag_refine,
    predict_4way_tta,
)
from morphometry_v001 import analyze_label_map
from preprocessing_v001 import PreprocessingPipeline

RUN_ID = f"c5_{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"

ALL_MODELS: list[str] = [
    "M01_Ridge_Watershed",
    "M02_Adaptive_Watershed",
    "M03_UNet",
    "M04_ResUNet",
    "M05_AttentionUNet",
    "M06_UNetPlusPlus",
    "M07_FPN",
    "M08_LightUNet",
    "H01_Ensemble_Fusion",
    "H02_DualHead_ResUNet",
    "H03_Deep_RAG_Refinement",
    "H04_AttnUNet_BoundaryTopo_TTA",
]

TRAIN_VAL_CSV_MAP: dict[str, str] = {
    "M01_Ridge_Watershed": "c2_M01_Ridge_Watershed_train_val_v001.csv",
    "M02_Adaptive_Watershed": "c2_M02_Adaptive_Watershed_train_val_v001.csv",
    "M03_UNet": "c3_M03_UNet_train_val_v001.csv",
    "M04_ResUNet": "c3_M04_ResUNet_train_val_v001.csv",
    "M05_AttentionUNet": "c3_M05_AttentionUNet_train_val_v001.csv",
    "M06_UNetPlusPlus": "c3_M06_UNetPlusPlus_train_val_v001.csv",
    "M07_FPN": "c3_M07_FPN_train_val_v001.csv",
    "M08_LightUNet": "c3_M08_LightUNet_train_val_v001.csv",
    "H01_Ensemble_Fusion": "c4_H01_Ensemble_Fusion_train_val_v001.csv",
    "H02_DualHead_ResUNet": "c4_H02_DualHead_ResUNet_train_val_v001.csv",
    "H03_Deep_RAG_Refinement": "c4_H03_Deep_RAG_Refinement_train_val_v001.csv",
    "H04_AttnUNet_BoundaryTopo_TTA": "c4_H04_AttnUNet_BoundaryTopo_TTA_train_val_v001.csv",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def log_line(log_path: Path, msg: str) -> None:
    ts = dt.datetime.now(dt.timezone.utc).isoformat()
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"[{ts}] [{RUN_ID}] {msg}\n")


def _compute_mean_cell_conf(morph: Any, raster_lbl: np.ndarray, p_int: np.ndarray) -> float | None:
    confs = []
    for c in morph.cells:
        if c.valid:
            mask_c = raster_lbl == c.cell_id
            if np.any(mask_c):
                confs.append(float(np.mean(p_int[mask_c])))
    return float(np.mean(confs)) if confs else None


def _ensure_test_gt_masks(proto_cfg: dict[str, Any]) -> int:
    adapter = SrepPointAdapter(Path(proto_cfg["paths"]["dataset_dir"]), proto_cfg["data"])
    records_by_id = {r["image_id"]: r for r in adapter.discover_records()}
    m_cfg = proto_cfg["morphometry"]
    ref_cfg = proto_cfg["reference_voronoi"]
    gt_dir = BASE_DIR / "outputs" / "predictions" / "_expert_gt"
    gt_dir.mkdir(parents=True, exist_ok=True)

    test_csv = BASE_DIR / proto_cfg["paths"]["splits"]["test_csv"]
    with open(test_csv, "r", encoding="utf-8", newline="") as f:
        ids = sorted(row["image_id"] for row in csv.DictReader(f))

    saved = 0
    for iid in ids:
        npz_path = gt_dir / f"{iid}_v001.npz"
        if npz_path.exists():
            continue
        samp = adapter.load_sample(records_by_id[iid])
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
        )
        gt_valid = exp_morph.valid_label_map if exp_morph.valid_label_map is not None else np.zeros_like(exp_lbl)
        gt_all = exp_morph.raster_label_map if exp_morph.raster_label_map is not None else exp_lbl
        with open(npz_path, "xb") as f:
            np.savez_compressed(
                f,
                gt_valid=gt_valid.astype(np.int32),
                gt_all=gt_all.astype(np.int32),
                ignore_mask=exp_ign.astype(bool),
            )
        saved += 1
    return saved


def stage_freeze(proto_cfg: dict[str, Any], log_path: Path) -> None:
    manifest_path = BASE_DIR / "models" / "frozen_models_manifest_v001.json"
    if manifest_path.exists():
        print(f"Frozen manifest already exists: {manifest_path}", flush=True)
        n_gt = _ensure_test_gt_masks(proto_cfg)
        print(f"Verified test GT masks (newly generated={n_gt}).", flush=True)
        return

    tables_dir = BASE_DIR / "outputs" / "tables"
    models_dir = BASE_DIR / "models"
    configs_dir = BASE_DIR / "configs"

    cfg_files = [
        configs_dir / "protocol_v001.yaml",
        configs_dir / "classical_frozen_v001.yaml",
        configs_dir / "c3_deep_models_v003.yaml",
        configs_dir / "c4_hybrid_models_v001.yaml",
        configs_dir / "h03_frozen_v001.yaml",
    ]
    split_files = {
        sp: BASE_DIR / proto_cfg["paths"]["splits"][f"{sp}_csv"]
        for sp in ("train", "val", "test")
    }

    frozen_models: dict[str, Any] = {}
    classical_cfg = yaml.safe_load((configs_dir / "classical_frozen_v001.yaml").read_text(encoding="utf-8"))

    for mid in ALL_MODELS:
        tv_csv = tables_dir / TRAIN_VAL_CSV_MAP[mid]
        if not tv_csv.exists():
            raise FileNotFoundError(f"Missing train_val CSV: {tv_csv}")
        entry: dict[str, Any] = {
            "model_id": mid,
            "train_val_csv": str(tv_csv),
            "train_val_csv_sha256": sha256_file(tv_csv),
        }
        if mid in ("M01_Ridge_Watershed", "M02_Adaptive_Watershed"):
            entry.update(
                {
                    "family": "Classical",
                    "param_count": 0,
                    "total_ckpt_bytes": 0,
                    "config_path": str(configs_dir / "classical_frozen_v001.yaml"),
                    "config_sha256": sha256_file(configs_dir / "classical_frozen_v001.yaml"),
                    "params": classical_cfg[mid]["params"],
                    "checkpoints": [],
                    "uncertainty_available": False,
                    "uncertainty_method": "None (evidence response map only)",
                }
            )
        else:
            reg_path = models_dir / f"{mid}_registry_v001.json"
            reg = json.loads(reg_path.read_text(encoding="utf-8"))
            ckpts = reg.get("checkpoints", [])
            # Verify every checkpoint sha256 matches disk now before freezing
            for ck in ckpts:
                p = Path(ck["file_path"])
                actual_hash = sha256_file(p)
                if actual_hash != ck["sha256"]:
                    raise RuntimeError(f"Checkpoint hash mismatch before freeze for {p}")
            entry.update(
                {
                    "family": "Hybrid" if mid.startswith("H") else "Deep",
                    "param_count": int(reg["param_count"]),
                    "total_ckpt_bytes": int(reg["total_ckpt_bytes"]),
                    "registry_path": str(reg_path),
                    "registry_sha256": sha256_file(reg_path),
                    "checkpoints": ckpts,
                    "uncertainty_available": bool(reg.get("uncertainty_available", True)),
                    "uncertainty_method": reg.get("uncertainty_method", ""),
                }
            )
        frozen_models[mid] = entry

    manifest = {
        "run_id": RUN_ID,
        "frozen_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "disclaimer": "Research use only",
        "configs_sha256": {str(p): sha256_file(p) for p in cfg_files},
        "splits_sha256": {k: sha256_file(v) for k, v in split_files.items()},
        "models": frozen_models,
    }
    with open(manifest_path, "x", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    n_gt = _ensure_test_gt_masks(proto_cfg)
    log_line(log_path, f"Frozen 12 models manifest -> {manifest_path} | new test GT masks={n_gt}")
    print(f"Frozen 12 models -> {manifest_path} | new test GT masks={n_gt}", flush=True)


def _verify_frozen_checkpoints(entry: dict[str, Any]) -> None:
    for ck in entry.get("checkpoints", []):
        p = Path(ck["file_path"])
        if sha256_file(p) != ck["sha256"]:
            raise RuntimeError(f"Frozen hash verification failed for {p}")


def _load_ensemble_nets(manifest_models: dict[str, Any], cfg_lookup: dict[str, Any], model_ids: list[str], hybrid: bool = False) -> dict[str, list[torch.nn.Module]]:
    out: dict[str, list[torch.nn.Module]] = {}
    for mid in model_ids:
        _verify_frozen_checkpoints(manifest_models[mid])
        m_cfg = cfg_lookup["models"][mid]
        nets = []
        for ck in manifest_models[mid]["checkpoints"]:
            sd = torch.load(Path(ck["file_path"]), map_location="cpu", weights_only=False)
            net = build_hybrid_dl_model(m_cfg) if hybrid else build_dl_model(m_cfg)
            net.load_state_dict(sd["model_state"])
            net.eval()
            nets.append(net)
        out[mid] = nets
    return out


def stage_eval_test(
    proto_cfg: dict[str, Any],
    c3_cfg: dict[str, Any],
    c4_cfg: dict[str, Any],
    model_id: str,
    chunk_size: int,
    log_path: Path,
) -> None:
    torch.set_num_threads(4)
    manifest_path = BASE_DIR / "models" / "frozen_models_manifest_v001.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Run --stage freeze before --stage eval_test: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if model_id not in manifest["models"]:
        raise ValueError(f"Unknown model_id: {model_id}")

    classical_cfg = yaml.safe_load((BASE_DIR / "configs" / "classical_frozen_v001.yaml").read_text(encoding="utf-8"))
    h03_frozen = yaml.safe_load((BASE_DIR / "configs" / "h03_frozen_v001.yaml").read_text(encoding="utf-8"))

    # Verify hashes of relevant frozen weights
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

    pred_dir = BASE_DIR / "outputs" / "predictions" / model_id
    pred_dir.mkdir(parents=True, exist_ok=True)
    test_out_csv = BASE_DIR / "outputs" / "tables" / f"c5_{model_id}_test_v001.csv"
    if test_out_csv.exists():
        print(f"[{model_id} test] Already exported: {test_out_csv}", flush=True)
        return

    todo = [iid for iid in sorted(test_rows.keys()) if not (pred_dir / f"{iid}_row_test_v001.json").exists()]
    print(f"[{model_id} test] Remaining test images: {len(todo)} / {len(test_rows)}", flush=True)
    log_line(log_path, f"=== C5 TEST EVAL ({model_id}, remaining={len(todo)}, chunk_size={chunk_size}) ===")

    processed_now = 0
    for iid in todo[:chunk_size]:
        ref_row = test_rows[iid]
        samp = adapter.load_sample(records_by_id[iid])
        gt_valid = np.load(gt_dir / f"{iid}_v001.npz")["gt_valid"]

        t0 = time.perf_counter()
        mean_cell_conf: float | None = None
        uncertainty_map: np.ndarray | None = None
        mean_probs: np.ndarray | None = None
        extra_arrays: dict[str, np.ndarray] = {}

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
                extra_arrays["dist_map"] = mean_dist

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
                extra_arrays["m04_border_prob"] = raw_probs[2].astype(np.float32)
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
        payload: dict[str, Any] = {
            "label_map": raster_lbl.astype(np.int32),
            "ignore_mask": ignore_mask.astype(bool),
            "evidence_map": evidence_map.astype(np.float32),
        }
        if mean_probs is not None:
            payload["interior_prob"] = mean_probs[1].astype(np.float32)
            payload["bg_prob"] = mean_probs[0].astype(np.float32)
        if uncertainty_map is not None:
            payload["uncertainty_map"] = uncertainty_map.astype(np.float32)
        payload.update(extra_arrays)

        with open(npz_path, "xb") as f:
            np.savez_compressed(f, **payload)

        row = evaluate_image_prediction(
            model_id,
            samp,
            "test",
            ref_row,
            gt_valid,
            morph,
            rt,
            tol_cfg,
            m_cfg,
            mean_cell_confidence=mean_cell_conf,
        )
        row["pred_npz"] = npz_path.name
        with open(pred_dir / f"{iid}_row_test_v001.json", "x", encoding="utf-8") as f:
            json.dump(row, f)

        processed_now += 1
        if processed_now % 20 == 0 or processed_now == min(len(todo), chunk_size):
            print(f"[{model_id} test] progress {processed_now}/{min(len(todo), chunk_size)} ({iid}, rt={rt:.2f}s)", flush=True)

    # Check if all 57 test rows done
    t_rows = []
    missing = 0
    for iid in sorted(test_rows.keys()):
        rj = pred_dir / f"{iid}_row_test_v001.json"
        if rj.exists():
            t_rows.append(json.loads(rj.read_text(encoding="utf-8")))
        else:
            missing += 1

    if missing > 0:
        print(f"[{model_id} test] Chunk complete. Remaining test images: {missing}.", flush=True)
        return

    write_csv_exclusive(test_out_csv, t_rows)

    # Merge test + val + train cleanly into c5_<ModelID>_all_v001.csv (385 rows: test first, then val, then train)
    tv_csv = BASE_DIR / "outputs" / "tables" / TRAIN_VAL_CSV_MAP[model_id]
    with open(tv_csv, "r", encoding="utf-8", newline="") as f:
        tv_rows = list(csv.DictReader(f))
    val_list = sorted([r for r in tv_rows if r["split"] == "val"], key=lambda r: r["image_id"])
    tr_list = sorted([r for r in tv_rows if r["split"] == "train"], key=lambda r: r["image_id"])
    all_rows = t_rows + val_list + tr_list
    if len(all_rows) != 385:
        raise RuntimeError(f"Expected 385 rows for {model_id}, got {len(all_rows)}")
    all_out_csv = BASE_DIR / "outputs" / "tables" / f"c5_{model_id}_all_v001.csv"
    write_csv_exclusive(all_out_csv, all_rows)

    t_sum = summarize_split_rows(t_rows)
    log_line(log_path, f"Test eval complete ({model_id}, n={len(t_rows)}): {json.dumps(t_sum)}")
    print(json.dumps({"model_id": model_id, "test_summary": t_sum, "test_csv": str(test_out_csv), "all_csv": str(all_out_csv)}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["freeze", "eval_test"], required=True)
    parser.add_argument("--model", default="")
    parser.add_argument("--chunk-size", type=int, default=60)
    args = parser.parse_args()

    proto_cfg = yaml.safe_load((BASE_DIR / "configs" / "protocol_v001.yaml").read_text(encoding="utf-8"))
    c3_cfg = yaml.safe_load((BASE_DIR / "configs" / "c3_deep_models_v003.yaml").read_text(encoding="utf-8"))
    c4_cfg = yaml.safe_load((BASE_DIR / "configs" / "c4_hybrid_models_v001.yaml").read_text(encoding="utf-8"))
    log_path = BASE_DIR / "logs" / "c5_run_v001.log"

    if args.stage == "freeze":
        stage_freeze(proto_cfg, log_path)
    else:
        if not args.model:
            raise ValueError("--model required for --stage eval_test")
        stage_eval_test(proto_cfg, c3_cfg, c4_cfg, args.model, args.chunk_size, log_path)


if __name__ == "__main__":
    main()
