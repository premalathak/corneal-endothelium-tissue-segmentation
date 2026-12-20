"""C4 Hybrid Models Training, Validation Tuning, and Train+Val Export Pipeline (v001).

Research use only. Never accesses split_test_v001.csv.
Supports:
  --stage h01          (chunked end-to-end ensemble inference & export)
  --stage tune_h03     (val-only grid search for H03, saves trials & frozen yaml)
  --stage export_h03   (chunked end-to-end M04 + Frangi + RAG export)
  --stage train        --model H02_DualHead_ResUNet | H04_AttnUNet_BoundaryTopo_TTA --seed <s >
  --stage export       --model H02_DualHead_ResUNet | H04_AttnUNet_BoundaryTopo_TTA
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import gc
import hashlib
import itertools
import json
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

SRC_DIR = Path(__file__).resolve().parent
BASE_DIR = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))

from c3_train_and_eval_v004 import (
    LeanPatchDataset,
    compute_masked_macro_dice,
    load_split_rows,
    next_exclusive_path,
    save_training_curves,
    set_all_seeds,
    write_csv_exclusive,
)
from data_adapter_v001 import SrepPointAdapter
from dl_dataset_v001 import pad_to_multiple
from dl_models_v001 import probs_to_label_map
from dl_models_v004 import build_dl_model
from eval_metrics_v001 import evaluate_image_prediction, summarize_split_rows
from hybrid_models_v001 import (
    BoundaryTopoLoss,
    DualHeadLoss,
    build_hybrid_dl_model,
    compute_normalized_cell_distance_target,
    dual_head_to_label_map,
    h03_rag_refine,
    predict_4way_tta,
)
from morphometry_v001 import analyze_label_map
from preprocessing_v001 import PreprocessingPipeline

RUN_ID = f"c4_{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"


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


class DualHeadLeanDataset(LeanPatchDataset):
    """LeanPatchDataset extended with on-the-fly per-cell normalized distance targets."""

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        item = self.items[idx]
        tgt_i64 = item["tgt_pad"].astype(np.int64)
        if self.is_train:
            img, tgt = self._random_crop(item["img_pad"], tgt_i64, item["sup_coords"])
            img_f, tgt_c = self._augment(img, tgt)
        else:
            img_f = item["img_pad"].astype(np.float32) / 255.0
            tgt_c = tgt_i64
        dist_np = compute_normalized_cell_distance_target(tgt_c)
        x = torch.from_numpy(np.ascontiguousarray(img_f)).unsqueeze(0).float()
        y = torch.from_numpy(np.ascontiguousarray(tgt_c)).long()
        d = torch.from_numpy(np.ascontiguousarray(dist_np)).float()
        return x, y, d


def load_hybrid_datasets(proto_cfg: dict[str, Any], seed: int, dual_head: bool) -> tuple[LeanPatchDataset, LeanPatchDataset]:
    cache_file = BASE_DIR / "outputs" / "predictions" / "_dl_cache" / "dl_train_val_lean_v001.pt"
    dl_cfg = proto_cfg["deep_training_protocol"]
    lean_data = torch.load(cache_file, map_location="cpu", weights_only=False)
    ds_cls = DualHeadLeanDataset if dual_head else LeanPatchDataset
    train_ds = ds_cls(lean_data["train_items"], dl_cfg["augmentations"], dl_cfg, is_train=True, seed=seed)
    val_ds = ds_cls(lean_data["val_items"], None, dl_cfg, is_train=False, seed=seed)
    return train_ds, val_ds


def _load_frozen_c3_models(c3_cfg: dict[str, Any], source_model_ids: list[str], seeds: list[int]) -> dict[str, list[torch.nn.Module]]:
    models_dir = BASE_DIR / "models"
    out: dict[str, list[torch.nn.Module]] = {}
    for mid in source_model_ids:
        m_cfg = c3_cfg["models"][mid]
        nets: list[torch.nn.Module] = []
        for sd in seeds:
            ckpt_path = models_dir / f"{mid}_seed{sd}_best.pt"
            if not ckpt_path.exists():
                raise FileNotFoundError(f"Missing C3 checkpoint: {ckpt_path}")
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            net = build_dl_model(m_cfg)
            net.load_state_dict(ckpt["model_state"])
            net.eval()
            nets.append(net)
        out[mid] = nets
    return out


def _compute_mean_cell_conf(morph: Any, raster_lbl: np.ndarray, p_int: np.ndarray) -> float | None:
    confs = []
    for c in morph.cells:
        if c.valid:
            mask_c = raster_lbl == c.cell_id
            if np.any(mask_c):
                confs.append(float(np.mean(p_int[mask_c])))
    return float(np.mean(confs)) if confs else None


def _save_pred_and_row(
    pred_dir: Path,
    iid: str,
    raster_lbl: np.ndarray,
    ignore_mask: np.ndarray,
    mean_probs: np.ndarray,
    uncertainty_map: np.ndarray | None,
    row: dict[str, Any],
    extra_arrays: dict[str, np.ndarray] | None = None,
) -> None:
    npz_path = next_exclusive_path(pred_dir / f"{iid}_v001.npz")
    payload: dict[str, Any] = {
        "label_map": raster_lbl.astype(np.int32),
        "ignore_mask": ignore_mask.astype(bool),
        "evidence_map": mean_probs[2].astype(np.float32),
        "interior_prob": mean_probs[1].astype(np.float32),
        "bg_prob": mean_probs[0].astype(np.float32),
    }
    if uncertainty_map is not None:
        payload["uncertainty_map"] = uncertainty_map.astype(np.float32)
    if extra_arrays:
        payload.update(extra_arrays)

    with open(npz_path, "xb") as f:
        np.savez_compressed(f, **payload)
    row["pred_npz"] = npz_path.name
    with open(pred_dir / f"{iid}_row_v001.json", "x", encoding="utf-8") as f:
        json.dump(row, f)


# ---------------------------------------------------------------------------
# H01: Ensemble Fusion of top-3 C3 models (M04_ResUNet, M08_LightUNet, M03_UNet)
# ---------------------------------------------------------------------------
def stage_h01_chunk(
    proto_cfg: dict[str, Any],
    c3_cfg: dict[str, Any],
    c4_cfg: dict[str, Any],
    chunk_size: int,
    log_path: Path,
) -> None:
    torch.set_num_threads(4)
    model_id = "H01_Ensemble_Fusion"
    h01_cfg = c4_cfg["models"][model_id]
    src_models = list(h01_cfg["source_models"])
    weights = np.asarray(h01_cfg["weights"], dtype=np.float32)
    weights = weights / np.sum(weights)

    dl_cfg = proto_cfg["deep_training_protocol"]
    seeds = [int(s) for s in dl_cfg["seeds"]]
    pad_h, pad_w = int(dl_cfg["pad_height"]), int(dl_cfg["pad_width"])
    post_cfg = dl_cfg["postprocessing"]
    m_cfg = proto_cfg["morphometry"]
    tol_cfg = proto_cfg["tolerances"]

    pred_dir = BASE_DIR / "outputs" / "predictions" / model_id
    pred_dir.mkdir(parents=True, exist_ok=True)
    gt_dir = BASE_DIR / "outputs" / "predictions" / "_expert_gt"

    adapter = SrepPointAdapter(Path(proto_cfg["paths"]["dataset_dir"]), proto_cfg["data"])
    records_by_id = {r["image_id"]: r for r in adapter.discover_records()}
    train_rows = load_split_rows(BASE_DIR / proto_cfg["paths"]["splits"]["train_csv"])
    val_rows = load_split_rows(BASE_DIR / proto_cfg["paths"]["splits"]["val_csv"])

    prep = PreprocessingPipeline(proto_cfg["preprocessing"])
    if not proto_cfg["preprocessing"].get("corpus_scaler", {}).get("enabled", False):
        prep.fit([], split_name="train")

    todo: list[tuple[str, str, dict[str, Any]]] = []
    for sp_name, sp_dict in [("train", train_rows), ("val", val_rows)]:
        for iid in sorted(sp_dict.keys()):
            if not (pred_dir / f"{iid}_row_v001.json").exists():
                todo.append((sp_name, iid, sp_dict[iid]))

    print(f"[{model_id}] Remaining images: {len(todo)}", flush=True)
    loaded = _load_frozen_c3_models(c3_cfg, src_models, seeds) if todo else {}
    log_line(log_path, f"=== H01 CHUNK (remaining={len(todo)}, chunk_size={chunk_size}) ===")

    processed_now = 0
    for sp_name, iid, ref_row in todo[:chunk_size]:
        samp = adapter.load_sample(records_by_id[iid])
        gt_valid = np.load(gt_dir / f"{iid}_v001.npz")["gt_valid"]

        t0 = time.perf_counter()
        pre = prep.transform(samp.image)
        pre_u8 = np.clip(pre, 0, 255).astype(np.uint8)
        img_pad, _ = pad_to_multiple(pre_u8, None, pad_h, pad_w)
        x = torch.from_numpy(img_pad.astype(np.float32) / 255.0).unsqueeze(0).unsqueeze(0)

        model_probs: list[np.ndarray] = []
        all_9_probs: list[np.ndarray] = []
        with torch.no_grad():
            for mid in src_models:
                s_probs = []
                for net in loaded[mid]:
                    pr = torch.softmax(net(x), dim=1)[0, :, : samp.height, : samp.width].numpy()
                    s_probs.append(pr)
                    all_9_probs.append(pr)
                model_probs.append(np.mean(np.stack(s_probs, axis=0), axis=0))

        mean_probs = np.tensordot(weights, np.stack(model_probs, axis=0), axes=([0], [0])).astype(np.float32)
        uncertainty_map = np.mean(np.std(np.stack(all_9_probs, axis=0), axis=0), axis=0).astype(np.float32)

        label_map, ignore_mask = probs_to_label_map(mean_probs, post_cfg)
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
        mean_cell_conf = _compute_mean_cell_conf(morph, raster_lbl, mean_probs[1])

        row = evaluate_image_prediction(
            model_id,
            samp,
            sp_name,
            ref_row,
            gt_valid,
            morph,
            rt,
            tol_cfg,
            m_cfg,
            mean_cell_confidence=mean_cell_conf,
        )
        _save_pred_and_row(pred_dir, iid, raster_lbl, ignore_mask, mean_probs, uncertainty_map, row)
        processed_now += 1
        if processed_now % 20 == 0 or processed_now == min(len(todo), chunk_size):
            print(f"[{model_id}] chunk progress {processed_now}/{min(len(todo), chunk_size)} ({sp_name} {iid}, rt={rt:.2f}s)", flush=True)

    # Assemble if complete
    all_rows, val_only_rows, missing = [], [], 0
    for sp_name, sp_dict in [("train", train_rows), ("val", val_rows)]:
        for iid in sorted(sp_dict.keys()):
            rj = pred_dir / f"{iid}_row_v001.json"
            if rj.exists():
                r = json.loads(rj.read_text(encoding="utf-8"))
                all_rows.append(r)
                if sp_name == "val":
                    val_only_rows.append(r)
            else:
                missing += 1

    if missing > 0:
        print(f"[{model_id}] Chunk complete. Remaining images: {missing}.", flush=True)
        return

    csv_path = next_exclusive_path(BASE_DIR / "outputs" / "tables" / f"c4_{model_id}_train_val_v001.csv")
    write_csv_exclusive(csv_path, all_rows)
    val_sum = summarize_split_rows(val_only_rows)

    total_params = sum(
        sum(p.numel() for p in loaded[mid][0].parameters()) if loaded else json.loads((BASE_DIR / "models" / f"{mid}_registry_v001.json").read_text(encoding="utf-8"))["param_count"]
        for mid in src_models
    )
    total_bytes = sum(
        json.loads((BASE_DIR / "models" / f"{mid}_registry_v001.json").read_text(encoding="utf-8"))["total_ckpt_bytes"]
        for mid in src_models
    )
    src_regs = {mid: str(BASE_DIR / "models" / f"{mid}_registry_v001.json") for mid in src_models}
    reg = {
        "run_id": RUN_ID,
        "model_id": model_id,
        "model_cfg": h01_cfg,
        "param_count": int(total_params),
        "total_ckpt_bytes": int(total_bytes),
        "source_registries": src_regs,
        "csv_path": str(csv_path),
        "csv_sha256": sha256_file(csv_path),
        "val_summary": val_sum,
        "uncertainty_available": True,
        "uncertainty_method": h01_cfg["uncertainty_method"],
    }
    reg_path = next_exclusive_path(BASE_DIR / "models" / f"{model_id}_registry_v001.json")
    with open(reg_path, "x", encoding="utf-8") as f:
        json.dump(reg, f, indent=2)

    log_line(log_path, f"Exported {model_id} ({len(all_rows)} rows): val={json.dumps(val_sum)}")
    print(json.dumps({"model_id": model_id, "val_summary": val_sum, "registry": str(reg_path)}, indent=2))


# ---------------------------------------------------------------------------
# H03: Tune on val (cached M04 probs) & Export End-to-End (M04 + Frangi + RAG)
# ---------------------------------------------------------------------------
def stage_tune_h03(
    proto_cfg: dict[str, Any],
    c4_cfg: dict[str, Any],
    log_path: Path,
) -> None:
    model_id = "H03_Deep_RAG_Refinement"
    h03_cfg = c4_cfg["models"][model_id]
    grid = h03_cfg["tuning_grid"]
    max_merge_fac = float(h03_cfg.get("max_merge_area_factor", 1.60))

    dl_cfg = proto_cfg["deep_training_protocol"]
    post_cfg = dl_cfg["postprocessing"]
    m_cfg = proto_cfg["morphometry"]
    tol_cfg = proto_cfg["tolerances"]

    adapter = SrepPointAdapter(Path(proto_cfg["paths"]["dataset_dir"]), proto_cfg["data"])
    records_by_id = {r["image_id"]: r for r in adapter.discover_records()}
    val_rows = load_split_rows(BASE_DIR / proto_cfg["paths"]["splits"]["val_csv"])
    prep = PreprocessingPipeline(proto_cfg["preprocessing"])
    if not proto_cfg["preprocessing"].get("corpus_scaler", {}).get("enabled", False):
        prep.fit([], split_name="train")

    gt_dir = BASE_DIR / "outputs" / "predictions" / "_expert_gt"
    m04_pred_dir = BASE_DIR / "outputs" / "predictions" / "M04_ResUNet"

    val_items = []
    for iid in sorted(val_rows.keys()):
        samp = adapter.load_sample(records_by_id[iid])
        pre_u8 = np.clip(prep.transform(samp.image), 0, 255).astype(np.uint8)
        gt_valid = np.load(gt_dir / f"{iid}_v001.npz")["gt_valid"]
        m04_npz = np.load(m04_pred_dir / f"{iid}_v001.npz")
        mean_probs = np.stack([m04_npz["bg_prob"], m04_npz["interior_prob"], m04_npz["evidence_map"]], axis=0)
        val_items.append((iid, samp, pre_u8, gt_valid, mean_probs, val_rows[iid]))

    combos = list(itertools.product(grid["alpha_ridge"], grid["tau_merge"], grid["split_area_factor"]))
    trial_rows = []
    log_line(log_path, f"=== H03 VAL TUNING START ({len(combos)} trials on n={len(val_items)}) ===")

    for t_idx, (alpha_r, tau_m, split_f) in enumerate(combos, start=1):
        rows_eval = []
        t0 = time.perf_counter()
        for iid, samp, pre_u8, gt_valid, mean_probs, ref_row in val_items:
            t_img = time.perf_counter()
            lbl, ign, _ = h03_rag_refine(
                mean_probs=mean_probs,
                pre_u8=pre_u8,
                post_cfg=post_cfg,
                alpha_ridge=float(alpha_r),
                tau_merge=float(tau_m),
                split_area_factor=float(split_f),
                max_merge_area_factor=max_merge_fac,
            )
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
            rt_refine = time.perf_counter() - t_img
            rows_eval.append(
                evaluate_image_prediction(model_id, samp, "val", ref_row, gt_valid, morph, rt_refine, tol_cfg, m_cfg)
            )
        summ = summarize_split_rows(rows_eval)
        trial_row = {
            "trial_idx": t_idx,
            "alpha_ridge": float(alpha_r),
            "tau_merge": float(tau_m),
            "split_area_factor": float(split_f),
            "max_merge_area_factor": max_merge_fac,
            **summ,
        }
        trial_rows.append(trial_row)
        print(
            f"[H03 tune {t_idx:02d}/{len(combos)}] alpha={alpha_r} merge={tau_m} split={split_f} | "
            f"all3={summ['n_all3_std']}/{summ['n_orig_valid']} norm_err={summ['mean_norm_err_std']} "
            f"Dice={summ['mean_dice']} mF1={summ['mean_matched_f1']} ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

    trials_csv = next_exclusive_path(BASE_DIR / "outputs" / "tables" / "c4_h03_val_trials_v001.csv")
    write_csv_exclusive(trials_csv, trial_rows)

    best = sorted(
        trial_rows,
        key=lambda r: (
            -int(r["n_all3_std"]),
            float(r["mean_norm_err_std"]) if r["mean_norm_err_std"] is not None else 1e9,
            -(float(r["mean_matched_f1"]) if r["mean_matched_f1"] is not None else 0.0),
            float(r["mean_runtime_sec"]),
        ),
    )[0]

    frozen = {
        "run_id": RUN_ID,
        "model_id": model_id,
        "tuned_on": "val_only",
        "max_merge_area_factor": max_merge_fac,
        "best_params": {
            "alpha_ridge": best["alpha_ridge"],
            "tau_merge": best["tau_merge"],
            "split_area_factor": best["split_area_factor"],
        },
        "val_tune_summary": best,
        "trials_csv": str(trials_csv),
    }
    frozen_path = next_exclusive_path(BASE_DIR / "configs" / "h03_frozen_v001.yaml")
    with open(frozen_path, "x", encoding="utf-8") as f:
        yaml.safe_dump(frozen, f, sort_keys=False)

    log_line(log_path, f"H03 best params: {frozen['best_params']} | summary={best}")
    print(f"H03 tuning frozen -> {frozen_path}", flush=True)


def stage_h03_export_chunk(
    proto_cfg: dict[str, Any],
    c3_cfg: dict[str, Any],
    c4_cfg: dict[str, Any],
    chunk_size: int,
    log_path: Path,
) -> None:
    torch.set_num_threads(4)
    model_id = "H03_Deep_RAG_Refinement"
    frozen_path = BASE_DIR / "configs" / "h03_frozen_v001.yaml"
    if not frozen_path.exists():
        raise FileNotFoundError(f"Run --stage tune_h03 first to create {frozen_path}")
    h03_frozen = yaml.safe_load(frozen_path.read_text(encoding="utf-8"))
    bp = h03_frozen["best_params"]
    alpha_r = float(bp["alpha_ridge"])
    tau_m = float(bp["tau_merge"])
    split_f = float(bp["split_area_factor"])
    max_merge_fac = float(h03_frozen.get("max_merge_area_factor", 1.60))

    dl_cfg = proto_cfg["deep_training_protocol"]
    seeds = [int(s) for s in dl_cfg["seeds"]]
    pad_h, pad_w = int(dl_cfg["pad_height"]), int(dl_cfg["pad_width"])
    post_cfg = dl_cfg["postprocessing"]
    m_cfg = proto_cfg["morphometry"]
    tol_cfg = proto_cfg["tolerances"]

    pred_dir = BASE_DIR / "outputs" / "predictions" / model_id
    pred_dir.mkdir(parents=True, exist_ok=True)
    gt_dir = BASE_DIR / "outputs" / "predictions" / "_expert_gt"

    adapter = SrepPointAdapter(Path(proto_cfg["paths"]["dataset_dir"]), proto_cfg["data"])
    records_by_id = {r["image_id"]: r for r in adapter.discover_records()}
    train_rows = load_split_rows(BASE_DIR / proto_cfg["paths"]["splits"]["train_csv"])
    val_rows = load_split_rows(BASE_DIR / proto_cfg["paths"]["splits"]["val_csv"])

    prep = PreprocessingPipeline(proto_cfg["preprocessing"])
    if not proto_cfg["preprocessing"].get("corpus_scaler", {}).get("enabled", False):
        prep.fit([], split_name="train")

    todo: list[tuple[str, str, dict[str, Any]]] = []
    for sp_name, sp_dict in [("train", train_rows), ("val", val_rows)]:
        for iid in sorted(sp_dict.keys()):
            if not (pred_dir / f"{iid}_row_v001.json").exists():
                todo.append((sp_name, iid, sp_dict[iid]))

    print(f"[{model_id} export] Remaining images: {len(todo)}", flush=True)
    m04_nets = _load_frozen_c3_models(c3_cfg, ["M04_ResUNet"], seeds)["M04_ResUNet"] if todo else []
    log_line(log_path, f"=== H03 EXPORT CHUNK (remaining={len(todo)}, chunk_size={chunk_size}) ===")

    processed_now = 0
    for sp_name, iid, ref_row in todo[:chunk_size]:
        samp = adapter.load_sample(records_by_id[iid])
        gt_valid = np.load(gt_dir / f"{iid}_v001.npz")["gt_valid"]

        t0 = time.perf_counter()
        pre_u8 = np.clip(prep.transform(samp.image), 0, 255).astype(np.uint8)
        img_pad, _ = pad_to_multiple(pre_u8, None, pad_h, pad_w)
        x = torch.from_numpy(img_pad.astype(np.float32) / 255.0).unsqueeze(0).unsqueeze(0)

        seed_probs = []
        with torch.no_grad():
            for net in m04_nets:
                seed_probs.append(torch.softmax(net(x), dim=1)[0, :, : samp.height, : samp.width].numpy())
        probs_stack = np.stack(seed_probs, axis=0)
        mean_probs = np.mean(probs_stack, axis=0)
        uncertainty_map = np.mean(np.std(probs_stack, axis=0), axis=0).astype(np.float32)

        lbl, ign, fused_brd = h03_rag_refine(
            mean_probs=mean_probs,
            pre_u8=pre_u8,
            post_cfg=post_cfg,
            alpha_ridge=alpha_r,
            tau_merge=tau_m,
            split_area_factor=split_f,
            max_merge_area_factor=max_merge_fac,
        )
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
        rt = time.perf_counter() - t0
        raster_lbl = morph.raster_label_map if morph.raster_label_map is not None else lbl
        mean_cell_conf = _compute_mean_cell_conf(morph, raster_lbl, mean_probs[1])

        fused_probs = mean_probs.copy()
        fused_probs[2] = fused_brd
        row = evaluate_image_prediction(
            model_id,
            samp,
            sp_name,
            ref_row,
            gt_valid,
            morph,
            rt,
            tol_cfg,
            m_cfg,
            mean_cell_confidence=mean_cell_conf,
        )
        _save_pred_and_row(
            pred_dir,
            iid,
            raster_lbl,
            ign,
            fused_probs,
            uncertainty_map,
            row,
            extra_arrays={"m04_border_prob": mean_probs[2].astype(np.float32)},
        )
        processed_now += 1
        if processed_now % 25 == 0 or processed_now == min(len(todo), chunk_size):
            print(f"[{model_id} export] chunk progress {processed_now}/{min(len(todo), chunk_size)} ({sp_name} {iid}, rt={rt:.2f}s)", flush=True)

    all_rows, val_only_rows, missing = [], [], 0
    for sp_name, sp_dict in [("train", train_rows), ("val", val_rows)]:
        for iid in sorted(sp_dict.keys()):
            rj = pred_dir / f"{iid}_row_v001.json"
            if rj.exists():
                r = json.loads(rj.read_text(encoding="utf-8"))
                all_rows.append(r)
                if sp_name == "val":
                    val_only_rows.append(r)
            else:
                missing += 1

    if missing > 0:
        print(f"[{model_id} export] Chunk complete. Remaining images: {missing}.", flush=True)
        return

    csv_path = next_exclusive_path(BASE_DIR / "outputs" / "tables" / f"c4_{model_id}_train_val_v001.csv")
    write_csv_exclusive(csv_path, all_rows)
    val_sum = summarize_split_rows(val_only_rows)

    m04_reg = json.loads((BASE_DIR / "models" / "M04_ResUNet_registry_v001.json").read_text(encoding="utf-8"))
    reg = {
        "run_id": RUN_ID,
        "model_id": model_id,
        "model_cfg": c4_cfg["models"][model_id],
        "frozen_tuning": h03_frozen,
        "param_count": m04_reg["param_count"],
        "total_ckpt_bytes": m04_reg["total_ckpt_bytes"],
        "base_registry": str(BASE_DIR / "models" / "M04_ResUNet_registry_v001.json"),
        "csv_path": str(csv_path),
        "csv_sha256": sha256_file(csv_path),
        "val_summary": val_sum,
        "uncertainty_available": True,
        "uncertainty_method": c4_cfg["models"][model_id]["uncertainty_method"],
    }
    reg_path = next_exclusive_path(BASE_DIR / "models" / f"{model_id}_registry_v001.json")
    with open(reg_path, "x", encoding="utf-8") as f:
        json.dump(reg, f, indent=2)

    log_line(log_path, f"Exported {model_id} ({len(all_rows)} rows): val={json.dumps(val_sum)}")
    print(json.dumps({"model_id": model_id, "val_summary": val_sum, "registry": str(reg_path)}, indent=2))


# ---------------------------------------------------------------------------
# Trainable Hybrids: H02_DualHead_ResUNet & H04_AttnUNet_BoundaryTopo_TTA
# ---------------------------------------------------------------------------
def stage_train_hybrid(
    proto_cfg: dict[str, Any],
    c4_cfg: dict[str, Any],
    model_id: str,
    seed: int,
    max_seconds: float,
    max_epochs_chunk: int,
    log_path: Path,
) -> None:
    torch.set_num_threads(4)
    models_dir = BASE_DIR / "models"
    last_ckpt = models_dir / f"{model_id}_seed{seed}_last.pt"
    best_ckpt = models_dir / f"{model_id}_seed{seed}_best.pt"

    if last_ckpt.exists():
        state = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        if state.get("finished", False):
            print(f"[{model_id} seed={seed}] Already finished at epoch {state['epoch']} (best_val_dice={state['best_val_dice']:.4f}).", flush=True)
            return

    dl_cfg = proto_cfg["deep_training_protocol"]
    max_epochs = int(dl_cfg["max_epochs"])
    patience = int(dl_cfg["early_stopping_patience"])
    batch_size = int(dl_cfg["batch_size"])
    lr = float(dl_cfg["learning_rate"])
    wd = float(dl_cfg["weight_decay"])
    lw = dl_cfg["loss_weights"]

    m_cfg = c4_cfg["models"][model_id]
    is_dual = m_cfg["type"] == "dual_head_res_unet"

    set_all_seeds(seed)
    train_ds, val_ds = load_hybrid_datasets(proto_cfg, seed=seed, dual_head=is_dual)
    model = build_hybrid_dl_model(m_cfg)
    param_count = sum(p.numel() for p in model.parameters())

    if is_dual:
        criterion: torch.nn.Module = DualHeadLoss(
            num_classes=int(dl_cfg["num_classes"]),
            ignore_index=int(dl_cfg["ignore_index"]),
            ce_weight=float(lw["ce"]),
            dice_weight=float(lw["dice"]),
            boundary_weight=float(lw["boundary"]),
            class_weights=list(dl_cfg["class_weights"]),
            dist_loss_weight=float(m_cfg.get("dist_loss_weight", 1.0)),
            dist_smooth_l1_beta=float(m_cfg.get("dist_smooth_l1_beta", 0.10)),
        )
    else:
        lcfg = m_cfg["loss"]
        criterion = BoundaryTopoLoss(
            num_classes=int(dl_cfg["num_classes"]),
            ignore_index=int(dl_cfg["ignore_index"]),
            class_weights=list(dl_cfg["class_weights"]),
            ce_weight=float(lcfg["ce_weight"]),
            tversky_weight=float(lcfg["tversky_weight"]),
            tversky_alpha=float(lcfg["tversky_alpha"]),
            tversky_beta=float(lcfg["tversky_beta"]),
            tversky_gamma=float(lcfg["tversky_gamma"]),
            topo_weight=float(lcfg["topo_weight"]),
            skel_iters=int(lcfg["skel_iters"]),
        )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-5)

    start_epoch = 1
    best_val_dice = -1.0
    best_epoch = 0
    epochs_no_improve = 0
    total_train_sec = 0.0
    history: list[dict[str, Any]] = []

    if last_ckpt.exists():
        ckpt = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_dice = float(ckpt["best_val_dice"])
        best_epoch = int(ckpt["best_epoch"])
        epochs_no_improve = int(ckpt["epochs_no_improve"])
        total_train_sec = float(ckpt.get("total_train_sec", 0.0))
        history = list(ckpt.get("history", []))
        print(f"[{model_id} seed={seed}] Resuming from epoch {start_epoch}/{max_epochs} (best_val_dice={best_val_dice:.4f})", flush=True)
    else:
        print(f"[{model_id} seed={seed}] Starting fresh | params={param_count}", flush=True)

    log_line(log_path, f"Train chunk start: {model_id} seed={seed} start_epoch={start_epoch} params={param_count}")

    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False, num_workers=0)
    chunk_t0 = time.perf_counter()
    epochs_done_this_chunk = 0

    for ep in range(start_epoch, max_epochs + 1):
        ep_t0 = time.perf_counter()
        train_ds.set_epoch_seed(ep)
        g = torch.Generator().manual_seed(seed * 1000 + ep)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, generator=g)

        model.train()
        tr_losses = []
        for batch in train_loader:
            optimizer.zero_grad()
            if is_dual:
                xb, yb, db = batch
                seg_logits, dist_pred = model(xb)
                loss = criterion(seg_logits, dist_pred, yb, db)
            else:
                xb, yb = batch
                logits = model(xb)
                loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            tr_losses.append(float(loss.item()))
        scheduler.step()

        model.eval()
        val_losses, val_dices = [], []
        with torch.no_grad():
            for batch in val_loader:
                if is_dual:
                    xb, yb, db = batch
                    seg_logits, dist_pred = model(xb)
                    val_losses.append(float(criterion(seg_logits, dist_pred, yb, db).item()))
                else:
                    xb, yb = batch
                    seg_logits = model(xb)
                    val_losses.append(float(criterion(seg_logits, yb).item()))
                val_dices.append(
                    compute_masked_macro_dice(
                        seg_logits,
                        yb,
                        num_classes=int(dl_cfg["num_classes"]),
                        ignore_index=int(dl_cfg["ignore_index"]),
                    )
                )

        tr_loss = float(np.mean(tr_losses))
        val_loss = float(np.mean(val_losses))
        val_dice = float(np.mean(val_dices))
        ep_sec = time.perf_counter() - ep_t0
        total_train_sec += ep_sec

        improved = val_dice > best_val_dice
        if improved:
            best_val_dice = val_dice
            best_epoch = ep
            epochs_no_improve = 0
            torch.save(
                {
                    "model_id": model_id,
                    "seed": seed,
                    "epoch": ep,
                    "param_count": param_count,
                    "model_cfg": m_cfg,
                    "best_val_dice": best_val_dice,
                    "model_state": model.state_dict(),
                },
                best_ckpt,
            )
        else:
            epochs_no_improve += 1

        history.append(
            {
                "epoch": ep,
                "train_loss": round(tr_loss, 5),
                "val_loss": round(val_loss, 5),
                "val_macro_dice": round(val_dice, 5),
                "epoch_sec": round(ep_sec, 2),
                "is_best": int(improved),
            }
        )
        finished = (ep >= max_epochs) or (epochs_no_improve >= patience)

        torch.save(
            {
                "model_id": model_id,
                "seed": seed,
                "epoch": ep,
                "best_epoch": best_epoch,
                "best_val_dice": best_val_dice,
                "epochs_no_improve": epochs_no_improve,
                "total_train_sec": total_train_sec,
                "finished": finished,
                "param_count": param_count,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "history": history,
            },
            last_ckpt,
        )
        gc.collect()

        epochs_done_this_chunk += 1
        mark = "*" if improved else ""
        print(f"  [{model_id} seed={seed}] ep {ep:02d}/{max_epochs} | tr={tr_loss:.4f} | val={val_loss:.4f} | dice={val_dice:.4f} {mark} ({ep_sec:.1f}s)", flush=True)

        if finished:
            hist_csv = next_exclusive_path(models_dir / f"{model_id}_seed{seed}_history_v001.csv")
            write_csv_exclusive(hist_csv, history)
            log_line(log_path, f"Finished {model_id} seed={seed} at ep={ep}, best_ep={best_epoch}, best_val_dice={best_val_dice:.4f}, total_sec={total_train_sec:.1f}")
            print(f"[{model_id} seed={seed}] TRAINING COMPLETE (best_ep={best_epoch}, best_val_dice={best_val_dice:.4f}).", flush=True)
            break

        if (epochs_done_this_chunk >= max_epochs_chunk) or ((time.perf_counter() - chunk_t0) >= max_seconds):
            print(f"[{model_id} seed={seed}] Chunk limit reached ({time.perf_counter() - chunk_t0:.1f}s, {epochs_done_this_chunk} ep). Saved ep {ep}.", flush=True)
            break


def stage_export_hybrid_chunk(
    proto_cfg: dict[str, Any],
    c4_cfg: dict[str, Any],
    model_id: str,
    chunk_size: int,
    log_path: Path,
) -> None:
    torch.set_num_threads(4)
    dl_cfg = proto_cfg["deep_training_protocol"]
    seeds = [int(s) for s in dl_cfg["seeds"]]
    models_dir = BASE_DIR / "models"
    m_cfg_model = c4_cfg["models"][model_id]
    is_dual = m_cfg_model["type"] == "dual_head_res_unet"
    is_tta = m_cfg_model["type"] == "boundary_topo_tta"

    loaded_models: list[torch.nn.Module] = []
    ckpt_records = []
    for sd in seeds:
        best_p = models_dir / f"{model_id}_seed{sd}_best.pt"
        if not best_p.exists():
            raise FileNotFoundError(f"Missing best checkpoint: {best_p}")
        ckpt = torch.load(best_p, map_location="cpu", weights_only=False)
        net = build_hybrid_dl_model(m_cfg_model)
        net.load_state_dict(ckpt["model_state"])
        net.eval()
        loaded_models.append(net)
        ckpt_records.append(
            {
                "seed": sd,
                "best_epoch": int(ckpt["epoch"]),
                "best_val_dice": round(float(ckpt["best_val_dice"]), 5),
                "param_count": int(ckpt["param_count"]),
                "file_path": str(best_p),
                "file_size_bytes": best_p.stat().st_size,
                "sha256": sha256_file(best_p),
            }
        )

    adapter = SrepPointAdapter(Path(proto_cfg["paths"]["dataset_dir"]), proto_cfg["data"])
    records_by_id = {r["image_id"]: r for r in adapter.discover_records()}
    train_rows = load_split_rows(BASE_DIR / proto_cfg["paths"]["splits"]["train_csv"])
    val_rows = load_split_rows(BASE_DIR / proto_cfg["paths"]["splits"]["val_csv"])

    prep = PreprocessingPipeline(proto_cfg["preprocessing"])
    if not proto_cfg["preprocessing"].get("corpus_scaler", {}).get("enabled", False):
        prep.fit([], split_name="train")

    pad_h, pad_w = int(dl_cfg["pad_height"]), int(dl_cfg["pad_width"])
    post_cfg = dl_cfg["postprocessing"]
    m_cfg = proto_cfg["morphometry"]
    tol_cfg = proto_cfg["tolerances"]
    gt_dir = BASE_DIR / "outputs" / "predictions" / "_expert_gt"

    pred_dir = BASE_DIR / "outputs" / "predictions" / model_id
    pred_dir.mkdir(parents=True, exist_ok=True)
    log_line(log_path, f"=== C4 EXPORT CHUNK ({model_id}, chunk_size={chunk_size}) ===")

    todo: list[tuple[str, str, dict[str, Any]]] = []
    for sp_name, sp_dict in [("train", train_rows), ("val", val_rows)]:
        for iid in sorted(sp_dict.keys()):
            if not (pred_dir / f"{iid}_row_v001.json").exists():
                todo.append((sp_name, iid, sp_dict[iid]))

    print(f"[{model_id} export] Remaining images: {len(todo)}", flush=True)
    processed_now = 0
    for sp_name, iid, ref_row in todo[:chunk_size]:
        samp = adapter.load_sample(records_by_id[iid])
        gt_valid = np.load(gt_dir / f"{iid}_v001.npz")["gt_valid"]

        t0 = time.perf_counter()
        pre_u8 = np.clip(prep.transform(samp.image), 0, 255).astype(np.uint8)
        img_pad, _ = pad_to_multiple(pre_u8, None, pad_h, pad_w)
        x = torch.from_numpy(img_pad.astype(np.float32) / 255.0).unsqueeze(0).unsqueeze(0)

        extra_arrays: dict[str, np.ndarray] | None = None
        if is_dual:
            seed_probs, seed_dists = [], []
            with torch.no_grad():
                for net in loaded_models:
                    s_log, d_hat = net(x)
                    seed_probs.append(torch.softmax(s_log, dim=1)[0, :, : samp.height, : samp.width].numpy())
                    seed_dists.append(d_hat[0, : samp.height, : samp.width].numpy())
            probs_stack = np.stack(seed_probs, axis=0)
            mean_probs = np.mean(probs_stack, axis=0)
            mean_dist = np.mean(np.stack(seed_dists, axis=0), axis=0).astype(np.float32)
            uncertainty_map = np.mean(np.std(probs_stack, axis=0), axis=0).astype(np.float32)
            label_map, ignore_mask = dual_head_to_label_map(mean_probs, mean_dist, post_cfg, m_cfg_model)
            extra_arrays = {"dist_map": mean_dist}
        elif is_tta:
            all_tta_probs = []
            for net in loaded_models:
                tta_p = predict_4way_tta(net, x, samp.height, samp.width)  # (4, 3, H, W)
                all_tta_probs.append(tta_p)
            flat_probs = np.concatenate(all_tta_probs, axis=0)  # (12, 3, H, W)
            mean_probs = np.mean(flat_probs, axis=0)
            uncertainty_map = np.mean(np.std(flat_probs, axis=0), axis=0).astype(np.float32)
            label_map, ignore_mask = probs_to_label_map(mean_probs, post_cfg)
        else:
            raise ValueError(f"Unsupported export type for {model_id}")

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
        mean_cell_conf = _compute_mean_cell_conf(morph, raster_lbl, mean_probs[1])

        row = evaluate_image_prediction(
            model_id,
            samp,
            sp_name,
            ref_row,
            gt_valid,
            morph,
            rt,
            tol_cfg,
            m_cfg,
            mean_cell_confidence=mean_cell_conf,
        )
        _save_pred_and_row(
            pred_dir,
            iid,
            raster_lbl,
            ignore_mask,
            mean_probs,
            uncertainty_map,
            row,
            extra_arrays=extra_arrays,
        )
        processed_now += 1
        if processed_now % 25 == 0 or processed_now == min(len(todo), chunk_size):
            print(f"[{model_id} export] chunk progress {processed_now}/{min(len(todo), chunk_size)} ({sp_name} {iid})", flush=True)

    all_rows, val_only_rows, missing = [], [], 0
    for sp_name, sp_dict in [("train", train_rows), ("val", val_rows)]:
        for iid in sorted(sp_dict.keys()):
            rj = pred_dir / f"{iid}_row_v001.json"
            if rj.exists():
                r = json.loads(rj.read_text(encoding="utf-8"))
                all_rows.append(r)
                if sp_name == "val":
                    val_only_rows.append(r)
            else:
                missing += 1

    if missing > 0:
        print(f"[{model_id} export] Chunk complete. Remaining images: {missing}.", flush=True)
        return

    csv_path = next_exclusive_path(BASE_DIR / "outputs" / "tables" / f"c4_{model_id}_train_val_v001.csv")
    write_csv_exclusive(csv_path, all_rows)

    curves_path = next_exclusive_path(BASE_DIR / "outputs" / "figures" / f"c4_{model_id}_curves_v001.png")
    save_training_curves(model_id, seeds, models_dir, curves_path)

    val_sum = summarize_split_rows(val_only_rows)
    reg = {
        "run_id": RUN_ID,
        "model_id": model_id,
        "model_cfg": m_cfg_model,
        "param_count": ckpt_records[0]["param_count"],
        "total_ckpt_bytes": sum(r["file_size_bytes"] for r in ckpt_records),
        "checkpoints": ckpt_records,
        "csv_path": str(csv_path),
        "csv_sha256": sha256_file(csv_path),
        "curves_png": str(curves_path),
        "val_summary": val_sum,
        "uncertainty_available": True,
        "uncertainty_method": m_cfg_model["uncertainty_method"],
    }
    reg_path = next_exclusive_path(models_dir / f"{model_id}_registry_v001.json")
    with open(reg_path, "x", encoding="utf-8") as f:
        json.dump(reg, f, indent=2)

    log_line(log_path, f"Exported {model_id} ({len(all_rows)} rows): val={json.dumps(val_sum)}")
    print(json.dumps({"model_id": model_id, "val_summary": val_sum, "registry": str(reg_path)}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["h01", "tune_h03", "export_h03", "train", "export"], required=True)
    parser.add_argument("--model", default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-seconds", type=float, default=135.0)
    parser.add_argument("--max-epochs-chunk", type=int, default=3)
    parser.add_argument("--chunk-size", type=int, default=90)
    args = parser.parse_args()

    proto_cfg = yaml.safe_load((BASE_DIR / "configs" / "protocol_v001.yaml").read_text(encoding="utf-8"))
    c3_cfg = yaml.safe_load((BASE_DIR / "configs" / "c3_deep_models_v003.yaml").read_text(encoding="utf-8"))
    c4_cfg = yaml.safe_load((BASE_DIR / "configs" / "c4_hybrid_models_v001.yaml").read_text(encoding="utf-8"))
    log_path = BASE_DIR / "logs" / "c4_run_v001.log"

    if args.stage == "h01":
        stage_h01_chunk(proto_cfg, c3_cfg, c4_cfg, args.chunk_size, log_path)
    elif args.stage == "tune_h03":
        stage_tune_h03(proto_cfg, c4_cfg, log_path)
    elif args.stage == "export_h03":
        stage_h03_export_chunk(proto_cfg, c3_cfg, c4_cfg, args.chunk_size, log_path)
    elif args.stage == "train":
        if not args.model:
            raise ValueError("--model required for --stage train")
        stage_train_hybrid(proto_cfg, c4_cfg, args.model, args.seed, args.max_seconds, args.max_epochs_chunk, log_path)
    elif args.stage == "export":
        if not args.model:
            raise ValueError("--model required for --stage export")
        stage_export_hybrid_chunk(proto_cfg, c4_cfg, args.model, args.chunk_size, log_path)


if __name__ == "__main__":
    main()
