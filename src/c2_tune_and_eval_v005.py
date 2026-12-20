"""C2 Pipeline v005: Fast Train+Val Export for Frozen M01 & M02 using cached Expert GT.

Research use only.
Never accesses split_test_v001.csv.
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
import yaml

SRC_DIR = Path(__file__).resolve().parent
BASE_DIR = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))

from classical_models_v002 import (
    build_artifact_ignore_mask,
    run_m01_ridge_watershed,
    run_m02_adaptive_watershed,
)
from data_adapter_v001 import SrepPointAdapter
from eval_metrics_v001 import evaluate_image_prediction, summarize_split_rows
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


def stage_export(proto_cfg: dict[str, Any], log_path: Path, model_filter: str) -> None:
    log_line(log_path, f"=== C2 STAGE EXPORT v005 (TRAIN + VAL ONLY; model={model_filter}) ===")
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
    am_cfg = frozen_cfg["artifact_mask"]
    gt_dir = BASE_DIR / "outputs" / "predictions" / "_expert_gt"

    models_spec = [
        ("M01_Ridge_Watershed", frozen_cfg["M01_Ridge_Watershed"]["params"], run_m01_ridge_watershed),
        ("M02_Adaptive_Watershed", frozen_cfg["M02_Adaptive_Watershed"]["params"], run_m02_adaptive_watershed),
    ]
    models_spec = [m for m in models_spec if m[0].startswith(model_filter)]
    if not models_spec:
        raise ValueError(f"Unknown model filter: {model_filter}")

    model_id, m_params, fn = models_spec[0]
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
            gt_valid = np.load(gt_dir / f"{iid}_v001.npz")["gt_valid"]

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
    out_summary = {
        "run_id": RUN_ID,
        "model_id": model_id,
        "csv_path": str(csv_path),
        "csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        "val_summary": val_sum,
        "uncertainty_available": False,
    }
    sum_path = BASE_DIR / "outputs" / "tables" / f"c2_val_summary_{model_filter}_v001.json"
    with open(sum_path, "x", encoding="utf-8") as f:
        json.dump(out_summary, f, indent=2)
    log_line(log_path, f"Exported {model_id} train+val ({len(model_rows)} rows): val={json.dumps(val_sum)}")
    print(json.dumps(out_summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["M01", "M02"])
    args = parser.parse_args()

    proto_cfg = yaml.safe_load((BASE_DIR / "configs" / "protocol_v001.yaml").read_text(encoding="utf-8"))
    log_path = BASE_DIR / "logs" / "c2_run_v001.log"
    stage_export(proto_cfg, log_path, model_filter=args.model)


if __name__ == "__main__":
    main()
