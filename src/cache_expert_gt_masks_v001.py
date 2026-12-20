"""Cache Expert Voronoi-Proxy Valid Label Maps (Train+Val in C2, Test in C5).

Research use only.
Avoids recomputing Voronoi rasterization across 12 models.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import yaml

SRC_DIR = Path(__file__).resolve().parent
BASE_DIR = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))

from data_adapter_v001 import SrepPointAdapter
from expert_labels_v001 import rasterize_expert_voronoi_labels
from morphometry_v001 import analyze_label_map


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", nargs="+", default=["train", "val"])
    args = parser.parse_args()

    proto_cfg = yaml.safe_load((BASE_DIR / "configs" / "protocol_v001.yaml").read_text(encoding="utf-8"))
    adapter = SrepPointAdapter(Path(proto_cfg["paths"]["dataset_dir"]), proto_cfg["data"])
    records_by_id = {r["image_id"]: r for r in adapter.discover_records()}

    m_cfg = proto_cfg["morphometry"]
    ref_cfg = proto_cfg["reference_voronoi"]
    out_dir = BASE_DIR / "outputs" / "predictions" / "_expert_gt"
    out_dir.mkdir(parents=True, exist_ok=True)

    split_key_map = {"train": "train_csv", "val": "val_csv", "test": "test_csv"}
    total_saved = 0
    for sp in args.splits:
        csv_path = BASE_DIR / proto_cfg["paths"]["splits"][split_key_map[sp]]
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            ids = sorted(row["image_id"] for row in csv.DictReader(f))
        for idx, iid in enumerate(ids, start=1):
            npz_path = out_dir / f"{iid}_v001.npz"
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
            total_saved += 1
            if idx % 100 == 0 or idx == len(ids):
                print(f"[expert_gt {sp}] {idx}/{len(ids)}", flush=True)
    print(f"Cached {total_saved} expert GT masks in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
