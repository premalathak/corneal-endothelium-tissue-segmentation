"""Generate Complete XAI Results for 3 Randomly Selected Test Images & Doctor Explanation Word Document.

Research use only. Reuses frozen C5 test predictions (.npz + CSVs) without altering any model.
Stages:
  --stage sample_and_xai --models <M...>   (picks deterministic random 3 valid test images seed=2026
                                            excluding C6 samples, renders 300-dpi PNG+PDF+CSVs+deletion)
  --stage combined_and_docx                (renders 3 combined PNG+PDFs and builds compact high-res
                                            doctor_explainability_3random_images_v001.docx)
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import random
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from PIL import Image
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor
import numpy as np
import yaml

SRC_DIR = Path(__file__).resolve().parent
BASE_DIR = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))

from c3_train_and_eval_v004 import next_exclusive_path, write_csv_exclusive
from c5_freeze_and_eval_test_v001 import ALL_MODELS
from c6_explainability_v001 import generate_combined_figure, generate_single_xai
from c8_build_manuscript_docx_v001 import _add_body, _add_heading, _add_styled_table
from data_adapter_v001 import SrepPointAdapter

RUN_ID = f"c9_{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
XAI_R3_ROOT = BASE_DIR / "outputs" / "explainability_random3"
SAMPLE_JSON = XAI_R3_ROOT / "random3_selection_v001.json"


def _fmt(v: Any, digits: int = 2) -> str:
    if v is None or v == "":
        return "N/A"
    return f"{float(v):.{digits}f}"


def ensure_random3_selection() -> list[dict[str, Any]]:
    XAI_R3_ROOT.mkdir(parents=True, exist_ok=True)
    if SAMPLE_JSON.exists():
        return json.loads(SAMPLE_JSON.read_text(encoding="utf-8"))["selected_samples"]

    c6_sel = json.loads((BASE_DIR / "outputs" / "tables" / "c1_sample_selection_v001.json").read_text(encoding="utf-8"))
    c6_ids = {s["image_id"] for s in c6_sel["selected_samples"]}

    with open(BASE_DIR / "outputs" / "tables" / "split_test_v001.csv", "r", encoding="utf-8", newline="") as f:
        candidates = [r for r in csv.DictReader(f) if r["orig_morphometry_status"] == "ok" and r["image_id"] not in c6_ids]
    candidates.sort(key=lambda r: r["image_id"])

    rng = random.Random(2026)
    picked = sorted(rng.sample(candidates, 3), key=lambda r: r["image_id"])
    sel_records = [
        {
            "image_id": r["image_id"],
            "image_filename": r["image_filename"],
            "quality_tier": r["quality_tier"],
            "proxy_quality_score": round(float(r["proxy_quality_score"]), 6),
            "orig_num_valid": int(float(r["orig_num_valid"])),
            "orig_ecd_per_1000px2": round(float(r["orig_ecd_per_1000px2"]), 4),
            "orig_cv_pct": round(float(r["orig_cv_pct"]), 4),
            "orig_hex_pct": round(float(r["orig_hex_pct"]), 4),
        }
        for r in picked
    ]
    with open(SAMPLE_JSON, "x", encoding="utf-8") as f:
        json.dump(
            {
                "run_id": RUN_ID,
                "random_seed": 2026,
                "pool": "split_test_v001 orig_morphometry_status==ok excluding C6 samples (72033, 72204, 72385)",
                "pool_size": len(candidates),
                "selected_samples": sel_records,
            },
            f,
            indent=2,
        )
    print(f"Selected 3 random test images (seed=2026): {[s['image_id'] for s in sel_records]}", flush=True)
    return sel_records


def stage_sample_and_xai(models: list[str]) -> None:
    proto_cfg = yaml.safe_load((BASE_DIR / "configs" / "protocol_v001.yaml").read_text(encoding="utf-8"))
    manifest = json.loads((BASE_DIR / "models" / "frozen_models_manifest_v001.json").read_text(encoding="utf-8"))
    sel = ensure_random3_selection()
    sample_ids = [s["image_id"] for s in sel]

    adapter = SrepPointAdapter(Path(proto_cfg["paths"]["dataset_dir"]), proto_cfg["data"])
    records_by_id = {r["image_id"]: r for r in adapter.discover_records()}
    samples_by_id = {iid: adapter.load_sample(records_by_id[iid]) for iid in sample_ids}
    gt_dir = BASE_DIR / "outputs" / "predictions" / "_expert_gt"
    gt_by_id = {iid: np.load(gt_dir / f"{iid}_v001.npz")["gt_valid"] for iid in sample_ids}
    m_cfg = proto_cfg["morphometry"]

    for mid in models:
        t0 = time.perf_counter()
        mdir = XAI_R3_ROOT / mid
        # Skip if already generated for all 3
        if all((mdir / f"{iid}_xai_v001.png").exists() for iid in sample_ids):
            print(f"[R3 {mid}] Already complete.", flush=True)
            continue
        unc_avail = bool(manifest["models"][mid]["uncertainty_available"])
        with open(BASE_DIR / "outputs" / "tables" / f"c5_{mid}_test_v001.csv", "r", encoding="utf-8", newline="") as f:
            test_rows = {r["image_id"]: r for r in csv.DictReader(f)}

        del_all = []
        for iid in sample_ids:
            pnpz = np.load(BASE_DIR / "outputs" / "predictions" / mid / f"{iid}_v001.npz")
            del_rows, _ = generate_single_xai(mid, samples_by_id[iid], gt_by_id[iid], pnpz, test_rows[iid], unc_avail, m_cfg, mdir)
            del_all.extend(del_rows)
        write_csv_exclusive(next_exclusive_path(mdir / f"{mid}_deletion_v001.csv"), del_all)
        print(f"[R3 {mid}] rendered 3 random samples in {time.perf_counter() - t0:.1f}s", flush=True)


def _resize_png_stream(png_path: Path, max_w_px: int = 1650) -> io.BytesIO:
    """Create lightweight lossless/compact RGB JPEG/PNG stream in memory so .docx stays portable."""
    with Image.open(png_path) as im:
        rgb = im.convert("RGB")
        if rgb.width > max_w_px:
            new_h = int(round(rgb.height * (max_w_px / rgb.width)))
            rgb = rgb.resize((max_w_px, new_h), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=88, optimize=True)
        buf.seek(0)
        return buf


def _add_doc_image(doc: Document, png_path: Path, caption: str, width_in: float = 6.3, max_w_px: int = 1650) -> None:
    stream = _resize_png_stream(png_path, max_w_px=max_w_px)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(stream, width=Inches(width_in))
    pc = doc.add_paragraph()
    pc.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pc.paragraph_format.space_after = Pt(8)
    rc = pc.add_run(caption)
    rc.italic = True
    rc.font.size = Pt(9.0)
    rc.font.color.rgb = RGBColor(70, 70, 70)


def stage_combined_and_docx() -> None:
    proto_cfg = yaml.safe_load((BASE_DIR / "configs" / "protocol_v001.yaml").read_text(encoding="utf-8"))
    sel = ensure_random3_selection()
    sample_ids = [s["image_id"] for s in sel]

    adapter = SrepPointAdapter(Path(proto_cfg["paths"]["dataset_dir"]), proto_cfg["data"])
    records_by_id = {r["image_id"]: r for r in adapter.discover_records()}
    samples_by_id = {iid: adapter.load_sample(records_by_id[iid]) for iid in sample_ids}
    gt_dir = BASE_DIR / "outputs" / "predictions" / "_expert_gt"
    gt_by_id = {iid: np.load(gt_dir / f"{iid}_v001.npz")["gt_valid"] for iid in sample_ids}
    m_cfg = proto_cfg["morphometry"]

    comb_dir = XAI_R3_ROOT / "_combined"
    comb_dir.mkdir(parents=True, exist_ok=True)
    for iid in sample_ids:
        if (comb_dir / f"combined_{iid}_v001.png").exists():
            continue
        preds_by_model = {mid: np.load(BASE_DIR / "outputs" / "predictions" / mid / f"{iid}_v001.npz") for mid in ALL_MODELS}
        tr_by_model = {}
        for mid in ALL_MODELS:
            with open(BASE_DIR / "outputs" / "tables" / f"c5_{mid}_test_v001.csv", "r", encoding="utf-8", newline="") as f:
                for r in csv.DictReader(f):
                    if r["image_id"] == iid:
                        tr_by_model[mid] = r
                        break
        generate_combined_figure(samples_by_id[iid], gt_by_id[iid], preds_by_model, tr_by_model, m_cfg, comb_dir)
        print(f"[R3 combined {iid}] rendered PNG+PDF", flush=True)

    # Assemble Doctor-Facing Word Document
    doc = Document()
    sec = doc.sections[0]
    sec.top_margin = Inches(0.75)
    sec.bottom_margin = Inches(0.75)
    sec.left_margin = Inches(0.75)
    sec.right_margin = Inches(0.75)
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(10.5)

    p0 = doc.add_paragraph()
    p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r0 = p0.add_run("RESEARCH USE ONLY — FOR OPHTHALMOLOGY COLLABORATOR EXPLANATION (NO CLINICAL CLAIMS)")
    r0.bold = True
    r0.font.size = Pt(10)
    r0.font.color.rgb = RGBColor(139, 0, 0)

    pt = doc.add_paragraph()
    pt.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rt = pt.add_run(
        "Explainable-AI Evaluation of 12 Corneal Endothelium Segmentation Models Across Three Randomly Selected Specular Microscopy Images"
    )
    rt.bold = True
    rt.font.size = Pt(15)
    rt.font.color.rgb = RGBColor(15, 61, 94)

    pa = doc.add_paragraph()
    pa.alignment = WD_ALIGN_PARAGRAPH.CENTER
    ra = pa.add_run(
        "BIT & Sankara Eye Hospital, Bangalore — Doctor Explanation Dossier\n"
        f"Random Selection Seed = 2026 (Held-out Test Split, excluding prior C6 samples) -> Selected Images: {', '.join(sample_ids)}"
    )
    ra.italic = True
    ra.font.size = Pt(10)
    ra.font.color.rgb = RGBColor(80, 80, 80)

    # Section 1: In-Depth Guide on How Every Parameter Is Achieved
    _add_heading(doc, "1. How Every Morphometric & Quality Parameter Is Achieved (Step-by-Step Pipeline)", level=1)
    _add_body(
        doc,
        "To guarantee a completely fair clinical and mathematical comparison, every model—classical, deep learning, "
        "and hybrid—plus the expert Voronoi-proxy ground truth goes through the exact same image pre-processing, "
        "cell extraction/validity filtering, and morphometry calculation pipeline. Any difference between models "
        "therefore reflects segmentation quality rather than differing measurement formulas."
    )

    _add_heading(doc, "Step 1: Image Normalization & Noise Suppression", level=2)
    _add_body(
        doc,
        "Every raw 260 x 477 specular microscopy image first undergoes identical illumination levelling and denoising: "
        "(1) flat-field Gaussian division (sigma = 35.0 px) removes uneven background illumination; "
        "(2) Contrast Limited Adaptive Histogram Equalization (CLAHE, clip limit = 2.0, 8 x 8 tiles) sharpens "
        "subtle endothelial cell junctions; and (3) edge-preserving bilateral filtering (diameter = 5 px) suppresses "
        "high-frequency sensor grain without blurring cell walls."
    )

    _add_heading(doc, "Step 2: Segmentation & Cell Boundary Reconstruction", level=2)
    _add_body(
        doc,
        "Depending on model family: Classical baselines (M01, M02) compute multi-scale Frangi ridge filters or "
        "adaptive Gaussian thresholds followed by morphological cleaning. Deep neural networks (M03-M08) and "
        "trainable hybrids (H02, H04) predict per-pixel 3-class probabilities: Class 0 (background/specular glare), "
        "Class 1 (cell interior), and Class 2 (cell border), averaged across 3 independent training seeds (and 4-way "
        "flip Test-Time Augmentation for H04). Hybrid H01 averages M04+M08+M03 probabilities; H03 fuses M04 border "
        "probabilities with Frangi ridge responses (weight 0.35), splits oversized cells (>2.1x median area) with "
        "multiple interior peaks, and merges over-segmented fragments across weak borders (mean fused border < 0.26). "
        "From interior probability cores and distance peaks (minimum separation 9 px), seeded watershed fills individual "
        "cell territories separated by 1-pixel watershed boundary lines inside the unmasked tissue ROI."
    )

    _add_heading(doc, "Step 3: Raster Cell Numbering (1..N) & Strict Validity Filtering", level=2)
    _add_body(
        doc,
        "All detected objects are ordered consistently in raster order—sorted top-to-bottom by rounded centroid Y and "
        "left-to-right by centroid X—and numbered 1..N so doctors can locate any numbered cell across images and tables. "
        "Next, a strict clinical validity rule excludes: (i) any object < 15 px^2 (noise specks), and (ii) any partial "
        "cell touching within 1 pixel of the outer image border or the ungradable artifact/glare mask (shaded grey on overlays). "
        "If fewer than 10 valid cells remain, spread/shape metrics (AVE, SD, CV, HEX) are left blank to prevent noise distortion."
    )

    _add_heading(doc, "Step 4: Exact Mathematical Computation of All Reported Parameters", level=2)
    # Grab worked numbers from first randomly picked image (e.g., M04_ResUNet) for concrete doctor walkthrough!
    iid0 = sample_ids[0]
    with open(BASE_DIR / "outputs" / "tables" / "c5_M04_ResUNet_test_v001.csv", "r", encoding="utf-8", newline="") as f:
        m04_row0 = next(r for r in csv.DictReader(f) if r["image_id"] == iid0)
    n6_m04_0 = int(round(float(m04_row0["pct_nbr_6_model"]) * float(m04_row0["num_model"]) / 100.0))

    p_hdr = ["Parameter", "How It Is Achieved (Formula & Rule)", f"Worked Example (M04_ResUNet on img {iid0})"]
    p_rows = [
        ["NUM (Valid Cells)", "Count of detected objects surviving validity filter (area >= 15 px^2, not touching outer frame or ignore mask).", f"NUM = {_fmt(m04_row0['num_model'], 0)} (Expert = {_fmt(m04_row0['num_orig'], 0)})"],
        ["AREA (Analysed Area)", "Sum of pixel areas A_1 + A_2 + ... + A_NUM over all valid interior cells (px^2; calibrated um^2 unavailable because pixel_scale_um=UNKNOWN).", f"AREA = {_fmt(m04_row0['area_model'], 0)} px^2"],
        ["ECD (Cell Density)", "Calculated directly as (NUM / AREA) x 1,000. Expressed in relative units (cells per 1,000 px^2) because physical microscope scale is unknown.", f"({int(float(m04_row0['num_model']))} / {int(float(m04_row0['area_model']))}) x 1,000 = {_fmt(m04_row0['ecd_model'], 4)}"],
        ["AVE (Mean Cell Area)", "Arithmetic average area per valid cell: AVE = AREA / NUM (px^2).", f"AVE = {_fmt(m04_row0['ave_model'], 2)} px^2"],
        ["SD (Area Std Dev)", "Sample standard deviation with Bessel correction (ddof=1): sqrt( sum((A_i - AVE)^2) / (NUM - 1) ). Quantifies spread in cell sizes.", f"SD = {_fmt(m04_row0['sd_model'], 2)} px^2"],
        ["CV (%) (Polymegathism)", "Coefficient of variation: (SD / AVE) x 100. Sensitive to missed borders (large merged cells) or false splits (tiny cells).", f"({_fmt(m04_row0['sd_model'], 2)} / {_fmt(m04_row0['ave_model'], 2)}) x 100 = {_fmt(m04_row0['cv_model'], 2)}%"],
        ["RAG Neighbour Count", "Each cell mask is dilated by 2 px (bridging 1-2.5 px walls) to find all touching adjacent cells and build the Region Adjacency Graph.", f"Tracked per cell in {iid0}_cells_v001.csv"],
        ["HEX (%) (Pleomorphism)", "Percentage of valid cells with exactly 6 RAG neighbours: (count(d_i == 6) / NUM) x 100. Highlighted in gold on XAI overlays.", f"({n6_m04_0} / {_fmt(m04_row0['num_model'], 0)}) x 100 = {_fmt(m04_row0['hex_model'], 2)}%"],
        ["Neighbour & Area Dist.", "% of valid cells with 4, 5, 6, 7, >=8 neighbours; plus min, p10, p50 (median), p90, max of cell areas A_i.", f"Median p50 = {_fmt(m04_row0['area_p50_model'], 1)} px^2"],
        ["Excluded Cells / Fraction", "Count of border-touching or <15 px^2 objects removed from AVE/CV/HEX, plus their pixel area fraction of foreground.", f"Excl = {m04_row0['excluded_cell_count']} ({_fmt(float(m04_row0['excluded_area_fraction'])*100, 1)}%)"],
        ["Overlap & Matched F1", "Hungarian 1:1 matching against expert Voronoi valid cells requiring cell IoU >= 0.50; computes Matched Precision, Recall, F1 + pixel Dice & 2px Boundary F1.", f"Dice={m04_row0['dice']}, MatchF1={m04_row0['matched_f1']}"],
        ["Uncertainty & Deletion", "Per-pixel std across ensemble/TTA passes -> per-cell confidence = mean interior prob. Deletion test removes bottom 10%/20% cells and checks dCV/dHEX. Saliency NOT used.", f"Mean cell conf = {m04_row0['mean_cell_confidence']}"],
    ]
    _add_styled_table(doc, p_hdr, p_rows, font_size_pt=8.2)

    # Load all C5 test rows by model
    rows_by_model_test: dict[str, dict[str, dict[str, str]]] = {}
    for mid in ALL_MODELS:
        with open(BASE_DIR / "outputs" / "tables" / f"c5_{mid}_test_v001.csv", "r", encoding="utf-8", newline="") as f:
            rows_by_model_test[mid] = {r["image_id"]: r for r in csv.DictReader(f)}

    # Sections 2..4: One comprehensive section per randomly selected test image
    for idx_s, s_info in enumerate(sel, start=1):
        iid = s_info["image_id"]
        doc.add_page_break()
        _add_heading(
            doc,
            f"{idx_s + 1}. Random Image #{idx_s}: {s_info['image_filename']} (ID {iid}, Quality Tier: {s_info['quality_tier']})",
            level=1,
        )
        _add_body(
            doc,
            f"Image {iid} (quality proxy score = {s_info['proxy_quality_score']}, tier = '{s_info['quality_tier']}') "
            f"contains {s_info['orig_num_valid']} expert-valid Voronoi-proxy cells, with reference ECD = {s_info['orig_ecd_per_1000px2']} "
            f"cells/1,000 px^2, CV = {s_info['orig_cv_pct']}%, and HEX = {s_info['orig_hex_pct']}%. "
            "Below is the parameter-by-parameter comparison of Original (Expert) vs. all 12 models, followed by the combined "
            "13-panel visual comparison and every individual model's 6-panel XAI explainability card."
        )

        # Table: Original vs All 12 Models for this image
        ref_r = rows_by_model_test["M04_ResUNet"][iid]
        m_hdr = ["Model ID", "NUM", "AREA(px2)", "ECD(/1k)", "AVE(px2)", "SD(px2)", "CV(%)", "HEX(%)", "Dice", "MatchF1", "Std Pass?"]
        m_rows = [
            [
                "EXPERT (Original)",
                _fmt(ref_r["num_orig"], 0),
                _fmt(ref_r["area_orig"], 0),
                _fmt(ref_r["ecd_orig"], 3),
                _fmt(ref_r["ave_orig"], 1),
                _fmt(ref_r["sd_orig"], 1),
                _fmt(ref_r["cv_orig"], 2),
                _fmt(ref_r["hex_orig"], 2),
                "1.000",
                "1.000",
                "Reference",
            ]
        ]
        for mid in ALL_MODELS:
            mr = rows_by_model_test[mid][iid]
            pass_txt = (
                f"E:{mr['ecd_within_std']} C:{mr['cv_within_std']} H:{mr['hex_within_std']}"
                + (" [ALL3]" if mr["all3_within_std"] == "1" else "")
            )
            m_rows.append(
                [
                    mid,
                    _fmt(mr["num_model"], 0),
                    _fmt(mr["area_model"], 0),
                    _fmt(mr["ecd_model"], 3),
                    _fmt(mr["ave_model"], 1),
                    _fmt(mr["sd_model"], 1),
                    _fmt(mr["cv_model"], 2),
                    _fmt(mr["hex_model"], 2),
                    _fmt(mr["dice"], 3),
                    _fmt(mr["matched_f1"], 3),
                    pass_txt,
                ]
            )
        _add_styled_table(doc, m_hdr, m_rows, font_size_pt=7.4, highlight_row_idx=0)

        # Combined Side-by-Side Figure
        _add_doc_image(
            doc,
            comb_dir / f"combined_{iid}_v001.png",
            f"Combined Side-by-Side Comparison on Random Image {iid}: Expert Reference vs. All 12 Models (same raster 1..N numbering).",
            width_in=6.6,
            max_w_px=1950,
        )

        # All 12 Individual Model 6-Panel XAI Cards
        _add_heading(doc, f"Individual 6-Panel Explainability Cards — Image {iid} (All 12 Models)", level=2)
        for m_idx, mid in enumerate(ALL_MODELS, start=1):
            mr = rows_by_model_test[mid][iid]
            card_png = XAI_R3_ROOT / mid / f"{iid}_xai_v001.png"
            cap = (
                f"Model {m_idx}/12 ({mid}) on Image {iid}: NUM={_fmt(mr['num_model'],0)} (Orig {_fmt(mr['num_orig'],0)}), "
                f"ECD={_fmt(mr['ecd_model'],3)} ({_fmt(mr['ecd_pct_err'],1)}%), CV={_fmt(mr['cv_model'],2)}% ({_fmt(mr['cv_pct_err'],1)}%), "
                f"HEX={_fmt(mr['hex_model'],2)}% ({_fmt(mr['hex_err'],1)} pp), MatchF1={_fmt(mr['matched_f1'],3)}."
            )
            _add_doc_image(doc, card_png, cap, width_in=6.3, max_w_px=1650)

    out_docx = next_exclusive_path(BASE_DIR / "reports" / "doctor_explainability_3random_images_v001.docx")
    doc.save(str(out_docx))
    print(f"Saved Doctor XAI Word Document -> {out_docx}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["sample_and_xai", "combined_and_docx"], required=True)
    parser.add_argument("--models", nargs="+", default=ALL_MODELS)
    args = parser.parse_args()

    if args.stage == "sample_and_xai":
        stage_sample_and_xai(args.models)
    else:
        stage_combined_and_docx()


if __name__ == "__main__":
    main()
