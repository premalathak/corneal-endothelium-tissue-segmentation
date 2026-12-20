"""Build Publication-Style Word Manuscript (.docx) for Ophthalmology Presentation.

Research use only. Uses exclusively verified metrics and figures from C0-C7.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

SRC_DIR = Path(__file__).resolve().parent
BASE_DIR = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))

from c3_train_and_eval_v004 import next_exclusive_path


def _shade_cell(cell: Any, hex_fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tc_pr.append(shd)


def _set_cell_margins(cell: Any, top: int = 60, bottom: int = 60, left: int = 90, right: int = 90) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tc_mar.append(node)
    tc_pr.append(tc_mar)


def _add_styled_table(
    doc: Document,
    headers: list[str],
    rows: list[list[str]],
    font_size_pt: float = 8.5,
    highlight_row_idx: int | None = None,
) -> None:
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    hdr_cells = table.rows[0].cells
    for j, h in enumerate(headers):
        hdr_cells[j].text = ""
        p = hdr_cells[j].paragraphs[0]
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(1)
        run = p.add_run(h)
        run.bold = True
        run.font.size = Pt(font_size_pt)
        run.font.color.rgb = RGBColor(255, 255, 255)
        _shade_cell(hdr_cells[j], "1F4E78")
        _set_cell_margins(hdr_cells[j])

    for i, rdata in enumerate(rows):
        row_cells = table.rows[i + 1].cells
        fill = "E2EFDA" if (highlight_row_idx is not None and i == highlight_row_idx) else ("F7F9FC" if i % 2 == 1 else "FFFFFF")
        for j, val in enumerate(rdata):
            row_cells[j].text = ""
            p = row_cells[j].paragraphs[0]
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(1)
            run = p.add_run(str(val))
            run.font.size = Pt(font_size_pt)
            if highlight_row_idx is not None and i == highlight_row_idx and j in (0, 1):
                run.bold = True
            _shade_cell(row_cells[j], fill)
            _set_cell_margins(row_cells[j])


def _add_heading(doc: Document, text: str, level: int = 1) -> None:
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.color.rgb = RGBColor(15, 61, 94)


def _add_body(doc: Document, text: str, bold_prefix: str | None = None) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_after = Pt(6)
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.bold = True
        rb.font.size = Pt(11)
    r = p.add_run(text)
    r.font.size = Pt(11)


def _add_figure(doc: Document, img_path: Path, caption: str, width_in: float = 6.3) -> None:
    if not img_path.exists():
        raise FileNotFoundError(f"Missing figure: {img_path}")
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.add_run().add_picture(str(img_path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(10)
    rc = p_cap.add_run(caption)
    rc.italic = True
    rc.font.size = Pt(9.5)
    rc.font.color.rgb = RGBColor(70, 70, 70)


def build_manuscript() -> Path:
    tables_dir = BASE_DIR / "outputs" / "tables"
    with open(tables_dir / "c5_model_selection_test_v001.csv", "r", encoding="utf-8", newline="") as f:
        test_rows = list(csv.DictReader(f))
    with open(tables_dir / "c5_model_selection_val_v001.csv", "r", encoding="utf-8", newline="") as f:
        val_rows = list(csv.DictReader(f))
    with open(tables_dir / "c7_tolerance_confusion_v001.csv", "r", encoding="utf-8", newline="") as f:
        conf_rows = list(csv.DictReader(f))
    mcn = json.loads((tables_dir / "c5_mcnemar_summary_v001.json").read_text(encoding="utf-8"))
    manifest = json.loads((BASE_DIR / "models" / "frozen_models_manifest_v001.json").read_text(encoding="utf-8"))

    doc = Document()
    sec = doc.sections[0]
    sec.top_margin = Inches(0.85)
    sec.bottom_margin = Inches(0.85)
    sec.left_margin = Inches(0.85)
    sec.right_margin = Inches(0.85)

    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(11)

    # Title & Header Banner
    p_top = doc.add_paragraph()
    p_top.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_banner = p_top.add_run("RESEARCH USE ONLY — NO CLINICAL CLAIMS")
    r_banner.bold = True
    r_banner.font.size = Pt(10)
    r_banner.font.color.rgb = RGBColor(139, 0, 0)

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(6)
    p_title.paragraph_format.space_after = Pt(6)
    rt = p_title.add_run(
        "Quantitative Benchmarking and Visual Explainability of Classical, Deep Convolutional, "
        "and Hybrid Segmentation Architectures for Corneal Endothelial Specular Microscopy"
    )
    rt.bold = True
    rt.font.size = Pt(15)
    rt.font.color.rgb = RGBColor(15, 61, 94)

    p_aff = doc.add_paragraph()
    p_aff.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_aff.paragraph_format.space_after = Pt(14)
    ra = p_aff.add_run(
        "Collaborative Research Proof of Concept: Bangalore Institute of Technology (BIT) "
        "& Sankara Eye Hospital, Bangalore\n"
        "Prepared for Ophthalmic Imaging & Eye-Bank Research Review"
    )
    ra.italic = True
    ra.font.size = Pt(10.5)
    ra.font.color.rgb = RGBColor(80, 80, 80)

    # Abstract
    _add_heading(doc, "Abstract", level=1)
    _add_body(
        doc,
        "Automated morphometric analysis of the corneal endothelium from specular microscopy relies critically "
        "on faithful delineation of individual hexagonal cell borders, as clinically informative indices—endothelial "
        "cell density (ECD), coefficient of variation in cell area (CV), and percentage of hexagonal cells (HEX)—"
        "are highly sensitive to merged cells, split fragments, and ungradable specular glare regions [citation needed]. "
        "In this research proof of concept, we present a strictly fair, zero-leakage comparison of 12 segmentation "
        "approaches on the public SREP-18-33533B specular microscopy corpus (385 grayscale images, 260 x 477 pixels): "
        "2 classical image-processing pipelines (M01 Ridge-Watershed, M02 Adaptive-Watershed), 6 convolutional deep "
        "learning architectures trained from scratch under an identical computational budget (M03 U-Net, M04 ResUNet, "
        "M05 Attention U-Net, M06 U-Net++, M07 MobileNetV2 FPN, M08 Light U-Net), and 4 hybrid models constructed in "
        "this project (H01 3-Model Ensemble Fusion, H02 Dual-Head Distance-Segmentation ResUNet, H03 Deep-Plus-Frangi "
        "Region-Adjacency Graph Refinement, and H04 Attention U-Net with Boundary-Topology Loss and 4-Way Test-Time "
        "Augmentation).",
        bold_prefix="Purpose: ",
    )
    _add_body(
        doc,
        "Because physical pixel calibration and patient identifiers are absent in the public corpus, datasets were "
        "partitioned strictly at the image-acquisition level (271 train / 57 validation / 57 test) and evaluated using "
        "one shared morphometry engine (pixel areas in px^2, relative ECD per 1,000 px^2) against expert Voronoi-proxy "
        "references. Models were frozen prior to a single locked evaluation on the held-out test split (45 expert-valid "
        "images; 12 zero-cell/sparse images). Primary selection ranked models by simultaneous compliance within "
        "STANDARD tolerances (ECD +/-10%, CV +/-10%, HEX +/-5 pp), breaking ties by lower mean normalised error.",
        bold_prefix="Methods: ",
    )
    _add_body(
        doc,
        "On the locked test split, M04 ResUNet, H01 Ensemble Fusion, and H02 Dual-Head ResUNet tied at 3/45 images "
        "(6.67%, 95% CI [0.00%, 15.56%]) satisfying all three STANDARD tolerances simultaneously, with M04 ResUNet "
        "ranking first via lower mean normalised error (3.8351 vs. 4.0283 and 4.1159), higher STRICT tolerance pass "
        "count (2/45 vs. 0/45), Matched Cell F1 of 0.7044, and 1.04 s CPU runtime per image. Exact McNemar testing "
        "between the top two models showed no statistically significant difference (p = 1.0). Notably, the hybrid model "
        "H03 Deep-RAG Refinement achieved the lowest overall parameter error across all 12 models (mean normalised error "
        "3.3829; ECD MAE 0.2939), highest ECD tolerance compliance (25/45 = 55.56%), highest overall closest-model win "
        "share (9.00/45), and top object-matching accuracy (Matched F1 = 0.7085). Across every model tested, positive CV "
        "bias (+8.59 to +15.10 pp) caused by perimeter partial cells and faint boundaries—not ECD or HEX—governed joint "
        "pass failures.",
        bold_prefix="Results: ",
    )
    _add_body(
        doc,
        "Pixel overlap scores (Dice 0.78-0.80) mask major differences in clinically relevant morphometry: classical "
        "methods hallucinate cells over bright reflection zones, whereas residual deep and hybrid RAG post-processing "
        "substantially improve cell-by-cell fidelity and uncertainty localization. All outputs are strictly for research "
        "use only; clinical tissue evaluation always integrates donor history, serology, slit-lamp biomicroscopy, and "
        "eye-bank parameters beyond image analysis alone.",
        bold_prefix="Conclusions: ",
    )

    # 1. Introduction
    _add_heading(doc, "1. Introduction", level=1)
    _add_body(
        doc,
        "Quantitative specular microscopy of the corneal endothelium is an indispensable tool in corneal disease research "
        "and eye-bank tissue evaluation [citation needed]. Ophthalmologists routinely examine three summary biomarkers of "
        "the endothelial mosaic: endothelial cell density (ECD), coefficient of variation of cell area (CV, an index of "
        "polymegathism), and percentage of hexagonal cells (HEX, an index of pleomorphism) [citation needed]. While the "
        "arithmetic formulas connecting segmented cell areas and neighbourhood graphs to ECD, CV, and HEX are standardized, "
        "downstream clinical and scientific reliability depends heavily on the upstream image segmentation step. A single "
        "undetected cell wall fuses two hexagonal cells into one elongated polygon—artificially lowering ECD, inflating area "
        "variance (CV), and distorting hexagonality (HEX)—while spurious over-segmentation across motion blur or specular "
        "glare creates tiny artifacts with identical destabilizing consequences."
    )
    _add_body(
        doc,
        "Historically, automated endothelial segmentation evolved from classical filtering—such as Frangi/Sato tubular ridge "
        "enhancement and adaptive thresholding paired with seeded watershed—toward convolutional encoder-decoder networks "
        "(U-Net variants) [citation needed]. More recently, attention gates, nested skip pathways (U-Net++), multi-scale "
        "feature pyramid networks (FPN), ensemble fusion, dual-head distance regression, and topology-aware losses have "
        "been explored to suppress background artifacts and preserve thin cell walls [citation needed]. However, comparing "
        "published studies across disparate datasets, pre-processing pipelines, post-processing heuristics, and metric "
        "definitions frequently conflates architectural merit with implementation differences. Moreover, clinician trust "
        "requires transparent, cell-by-cell explainability showing precisely which cells were counted, excluded, matched, "
        "split, or merged, alongside spatially explicit predictive uncertainty."
    )
    _add_body(
        doc,
        "To address these gaps under a single controlled experimental design, this BIT–Sankara Eye Hospital research proof "
        "of concept benchmarks 12 segmentation models—2 classical baselines, 6 deep networks trained from scratch, and "
        "4 hybrid models constructed in this project—on the public SREP-18-33533B dataset (https://rdcu.be/brYSJ). Every "
        "model is evaluated through one identical morphometry module, unified statistical tolerance criteria, complete Excel "
        "audit tables, and standardized 6-panel visual explainability cards with numbered cells. We emphasize that image-derived "
        "parameters form only part of eye-bank tissue assessment—donor age, cause and time of death, storage duration, "
        "serology, slit-lamp examination, and recipient factors are not included here—and no clinical claims are made."
    )

    # 2. Materials and Methods
    _add_heading(doc, "2. Materials and Methods", level=1)

    _add_heading(doc, "2.1 Dataset, Calibration Status, and Reference Standard", level=2)
    _add_body(
        doc,
        "All experiments utilized the publicly annotated specular microscopy corpus SREP-18-33533B "
        "(https://www.ncbi.nlm.nih.gov/pubmed/30894636), consisting of 385 grayscale TIFF images (JPEG-compressed, uniform "
        "resolution 260 x 477 pixels) paired with 385 coordinate text files containing 42,147 expert manual cell-center "
        "annotations (tags 0 and 1; 4 out-of-bounds points outside image coordinates were discarded). Exactly 61 images contain "
        "zero annotated cells (ungradable/artifact frames). Two critical metadata elements are absent from the public release "
        "and therefore recorded strictly as UNKNOWN: (i) physical microscope pixel calibration (pixel_scale_um), and "
        "(ii) patient or eye identifiers. Consequently, cell areas are reported in square pixels (px^2) and ECD is reported in "
        "relative units of cells per 1,000 px^2 rather than clinical cells/mm^2, avoiding any unverified scale assumptions."
    )
    _add_body(
        doc,
        "To obtain closed cell polygons for supervised training and spatial overlap scoring from expert center clicks, we "
        "constructed a bounded Voronoi tessellation capped radially at 1.25 times each image's median nearest-neighbour "
        "centroid distance. Applying the same morphometry module to these Voronoi-proxy masks establishes the ground-truth "
        "'original' values for every image; hence, this study strictly evaluates segmentation fidelity against the proxy standard."
    )

    _add_heading(doc, "2.2 Fair Splitting, Preprocessing, and Shared Morphometry", level=2)
    _add_body(
        doc,
        "In the absence of patient/eye labels, images were split at the acquisition level (70% train = 271 [215 valid morphometry], "
        "15% validation = 57 [40 valid morphometry], 15% held-out test = 57 [45 valid morphometry]; fixed seed = 42), stratified "
        "across image-quality tertiles (low, medium, high) and zero-cell status. Programmatic checks verified zero overlap across "
        "image IDs, group IDs, file hashes, and pixel hashes. All classical, deep, and hybrid pipelines consumed identical "
        "preprocessed inputs (Gaussian flat-field correction sigma = 35.0, CLAHE clip limit = 2.0 on 8 x 8 tiles, and bilateral "
        "denoising d = 5). All segmentations were decoded into numbered cells via one shared Python morphometry engine: regions "
        "smaller than 15 px^2 or within 1 px of the outer frame or specular ignore mask were excluded from statistics, valid "
        "morphometry required at least 10 valid cells, area standard deviation used Bessel correction (ddof = 1), and cell "
        "adjacency was computed via 2 px binary dilation across borders up to 2.5 px wide."
    )

    _add_heading(doc, "2.3 Models Compared and Common Training Protocol", level=2)
    _add_body(
        doc,
        "Twelve models spanning three methodological families were frozen prior to test evaluation (Table 1). To ensure strict "
        "fairness on local CPU hardware (zero pretrained weight downloads), all 8 trainable architectures (M03-M08, H02, H04) "
        "were trained from scratch across 3 fixed random seeds (42, 101, 202) on identical 160 x 160 patches with identical "
        "geometric/photometric augmentations, AdamW optimization (lr = 0.0015, weight decay = 1e-4, batch size = 8), cosine "
        "annealing, max 20 epochs, and early stopping (patience = 6 on validation macro-Dice). Classical parameters (M01, M02) "
        "and hybrid refinement hyperparameters (H03) were tuned exclusively on the validation split."
    )

    t1_hdr = ["Model ID", "Family", "Parameters", "Design & Uncertainty Estimation"]
    t1_rows = [
        ["M01_Ridge_Watershed", "Classical", "0", "Frangi ridge filter (w=0.3) + seeded watershed; no uncertainty (evidence map only)"],
        ["M02_Adaptive_Watershed", "Classical", "0", "Adaptive Gaussian threshold (blk=31, off=-2) + open/close + watershed; no uncertainty"],
        ["M03_UNet", "Deep", "487,747", "4-level U-Net baseline (bc=16); masked CE+Dice+Boundary loss; 3-seed std uncertainty"],
        ["M04_ResUNet", "Deep", "514,643", "4-level Residual U-Net with skip-projected conv blocks; 3-seed std uncertainty"],
        ["M05_AttentionUNet", "Deep", "496,094", "4-level U-Net with additive skip attention gates; 3-seed std uncertainty"],
        ["M06_UNetPlusPlus", "Deep", "428,515", "Nested U-Net++ dense multi-scale skip architecture (bc=14); 3-seed std"],
        ["M07_FPN", "Deep", "2,813,699", "Feature Pyramid Network with MobileNetV2 encoder (auto-padded 480x288); 3-seed std"],
        ["M08_LightUNet", "Deep", "274,659", "Lightweight U-Net (bc=12) benchmarked for parameter efficiency; 3-seed std"],
        ["H01_Ensemble_Fusion", "Hybrid*", "1,277,049", "Equal-weight probability fusion of M04+M08+M03 (9 checkpoints); inter-model variance"],
        ["H02_DualHead_ResUNet", "Hybrid*", "516,996", "Shared ResUNet outputting 3-class segmentation + normalized intra-cell distance head"],
        ["H03_Deep_RAG_Refinement", "Hybrid*", "514,643", "M04 border prob fused with Frangi (alpha=0.35) + RAG merge (0.26) & split (2.1x)"],
        ["H04_AttnUNet_BoundaryTopo_TTA", "Hybrid*", "496,094", "AttentionUNet with Focal-Tversky + soft-skeleton clDice loss + 4-way TTA (12 passes)"],
    ]
    _add_styled_table(doc, t1_hdr, t1_rows, font_size_pt=8.2)
    p_fn = doc.add_paragraph("* Hybrid model constructed in this project (no claim of literature novelty).")
    p_fn.runs[0].italic = True
    p_fn.runs[0].font.size = Pt(8.5)

    _add_heading(doc, "2.4 Selection Criteria, Statistical Testing, and Explainability", level=2)
    _add_body(
        doc,
        "Pre-registered tolerance sets defined clinical-style agreement benchmarks relative to Voronoi expert values: STANDARD "
        "(ECD within +/-10%, CV within +/-10%, HEX within +/-5.0 percentage points [pp]) and STRICT (ECD +/-5%, CV +/-5%, "
        "HEX +/-2.5 pp). Percentage compliance across the 45 expert-valid test images was accompanied by 2,000-resample "
        "acquisition-level bootstrap 95% confidence intervals (seed = 42), closest-model win counts (sharing fractional ties "
        "on normalised error), and spatial overlap metrics (Dice, IoU, Boundary F1 at 2 px tolerance, and object-level Matched "
        "F1 at cell IoU >= 0.50). By the frozen selection rule, models ranked by (1) highest All-3 STANDARD pass count, "
        "(2) lowest mean normalised error across (ECD, CV, HEX), and (3) lowest CPU runtime per image, with a two-sided exact "
        "McNemar test comparing Rank #1 and #2. Visual explainability cards (300 dpi PNG + vector PDF) were produced for 3 "
        "test images selected by rule (high count 72033, median count 72204, lowest quality score 72385) alongside 10%/20% "
        "low-confidence cell deletion checks and cell matching tables; pixel saliency maps (e.g., Seg-Grad-CAM) were not used."
    )

    # 3. Results
    _add_heading(doc, "3. Results", level=1)

    _add_heading(doc, "3.1 Held-Out Test Performance Across All 12 Models", level=2)
    _add_body(
        doc,
        "Table 2 reports the complete locked test-split comparison across all 12 models (n = 57 total images; n = 45 "
        "expert-valid morphometry). Under the primary criterion, M04_ResUNet, H01_Ensemble_Fusion, and H02_DualHead_ResUNet "
        "each achieved 3/45 (6.67%, 95% CI [0.00%, 15.56%]) images simultaneously within STANDARD tolerances for ECD, CV, "
        "and HEX. Tie-Breaker 1 separated M04_ResUNet as Rank #1 (mean normalised error 3.8351 vs. 4.0283 for H01 and 4.1159 "
        "for H02), while also delivering 2/45 STRICT passes, Dice = 0.7903, and Matched F1 = 0.7044 in 1.0399 s/image. "
        "H03_Deep_RAG_Refinement (Rank #4) yielded the lowest continuous error across the entire benchmark (3.3829), highest "
        "ECD pass count (25/45 = 55.56%), highest overall closest-model win share (9.00), and highest Matched F1 (0.7085). "
        "Comparing Rank #1 (M04_ResUNet) against Rank #2 (H01_Ensemble_Fusion) via paired exact McNemar testing showed identical "
        "joint pass/fail decisions across all 45 images (both pass = 3, discordant = 0 + 0, exact two-sided p = 1.0; Table 3 note)."
    )

    t2_hdr = ["Rank", "Model ID", "All-3 Std (95% CI)", "Strict", "ECD Std", "CV Std", "HEX Std", "Norm Err", "Dice", "Match F1", "Closest", "Time(s)"]
    t2_rows = []
    for r in test_rows:
        t2_rows.append(
            [
                r["rank"],
                r["model_id"],
                f"{r['n_all3_std']}/45 ({r['pct_all3_std']}%) {r['ci_all3_std']}",
                f"{r['n_all3_strict']}/45",
                f"{r['n_ecd_std']} ({r['pct_ecd_std']}%)",
                f"{r['n_cv_std']} ({r['pct_cv_std']}%)",
                f"{r['n_hex_std']} ({r['pct_hex_std']}%)",
                r["mean_norm_err_std"],
                r["mean_dice"],
                r["mean_matched_f1"],
                r["closest_wins_overall"],
                r["mean_runtime_sec"],
            ]
        )
    _add_styled_table(doc, t2_hdr, t2_rows, font_size_pt=7.3, highlight_row_idx=0)

    _add_heading(doc, "3.2 Error Magnitude, Systematic Bias, Validation Comparison & Tolerance Confusion", level=2)
    _add_body(
        doc,
        "Table 3 details mean absolute error (MAE), bias (model minus expert), and validation-split concordance across all 12 models. "
        "Every architecture exhibited pronounced positive CV bias (+8.59 to +15.10 pp) alongside moderate negative HEX bias "
        "(-6.41 to -10.65 pp). Notably, pixel Dice did not predict morphometric fidelity: M07_FPN achieved the highest pixel Dice "
        "(0.7982) yet suffered poor object matching (Matched F1 = 0.5657) and high error (5.1714), while M02_Adaptive_Watershed "
        "attained Dice = 0.7911 despite the worst Matched F1 (0.4462). Across all 540 pooled model-image test evaluations, "
        "7 (1.30%) satisfied STRICT tolerances, 11 (2.04%) passed STANDARD only, and 522 (96.67%) fell outside STANDARD—showing "
        "that tightening from STANDARD to STRICT eliminated 61.1% (11/18) of joint passes."
    )

    val_map = {r["model_id"]: r for r in val_rows}
    t3_hdr = ["Model ID", "ECD MAE / Bias", "CV MAE / Bias", "HEX MAE / Bias", "Val All-3 Std", "Val Norm Err", "Val Match F1"]
    t3_rows = []
    for r in test_rows:
        vr = val_map[r["model_id"]]
        t3_rows.append(
            [
                r["model_id"],
                f"{r['ecd_mae']} / {float(r['ecd_bias']):+.4f}",
                f"{r['cv_mae']} / {float(r['cv_bias']):+.2f}",
                f"{r['hex_mae']} / {float(r['hex_bias']):+.2f}",
                f"{vr['n_all3_std']}/40 ({vr['pct_all3_std']}%)",
                vr["mean_norm_err_std"],
                vr["mean_matched_f1"],
            ]
        )
    _add_styled_table(doc, t3_hdr, t3_rows, font_size_pt=7.8, highlight_row_idx=0)

    _add_heading(doc, "3.3 Visual Explainability, Error Localization, and Deletion Checks", level=2)
    _add_body(
        doc,
        "Side-by-side comparison across all 12 models on median sample 72204 (Figure 1) illustrates why classical baselines "
        "underperform object matching despite reasonable pixel Dice: both M01 (N = 132) and M02 (N = 163 vs. expert 97) "
        "segment spurious cells across the bright left reflection band, whereas M04_ResUNet (N = 117) and hybrid models "
        "H01-H04 confine cell detection cleanly to the intact endothelial mosaic. On M04_ResUNet's 6-panel card for 72204 "
        "(Figure 2), spatial uncertainty concentrates precisely along weak peripheral borders, and deleting the lowest-confidence "
        "10% / 20% valid cells progressively reduces CV (-0.89 / -1.04 pp) while raising HEX (+3.10 / +3.18 pp), confirming "
        "that low-confidence cells correspond to borderline morphological distortions. Conversely, on the lowest-quality test case "
        "72385 (expert N = 13, Figure 3), severe haze induces 31 false extra predictions (ECD +134.4%, CV +168.8%, Matched F1 = 0.32), "
        "correctly flagged by intense predictive uncertainty across the entire ungradable upper field."
    )

    _add_figure(
        doc,
        BASE_DIR / "outputs" / "explainability" / "_combined" / "combined_72204_v001.png",
        "Figure 1. Side-by-side comparison of Expert Voronoi-proxy reference (top-left) and all 12 models on test sample 72204 "
        "(median cell count N=97). Cells are numbered sequentially in raster order; valid cells are coloured by area, 6-neighbour "
        "cells highlighted in gold, and border-excluded cells shaded grey. Classical baselines M01/M02 over-segment specular glare on the left.",
        width_in=6.5,
    )
    _add_figure(
        doc,
        BASE_DIR / "outputs" / "explainability" / "M04_ResUNet" / "72204_xai_v001.png",
        "Figure 2. Six-panel explainability card for Rank #1 M04_ResUNet on sample 72204 showing raster-numbered cells, border "
        "probability, predictive uncertainty concentrating along faint peripheral margins, IoU >= 0.50 spatial error map, and working table.",
        width_in=6.3,
    )
    _add_figure(
        doc,
        BASE_DIR / "outputs" / "explainability" / "M04_ResUNet" / "72385_xai_v001.png",
        "Figure 3. Difficult low-quality failure case (sample 72385, expert N=13): severe specular haze yields 31 extra predictions "
        "and high CV distortion (+29.85 pp), accompanied by elevated predictive uncertainty across the ungradable upper region.",
        width_in=6.3,
    )

    _add_heading(doc, "3.4 Reproducibility, Audit, and Data Integrity", level=2)
    _add_body(
        doc,
        "A complete from-scratch rerun of all 12 frozen models across all 57 test images (684 evaluations) into an isolated "
        "verification directory reproduced bitwise-identical label maps, zero numerical difference (max_abs_diff = 0.0 excluding "
        "wall-clock runtime), and identical rankings. Openpyxl read-back confirmed exact parity across all 15 Excel sheets "
        "(12 x 385 rows, max_abs_diff = 0.000e+00), all 18 active C1-C7 unit tests passed after final file creation, and the "
        "after-manifest confirmed zero modified, added, or deleted files across all 9,233 pre-existing files in the workspace."
    )

    # 4. Discussion
    _add_heading(doc, "4. Discussion for Clinical and Eye-Bank Colleagues", level=1)
    _add_body(
        doc,
        "From an ophthalmologist's perspective, three practical insights emerge from this controlled comparison. First, "
        "pixel-level Dice—frequently emphasized in engineering papers—can mislead clinical expectations: FPN (Dice 0.7982) and "
        "adaptive thresholding (Dice 0.7911) missed single cell junctions or segmented artifact glare, lowering true matched-cell F1 "
        "below 0.57. Second, CV% polymegathism (+8.6 to +15.1 pp positive bias) is consistently the hardest metric to match because "
        "even a few over-split or partially merged perimeter cells sharply widen the area distribution standard deviation; clinically, "
        "automated CV values should therefore be reviewed alongside numbered cell overlays and uncertainty maps before acceptance. "
        "Third, hybrid engineering strategies developed in this project show complementary strengths: M04_ResUNet delivered the best "
        "joint pass rate and top ranking under pre-specified tolerances, while H03_Deep_RAG_Refinement demonstrated how coupling "
        "classical ridge priors and region-adjacency splitting/merging further lowers mean parameter error (3.38 vs. 3.84) and "
        "improves individual ECD accuracy (55.6% within +/-10%)."
    )
    _add_body(
        doc,
        "Several limitations restrict direct clinical translation at this stage. Physical calibration (pixel_scale_um) and "
        "patient/eye identifiers are unknown in SREP-18-33533B, restricting measurements to relative uncalibrated pixel densities and "
        "acquisition-level splits. Ground truth consists of bounded Voronoi proxies around point clicks rather than manual wall tracings, "
        "amplifying perimeter CV discrepancies on sparse frames (<20 cells). Future clinical translation with Sankara Eye Hospital "
        "requires calibrated clinical device exports (micrometres/pixel), multi-patient longitudinal validation, and clinical grading "
        "integration alongside donor and slit-lamp records."
    )

    # 5. Conclusion
    _add_heading(doc, "5. Conclusion", level=1)
    _add_body(
        doc,
        "Under a unified, leak-free experimental protocol comparing 12 classical, deep, and project-constructed hybrid segmentation "
        "models on 385 corneal endothelial specular microscopy images, M04_ResUNet ranked first by the pre-registered joint tolerance "
        "rule (3/45 within STANDARD tolerances, 2/45 within STRICT, mean normalised error 3.8351, Matched F1 0.7044), although "
        "its joint pass rate did not differ significantly from H01_Ensemble_Fusion (p = 1.0) and H03_Deep_RAG_Refinement achieved "
        "the lowest continuous parameter error (3.3829) and highest object matching (Matched F1 = 0.7085). Providing numbered cell "
        "overlays, uncertainty localization, and confidence-based deletion diagnostics equips ophthalmology collaborators with an "
        "auditable research workflow—strictly for research use only—as a foundation for future calibrated clinical validation studies."
    )

    # References
    _add_heading(doc, "References", level=1)
    refs = [
        "1. Public Corneal Endothelial Specular Microscopy Dataset SREP-18-33533B. Available at: https://rdcu.be/brYSJ and https://www.ncbi.nlm.nih.gov/pubmed/30894636 (opened and verified in dataset README.md).",
        "2. Background clinical specular microscopy, polymegathism/pleomorphism thresholds, and architectural citations (Ronneberger et al. U-Net, Attention U-Net, U-Net++, Frangi filtering, clDice) [citation needed — insert verified bibliographic entries prior to journal submission].",
    ]
    for rf in refs:
        p = doc.add_paragraph(rf)
        p.paragraph_format.space_after = Pt(4)
        p.runs[0].font.size = Pt(9.5)

    out_docx = next_exclusive_path(BASE_DIR / "reports" / "manuscript_corneal_endothelium_v001.docx")
    doc.save(str(out_docx))
    print(f"Saved Word manuscript -> {out_docx}", flush=True)
    return out_docx


if __name__ == "__main__":
    build_manuscript()
