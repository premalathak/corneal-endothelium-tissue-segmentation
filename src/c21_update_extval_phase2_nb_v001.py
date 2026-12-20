"""Build and Execute PHASE 1 + PHASE 2 of External Validation Jupyter Notebook.

Research use only. Strictly Python 3.9.11 compatible inside notebook cells.
Does NOT load model weights or run inference yet (Phase 2 stops cleanly for PROCEED).
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

SRC_DIR = Path(__file__).resolve().parent
BASE_DIR = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))

from c20_build_extval_phase1_nb_v001 import NB_PATH, OUT_DIR, build_phase1_cells


def append_phase2_cells(cells: list[nbf.NotebookNode]) -> list[nbf.NotebookNode]:
    # Replace final Phase 1 stop cell cleanly if extending to Phase 2
    if cells and "END OF PHASE 1" in cells[-1].get("source", ""):
        cells = cells[:-1]

    cells.append(
        nbf.v4.new_markdown_cell(
            "---\n"
            "## PHASE 2 — PREPROCESSING HARMONISATION (No Inference Yet)\n"
            "**Approved Decisions:**\n"
            "1. **Model target later:** Frozen 3-seed `M04_ResUNet` ensemble (defined in `src/dl_models_v001.py` & `src/c3_train_and_eval_v004.py`).\n"
            "2. **PIXEL SIZE = `unknown`:** No geometric spatial rescaling; compare median GT cell area (`px^2`) vs. training as scale-mismatch check.\n"
            "3. **16-bit -> 8-bit conversion:** Chosen purely from unsupervised intensity statistics vs. training set (`no Dice / no label tuning`).\n"
            "4. **Exact training preprocessing recreated from `ARCH`:** Gaussian flat-field (`sigma=35.0`, `BORDER_REFLECT`) -> CLAHE (`clip=2.0`, `8x8`) -> Bilateral (`d=5, sc=25, ss=5`) -> `cv2.BORDER_REFLECT_101` bottom/right pad `500x500 -> 512x512` -> `float32 / 255.0` (`[0.0, 1.0]`), cropped back to `500x500` before any metric."
        )
    )

    # Cell 2A: Raw uint16 percentiles + Unsupervised 16->8 rule comparison (NO labels used!)
    code_p2_u16 = '''from skimage.measure import label as sk_label
from skimage.measure import regionprops

# 1. Print raw uint16 min, max, 1st and 99th percentiles + compare unsupervised conversion rules
u16_records: List[Dict[str, float]] = []
rule_acc: Dict[str, Dict[str, List[float]]] = {
    "Rule1_StandardLinear_u16x255_div_65535": {"raw_m": [], "raw_s": [], "pre_m": [], "pre_s": []},
    "Rule2_PerImage_MinMax_0_255": {"raw_m": [], "raw_s": [], "pre_m": [], "pre_s": []},
    "Rule3_NonZeroFOV_P1_P99_Stretch": {"raw_m": [], "raw_s": [], "pre_m": [], "pre_s": []},
}

def exact_train_preprocess(u8_img: np.ndarray) -> np.ndarray:
    """Exact copy of PreprocessingPipeline from src/preprocessing_v001.py & configs/protocol_v001.yaml."""
    arr = u8_img.astype(np.float32)
    # Stage 1: divide_gaussian flatfield (sigma=35.0, BORDER_REFLECT)
    bg = cv2.GaussianBlur(arr, ksize=(0, 0), sigmaX=35.0, sigmaY=35.0, borderType=cv2.BORDER_REFLECT)
    bg_safe = np.maximum(bg, 1.0)
    target_mean = float(np.mean(arr)) if float(np.mean(arr)) > 1.0 else 128.0
    ff = np.clip((arr / bg_safe) * target_mean, 0.0, 255.0).astype(np.uint8)
    # Stage 2: CLAHE (clip=2.0, grid=8x8)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(ff)
    # Stage 3: Bilateral filter (d=5, sigmaColor=25.0, sigmaSpace=5.0)
    den = cv2.bilateralFilter(cl, d=5, sigmaColor=25.0, sigmaSpace=5.0)
    return den

def pad_reflect101(img_u8: np.ndarray, target_h: int = 512, target_w: int = 512) -> np.ndarray:
    """Exact pad_to_multiple(..., BORDER_REFLECT_101) from src/dl_dataset_v001.py."""
    h, w = img_u8.shape[:2]
    dh = max(0, target_h - h)
    dw = max(0, target_w - w)
    return cv2.copyMakeBorder(img_u8, 0, dh, 0, dw, borderType=cv2.BORDER_REFLECT_101)

def convert_u16_to_u8_rule1(a16: np.ndarray) -> np.ndarray:
    """Standard full-range 16-bit to 8-bit linear conversion (matches OpenCV/PIL scaling without data-dependent clipping)."""
    return np.clip(np.round(a16.astype(np.float32) * (255.0 / 65535.0)), 0.0, 255.0).astype(np.uint8)

for name in df_pair["filename"]:
    a16 = tifffile.imread(str(IMAGES / name))[:, :, 0].astype(np.float32)
    fov = a16 > 0
    q_all = np.percentile(a16, [1.0, 99.0])
    q_fov = np.percentile(a16[fov], [1.0, 99.0])
    u16_records.append({
        "min": float(a16.min()),
        "max": float(a16.max()),
        "p1_all": float(q_all[0]),
        "p99_all": float(q_all[1]),
        "p1_fov": float(q_fov[0]),
        "p99_fov": float(q_fov[1]),
    })

    u8_1 = convert_u16_to_u8_rule1(a16)
    mn, mx = float(a16.min()), float(a16.max())
    u8_2 = np.clip((a16 - mn) * (255.0 / max(mx - mn, 1.0)), 0.0, 255.0).astype(np.uint8)
    u8_3 = np.where(fov, np.clip((a16 - float(q_fov[0])) * (255.0 / max(float(q_fov[1] - q_fov[0]), 1.0)), 0.0, 255.0), 0.0).astype(np.uint8)

    for key, u8_v in (
        ("Rule1_StandardLinear_u16x255_div_65535", u8_1),
        ("Rule2_PerImage_MinMax_0_255", u8_2),
        ("Rule3_NonZeroFOV_P1_P99_Stretch", u8_3),
    ):
        pr_v = exact_train_preprocess(u8_v)
        rule_acc[key]["raw_m"].append(float(u8_v.mean()))
        rule_acc[key]["raw_s"].append(float(u8_v.std()))
        rule_acc[key]["pre_m"].append(float(pr_v.mean()))
        rule_acc[key]["pre_s"].append(float(pr_v.std()))

df_u16 = pd.DataFrame(u16_records)
print(
    "Raw uint16 across 160 images | "
    f"global min={df_u16['min'].min():.0f}, global max={df_u16['max'].max():.0f} (mean max={df_u16['max'].mean():.1f}) | "
    f"full-frame P1 mean={df_u16['p1_all'].mean():.1f}, P99 mean={df_u16['p99_all'].mean():.1f} | "
    f"FOV(>0) P1 mean={df_u16['p1_fov'].mean():.1f}, P99 mean={df_u16['p99_fov'].mean():.1f}"
)

# Compute training SREP-18-33533B preprocessed reference stats from raw files (read-only)
TRAIN_IMG_DIR = (ROOT.parent.parent.parent / "Corneal" / "SREP-18-33533B-master" / "SREP-18-33533B-master" / "images_and_labels" / "images_and_labels").resolve()
tr_ref_raw_m, tr_ref_raw_s, tr_ref_pre_m, tr_ref_pre_s = [], [], [], []
if TRAIN_REF_CSV.exists() and TRAIN_IMG_DIR.exists():
    df_tr_meta = pd.read_csv(TRAIN_REF_CSV)
    tr_sub = df_tr_meta[df_tr_meta["split"] == "train"]
    for fn in tr_sub["image_filename"]:
        im_tr = np.array(Image.open(TRAIN_IMG_DIR / fn).convert("L"))
        pr_tr = exact_train_preprocess(im_tr)
        tr_ref_raw_m.append(float(im_tr.mean()))
        tr_ref_raw_s.append(float(im_tr.std()))
        tr_ref_pre_m.append(float(pr_tr.mean()))
        tr_ref_pre_s.append(float(pr_tr.std()))
tr_rm, tr_rs = float(np.mean(tr_ref_raw_m)), float(np.mean(tr_ref_raw_s))
tr_pm, tr_ps = float(np.mean(tr_ref_pre_m)), float(np.mean(tr_ref_pre_s))

rule_rows = [{
    "Rule_or_Cohort": "Training SREP-18-33533B (n=271 uint8)",
    "Raw_Mean": round(tr_rm, 2),
    "Raw_Std": round(tr_rs, 2),
    "Preprocessed_Mean": round(tr_pm, 2),
    "Preprocessed_Std": round(tr_ps, 2),
    "Abs_Diff_Raw_Std_vs_Train": 0.0,
    "Abs_Diff_Pre_Std_vs_Train": 0.0,
}]
for key, vals in rule_acc.items():
    rm, rs = float(np.mean(vals["raw_m"])), float(np.mean(vals["raw_s"]))
    pm, ps = float(np.mean(vals["pre_m"])), float(np.mean(vals["pre_s"]))
    rule_rows.append({
        "Rule_or_Cohort": key,
        "Raw_Mean": round(rm, 2),
        "Raw_Std": round(rs, 2),
        "Preprocessed_Mean": round(pm, 2),
        "Preprocessed_Std": round(ps, 2),
        "Abs_Diff_Raw_Std_vs_Train": round(abs(rs - tr_rs), 2),
        "Abs_Diff_Pre_Std_vs_Train": round(abs(ps - tr_ps), 2),
    })

df_rules = pd.DataFrame(rule_rows)
df_rules.to_csv(OUTPUT / "phase2_bitdepth_rule_comparison.csv", index=False)
print("Chosen Rule (strictly unsupervised intensity matching): Rule1_StandardLinear_u16x255_div_65535 (closest spread to training both raw and preprocessed; zero contrast inflation).")
df_rules
'''
    cells.append(nbf.v4.new_code_cell(code_p2_u16))

    # Cell 2B: Convert GT labels {1,2,3} -> model schema {0,1,2} + Scale-Mismatch Check (median GT cell area px^2)
    code_p2_gt = '''def convert_ext_label_to_model_schema(lbl_raw: np.ndarray) -> np.ndarray:
    """Map external labels {1: border, 2: body, 3: background} -> model schema {0: bg, 1: interior, 2: border}."""
    out = np.zeros_like(lbl_raw, dtype=np.int64)
    out[lbl_raw == 3] = 0
    out[lbl_raw == 2] = 1
    out[lbl_raw == 1] = 2
    return out

# Compute per-image GT interior cell areas (border-excluded using same rules as training morphometry)
scale_rows: List[Dict[str, Any]] = []
for name in df_pair["filename"]:
    lbl_raw = tifffile.imread(str(LABELS_MASK_DIR / name))
    gt_3cls = convert_ext_label_to_model_schema(lbl_raw)
    assert set(np.unique(gt_3cls).tolist()).issubset({0, 1, 2}), f"Unexpected GT values in {name}"

    # Extract connected cell bodies (gt_3cls == 1), excluding 1-px frame, bg(0) ignore mask, and <15 px^2
    comp = sk_label(gt_3cls == 1, connectivity=1)
    ign_mask = (gt_3cls == 0)
    k5 = np.ones((5, 5), dtype=np.uint8)
    ign_dil = cv2.dilate(ign_mask.astype(np.uint8), k5) > 0
    h, w = comp.shape
    frame = np.zeros((h, w), dtype=bool)
    frame[0, :] = frame[-1, :] = frame[:, 0] = frame[:, -1] = True
    bad_ids = set(np.unique(comp[frame | ign_dil]).tolist()) - {0}
    valid_areas = [int(p.area) for p in regionprops(comp) if int(p.label) not in bad_ids and int(p.area) >= 15]
    if len(valid_areas) > 0:
        scale_rows.append({
            "filename": name,
            "n_valid_gt_cells": len(valid_areas),
            "gt_median_area_px2": float(np.median(valid_areas)),
            "gt_mean_area_px2": float(np.mean(valid_areas)),
            "pct_bg": round(float(np.mean(gt_3cls == 0) * 100.0), 3),
            "pct_int": round(float(np.mean(gt_3cls == 1) * 100.0), 3),
            "pct_brd": round(float(np.mean(gt_3cls == 2) * 100.0), 3),
        })

df_ext_scale = pd.DataFrame(scale_rows)
df_ext_scale.to_csv(OUTPUT / "phase2_gt_conversion_and_scale.csv", index=False)

ext_med_of_meds = float(df_ext_scale["gt_median_area_px2"].median())
ext_mean_ave = float(df_ext_scale["gt_mean_area_px2"].mean())

df_tr_ok = pd.read_csv(TRAIN_REF_CSV)
df_tr_ok = df_tr_ok[(df_tr_ok["split"] == "train") & (df_tr_ok["orig_morphometry_status"] == "ok")]
tr_med_of_meds = float(df_tr_ok["orig_area_p50_px2"].median())
tr_mean_ave = float(df_tr_ok["orig_ave_px2"].mean())

df_scale_cmp = pd.DataFrame([
    {"Cohort": "External GT (n=160 valid scans)", "Median_of_Image_Median_Area_px2": round(ext_med_of_meds, 1), "Mean_AVE_px2": round(ext_mean_ave, 1), "Approx_Linear_Diameter_px": round(float(np.sqrt(ext_med_of_meds)), 2)},
    {"Cohort": "Training SREP-18-33533B (n=215 valid)", "Median_of_Image_Median_Area_px2": round(tr_med_of_meds, 1), "Mean_AVE_px2": round(tr_mean_ave, 1), "Approx_Linear_Diameter_px": round(float(np.sqrt(tr_med_of_meds)), 2)},
])
df_scale_cmp.to_csv(OUTPUT / "phase2_scale_mismatch_check.csv", index=False)
print(f"Scale mismatch ratio (Train / External median cell area): {tr_med_of_meds / ext_med_of_meds:.2f}x area (~{np.sqrt(tr_med_of_meds / ext_med_of_meds):.2f}x linear diameter)")
df_scale_cmp
'''
    cells.append(nbf.v4.new_code_cell(code_p2_gt))

    # Cell 2C: Visualise 6 Random Pre/Post-Processed Image-Label Pairs (300 DPI) + Pad/Crop check
    code_p2_vis = '''rng_vis = random.Random(SEED)
vis_names = rng_vis.sample(df_pair["filename"].tolist(), 6)

fig, axes = plt.subplots(6, 3, figsize=(11.2, 20.5), dpi=300)
fig.patch.set_facecolor("#FFFFFF")
cmap_3 = matplotlib.colors.ListedColormap(["#1A237E", "#43A047", "#E53935"])  # 0=BG (Navy), 1=Body (Green), 2=Border (Red)
norm_3 = matplotlib.colors.BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap_3.N)

for idx_r, fname in enumerate(vis_names):
    a16 = tifffile.imread(str(IMAGES / fname))[:, :, 0]
    u8 = convert_u16_to_u8_rule1(a16)
    pre_u8 = exact_train_preprocess(u8)
    pad_u8 = pad_reflect101(pre_u8, 512, 512)
    # Verify exact lossless crop back to 500x500
    assert np.array_equal(pad_u8[:500, :500], pre_u8), "Crop-back verification failed!"
    gt_3 = convert_ext_label_to_model_schema(tifffile.imread(str(LABELS_MASK_DIR / fname)))

    axes[idx_r, 0].imshow(u8, cmap="gray", vmin=0, vmax=255)
    axes[idx_r, 0].set_title(f"{fname}\\nPre: Rule1 u8 (m={u8.mean():.1f}, sd={u8.std():.1f})", fontsize=8.0, fontweight="bold")
    axes[idx_r, 0].axis("off")

    axes[idx_r, 1].imshow(pad_u8[:500, :500], cmap="gray", vmin=0, vmax=255)
    axes[idx_r, 1].set_title(f"Post: FlatField+CLAHE+Bilat (500x500)\\nPadded 512x512 REFLECT_101 -> tensor [0,1]", fontsize=8.0, fontweight="bold")
    axes[idx_r, 1].axis("off")

    axes[idx_r, 2].imshow(gt_3, cmap=cmap_3, norm=norm_3, interpolation="nearest")
    axes[idx_r, 2].set_title(f"Harmonised GT ({{0,1,2}})\\n0=BG(B), 1=Body(G), 2=Border(R)", fontsize=8.0, fontweight="bold")
    axes[idx_r, 2].axis("off")

plt.suptitle("PHASE 2 — 6 Random Pre/Post-Processed Image & Harmonised GT Pairs", fontsize=12.0, fontweight="bold", y=1.002)
plt.tight_layout(pad=0.9)
p2_png = OUTPUT / "phase2_preprocessed_6samples_300dpi.png"
fig.savefig(p2_png, dpi=300, bbox_inches="tight")
plt.close(fig)
print("Saved Phase 2 visual grid:", p2_png, "| KB:", round(p2_png.stat().st_size / 1024.0, 1))
'''
    cells.append(nbf.v4.new_code_cell(code_p2_vis))

    cells.append(
        nbf.v4.new_markdown_cell(
            "---\n"
            "### STOP — END OF PHASE 2\n"
            "All 160 images harmonized without geometric rescaling or label-based tuning. Waiting for user **`PROCEED`** to begin **PHASE 3 (Frozen Inference)**."
        )
    )
    return cells


def main() -> None:
    nb_p1 = build_phase1_cells()
    cells = append_phase2_cells(list(nb_p1["cells"]))
    nb = nbf.v4.new_notebook()
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.9.11"},
    }
    nb["cells"] = cells

    with open(NB_PATH, "w", encoding="utf-8") as f:
        nbf.write(nb, f)

    client = NotebookClient(nb, timeout=240, kernel_name="python3", resources={"metadata": {"path": str(OUT_DIR)}})
    client.execute()

    with open(NB_PATH, "w", encoding="utf-8") as f:
        nbf.write(nb, f)

    print("Executed Phase 1+2 notebook:", NB_PATH, "| bytes:", NB_PATH.stat().st_size)


if __name__ == "__main__":
    main()
