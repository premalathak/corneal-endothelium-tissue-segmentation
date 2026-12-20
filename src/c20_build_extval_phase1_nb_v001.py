"""Build and Execute PHASE 1 (Data Audit) of the External Validation Jupyter Notebook.

Creates:
  D:/Sankara Eye Hospital/Corneal_Model_Comparison/U-Net_Segmentation-Cornea_Cells-main/
      cross_validation_outputs/external_validation_v001.ipynb
Strictly Python 3.9 compatible inside all notebook cells. Executes Phase 1 cells only.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

BASE_DIR = Path(r"D:\Sankara Eye Hospital\Corneal_Model_Comparison")
OUT_DIR = BASE_DIR / "U-Net_Segmentation-Cornea_Cells-main" / "cross_validation_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
NB_PATH = OUT_DIR / "external_validation_v001.ipynb"


def build_phase1_cells() -> list[nbf.NotebookNode]:
    cells = []

    cells.append(
        nbf.v4.new_markdown_cell(
            "# External Cross-Dataset Validation (Frozen Model Zero-Shot Generalisation)\n"
            "**Research Use Only.** Make no clinical claims. Do NOT modify `IMAGES` or `LABELS`.\n\n"
            "This notebook follows a strict phased validation protocol (`PHASE 1` through `PHASE 8`), stopping after each phase for verification and approval (`PROCEED`)."
        )
    )

    # Cell 1: Environment, Versions, Seeds, Relative Paths
    code_env = '''import os
import sys
import random
import platform
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import PIL
from PIL import Image
import scipy
from scipy import ndimage as ndi
import skimage
import tifffile
import torch

# ---------------------------------------------------------------------------
# Reproducibility Seeds
# ---------------------------------------------------------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 4 if DEVICE.type == "cpu" else 16

# ---------------------------------------------------------------------------
# Relative Paths Configuration
# ---------------------------------------------------------------------------
CWD = Path(".").resolve()
if (CWD / "dataset").exists():
    ROOT = CWD
    OUTPUT = (ROOT.parent / "cross_validation_outputs").resolve()
elif (CWD.parent / "U-Net_Segmentation-Cornea_Cells-main").exists():
    OUTPUT = CWD
    ROOT = (CWD.parent / "U-Net_Segmentation-Cornea_Cells-main").resolve()
else:
    ROOT = Path("U-Net_Segmentation-Cornea_Cells-main").resolve()
    OUTPUT = (ROOT.parent / "cross_validation_outputs").resolve()

IMAGES = ROOT / "dataset"
LABELS_VIS_DIR = ROOT / "labelImages"
LABELS_MASK_DIR = ROOT / "labels"
OUTPUT.mkdir(parents=True, exist_ok=True)

# Training dataset audit CSV (read-only reference for domain-gap comparison)
TRAIN_REF_CSV = (ROOT.parent.parent / "outputs" / "tables" / "dataset_reference_all_v001.csv").resolve()

# Placeholders to be confirmed before Phase 2/3
MODEL_PATH = None   # Pending confirmation: e.g. 3-seed M04_ResUNet ensemble checkpoints
ARCH_PATH = None    # Pending confirmation: e.g. src/dl_models_v001.py
PIXEL_SIZE_UM = "unknown"  # Pending confirmation

env_log = {
    "python_runtime": platform.python_version(),
    "platform": platform.platform(),
    "device": str(DEVICE),
    "cpu_threads": torch.get_num_threads(),
    "batch_size": BATCH_SIZE,
    "seed": SEED,
    "numpy": np.__version__,
    "scipy": scipy.__version__,
    "pandas": pd.__version__,
    "cv2": cv2.__version__,
    "PIL": PIL.__version__,
    "tifffile": tifffile.__version__,
    "skimage": skimage.__version__,
    "matplotlib": matplotlib.__version__,
    "torch": torch.__version__,
    "ROOT_exists": ROOT.exists(),
    "IMAGES_exists": IMAGES.exists(),
    "LABELS_VIS_exists": LABELS_VIS_DIR.exists(),
    "LABELS_MASK_exists": LABELS_MASK_DIR.exists(),
    "OUTPUT": str(OUTPUT),
}
for k, v in env_log.items():
    print(f"{k:22s}: {v}")
'''
    cells.append(nbf.v4.new_code_cell(code_env))

    # Phase 1 Header
    cells.append(
        nbf.v4.new_markdown_cell(
            "## PHASE 1 — DATA AUDIT (No Model Loaded)\n"
            "1. File counts, extensions, image dimensions, bit depth, and channels across `IMAGES`, `labelImages`, and `labels`.\n"
            "2. Exact filename pairing table & unmatched flag check.\n"
            "3. Folder role verification (`labelImages` RGB visualization vs. `labels` 3-class segmentation mask) with 3 visual triplets (300 dpi).\n"
            "4. Label polarity, class percentages, border thickness, empty masks, and image-label spatial alignment check.\n"
            "5. Raw `uint16` vs. 8-bit intensity distribution comparison against training split (`SREP-18-33533B`)."
        )
    )

    # Cell 2: Full pairing, metadata, label value & intensity audit
    code_p1_audit = '''def scan_folder(folder: Path) -> Dict[str, Path]:
    files = sorted([p for p in folder.iterdir() if p.is_file()])
    return {p.name: p for p in files}

img_map = scan_folder(IMAGES)
li_map = scan_folder(LABELS_VIS_DIR)
lb_map = scan_folder(LABELS_MASK_DIR)

all_names = sorted(set(img_map.keys()) | set(li_map.keys()) | set(lb_map.keys()))
pairing_rows: List[Dict[str, Any]] = []
intensity_rows: List[Dict[str, Any]] = []

for name in all_names:
    p_img = img_map.get(name)
    p_li = li_map.get(name)
    p_lb = lb_map.get(name)
    matched_all = (p_img is not None) and (p_li is not None) and (p_lb is not None)

    row: Dict[str, Any] = {
        "filename": name,
        "stem": Path(name).stem,
        "has_image": p_img is not None,
        "has_labelImages": p_li is not None,
        "has_labels": p_lb is not None,
        "paired_all_three": matched_all,
    }

    if p_img is not None:
        raw16 = tifffile.imread(str(p_img))
        with Image.open(p_img) as im_p:
            pil8 = np.array(im_p)
            row["img_pil_mode"] = im_p.mode
        row["img_shape"] = str(raw16.shape)
        row["img_raw_dtype"] = str(raw16.dtype)
        row["img_rgb_identical"] = bool(np.array_equal(raw16[:, :, 0], raw16[:, :, 1]) and np.array_equal(raw16[:, :, 1], raw16[:, :, 2]))
        g16 = raw16[:, :, 0].astype(np.float32)
        g8 = pil8[:, :, 0].astype(np.float32)
        q16 = np.percentile(g16, [5, 50, 95])
        q8 = np.percentile(g8, [5, 50, 95])
        intensity_rows.append({
            "filename": name,
            "u16_mean": float(g16.mean()),
            "u16_std": float(g16.std()),
            "u16_min": float(g16.min()),
            "u16_p5": float(q16[0]),
            "u16_p50": float(q16[1]),
            "u16_p95": float(q16[2]),
            "u16_max": float(g16.max()),
            "u8_mean": float(g8.mean()),
            "u8_std": float(g8.std()),
            "u8_min": float(g8.min()),
            "u8_p5": float(q8[0]),
            "u8_p50": float(q8[1]),
            "u8_p95": float(q8[2]),
            "u8_max": float(g8.max()),
        })

    if p_li is not None:
        arr_li = tifffile.imread(str(p_li))
        row["labelImages_shape"] = str(arr_li.shape)
        row["labelImages_dtype"] = str(arr_li.dtype)
        row["labelImages_size_match_500"] = (arr_li.shape[:2] == (500, 500))
        row["labelImages_empty"] = not bool(np.any(arr_li > 0))

    if p_lb is not None:
        arr_lb = tifffile.imread(str(p_lb))
        row["labels_shape"] = str(arr_lb.shape)
        row["labels_dtype"] = str(arr_lb.dtype)
        row["labels_size_match_500"] = (arr_lb.shape[:2] == (500, 500))
        row["labels_unique"] = str([int(x) for x in np.unique(arr_lb)])
        row["pct_cls1_border"] = round(float(np.mean(arr_lb == 1) * 100.0), 3)
        row["pct_cls2_interior"] = round(float(np.mean(arr_lb == 2) * 100.0), 3)
        row["pct_cls3_bg"] = round(float(np.mean(arr_lb == 3) * 100.0), 3)
        row["labels_empty_fg"] = not bool(np.any((arr_lb == 1) | (arr_lb == 2)))

        # Alignment & border thickness verification
        bmask = (arr_lb == 1)
        if np.any(bmask):
            edt = ndi.distance_transform_edt(bmask)
            row["border_thickness_px_med"] = round(float(2.0 * np.median(edt[bmask])), 3)
        else:
            row["border_thickness_px_med"] = 0.0
        if p_img is not None and np.any(arr_lb == 2) and np.any(bmask):
            row["u8_interior_minus_border"] = round(float(g8[arr_lb == 2].mean() - g8[bmask].mean()), 3)
        else:
            row["u8_interior_minus_border"] = np.nan

    pairing_rows.append(row)

df_pair = pd.DataFrame(pairing_rows)
df_int = pd.DataFrame(intensity_rows)
df_pair.to_csv(OUTPUT / "phase1_pairing_table.csv", index=False)
df_int.to_csv(OUTPUT / "phase1_intensity_stats.csv", index=False)

print("Total IMAGES:", len(img_map), "| labelImages:", len(li_map), "| labels:", len(lb_map))
print("Matched all three:", int(df_pair["paired_all_three"].sum()), "/", len(df_pair))
print("labels empty fg count:", int(df_pair["labels_empty_fg"].sum()))
print("labelImages size != (500,500):", df_pair[~df_pair["labelImages_size_match_500"]][["filename", "labelImages_shape"]].to_dict("records"))
print("All labels (500,500)?", bool(df_pair["labels_size_match_500"].all()))
print("All interior brighter than border?", bool((df_pair["u8_interior_minus_border"] > 0).all()),
      f"(mean diff = {df_pair['u8_interior_minus_border'].mean():.2f} +/- {df_pair['u8_interior_minus_border'].std(ddof=1):.2f} u8)")
print("Border width (px) across 160 images:", f"mean={df_pair['border_thickness_px_med'].mean():.3f}, min={df_pair['border_thickness_px_med'].min():.3f}, max={df_pair['border_thickness_px_med'].max():.3f}")
df_pair.head(10)
'''
    cells.append(nbf.v4.new_code_cell(code_p1_audit))

    # Cell 3: Verify exact RGB mapping between labelImages & labels + Domain Gap vs SREP-18-33533B
    code_p1_domain = '''# 1) Cross-check labelImages RGB channels against labels classes {1, 2, 3}
rgb_map_counts: Dict[int, set] = {1: set(), 2: set(), 3: set()}
for name in df_pair[df_pair["labelImages_size_match_500"]]["filename"].iloc[:10]:
    li = np.array(Image.open(LABELS_VIS_DIR / name))
    lb = np.array(Image.open(LABELS_MASK_DIR / name))
    for k in (1, 2, 3):
        vals = np.unique(li[lb == k].reshape(-1, 3), axis=0)
        for v in vals:
            rgb_map_counts[k].add(tuple(int(x) for x in v))
print("Exact labels -> labelImages RGB correspondence (first 10 normal 500x500 files):")
for k in (1, 2, 3):
    print(f"  labels == {k}: labelImages RGB = {sorted(rgb_map_counts[k])}")

# 2) Compare Intensity Domain Gap vs Training SREP-18-33533B
domain_rows = [
    {
        "Cohort": "External Raw (16-bit uint16 ch0, n=160)",
        "Resolution": "500x500",
        "Intensity_Mean_SD": f"{df_int['u16_mean'].mean():.1f} +/- {df_int['u16_mean'].std(ddof=1):.1f}",
        "WithinImage_Std": f"{df_int['u16_std'].mean():.1f} +/- {df_int['u16_std'].std(ddof=1):.1f}",
        "Median_P50": f"{df_int['u16_p50'].mean():.1f}",
        "P5_to_P95": f"{df_int['u16_p5'].mean():.1f} to {df_int['u16_p95'].mean():.1f}",
    },
    {
        "Cohort": "External 8-bit Scaled (PIL/cv2 u8, n=160)",
        "Resolution": "500x500",
        "Intensity_Mean_SD": f"{df_int['u8_mean'].mean():.2f} +/- {df_int['u8_mean'].std(ddof=1):.2f}",
        "WithinImage_Std": f"{df_int['u8_std'].mean():.2f} +/- {df_int['u8_std'].std(ddof=1):.2f}",
        "Median_P50": f"{df_int['u8_p50'].mean():.2f}",
        "P5_to_P95": f"{df_int['u8_p5'].mean():.2f} to {df_int['u8_p95'].mean():.2f}",
    },
]
if TRAIN_REF_CSV.exists():
    df_tr = pd.read_csv(TRAIN_REF_CSV)
    tr = df_tr[df_tr["split"] == "train"]
    domain_rows.append({
        "Cohort": "Training SREP-18-33533B (uint8, n=271)",
        "Resolution": "260x477",
        "Intensity_Mean_SD": f"{tr['intensity_mean'].mean():.2f} +/- {tr['intensity_mean'].std(ddof=1):.2f}",
        "WithinImage_Std": f"{tr['intensity_std'].mean():.2f} +/- {tr['intensity_std'].std(ddof=1):.2f}",
        "Median_P50": "N/A (summary CSV)",
        "P5_to_P95": "N/A (summary CSV)",
    })

df_dom = pd.DataFrame(domain_rows)
df_dom.to_csv(OUTPUT / "phase1_domain_gap_summary.csv", index=False)
df_dom
'''
    cells.append(nbf.v4.new_code_cell(code_p1_domain))

    # Cell 4: Visualise 3 Example Triplets Side by Side (Image | labelImages | labels) at 300 DPI
    code_p1_plot = '''sample_names = [
    df_pair["filename"].iloc[0],
    df_pair["filename"].iloc[len(df_pair) // 2],
    df_pair["filename"].iloc[-1],
]

fig, axes = plt.subplots(3, 3, figsize=(11.5, 11.2), dpi=300)
fig.patch.set_facecolor("#FFFFFF")

# Distinct colormap for labels {1=Border (Red), 2=Interior (Green), 3=Background (Navy)}
cmap_lbl = matplotlib.colors.ListedColormap(["#E53935", "#43A047", "#1A237E"])
norm_lbl = matplotlib.colors.BoundaryNorm([0.5, 1.5, 2.5, 3.5], cmap_lbl.N)

for r_idx, fname in enumerate(sample_names):
    img_u8 = np.array(Image.open(IMAGES / fname))[:, :, 0]
    vis_rgb = np.array(Image.open(LABELS_VIS_DIR / fname))
    # Rescale 128 -> 255 strictly for crisp visual contrast in figure
    vis_show = np.clip(vis_rgb.astype(np.float32) * (255.0 / 128.0), 0, 255).astype(np.uint8)
    lbl_arr = np.array(Image.open(LABELS_MASK_DIR / fname))

    axes[r_idx, 0].imshow(img_u8, cmap="gray", vmin=0, vmax=255)
    axes[r_idx, 0].set_title(f"{fname}\\nRaw Specular Image (8-bit view)", fontsize=8.5, fontweight="bold")
    axes[r_idx, 0].axis("off")

    axes[r_idx, 1].imshow(vis_show)
    axes[r_idx, 1].set_title(f"labelImages ({vis_rgb.shape[0]}x{vis_rgb.shape[1]})\\nRGB Vis: R=BG, G=Body, B=Border", fontsize=8.5, fontweight="bold")
    axes[r_idx, 1].axis("off")

    axes[r_idx, 2].imshow(lbl_arr, cmap=cmap_lbl, norm=norm_lbl, interpolation="nearest")
    axes[r_idx, 2].set_title(f"labels ({lbl_arr.shape[0]}x{lbl_arr.shape[1]})\\n1=Border(R), 2=Body(G), 3=BG(B)", fontsize=8.5, fontweight="bold")
    axes[r_idx, 2].axis("off")

plt.suptitle("PHASE 1 Audit — Example External Dataset Triplets (dataset | labelImages | labels)", fontsize=11.5, fontweight="bold")
plt.tight_layout(pad=1.0)
triplet_png = OUTPUT / "phase1_triplets_300dpi.png"
fig.savefig(triplet_png, dpi=300, bbox_inches="tight")
plt.close(fig)
print("Saved triplet figure:", triplet_png, "| size KB:", round(triplet_png.stat().st_size / 1024.0, 1))
'''
    cells.append(nbf.v4.new_code_cell(code_p1_plot))

    cells.append(
        nbf.v4.new_markdown_cell(
            "---\n"
            "### STOP — END OF PHASE 1\n"
            "Do not proceed until open questions (`MODEL`, `ARCH`, `PIXEL SIZE`, and `uint16` vs. `uint8` normalization choice) are confirmed with `PROCEED`."
        )
    )

    nb = nbf.v4.new_notebook()
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.9.11"},
    }
    nb["cells"] = cells
    return nb


def main() -> None:
    nb = build_phase1_cells()
    with open(NB_PATH, "w", encoding="utf-8") as f:
        nbf.write(nb, f)

    client = NotebookClient(nb, timeout=180, kernel_name="python3", resources={"metadata": {"path": str(OUT_DIR)}})
    client.execute()

    with open(NB_PATH, "w", encoding="utf-8") as f:
        nbf.write(nb, f)

    print("Executed and saved notebook:", NB_PATH, "| bytes:", NB_PATH.stat().st_size)


if __name__ == "__main__":
    main()
