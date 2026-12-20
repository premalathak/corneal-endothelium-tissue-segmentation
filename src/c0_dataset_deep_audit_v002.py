"""C0 Deep Dataset Audit (read-only) for SREP-18-33533B images (.tiff) and labels (.txt)."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import uuid
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

RUN_ID = f"c0_deep_{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
BASE_DIR = Path(r"D:\Sankara Eye Hospital\Corneal_Model_Comparison")
DATASET_DIR = Path(
    r"D:\Sankara Eye Hospital\Corneal\SREP-18-33533B-master\SREP-18-33533B-master\images_and_labels\images_and_labels"
)
LOG_PATH = BASE_DIR / "logs" / "c0_run_v001.log"
OUT_JSON = BASE_DIR / "reports" / "c0_dataset_deep_audit_v002.json"


def log_line(msg: str) -> None:
    ts = dt.datetime.now(dt.timezone.utc).isoformat()
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(f"[{ts}] [{RUN_ID}] {msg}\n")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main() -> None:
    log_line("Starting C0 deep dataset audit (.tiff vs .txt)")
    tiffs = sorted(DATASET_DIR.glob("*.tiff"))
    txts = sorted(DATASET_DIR.glob("*.txt"))
    others = [p.name for p in sorted(DATASET_DIR.iterdir()) if p.suffix.lower() not in {".tiff", ".txt"}]

    tiff_stems = {p.stem: p for p in tiffs}
    txt_stems = {p.stem: p for p in txts}
    common_stems = sorted(set(tiff_stems) & set(txt_stems))

    img_formats = Counter()
    img_magic = Counter()
    img_modes = Counter()
    img_sizes_wh = Counter()
    img_corrupt = []
    img_hashes = defaultdict(list)
    pixel_hashes = defaultdict(list)

    for stem in common_stems:
        p = tiff_stems[stem]
        raw_bytes = p.read_bytes()
        img_hashes[sha256_bytes(raw_bytes)].append(p.name)
        img_magic[raw_bytes[:4].hex()] += 1
        try:
            with Image.open(p) as im:
                im.load()
                img_formats[str(im.format)] += 1
                img_modes[str(im.mode)] += 1
                img_sizes_wh[f"{im.size[0]}x{im.size[1]}"] += 1
                arr = np.array(im)
                pixel_hashes[sha256_bytes(arr.tobytes())].append(p.name)
        except Exception as exc:
            img_corrupt.append({"file": p.name, "error": str(exc)})

    txt_line_counts = Counter()
    txt_corrupt = []
    txt_first_lines_sample = []
    tag_counts = Counter()
    total_points = 0
    zero_cell_files = []
    oob_points = []
    xs_all = []
    ys_all = []
    cols_per_line = Counter()

    for idx, stem in enumerate(common_stems):
        p = txt_stems[stem]
        try:
            text = p.read_text(encoding="utf-8")
        except Exception as exc:
            txt_corrupt.append({"file": p.name, "error": str(exc)})
            continue
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if idx < 3:
            txt_first_lines_sample.append({"file": p.name, "lines": lines[:8]})
        if not lines:
            txt_corrupt.append({"file": p.name, "error": "empty file"})
            continue
        # Check format: first line is 'width height' or header? Let's parse carefully
        first_parts = lines[0].split()
        cols_per_line[f"first_line:{len(first_parts)}"] += 1
        # Parse remaining lines
        if len(lines) == 1:
            zero_cell_files.append({"file": p.name, "line0": lines[0]})
        for ln in lines[1:]:
            parts = ln.split()
            cols_per_line[f"data_line:{len(parts)}"] += 1
            if len(parts) >= 3:
                try:
                    x = float(parts[0])
                    y = float(parts[1])
                    tag = parts[2]
                    tag_counts[tag] += 1
                    xs_all.append(x)
                    ys_all.append(y)
                    total_points += 1
                    # Check bounds against 260x477
                    if x < 0 or x >= 260 or y < 0 or y >= 477:
                        oob_points.append({"file": p.name, "x": x, "y": y, "tag": tag})
                except ValueError:
                    txt_corrupt.append({"file": p.name, "error": f"non-numeric line: {ln}"})
        txt_line_counts[len(lines) - 1] += 1

    # Check if first line in all txt files is identical
    first_lines_unique = Counter()
    for stem in common_stems:
        lines = [ln.strip() for ln in txt_stems[stem].read_text(encoding="utf-8").splitlines() if ln.strip()]
        if lines:
            first_lines_unique[lines[0]] += 1

    dup_img_files = {h: names for h, names in img_hashes.items() if len(names) > 1}
    dup_pixel_files = {h: names for h, names in pixel_hashes.items() if len(names) > 1}

    out = {
        "run_id": RUN_ID,
        "dataset_dir": str(DATASET_DIR),
        "counts": {
            "tiff_files": len(tiffs),
            "txt_files": len(txts),
            "other_files": others,
            "paired_stems": len(common_stems),
            "unpaired_tiffs": sorted(set(tiff_stems) - set(txt_stems)),
            "unpaired_txts": sorted(set(txt_stems) - set(tiff_stems)),
        },
        "images": {
            "pil_formats": dict(img_formats),
            "magic_4bytes_hex": dict(img_magic),
            "modes": dict(img_modes),
            "sizes_wh": dict(img_sizes_wh),
            "corrupt_images": img_corrupt,
            "duplicate_image_file_hashes": dup_img_files,
            "duplicate_pixel_hashes": dup_pixel_files,
        },
        "labels": {
            "corrupt_txt": txt_corrupt,
            "first_lines_unique_counts": dict(first_lines_unique),
            "cols_per_line_counts": dict(cols_per_line),
            "total_points": total_points,
            "tag_counts": dict(tag_counts),
            "zero_cell_file_count": len(zero_cell_files),
            "zero_cell_files_sample": zero_cell_files[:5],
            "oob_points_against_260x477": oob_points,
            "x_min": min(xs_all) if xs_all else None,
            "x_max": max(xs_all) if xs_all else None,
            "y_min": min(ys_all) if ys_all else None,
            "y_max": max(ys_all) if ys_all else None,
            "points_per_image_min": min(txt_line_counts.keys()) if txt_line_counts else None,
            "points_per_image_max": max(txt_line_counts.keys()) if txt_line_counts else None,
            "sample_txt_contents": txt_first_lines_sample,
        },
    }

    with open(OUT_JSON, "x", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    log_line(f"C0 deep dataset audit complete -> {OUT_JSON}")
    print(json.dumps({
        "paired_stems": out["counts"]["paired_stems"],
        "pil_formats": out["images"]["pil_formats"],
        "sizes_wh": out["images"]["sizes_wh"],
        "corrupt_images": len(img_corrupt),
        "dup_img_files": len(dup_img_files),
        "dup_pixel_files": len(dup_pixel_files),
        "total_points": total_points,
        "zero_cell_files": len(zero_cell_files),
        "oob_points": len(oob_points),
        "first_lines_unique": dict(first_lines_unique),
        "tag_counts": dict(tag_counts),
    }, indent=2))


if __name__ == "__main__":
    main()
