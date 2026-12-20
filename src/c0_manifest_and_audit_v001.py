"""C0 Setup and Audit script (read-only on dataset and existing folders).

Generates:
- reports/manifest_before_v001.csv (exclusive create)
- reports/c0_audit_v001.json (exclusive create)
- logs/c0_run_v001.log (append-only)
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import importlib.metadata as importlib_metadata
import json
import os
import platform
import shutil
import sys
import uuid
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import psutil
from PIL import Image, ExifTags

RUN_ID = f"c0_{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"

BASE_DIR = Path(r"D:\Sankara Eye Hospital\Corneal_Model_Comparison")
CORNEAL_DIR = Path(r"D:\Sankara Eye Hospital\Corneal")
POC_DIR = Path(r"D:\Sankara Eye Hospital\Corneal\POC")
DATASET_DIR = Path(
    r"D:\Sankara Eye Hospital\Corneal\SREP-18-33533B-master\SREP-18-33533B-master\images_and_labels\images_and_labels"
)
DATASET_REPO_DIR = Path(
    r"D:\Sankara Eye Hospital\Corneal\SREP-18-33533B-master\SREP-18-33533B-master"
)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".gif", ".webp"}


def log_line(log_path: Path, msg: str) -> None:
    ts = dt.datetime.now(dt.timezone.utc).isoformat()
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"[{ts}] [{RUN_ID}] {msg}\n")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def build_before_manifest(manifest_csv: Path, log_path: Path) -> dict:
    log_line(log_path, f"Building before-manifest for {CORNEAL_DIR}")
    rows = []
    poc_count = 0
    poc_non_img = 0
    total_count = 0
    total_non_img = 0
    total_bytes = 0

    for root, dirs, files in os.walk(CORNEAL_DIR):
        root_path = Path(root)
        # Safety exclusion in case anything were ever nested
        dirs[:] = sorted(d for d in dirs if (root_path / d) != BASE_DIR)
        for fname in sorted(files):
            fpath = root_path / fname
            stat = fpath.stat()
            ext = fpath.suffix.lower()
            is_img = ext in IMAGE_EXTS
            digest = "" if is_img else sha256_file(fpath)
            rel_corneal = str(fpath.relative_to(CORNEAL_DIR))
            in_poc = POC_DIR in fpath.parents
            mtime_iso = dt.datetime.fromtimestamp(
                stat.st_mtime, tz=dt.timezone.utc
            ).isoformat()
            rows.append(
                {
                    "in_poc": str(in_poc),
                    "rel_path_from_corneal": rel_corneal,
                    "full_path": str(fpath),
                    "size_bytes": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns,
                    "mtime_utc": mtime_iso,
                    "is_image": str(is_img),
                    "sha256": digest,
                }
            )
            total_count += 1
            total_bytes += stat.st_size
            if not is_img:
                total_non_img += 1
            if in_poc:
                poc_count += 1
                if not is_img:
                    poc_non_img += 1

    with open(manifest_csv, "x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "in_poc",
                "rel_path_from_corneal",
                "full_path",
                "size_bytes",
                "mtime_ns",
                "mtime_utc",
                "is_image",
                "sha256",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "manifest_path": str(manifest_csv),
        "total_files": total_count,
        "total_non_image_files_hashed": total_non_img,
        "total_bytes": total_bytes,
        "poc_files": poc_count,
        "poc_non_image_files_hashed": poc_non_img,
    }
    log_line(log_path, f"Manifest complete: {json.dumps(summary)}")
    return summary


def inspect_hardware_and_libs(log_path: Path) -> dict:
    log_line(log_path, "Inspecting hardware and Python libraries")
    vm = psutil.virtual_memory()
    disk = shutil.disk_usage("D:\\")

    torch_info = {}
    try:
        import torch

        torch_info = {
            "version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_version": torch.version.cuda,
            "device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
            "devices": [
                torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
            ]
            if torch.cuda.is_available()
            else [],
            "mps_available": bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()),
        }
    except Exception as exc:
        torch_info = {"error": str(exc)}

    key_pkgs = [
        "numpy",
        "scipy",
        "pandas",
        "scikit-image",
        "scikit-learn",
        "opencv-python",
        "pillow",
        "tifffile",
        "matplotlib",
        "seaborn",
        "torch",
        "torchvision",
        "segmentation-models-pytorch",
        "timm",
        "PyYAML",
        "openpyxl",
        "xlsxwriter",
        "networkx",
        "shapely",
        "tqdm",
        "psutil",
        "pytest",
        "albumentations",
        "cellpose",
        "monai",
    ]
    installed = {d.metadata["Name"].lower(): d.version for d in importlib_metadata.distributions()}
    key_status = {pkg: installed.get(pkg.lower(), "NOT_INSTALLED") for pkg in key_pkgs}

    info = {
        "python_version": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count_logical": os.cpu_count(),
        "cpu_count_physical": psutil.cpu_count(logical=False),
        "ram_total_gb": round(vm.total / (1024**3), 3),
        "ram_available_gb": round(vm.available / (1024**3), 3),
        "disk_d_total_gb": round(disk.total / (1024**3), 3),
        "disk_d_used_gb": round(disk.used / (1024**3), 3),
        "disk_d_free_gb": round(disk.free / (1024**3), 3),
        "torch": torch_info,
        "key_packages": key_status,
        "total_installed_packages": len(installed),
    }
    log_line(log_path, "Hardware and library inspection complete")
    return info


def audit_dataset(log_path: Path) -> dict:
    log_line(log_path, f"Auditing dataset at {DATASET_DIR}")
    repo_files = []
    texts = {}
    for p in sorted(DATASET_REPO_DIR.iterdir()):
        repo_files.append({"name": p.name, "is_dir": p.is_dir(), "size": p.stat().st_size if p.is_file() else None})
        if p.is_file() and p.suffix.lower() in {".md", ".txt", ".license", ""}:
            try:
                texts[p.name] = p.read_text(encoding="utf-8", errors="replace")
            except Exception as exc:
                texts[p.name] = f"<read error: {exc}>"

    subdirs = defaultdict(list)
    all_files = []
    ext_counts = Counter()
    hash_map = defaultdict(list)
    corrupt_files = []

    for root, dirs, files in os.walk(DATASET_DIR):
        dirs.sort()
        rel_dir = str(Path(root).relative_to(DATASET_DIR))
        for fname in sorted(files):
            fpath = Path(root) / fname
            ext = fpath.suffix.lower()
            ext_counts[ext] += 1
            fhash = sha256_file(fpath)
            hash_map[fhash].append(str(fpath.relative_to(DATASET_DIR)))
            rec = {
                "rel_dir": rel_dir,
                "name": fname,
                "stem": fpath.stem,
                "ext": ext,
                "size_bytes": fpath.stat().st_size,
                "sha256": fhash,
            }
            try:
                with Image.open(fpath) as im:
                    im.load()
                    arr = np.array(im)
                    info_keys = {str(k): str(v)[:200] for k, v in (im.info or {}).items()}
                    exif_dict = {}
                    try:
                        raw_exif = im.getexif()
                        if raw_exif:
                            for tag_id, val in raw_exif.items():
                                tag = ExifTags.TAGS.get(tag_id, tag_id)
                                exif_dict[str(tag)] = str(val)[:200]
                    except Exception:
                        pass
                    rec.update(
                        {
                            "format": im.format,
                            "mode": im.mode,
                            "size_wh": list(im.size),
                            "shape": list(arr.shape),
                            "dtype": str(arr.dtype),
                            "min_val": int(arr.min()) if np.issubdtype(arr.dtype, np.integer) else float(arr.min()),
                            "max_val": int(arr.max()) if np.issubdtype(arr.dtype, np.integer) else float(arr.max()),
                            "n_unique": int(len(np.unique(arr))) if arr.size <= 4_000_000 else -1,
                            "unique_sample": [int(x) for x in np.unique(arr)[:10]] if np.issubdtype(arr.dtype, np.integer) else [],
                            "pil_info": info_keys,
                            "exif": exif_dict,
                        }
                    )
            except Exception as exc:
                rec["error"] = str(exc)
                corrupt_files.append(str(fpath.relative_to(DATASET_DIR)))
            subdirs[rel_dir].append(rec)
            all_files.append(rec)

    duplicates = {h: paths for h, paths in hash_map.items() if len(paths) > 1}

    # Summarize per subdirectory
    dir_summary = {}
    for d, recs in subdirs.items():
        shapes = Counter(tuple(r.get("shape", [])) for r in recs)
        modes = Counter(r.get("mode", "ERR") for r in recs)
        dtypes = Counter(r.get("dtype", "ERR") for r in recs)
        n_uniques = Counter(r.get("n_unique", -1) for r in recs)
        sample_info = [r.get("pil_info", {}) for r in recs[:3]]
        sample_exif = [r.get("exif", {}) for r in recs[:3]]
        dir_summary[d] = {
            "count": len(recs),
            "extensions": dict(Counter(r["ext"] for r in recs)),
            "shapes": {str(k): v for k, v in shapes.items()},
            "modes": dict(modes),
            "dtypes": dict(dtypes),
            "n_unique_counts": dict(n_uniques),
            "min_size_bytes": min(r["size_bytes"] for r in recs) if recs else 0,
            "max_size_bytes": max(r["size_bytes"] for r in recs) if recs else 0,
            "sample_filenames": [r["name"] for r in recs[:5]],
            "sample_pil_info": sample_info,
            "sample_exif": sample_exif,
            "sample_unique_vals": [r.get("unique_sample", []) for r in recs[:3]],
        }

    # Check pairing across subdirs
    by_dir_stems = {d: {r["stem"]: r for r in recs} for d, recs in subdirs.items()}
    pairing = {}
    dir_names = sorted(by_dir_stems.keys())
    if len(dir_names) >= 2:
        base_d = dir_names[0]
        base_stems = set(by_dir_stems[base_d].keys())
        for other_d in dir_names[1:]:
            other_stems = set(by_dir_stems[other_d].keys())
            pairing[f"{base_d}__vs__{other_d}"] = {
                "common_stems": len(base_stems & other_stems),
                "only_in_first": sorted(base_stems - other_stems)[:20],
                "only_in_second": sorted(other_stems - base_stems)[:20],
                "only_in_first_count": len(base_stems - other_stems),
                "only_in_second_count": len(other_stems - base_stems),
            }

    # Check all filenames for patterns / potential patient IDs or metadata
    all_names = [r["name"] for r in all_files]
    all_pil_info_keys = sorted({k for r in all_files for k in r.get("pil_info", {}).keys()})
    all_exif_keys = sorted({k for r in all_files for k in r.get("exif", {}).keys()})

    audit = {
        "dataset_dir": str(DATASET_DIR),
        "repo_top_level": repo_files,
        "repo_text_files": texts,
        "total_files_in_dataset_dir": len(all_files),
        "extensions": dict(ext_counts),
        "corrupt_files": corrupt_files,
        "duplicate_file_hashes": duplicates,
        "dir_summary": dir_summary,
        "pairing": pairing,
        "all_pil_info_keys": all_pil_info_keys,
        "all_exif_keys": all_exif_keys,
        "all_filenames_sample": all_names[:30],
    }
    log_line(log_path, f"Dataset audit complete: total_files={len(all_files)}, corrupt={len(corrupt_files)}, dup_hashes={len(duplicates)}")
    return audit


def main() -> None:
    log_path = BASE_DIR / "logs" / "c0_run_v001.log"
    manifest_csv = BASE_DIR / "reports" / "manifest_before_v001.csv"
    audit_json = BASE_DIR / "reports" / "c0_audit_v001.json"

    log_line(log_path, "=== START C0 MANIFEST AND AUDIT ===")
    manifest_summary = build_before_manifest(manifest_csv, log_path)
    hw_info = inspect_hardware_and_libs(log_path)
    ds_audit = audit_dataset(log_path)

    result = {
        "run_id": RUN_ID,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "manifest_summary": manifest_summary,
        "hardware_and_libs": hw_info,
        "dataset_audit": ds_audit,
    }
    with open(audit_json, "x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    log_line(log_path, f"Saved {audit_json}")
    print(json.dumps({"run_id": RUN_ID, "manifest_summary": manifest_summary, "corrupt": len(ds_audit["corrupt_files"])}, indent=2))


if __name__ == "__main__":
    main()
