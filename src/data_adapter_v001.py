"""Data Adapter for SREP-18-33533B Corneal Endothelium Dataset.

Research use only.
Adapted from D:\\Sankara Eye Hospital\\Corneal\\POC\\src\\data_adapter.py (read-only).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


@dataclass
class ImageSample:
    """Standardized sample returned by the dataset adapter."""

    image_id: str
    group_id: str
    image_path: Path
    image: np.ndarray  # 2D uint8 greyscale array (H, W)
    width: int
    height: int
    points_xy: np.ndarray  # (N, 2) float64 [x, y]
    point_tags: list[str]
    dropped_oob_count: int = 0
    pixel_scale_um: float | None = None
    roi_mask: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class SrepPointAdapter:
    """Adapter for SREP-18-33533B (JPEG-in-.tiff greyscale + txt point labels)."""

    def __init__(self, dataset_dir: Path, data_cfg: dict[str, Any]) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.cfg = data_cfg

    def discover_records(self) -> list[dict[str, Any]]:
        img_glob = self.cfg.get("image_glob", "*.tiff")
        lbl_ext = self.cfg.get("label_extension", ".txt")
        records: list[dict[str, Any]] = []
        for img_path in sorted(self.dataset_dir.glob(img_glob)):
            if "__MACOSX" in img_path.parts or img_path.name.startswith("._"):
                continue
            lbl_path = img_path.with_suffix(lbl_ext)
            records.append(
                {
                    "image_id": img_path.stem,
                    "group_id": img_path.stem,  # No patient/eye ID in SREP-18-33533B
                    "image_path": img_path,
                    "label_path": lbl_path if lbl_path.exists() else None,
                }
            )
        return records

    def load_sample(self, record: dict[str, Any]) -> ImageSample:
        img_path = Path(record["image_path"])
        with Image.open(img_path) as im:
            im_gray = im.convert("L")
            arr = np.asarray(im_gray, dtype=np.uint8)

        pts: list[list[float]] = []
        tags: list[str] = []
        include_tags = set(str(t) for t in self.cfg.get("include_tags", ["0", "1"]))

        lbl_path = record.get("label_path")
        if lbl_path is not None and Path(lbl_path).exists():
            lines = Path(lbl_path).read_text(encoding="utf-8", errors="replace").splitlines()
            for line in lines[1:]:
                stripped = line.strip()
                if not stripped:
                    continue
                parts = stripped.split()
                if len(parts) < 4:
                    continue
                _, xs, ys, tag = parts[0], parts[1], parts[2], str(parts[3])
                if tag not in include_tags:
                    continue
                pts.append([float(xs), float(ys)])
                tags.append(tag)

        points_xy = np.array(pts, dtype=np.float64) if pts else np.zeros((0, 2), dtype=np.float64)
        h, w = arr.shape[:2]

        dropped_oob = 0
        if self.cfg.get("drop_oob_points", True) and len(points_xy) > 0:
            in_bounds = (
                (points_xy[:, 0] >= 0.0)
                & (points_xy[:, 0] < float(w))
                & (points_xy[:, 1] >= 0.0)
                & (points_xy[:, 1] < float(h))
            )
            dropped_oob = int((~in_bounds).sum())
            points_xy = points_xy[in_bounds]
            tags = [t for t, keep in zip(tags, in_bounds) if keep]

        return ImageSample(
            image_id=str(record["image_id"]),
            group_id=str(record["group_id"]),
            image_path=img_path,
            image=arr,
            width=w,
            height=h,
            points_xy=points_xy,
            point_tags=tags,
            dropped_oob_count=dropped_oob,
            pixel_scale_um=self.cfg.get("pixel_scale_um"),
            roi_mask=np.ones((h, w), dtype=bool),
            metadata={"label_path": str(lbl_path) if lbl_path else None},
        )
