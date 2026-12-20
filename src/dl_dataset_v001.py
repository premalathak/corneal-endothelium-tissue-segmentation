"""PyTorch Dataset, Voronoi Supervision Targets, and Augmentations for C3.

Research use only.
Copied and adapted from D:\\Sankara Eye Hospital\\Corneal\\POC\\src\\dl_dataset.py (read-only).
Generates 3-class pixel targets (0=background/ungradable, 1=cell_interior,
2=cell_border, ignore_index=-100) strictly from train/val samples.
"""

from __future__ import annotations

import random
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from data_adapter_v001 import ImageSample
from preprocessing_v001 import PreprocessingPipeline
from reference_standard_v001 import ReferenceMetrics


def build_voronoi_target_mask(
    raw: np.ndarray,
    ref: ReferenceMetrics,
    border_thickness_px: int = 2,
    ignore_index: int = -100,
) -> np.ndarray:
    """Build 3-class supervision mask (0=bg, 1=interior, 2=border, -100=ignore)."""
    h, w = raw.shape
    if ref.cell_count == 0:
        return np.zeros((h, w), dtype=np.int64)

    mask = np.full((h, w), ignore_index, dtype=np.int64)

    # Supervise unambiguous dark borders and bright specular glare as class 0
    dark_mask = raw <= 12
    smoothed = cv2.GaussianBlur(raw.astype(np.float32), (0, 0), sigmaX=4.0, sigmaY=4.0)
    glare_mask = smoothed >= 175.0
    mask[dark_mask | glare_mask] = 0

    if ref.interior_polygons:
        poly_canvas = np.zeros((h, w), dtype=np.int32)
        for idx, poly in enumerate(ref.interior_polygons, start=1):
            pts = np.round(poly).astype(np.int32).reshape((-1, 1, 2))
            cv2.fillPoly(poly_canvas, [pts], color=int(idx))
        mask[poly_canvas > 0] = 1

        border_canvas = np.zeros((h, w), dtype=np.uint8)
        for poly in ref.interior_polygons:
            pts = np.round(poly).astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(border_canvas, [pts], isClosed=True, color=1, thickness=int(border_thickness_px))
        mask[(border_canvas > 0) & (poly_canvas > 0)] = 2

    return mask


def pad_to_multiple(
    image: np.ndarray,
    target: np.ndarray | None,
    pad_h: int,
    pad_w: int,
    ignore_index: int = -100,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Bottom/right pad image (reflect) and target (ignore_index) without interpolation."""
    h, w = image.shape[:2]
    dh = max(0, pad_h - h)
    dw = max(0, pad_w - w)
    img_pad = cv2.copyMakeBorder(image, 0, dh, 0, dw, borderType=cv2.BORDER_REFLECT_101)
    if target is None:
        return img_pad, None
    tgt_pad = cv2.copyMakeBorder(
        target.astype(np.int32),
        0,
        dh,
        0,
        dw,
        borderType=cv2.BORDER_CONSTANT,
        value=int(ignore_index),
    )
    return img_pad, tgt_pad.astype(np.int64)


class CornealPatchDataset(Dataset):
    """Dataset returning preprocessed (1, H, W) float32 tensors and (H, W) targets."""

    def __init__(
        self,
        samples: list[ImageSample],
        refs: list[ReferenceMetrics],
        prep_pipeline: PreprocessingPipeline,
        data_cfg: dict[str, Any],
        aug_cfg: dict[str, Any] | None = None,
        is_train: bool = True,
        seed: int = 42,
    ) -> None:
        assert len(samples) == len(refs)
        self.is_train = is_train
        self.data_cfg = data_cfg
        self.aug_cfg = aug_cfg or {}
        self.ignore_index = int(data_cfg.get("ignore_index", -100))
        self.crop_size = int(data_cfg.get("crop_size", 160))
        self.pad_h = int(data_cfg.get("pad_height", 480))
        self.pad_w = int(data_cfg.get("pad_width", 272))
        self.border_thickness = int(data_cfg.get("border_thickness_px", 2))
        self.sup_crop_prob = float(data_cfg.get("supervised_crop_prob", 0.85))
        self.base_seed = int(seed)
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)

        self.items: list[dict[str, Any]] = []
        for samp, ref in zip(samples, refs):
            pre = prep_pipeline.transform(samp.image)
            pre_u8 = np.clip(pre, 0, 255).astype(np.uint8)
            tgt = build_voronoi_target_mask(
                samp.image,
                ref,
                border_thickness_px=self.border_thickness,
                ignore_index=self.ignore_index,
            )
            img_pad, tgt_pad = pad_to_multiple(pre_u8, tgt, self.pad_h, self.pad_w, self.ignore_index)
            sup_coords = np.argwhere(tgt_pad != self.ignore_index)
            self.items.append(
                {
                    "image_id": samp.image_id,
                    "img_pad": img_pad,
                    "tgt_pad": tgt_pad,
                    "sup_coords": sup_coords,
                    "orig_h": samp.height,
                    "orig_w": samp.width,
                }
            )

    def set_epoch_seed(self, epoch: int) -> None:
        s = self.base_seed * 1000 + int(epoch)
        self.rng.seed(s)
        self.np_rng = np.random.default_rng(s)

    def __len__(self) -> int:
        return len(self.items)

    def _random_crop(self, img: np.ndarray, tgt: np.ndarray, sup_coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h, w = img.shape
        cs = self.crop_size
        if len(sup_coords) > 0 and self.rng.random() < self.sup_crop_prob:
            idx = self.rng.randrange(len(sup_coords))
            cy, cx = int(sup_coords[idx, 0]), int(sup_coords[idx, 1])
            y0 = max(0, min(h - cs, cy - cs // 2 + self.rng.randint(-cs // 4, cs // 4)))
            x0 = max(0, min(w - cs, cx - cs // 2 + self.rng.randint(-cs // 4, cs // 4)))
        else:
            y0 = self.rng.randint(0, max(0, h - cs))
            x0 = self.rng.randint(0, max(0, w - cs))
        return img[y0 : y0 + cs, x0 : x0 + cs].copy(), tgt[y0 : y0 + cs, x0 : x0 + cs].copy()

    def _augment(self, img: np.ndarray, tgt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ac = self.aug_cfg
        if self.rng.random() < float(ac.get("hflip_prob", 0.5)):
            img = np.fliplr(img)
            tgt = np.fliplr(tgt)
        if self.rng.random() < float(ac.get("vflip_prob", 0.5)):
            img = np.flipud(img)
            tgt = np.flipud(tgt)
        if self.rng.random() < float(ac.get("rot90_prob", 0.5)):
            k = self.rng.randint(1, 3)
            img = np.rot90(img, k)
            tgt = np.rot90(tgt, k)

        max_deg = float(ac.get("small_rotate_deg", 15.0))
        if max_deg > 0 and self.rng.random() < 0.5:
            angle = self.rng.uniform(-max_deg, max_deg)
            h, w = img.shape
            mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
            img = cv2.warpAffine(img, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            tgt = cv2.warpAffine(
                tgt.astype(np.int32),
                mat,
                (w, h),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=int(self.ignore_index),
            ).astype(np.int64)

        b_jit = float(ac.get("brightness_jitter", 0.18))
        c_jit = float(ac.get("contrast_jitter", 0.18))
        alpha = self.rng.uniform(1.0 - c_jit, 1.0 + c_jit)
        beta = self.rng.uniform(-b_jit, b_jit) * 255.0
        img_f = np.clip(img.astype(np.float32) * alpha + beta, 0.0, 255.0).astype(np.uint8)

        if self.rng.random() < float(ac.get("blur_prob", 0.25)):
            sigma = self.rng.uniform(0.4, 1.1)
            img_f = cv2.GaussianBlur(img_f, (0, 0), sigmaX=sigma, sigmaY=sigma)

        if self.rng.random() < float(ac.get("jpeg_prob", 0.30)):
            q_lo, q_hi = [int(v) for v in ac.get("jpeg_quality_range", [55, 95])]
            q = self.rng.randint(q_lo, q_hi)
            ok, enc = cv2.imencode(".jpg", img_f, [int(cv2.IMWRITE_JPEG_QUALITY), q])
            if ok:
                dec = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
                if dec is not None:
                    img_f = dec

        out = img_f.astype(np.float32) / 255.0
        if self.rng.random() < float(ac.get("noise_prob", 0.30)):
            n_std = float(ac.get("noise_std", 0.04))
            out = np.clip(out + self.np_rng.normal(0.0, n_std, size=out.shape).astype(np.float32), 0.0, 1.0)
        return out, tgt.copy()

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        item = self.items[idx]
        if self.is_train:
            img, tgt = self._random_crop(item["img_pad"], item["tgt_pad"], item["sup_coords"])
            img_f, tgt_c = self._augment(img, tgt)
        else:
            img_f = item["img_pad"].astype(np.float32) / 255.0
            tgt_c = item["tgt_pad"].copy()

        x = torch.from_numpy(np.ascontiguousarray(img_f)).unsqueeze(0).float()
        y = torch.from_numpy(np.ascontiguousarray(tgt_c)).long()
        return x, y
