"""Configurable Preprocessing Pipeline.

Research use only.
Copied and adapted from D:\\Sankara Eye Hospital\\Corneal\\POC\\src\\preprocessing.py (read-only).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass
class PreprocessingStages:
    """Container holding intermediate and final preprocessing outputs."""

    raw: np.ndarray
    flatfield: np.ndarray
    contrast: np.ndarray
    denoised: np.ndarray
    final: np.ndarray


class PreprocessingPipeline:
    """Config-driven stateless per-image preprocessing pipeline with train-only scaler guard."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self._corpus_mean: float | None = None
        self._corpus_std: float | None = None
        self._is_fit: bool = False

    def fit(self, train_images: list[np.ndarray], split_name: str = "train") -> "PreprocessingPipeline":
        if split_name != "train":
            raise ValueError(f"Leakage guard: fit() may only run on 'train', got '{split_name}'.")
        scaler_cfg = self.cfg.get("corpus_scaler", {})
        if not scaler_cfg.get("enabled", False):
            self._is_fit = True
            return self
        if not train_images:
            raise ValueError("Cannot fit corpus scaler on empty train_images.")

        pixel_sum = 0.0
        pixel_sq_sum = 0.0
        pixel_count = 0
        for img in train_images:
            arr = self._apply_per_image_stages(img).final.astype(np.float64)
            pixel_sum += float(arr.sum())
            pixel_sq_sum += float(np.square(arr).sum())
            pixel_count += int(arr.size)

        mean = pixel_sum / pixel_count
        var = max(1e-8, (pixel_sq_sum / pixel_count) - (mean ** 2))
        self._corpus_mean = mean
        self._corpus_std = float(np.sqrt(var))
        self._is_fit = True
        return self

    def _flatfield_correct(self, img: np.ndarray) -> np.ndarray:
        ff_cfg = self.cfg.get("flatfield_correction", {})
        if not ff_cfg.get("enabled", False) or ff_cfg.get("method", "none") == "none":
            return img.copy()

        method = ff_cfg["method"]
        sigma = float(ff_cfg.get("sigma", 35.0))
        arr = img.astype(np.float32)
        bg = cv2.GaussianBlur(arr, ksize=(0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT)

        if method == "divide_gaussian":
            bg_safe = np.maximum(bg, 1.0)
            target_mean = float(np.mean(arr)) if np.mean(arr) > 1.0 else 128.0
            corrected = (arr / bg_safe) * target_mean
        elif method == "subtract_gaussian":
            corrected = arr - bg + 128.0
        else:
            raise ValueError(f"Unknown flatfield method: {method}")

        return np.clip(corrected, 0, 255).astype(np.uint8)

    def _contrast_normalize(self, img: np.ndarray) -> np.ndarray:
        c_cfg = self.cfg.get("contrast_normalization", {})
        if not c_cfg.get("enabled", False) or c_cfg.get("method", "none") == "none":
            return img.copy()

        method = c_cfg["method"]
        if method == "clahe":
            clip = float(c_cfg.get("clahe_clip_limit", 2.0))
            grid = tuple(int(v) for v in c_cfg.get("clahe_tile_grid", [8, 8]))
            clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=grid)
            return clahe.apply(img)
        if method == "percentile_stretch":
            p_low = float(c_cfg.get("percentile_low", 1.0))
            p_high = float(c_cfg.get("percentile_high", 99.0))
            lo, hi = np.percentile(img, [p_low, p_high])
            if hi <= lo:
                return img.copy()
            scaled = (img.astype(np.float32) - lo) * (255.0 / (hi - lo))
            return np.clip(scaled, 0, 255).astype(np.uint8)
        raise ValueError(f"Unknown contrast normalization method: {method}")

    def _denoise(self, img: np.ndarray) -> np.ndarray:
        d_cfg = self.cfg.get("denoising", {})
        if not d_cfg.get("enabled", False) or d_cfg.get("method", "none") == "none":
            return img.copy()

        method = d_cfg["method"]
        if method == "bilateral":
            d = int(d_cfg.get("bilateral_d", 5))
            sc = float(d_cfg.get("bilateral_sigma_color", 25.0))
            ss = float(d_cfg.get("bilateral_sigma_space", 5.0))
            return cv2.bilateralFilter(img, d=d, sigmaColor=sc, sigmaSpace=ss)
        if method == "gaussian":
            sigma = float(d_cfg.get("gaussian_sigma", 0.8))
            return cv2.GaussianBlur(img, ksize=(0, 0), sigmaX=sigma, sigmaY=sigma)
        if method == "nlm":
            h = float(d_cfg.get("nlm_h", 7.0))
            return cv2.fastNlMeansDenoising(img, None, h=h, templateWindowSize=7, searchWindowSize=21)
        raise ValueError(f"Unknown denoising method: {method}")

    def _apply_per_image_stages(self, img: np.ndarray) -> PreprocessingStages:
        if img.ndim != 2:
            raise ValueError(f"Expected 2D greyscale image, got shape {img.shape}")
        raw = img.astype(np.uint8, copy=True)
        ff = self._flatfield_correct(raw)
        contrast = self._contrast_normalize(ff)
        denoised = self._denoise(contrast)
        return PreprocessingStages(
            raw=raw,
            flatfield=ff,
            contrast=contrast,
            denoised=denoised,
            final=denoised,
        )

    def transform_with_stages(self, img: np.ndarray) -> PreprocessingStages:
        stages = self._apply_per_image_stages(img)
        scaler_cfg = self.cfg.get("corpus_scaler", {})
        if scaler_cfg.get("enabled", False):
            if not self._is_fit or self._corpus_mean is None or self._corpus_std is None:
                raise RuntimeError("Corpus scaler enabled but pipeline.fit(train_images) was not called.")
            final_norm = (stages.denoised.astype(np.float32) - self._corpus_mean) / self._corpus_std
            return PreprocessingStages(
                raw=stages.raw,
                flatfield=stages.flatfield,
                contrast=stages.contrast,
                denoised=stages.denoised,
                final=final_norm,
            )
        return stages

    def transform(self, img: np.ndarray) -> np.ndarray:
        return self.transform_with_stages(img).final
