"""Hybrid Segmentation Models H01-H04 Constructed in This Project.

Research use only.
H01_Ensemble_Fusion: Averages 3-class probability maps of top C3 models (M04, M08, M03).
H02_DualHead_ResUNet: Shared ResUNet trunk with 3-class segmentation head + normalized distance-transform head.
H03_Deep_RAG_Refinement: M04 border probability fused with M01 Frangi ridge + RAG weak-border merge & oversized split.
H04_AttnUNet_BoundaryTopo_TTA: AttentionUNet trained with Focal-Tversky + soft-skeleton topology loss + 4-way flip TTA.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import watershed
import torch
import torch.nn as nn
import torch.nn.functional as F

from classical_models_v002 import compute_ridge_response
from dl_models_v001 import MaskedSegmentationLoss, ResConvBlock
from dl_models_v002 import AttentionUNet


class DualHeadResUNet(nn.Module):
    """H02: Shared ResUNet encoder-decoder trunk with dual seg (3-ch) + normalized distance (1-ch) heads."""

    def __init__(self, in_channels: int = 1, num_classes: int = 3, base_channels: int = 16, dropout_p: float = 0.10) -> None:
        super().__init__()
        c1, c2, c3, c4 = base_channels, base_channels * 2, base_channels * 4, base_channels * 8
        self.enc1 = ResConvBlock(in_channels, c1, dropout_p=0.0)
        self.enc2 = ResConvBlock(c1, c2, dropout_p=dropout_p * 0.5)
        self.enc3 = ResConvBlock(c2, c3, dropout_p=dropout_p)
        self.bottleneck = ResConvBlock(c3, c4, dropout_p=dropout_p)

        self.pool = nn.MaxPool2d(2)
        self.dec3 = ResConvBlock(c4 + c3, c3, dropout_p=dropout_p * 0.5)
        self.dec2 = ResConvBlock(c3 + c2, c2, dropout_p=0.0)
        self.dec1 = ResConvBlock(c2 + c1, c1, dropout_p=0.0)

        self.seg_head = nn.Conv2d(c1, num_classes, kernel_size=1)
        self.dist_head = nn.Sequential(
            nn.Conv2d(c1, c1, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.SiLU(inplace=True),
            nn.Conv2d(c1, 1, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))

        d3 = F.interpolate(b, size=e3.shape[2:], mode="bilinear", align_corners=False)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))
        d2 = F.interpolate(d3, size=e2.shape[2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = F.interpolate(d2, size=e1.shape[2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))
        return self.seg_head(d1), self.dist_head(d1).squeeze(1)


def compute_normalized_cell_distance_target(tgt: np.ndarray) -> np.ndarray:
    """Compute per-cell normalized Euclidean distance transform in [0, 1] from discrete 3-class target."""
    int_mask = tgt == 1
    if not np.any(int_mask):
        return np.zeros(tgt.shape, dtype=np.float32)

    dist = ndi.distance_transform_edt(int_mask).astype(np.float32)
    comp, n_comp = ndi.label(int_mask)
    if n_comp <= 0:
        return np.zeros(tgt.shape, dtype=np.float32)

    max_per_comp = ndi.maximum(dist, labels=comp, index=np.arange(1, n_comp + 1))
    scale_arr = np.ones(n_comp + 1, dtype=np.float32)
    scale_arr[1:] = np.maximum(np.asarray(max_per_comp, dtype=np.float32), 1.0)
    norm_dist = np.where(comp > 0, dist / scale_arr[comp], 0.0)
    return np.clip(norm_dist, 0.0, 1.0).astype(np.float32)


class DualHeadLoss(nn.Module):
    """H02 joint loss: MaskedSegmentationLoss on seg_logits + masked SmoothL1 on normalized interior distance."""

    def __init__(
        self,
        num_classes: int = 3,
        ignore_index: int = -100,
        ce_weight: float = 1.0,
        dice_weight: float = 1.0,
        boundary_weight: float = 0.75,
        class_weights: list[float] | None = None,
        dist_loss_weight: float = 1.0,
        dist_smooth_l1_beta: float = 0.10,
    ) -> None:
        super().__init__()
        self.ignore_index = ignore_index
        self.seg_loss = MaskedSegmentationLoss(
            num_classes=num_classes,
            ignore_index=ignore_index,
            ce_weight=ce_weight,
            dice_weight=dice_weight,
            boundary_weight=boundary_weight,
            class_weights=class_weights,
        )
        self.dist_loss_weight = float(dist_loss_weight)
        self.beta = float(dist_smooth_l1_beta)

    def forward(
        self,
        seg_logits: torch.Tensor,
        dist_pred: torch.Tensor,
        targets: torch.Tensor,
        dist_targets: torch.Tensor,
    ) -> torch.Tensor:
        base_loss = self.seg_loss(seg_logits, targets)
        valid = targets != self.ignore_index
        if not torch.any(valid):
            return base_loss
        l1_map = F.smooth_l1_loss(dist_pred, dist_targets, reduction="none", beta=self.beta)
        dist_loss = l1_map[valid].mean()
        return base_loss + self.dist_loss_weight * dist_loss


def dual_head_to_label_map(
    probs: np.ndarray,
    dist_hat: np.ndarray,
    post_cfg: dict[str, Any],
    h02_cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Decode H02 (probs, predicted distance) using interior-head seeded watershed."""
    p_bg, p_int, p_brd = probs[0], probs[1], probs[2]
    bg_thresh = float(post_cfg.get("bg_prob_threshold", 0.50))
    int_thresh = float(post_cfg.get("interior_prob_threshold", 0.35))
    min_dist = int(post_cfg.get("min_peak_distance_px", 9))
    peak_rel = float(post_cfg.get("peak_threshold_rel", 0.20))
    compactness = float(post_cfg.get("compactness", 0.01))
    min_tissue = int(post_cfg.get("min_tissue_pixels", 400))

    w_int = float(h02_cfg.get("seed_int_weight", 0.45))
    w_dst = float(h02_cfg.get("seed_dist_weight", 0.55))
    dist_core_th = float(h02_cfg.get("dist_core_threshold", 0.30))

    tissue_mask = (p_bg < bg_thresh) & ((p_int + p_brd) > (1.0 - bg_thresh))
    ignore_mask = ~tissue_mask
    if int(np.sum(tissue_mask)) < min_tissue:
        return np.zeros_like(p_bg, dtype=np.int32), np.ones_like(tissue_mask, dtype=bool)

    dist_c = np.clip(dist_hat, 0.0, 1.0)
    core_mask = ((p_int >= int_thresh) | (dist_c >= dist_core_th)) & tissue_mask
    seed_surface = (w_int * p_int + w_dst * dist_c) * core_mask.astype(np.float32)

    coords = peak_local_max(
        seed_surface,
        min_distance=min_dist,
        threshold_rel=peak_rel,
        labels=tissue_mask.astype(np.int32),
    )
    if len(coords) == 0:
        return np.zeros_like(p_bg, dtype=np.int32), np.ones_like(tissue_mask, dtype=bool)

    markers = np.zeros_like(p_bg, dtype=np.int32)
    for idx, (r, c) in enumerate(coords, start=1):
        markers[int(r), int(c)] = idx

    combined_int = np.clip(0.5 * p_int + 0.5 * dist_c, 0.0, 1.0)
    surface = np.clip(0.6 * p_brd + 0.4 * (1.0 - combined_int), 0.0, 1.0)
    label_map = watershed(
        surface,
        markers=markers,
        mask=tissue_mask,
        compactness=compactness,
        watershed_line=True,
    ).astype(np.int32)
    return label_map, ignore_mask


def soft_erode(img: torch.Tensor) -> torch.Tensor:
    p1 = -F.max_pool2d(-img, (3, 1), (1, 1), (1, 0))
    p2 = -F.max_pool2d(-img, (1, 3), (1, 1), (0, 1))
    return torch.min(p1, p2)


def soft_dilate(img: torch.Tensor) -> torch.Tensor:
    return F.max_pool2d(img, (3, 3), (1, 1), (1, 1))


def soft_open(img: torch.Tensor) -> torch.Tensor:
    return soft_dilate(soft_erode(img))


def soft_skel(img: torch.Tensor, iters: int = 5) -> torch.Tensor:
    """Differentiable morphological soft-skeletonization (Shit et al., clDice style)."""
    img1 = soft_open(img)
    skel = F.relu(img - img1)
    cur = img
    for _ in range(iters):
        cur = soft_erode(cur)
        img1 = soft_open(cur)
        delta = F.relu(cur - img1)
        skel = skel + F.relu(delta - skel * delta)
    return skel


class BoundaryTopoLoss(nn.Module):
    """H04 loss: Masked CE + Focal-Tversky + Soft-Skeleton Topology Loss on cell borders."""

    def __init__(
        self,
        num_classes: int = 3,
        ignore_index: int = -100,
        class_weights: list[float] | None = None,
        ce_weight: float = 0.75,
        tversky_weight: float = 1.00,
        tversky_alpha: float = 0.35,
        tversky_beta: float = 0.65,
        tversky_gamma: float = 1.33,
        topo_weight: float = 0.60,
        skel_iters: int = 5,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.ce_weight = float(ce_weight)
        self.tversky_weight = float(tversky_weight)
        self.alpha = float(tversky_alpha)
        self.beta = float(tversky_beta)
        self.gamma = float(tversky_gamma)
        self.topo_weight = float(topo_weight)
        self.skel_iters = int(skel_iters)
        if class_weights is not None:
            self.register_buffer("class_weights", torch.tensor(class_weights, dtype=torch.float32))
        else:
            self.class_weights = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        valid = targets != self.ignore_index
        if not torch.any(valid):
            return logits.sum() * 0.0

        ce = F.cross_entropy(logits, targets, weight=self.class_weights, ignore_index=self.ignore_index)
        probs = F.softmax(logits, dim=1)
        safe_targets = torch.where(valid, targets, torch.zeros_like(targets))
        one_hot = F.one_hot(safe_targets, num_classes=self.num_classes).permute(0, 3, 1, 2).float()
        valid_f = valid.unsqueeze(1).float()

        p_m = probs * valid_f
        t_m = one_hot * valid_f
        tp = (p_m * t_m).sum(dim=(0, 2, 3))
        fp = (p_m * (1.0 - t_m) * valid_f).sum(dim=(0, 2, 3))
        fn = ((1.0 - p_m) * t_m).sum(dim=(0, 2, 3))
        tversky = (tp + 1.0) / (tp + self.alpha * fp + self.beta * fn + 1.0)
        focal_tversky = torch.pow(torch.clamp(1.0 - tversky, min=1e-6), self.gamma).mean()

        # Soft-skeleton topology loss on class 2 (cell borders)
        p_brd = p_m[:, 2:3]
        t_brd = t_m[:, 2:3]
        skel_p = soft_skel(p_brd, iters=self.skel_iters) * valid_f
        skel_t = soft_skel(t_brd, iters=self.skel_iters) * valid_f
        tprec = ((skel_p * t_brd).sum() + 1.0) / (skel_p.sum() + 1.0)
        tsens = ((skel_t * p_brd).sum() + 1.0) / (skel_t.sum() + 1.0)
        cl_dice = 2.0 * (tprec * tsens) / (tprec + tsens + 1e-6)
        topo_loss = 1.0 - cl_dice

        return self.ce_weight * ce + self.tversky_weight * focal_tversky + self.topo_weight * topo_loss


def predict_4way_tta(net: nn.Module, x_single: torch.Tensor, h: int, w: int) -> np.ndarray:
    """Run batched 4-way flip TTA (id, hflip, vflip, hvflip) and return (4, 3, H, W) probabilities."""
    x_h = torch.flip(x_single, dims=[3])
    x_v = torch.flip(x_single, dims=[2])
    x_hv = torch.flip(x_single, dims=[2, 3])
    batch = torch.cat([x_single, x_h, x_v, x_hv], dim=0)
    with torch.no_grad():
        logits = net(batch)
        probs = torch.softmax(logits, dim=1)
    p0 = probs[0, :, :h, :w]
    p1 = torch.flip(probs[1], dims=[2])[:, :h, :w]
    p2 = torch.flip(probs[2], dims=[1])[:, :h, :w]
    p3 = torch.flip(probs[3], dims=[1, 2])[:, :h, :w]
    return torch.stack([p0, p1, p2, p3], dim=0).cpu().numpy()


def compute_inv_norm_for_ridge(pre_u8: np.ndarray) -> np.ndarray:
    """Normalize preprocessed image into inverted [0, 1] dark-border representation (matching M01)."""
    p_lo, p_hi = np.percentile(pre_u8, [2.0, 98.0])
    denom = max(float(p_hi - p_lo), 1.0)
    norm = np.clip((pre_u8.astype(np.float32) - float(p_lo)) / denom, 0.0, 1.0)
    return 1.0 - norm


def h03_rag_refine(
    mean_probs: np.ndarray,
    pre_u8: np.ndarray,
    post_cfg: dict[str, Any],
    alpha_ridge: float,
    tau_merge: float,
    split_area_factor: float,
    max_merge_area_factor: float = 1.60,
    ridge_sigmas: list[float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """H03: Deep M04 border probability fused with M01 Frangi ridge + RAG merge + oversized split."""
    if ridge_sigmas is None:
        ridge_sigmas = [1.0, 2.0, 3.0]

    inv_norm = compute_inv_norm_for_ridge(pre_u8)
    ridge_map = compute_ridge_response(inv_norm, "frangi", ridge_sigmas).astype(np.float32)

    p_bg, p_int, p_brd = mean_probs[0], mean_probs[1], mean_probs[2]
    bg_thresh = float(post_cfg.get("bg_prob_threshold", 0.50))
    int_thresh = float(post_cfg.get("interior_prob_threshold", 0.35))
    min_dist = int(post_cfg.get("min_peak_distance_px", 9))
    peak_rel = float(post_cfg.get("peak_threshold_rel", 0.20))
    compactness = float(post_cfg.get("compactness", 0.01))
    min_tissue = int(post_cfg.get("min_tissue_pixels", 400))

    tissue_mask = (p_bg < bg_thresh) & ((p_int + p_brd) > (1.0 - bg_thresh))
    ignore_mask = ~tissue_mask

    fused_border = np.clip((1.0 - float(alpha_ridge)) * p_brd + float(alpha_ridge) * ridge_map, 0.0, 1.0)

    if int(np.sum(tissue_mask)) < min_tissue:
        return np.zeros_like(p_bg, dtype=np.int32), np.ones_like(tissue_mask, dtype=bool), fused_border

    core_mask = (p_int >= int_thresh) & tissue_mask
    dist = ndi.distance_transform_edt(core_mask)
    dist_norm = dist / max(float(np.max(dist)), 1.0)
    seed_surface = (0.65 * p_int + 0.35 * dist_norm) * tissue_mask.astype(np.float32)

    coords = peak_local_max(
        seed_surface,
        min_distance=min_dist,
        threshold_rel=peak_rel,
        labels=tissue_mask.astype(np.int32),
    )
    if len(coords) == 0:
        return np.zeros_like(p_bg, dtype=np.int32), np.ones_like(tissue_mask, dtype=bool), fused_border

    markers = np.zeros_like(p_bg, dtype=np.int32)
    for idx, (r, c) in enumerate(coords, start=1):
        markers[int(r), int(c)] = idx

    ws_surface = np.clip(0.6 * fused_border + 0.4 * (1.0 - p_int), 0.0, 1.0)
    lbl = watershed(
        ws_surface,
        markers=markers,
        mask=tissue_mask,
        compactness=compactness,
        watershed_line=True,
    ).astype(np.int32)

    # Step A: Split under-segmented oversized cells containing >= 2 clear interior peaks
    unique_ids, counts = np.unique(lbl[lbl > 0], return_counts=True)
    if len(unique_ids) >= 5:
        median_area = float(np.median(counts))
        split_thresh = float(split_area_factor) * median_area
        max_id = int(unique_ids.max())
        split_min_dist = max(5, int(round(min_dist * 0.70)))
        slices = ndi.find_objects(lbl)
        for cid, cnt in zip(unique_ids.tolist(), counts.tolist()):
            if float(cnt) < split_thresh or cid - 1 >= len(slices) or slices[cid - 1] is None:
                continue
            sl = slices[cid - 1]
            sub_mask = lbl[sl] == cid
            sub_dist = ndi.distance_transform_edt(sub_mask)
            sub_dmax = max(float(np.max(sub_dist)), 1.0)
            sub_seed = (0.45 * p_int[sl] + 0.55 * (sub_dist / sub_dmax)) * sub_mask.astype(np.float32)
            sub_peaks = peak_local_max(
                sub_seed,
                min_distance=split_min_dist,
                threshold_rel=0.35,
                labels=sub_mask.astype(np.int32),
            )
            if len(sub_peaks) >= 2:
                sub_markers = np.zeros(sub_mask.shape, dtype=np.int32)
                for k, (rr, cc) in enumerate(sub_peaks, start=1):
                    sub_markers[int(rr), int(cc)] = k
                sub_ws = watershed(
                    ws_surface[sl],
                    markers=sub_markers,
                    mask=sub_mask,
                    compactness=compactness,
                    watershed_line=True,
                ).astype(np.int32)
                sub_view = lbl[sl]
                sub_view[sub_mask] = 0
                pos = sub_ws > 0
                # Map first region back to cid and new regions to max_id+1..
                new_vals = np.where(sub_ws == 1, cid, np.where(pos, max_id + (sub_ws - 1), 0))
                sub_view[pos] = new_vals[pos]
                max_id += int(len(sub_peaks) - 1)

    # Step B: RAG merge of over-segmented fragments across weak borders
    if float(tau_merge) > 0.0:
        h, w = lbl.shape
        ws_lines = (lbl == 0) & tissue_mask
        w_coords = np.argwhere(ws_lines)
        pair_scores: dict[tuple[int, int], list[tuple[int, int, float]]] = {}
        for r, c in w_coords.tolist():
            r0, r1 = max(0, r - 1), min(h, r + 2)
            c0, c1 = max(0, c - 1), min(w, c + 2)
            nb = lbl[r0:r1, c0:c1]
            vals = np.unique(nb)
            vals = vals[vals > 0]
            if len(vals) == 2:
                u, v = int(vals[0]), int(vals[1])
                pair = (u, v) if u < v else (v, u)
                pair_scores.setdefault(pair, []).append((r, c, float(fused_border[r, c])))

        if pair_scores:
            u_ids, u_cnts = np.unique(lbl[lbl > 0], return_counts=True)
            if len(u_ids) > 0:
                area_map = {int(i): int(c) for i, c in zip(u_ids.tolist(), u_cnts.tolist())}
                med_area = float(np.median(u_cnts))
                max_merged_area = float(max_merge_area_factor) * med_area
                parent = {int(i): int(i) for i in u_ids.tolist()}

                def find(x: int) -> int:
                    while parent[x] != x:
                        parent[x] = parent[parent[x]]
                        x = parent[x]
                    return x

                edges = []
                for (u, v), pts in pair_scores.items():
                    mean_b = float(np.mean([p[2] for p in pts]))
                    edges.append((mean_b, u, v, pts))
                edges.sort(key=lambda t: t[0])

                for mean_b, u, v, pts in edges:
                    if mean_b >= float(tau_merge):
                        break
                    ru, rv = find(u), find(v)
                    if ru == rv:
                        continue
                    combined = area_map[ru] + area_map[rv]
                    if combined <= max_merged_area:
                        keep, drop = (ru, rv) if area_map[ru] >= area_map[rv] else (rv, ru)
                        parent[drop] = keep
                        area_map[keep] = combined + len(pts)
                        for r, c, _ in pts:
                            lbl[r, c] = keep

                # Apply union-find relabeling over foreground pixels
                all_fg = lbl > 0
                max_lbl = int(lbl.max())
                lut = np.zeros(max_lbl + 1, dtype=np.int32)
                for cid in parent:
                    lut[cid] = find(cid)
                lbl[all_fg] = lut[lbl[all_fg]]

    return lbl, ignore_mask, fused_border


def build_hybrid_dl_model(model_cfg: dict[str, Any]) -> nn.Module:
    arch = str(model_cfg["arch"])
    bc = int(model_cfg.get("base_channels", 16))
    dp = float(model_cfg.get("dropout_p", 0.10))
    nc = int(model_cfg.get("num_classes", 3))
    if arch == "dual_head_res_unet":
        return DualHeadResUNet(in_channels=1, num_classes=nc, base_channels=bc, dropout_p=dp)
    if arch == "attention_unet":
        return AttentionUNet(in_channels=1, num_classes=nc, base_channels=bc, dropout_p=dp)
    raise ValueError(f"Unknown hybrid DL arch: {arch}")
