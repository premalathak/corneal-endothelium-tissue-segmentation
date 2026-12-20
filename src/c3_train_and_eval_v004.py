"""C3 Resumable Deep Model Training & Chunked Train+Val Export Pipeline (v004).

Research use only.
Never accesses split_test_v001.csv.
Both training and export are resumable in <= 240s chunks.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import gc
import hashlib
import json
import random
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
import yaml

SRC_DIR = Path(__file__).resolve().parent
BASE_DIR = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))

from data_adapter_v001 import SrepPointAdapter
from dl_dataset_v001 import CornealPatchDataset, pad_to_multiple
from dl_models_v001 import MaskedSegmentationLoss, build_dl_model, probs_to_label_map
from eval_metrics_v001 import evaluate_image_prediction, summarize_split_rows
from morphometry_v001 import analyze_label_map
from preprocessing_v001 import PreprocessingPipeline

RUN_ID = f"c3_{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"


def log_line(log_path: Path, msg: str) -> None:
    ts = dt.datetime.now(dt.timezone.utc).isoformat()
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"[{ts}] [{RUN_ID}] {msg}\n")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_split_rows(csv_path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            out[row["image_id"]] = dict(row)
    return out


def write_csv_exclusive(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    fieldnames = list(rows[0].keys())
    with open(path, "x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def next_exclusive_path(path: Path) -> Path:
    if not path.exists():
        return path
    stem = path.stem
    suffix = path.suffix
    # Handle _v001 -> _v002 etc. if present
    if stem.endswith("_v001"):
        base_stem = stem[:-5]
        for v in range(2, 100):
            cand = path.with_name(f"{base_stem}_v{v:03d}{suffix}")
            if not cand.exists():
                return cand
    for v in range(2, 100):
        cand = path.with_name(f"{stem}_r{v:02d}{suffix}")
        if not cand.exists():
            return cand
    raise RuntimeError(f"Too many versions for {path}")


def compute_masked_macro_dice(logits: torch.Tensor, targets: torch.Tensor, num_classes: int = 3, ignore_index: int = -100) -> float:
    valid = targets != ignore_index
    if not torch.any(valid):
        return 0.0
    preds = torch.argmax(logits, dim=1)
    dices = []
    for c in range(num_classes):
        p_c = (preds == c) & valid
        t_c = (targets == c) & valid
        denom = float((p_c.sum() + t_c.sum()).item())
        if denom > 0.0:
            inter = float((p_c & t_c).sum().item())
            dices.append(2.0 * inter / denom)
    return float(np.mean(dices)) if dices else 0.0


class LeanPatchDataset(CornealPatchDataset):
    """Memory-lean dataset storing int16 targets and strided int16 supervised coords (~50 MB total)."""

    def __init__(self, items: list[dict[str, Any]], aug_cfg: dict[str, Any] | None, dl_cfg: dict[str, Any], is_train: bool, seed: int) -> None:
        Dataset.__init__(self)
        self.is_train = is_train
        self.data_cfg = dl_cfg
        self.aug_cfg = aug_cfg or {}
        self.ignore_index = int(dl_cfg.get("ignore_index", -100))
        self.crop_size = int(dl_cfg.get("crop_size", 160))
        self.pad_h = int(dl_cfg.get("pad_height", 480))
        self.pad_w = int(dl_cfg.get("pad_width", 272))
        self.border_thickness = int(dl_cfg.get("border_thickness_px", 2))
        self.sup_crop_prob = float(dl_cfg.get("supervised_crop_prob", 0.85))
        self.base_seed = int(seed)
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)
        self.items = items

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        item = self.items[idx]
        tgt_i64 = item["tgt_pad"].astype(np.int64)
        if self.is_train:
            img, tgt = self._random_crop(item["img_pad"], tgt_i64, item["sup_coords"])
            img_f, tgt_c = self._augment(img, tgt)
        else:
            img_f = item["img_pad"].astype(np.float32) / 255.0
            tgt_c = tgt_i64
        x = torch.from_numpy(np.ascontiguousarray(img_f)).unsqueeze(0).float()
        y = torch.from_numpy(np.ascontiguousarray(tgt_c)).long()
        return x, y


def load_lean_datasets(proto_cfg: dict[str, Any], seed: int) -> tuple[LeanPatchDataset, LeanPatchDataset]:
    cache_dir = BASE_DIR / "outputs" / "predictions" / "_dl_cache"
    lean_file = cache_dir / "dl_train_val_lean_v001.pt"
    dl_cfg = proto_cfg["deep_training_protocol"]
    lean_data = torch.load(lean_file, map_location="cpu", weights_only=False)
    train_ds = LeanPatchDataset(lean_data["train_items"], dl_cfg["augmentations"], dl_cfg, is_train=True, seed=seed)
    val_ds = LeanPatchDataset(lean_data["val_items"], None, dl_cfg, is_train=False, seed=seed)
    return train_ds, val_ds


def stage_train(
    proto_cfg: dict[str, Any],
    c3_cfg: dict[str, Any],
    model_id: str,
    seed: int,
    max_seconds: float,
    max_epochs_chunk: int,
    log_path: Path,
) -> None:
    torch.set_num_threads(4)
    models_dir = BASE_DIR / "models"
    last_ckpt = models_dir / f"{model_id}_seed{seed}_last.pt"
    best_ckpt = models_dir / f"{model_id}_seed{seed}_best.pt"

    if last_ckpt.exists():
        state = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        if state.get("finished", False):
            print(f"[{model_id} seed={seed}] Already finished at epoch {state['epoch']} (best_val_dice={state['best_val_dice']:.4f}).", flush=True)
            return

    dl_cfg = proto_cfg["deep_training_protocol"]
    max_epochs = int(dl_cfg["max_epochs"])
    patience = int(dl_cfg["early_stopping_patience"])
    batch_size = int(dl_cfg["batch_size"])
    lr = float(dl_cfg["learning_rate"])
    wd = float(dl_cfg["weight_decay"])
    lw = dl_cfg["loss_weights"]

    set_all_seeds(seed)
    train_ds, val_ds = load_lean_datasets(proto_cfg, seed=seed)
    m_cfg = c3_cfg["models"][model_id]
    model = build_dl_model(m_cfg)
    param_count = sum(p.numel() for p in model.parameters())

    criterion = MaskedSegmentationLoss(
        num_classes=int(dl_cfg["num_classes"]),
        ignore_index=int(dl_cfg["ignore_index"]),
        ce_weight=float(lw["ce"]),
        dice_weight=float(lw["dice"]),
        boundary_weight=float(lw["boundary"]),
        class_weights=list(dl_cfg["class_weights"]),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-5)

    start_epoch = 1
    best_val_dice = -1.0
    best_epoch = 0
    epochs_no_improve = 0
    total_train_sec = 0.0
    history: list[dict[str, Any]] = []

    if last_ckpt.exists():
        ckpt = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_dice = float(ckpt["best_val_dice"])
        best_epoch = int(ckpt["best_epoch"])
        epochs_no_improve = int(ckpt["epochs_no_improve"])
        total_train_sec = float(ckpt.get("total_train_sec", 0.0))
        history = list(ckpt.get("history", []))
        print(f"[{model_id} seed={seed}] Resuming from epoch {start_epoch}/{max_epochs} (best_val_dice={best_val_dice:.4f})", flush=True)
    else:
        print(f"[{model_id} seed={seed}] Starting fresh | params={param_count}", flush=True)

    log_line(log_path, f"Train chunk start: {model_id} seed={seed} start_epoch={start_epoch} params={param_count}")

    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False, num_workers=0)
    chunk_t0 = time.perf_counter()
    epochs_done_this_chunk = 0

    for ep in range(start_epoch, max_epochs + 1):
        ep_t0 = time.perf_counter()
        train_ds.set_epoch_seed(ep)
        g = torch.Generator().manual_seed(seed * 1000 + ep)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, generator=g)

        model.train()
        tr_losses = []
        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            tr_losses.append(float(loss.item()))
        scheduler.step()

        model.eval()
        val_losses, val_dices = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                logits = model(xb)
                val_losses.append(float(criterion(logits, yb).item()))
                val_dices.append(compute_masked_macro_dice(logits, yb, num_classes=int(dl_cfg["num_classes"]), ignore_index=int(dl_cfg["ignore_index"])))

        tr_loss = float(np.mean(tr_losses))
        val_loss = float(np.mean(val_losses))
        val_dice = float(np.mean(val_dices))
        ep_sec = time.perf_counter() - ep_t0
        total_train_sec += ep_sec

        improved = val_dice > best_val_dice
        if improved:
            best_val_dice = val_dice
            best_epoch = ep
            epochs_no_improve = 0
            torch.save(
                {
                    "model_id": model_id,
                    "seed": seed,
                    "epoch": ep,
                    "param_count": param_count,
                    "model_cfg": m_cfg,
                    "best_val_dice": best_val_dice,
                    "model_state": model.state_dict(),
                },
                best_ckpt,
            )
        else:
            epochs_no_improve += 1

        history.append(
            {
                "epoch": ep,
                "train_loss": round(tr_loss, 5),
                "val_loss": round(val_loss, 5),
                "val_macro_dice": round(val_dice, 5),
                "epoch_sec": round(ep_sec, 2),
                "is_best": int(improved),
            }
        )
        finished = (ep >= max_epochs) or (epochs_no_improve >= patience)

        torch.save(
            {
                "model_id": model_id,
                "seed": seed,
                "epoch": ep,
                "best_epoch": best_epoch,
                "best_val_dice": best_val_dice,
                "epochs_no_improve": epochs_no_improve,
                "total_train_sec": total_train_sec,
                "finished": finished,
                "param_count": param_count,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "history": history,
            },
            last_ckpt,
        )
        gc.collect()

        epochs_done_this_chunk += 1
        mark = "*" if improved else ""
        print(f"  [{model_id} seed={seed}] ep {ep:02d}/{max_epochs} | tr={tr_loss:.4f} | val={val_loss:.4f} | dice={val_dice:.4f} {mark} ({ep_sec:.1f}s)", flush=True)

        if finished:
            hist_csv = next_exclusive_path(models_dir / f"{model_id}_seed{seed}_history_v001.csv")
            write_csv_exclusive(hist_csv, history)
            log_line(log_path, f"Finished {model_id} seed={seed} at ep={ep}, best_ep={best_epoch}, best_val_dice={best_val_dice:.4f}, total_sec={total_train_sec:.1f}")
            print(f"[{model_id} seed={seed}] TRAINING COMPLETE (best_ep={best_epoch}, best_val_dice={best_val_dice:.4f}).", flush=True)
            break

        if (epochs_done_this_chunk >= max_epochs_chunk) or ((time.perf_counter() - chunk_t0) >= max_seconds):
            print(f"[{model_id} seed={seed}] Chunk limit reached ({time.perf_counter() - chunk_t0:.1f}s, {epochs_done_this_chunk} ep). Saved ep {ep}.", flush=True)
            break


def save_training_curves(model_id: str, seeds: list[int], models_dir: Path, out_png: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=150)
    for sd in seeds:
        hist_csv = models_dir / f"{model_id}_seed{sd}_history_v001.csv"
        if not hist_csv.exists():
            continue
        with open(hist_csv, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        eps = [int(r["epoch"]) for r in rows]
        tr_l = [float(r["train_loss"]) for r in rows]
        vl_l = [float(r["val_loss"]) for r in rows]
        vl_d = [float(r["val_macro_dice"]) for r in rows]
        axes[0].plot(eps, tr_l, linestyle="--", alpha=0.65, label=f"seed {sd} train")
        axes[0].plot(eps, vl_l, linewidth=1.8, label=f"seed {sd} val")
        axes[1].plot(eps, vl_d, marker="o", markersize=3, linewidth=1.8, label=f"seed {sd} val dice")

    axes[0].set_title(f"{model_id}: Loss Curves")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Masked Loss")
    axes[0].legend(fontsize=7)
    axes[1].set_title(f"{model_id}: Validation Macro-Dice")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro-Dice")
    axes[1].legend(fontsize=7)
    fig.suptitle(f"{model_id} Training History — Research use only", fontsize=11, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def stage_export_chunk(
    proto_cfg: dict[str, Any],
    c3_cfg: dict[str, Any],
    model_id: str,
    chunk_size: int,
    log_path: Path,
) -> None:
    torch.set_num_threads(4)
    dl_cfg = proto_cfg["deep_training_protocol"]
    seeds = [int(s) for s in dl_cfg["seeds"]]
    models_dir = BASE_DIR / "models"
    m_cfg_model = c3_cfg["models"][model_id]

    loaded_models: list[torch.nn.Module] = []
    ckpt_records = []
    for sd in seeds:
        best_p = models_dir / f"{model_id}_seed{sd}_best.pt"
        if not best_p.exists():
            raise FileNotFoundError(f"Missing best checkpoint: {best_p}")
        ckpt = torch.load(best_p, map_location="cpu", weights_only=False)
        net = build_dl_model(m_cfg_model)
        net.load_state_dict(ckpt["model_state"])
        net.eval()
        loaded_models.append(net)
        ckpt_records.append(
            {
                "seed": sd,
                "best_epoch": int(ckpt["epoch"]),
                "best_val_dice": round(float(ckpt["best_val_dice"]), 5),
                "param_count": int(ckpt["param_count"]),
                "file_path": str(best_p),
                "file_size_bytes": best_p.stat().st_size,
                "sha256": sha256_file(best_p),
            }
        )

    dataset_dir = Path(proto_cfg["paths"]["dataset_dir"])
    adapter = SrepPointAdapter(dataset_dir, proto_cfg["data"])
    records_by_id = {r["image_id"]: r for r in adapter.discover_records()}
    train_rows = load_split_rows(BASE_DIR / proto_cfg["paths"]["splits"]["train_csv"])
    val_rows = load_split_rows(BASE_DIR / proto_cfg["paths"]["splits"]["val_csv"])

    prep = PreprocessingPipeline(proto_cfg["preprocessing"])
    if not proto_cfg["preprocessing"].get("corpus_scaler", {}).get("enabled", False):
        prep.fit([], split_name="train")

    pad_h, pad_w = int(dl_cfg["pad_height"]), int(dl_cfg["pad_width"])
    post_cfg = dl_cfg["postprocessing"]
    m_cfg = proto_cfg["morphometry"]
    tol_cfg = proto_cfg["tolerances"]
    gt_dir = BASE_DIR / "outputs" / "predictions" / "_expert_gt"

    pred_dir = BASE_DIR / "outputs" / "predictions" / model_id
    pred_dir.mkdir(parents=True, exist_ok=True)
    log_line(log_path, f"=== C3 EXPORT CHUNK ({model_id}, chunk_size={chunk_size}) ===")

    todo: list[tuple[str, str, dict[str, Any]]] = []
    for sp_name, sp_dict in [("train", train_rows), ("val", val_rows)]:
        for iid in sorted(sp_dict.keys()):
            if not (pred_dir / f"{iid}_row_v001.json").exists():
                todo.append((sp_name, iid, sp_dict[iid]))

    print(f"[{model_id} export] Remaining images: {len(todo)}", flush=True)
    processed_now = 0
    for sp_name, iid, ref_row in todo[:chunk_size]:
        samp = adapter.load_sample(records_by_id[iid])
        gt_valid = np.load(gt_dir / f"{iid}_v001.npz")["gt_valid"]

        t0 = time.perf_counter()
        pre = prep.transform(samp.image)
        pre_u8 = np.clip(pre, 0, 255).astype(np.uint8)
        img_pad, _ = pad_to_multiple(pre_u8, None, pad_h, pad_w)
        x = torch.from_numpy(img_pad.astype(np.float32) / 255.0).unsqueeze(0).unsqueeze(0)

        seed_probs = []
        with torch.no_grad():
            for net in loaded_models:
                pr = torch.softmax(net(x), dim=1)[0, :, : samp.height, : samp.width].numpy()
                seed_probs.append(pr)

        probs_stack = np.stack(seed_probs, axis=0)
        mean_probs = np.mean(probs_stack, axis=0)
        uncertainty_map = np.mean(np.std(probs_stack, axis=0), axis=0).astype(np.float32)

        label_map, ignore_mask = probs_to_label_map(mean_probs, post_cfg)
        morph = analyze_label_map(
            label_map,
            pixel_scale_um=m_cfg["pixel_scale_um"],
            ignore_mask=ignore_mask,
            min_cell_area_px=int(m_cfg["min_cell_area_px"]),
            border_width_px=int(m_cfg["border_width_px"]),
            rag_dilation_px=int(m_cfg["rag_dilation_px"]),
            max_border_gap_px=float(m_cfg["max_border_gap_px"]),
            min_valid_cells=int(m_cfg["min_valid_cells"]),
            ddof=int(m_cfg["ddof"]),
            raster_order=True,
        )
        rt = time.perf_counter() - t0
        raster_lbl = morph.raster_label_map if morph.raster_label_map is not None else label_map

        p_int = mean_probs[1]
        cell_confs = []
        for c in morph.cells:
            if c.valid:
                mask_c = raster_lbl == c.cell_id
                if np.any(mask_c):
                    cell_confs.append(float(np.mean(p_int[mask_c])))
        mean_cell_conf = float(np.mean(cell_confs)) if cell_confs else None

        npz_path = next_exclusive_path(pred_dir / f"{iid}_v001.npz")
        with open(npz_path, "xb") as f:
            np.savez_compressed(
                f,
                label_map=raster_lbl.astype(np.int32),
                ignore_mask=ignore_mask.astype(bool),
                evidence_map=mean_probs[2].astype(np.float32),
                interior_prob=mean_probs[1].astype(np.float32),
                bg_prob=mean_probs[0].astype(np.float32),
                uncertainty_map=uncertainty_map,
            )

        row = evaluate_image_prediction(
            model_id,
            samp,
            sp_name,
            ref_row,
            gt_valid,
            morph,
            rt,
            tol_cfg,
            m_cfg,
            mean_cell_confidence=mean_cell_conf,
        )
        row["pred_npz"] = npz_path.name
        with open(pred_dir / f"{iid}_row_v001.json", "x", encoding="utf-8") as f:
            json.dump(row, f)

        processed_now += 1
        if processed_now % 25 == 0 or processed_now == min(len(todo), chunk_size):
            print(f"[{model_id} export] chunk progress {processed_now}/{min(len(todo), chunk_size)} ({sp_name} {iid})", flush=True)

    # Assemble once all 328 images are exported
    all_rows, val_only_rows = [], []
    missing = 0
    for sp_name, sp_dict in [("train", train_rows), ("val", val_rows)]:
        for iid in sorted(sp_dict.keys()):
            rj = pred_dir / f"{iid}_row_v001.json"
            if rj.exists():
                r = json.loads(rj.read_text(encoding="utf-8"))
                all_rows.append(r)
                if sp_name == "val":
                    val_only_rows.append(r)
            else:
                missing += 1

    if missing > 0:
        print(f"[{model_id} export] Chunk complete. Remaining images: {missing}.", flush=True)
        return

    csv_path = next_exclusive_path(BASE_DIR / "outputs" / "tables" / f"c3_{model_id}_train_val_v001.csv")
    write_csv_exclusive(csv_path, all_rows)

    curves_path = next_exclusive_path(BASE_DIR / "outputs" / "figures" / f"c3_{model_id}_curves_v001.png")
    save_training_curves(model_id, seeds, models_dir, curves_path)

    val_sum = summarize_split_rows(val_only_rows)
    reg = {
        "run_id": RUN_ID,
        "model_id": model_id,
        "model_cfg": m_cfg_model,
        "param_count": ckpt_records[0]["param_count"],
        "total_ckpt_bytes": sum(r["file_size_bytes"] for r in ckpt_records),
        "checkpoints": ckpt_records,
        "csv_path": str(csv_path),
        "csv_sha256": sha256_file(csv_path),
        "curves_png": str(curves_path),
        "val_summary": val_sum,
        "uncertainty_available": True,
        "uncertainty_method": "3-seed ensemble mean class std + per-cell mean interior probability",
    }
    reg_path = next_exclusive_path(models_dir / f"{model_id}_registry_v001.json")
    with open(reg_path, "x", encoding="utf-8") as f:
        json.dump(reg, f, indent=2)

    log_line(log_path, f"Exported {model_id} ({len(all_rows)} rows): val={json.dumps(val_sum)}")
    print(json.dumps({"model_id": model_id, "val_summary": val_sum, "registry": str(reg_path)}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["train", "export"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-seconds", type=float, default=120.0)
    parser.add_argument("--max-epochs-chunk", type=int, default=3)
    parser.add_argument("--chunk-size", type=int, default=110)
    args = parser.parse_args()

    proto_cfg = yaml.safe_load((BASE_DIR / "configs" / "protocol_v001.yaml").read_text(encoding="utf-8"))
    c3_cfg = yaml.safe_load((BASE_DIR / "configs" / "c3_deep_models_v001.yaml").read_text(encoding="utf-8"))
    log_path = BASE_DIR / "logs" / "c3_run_v001.log"

    if args.stage == "train":
        stage_train(proto_cfg, c3_cfg, args.model, args.seed, args.max_seconds, args.max_epochs_chunk, log_path)
    else:
        stage_export_chunk(proto_cfg, c3_cfg, args.model, args.chunk_size, log_path)


if __name__ == "__main__":
    main()
