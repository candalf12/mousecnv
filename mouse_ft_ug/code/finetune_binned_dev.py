#!/usr/bin/env python3
"""Few-shot fine-tuning of BinnedDevModel on OOD datasets.

Three experiments:
  1. scone_gbm: fine-tune on 450 normal cells → eval on 390 tumor cells
  2. a375: fine-tune on 1-2 chromosomes (all cells) → eval on all chromosomes
  3. mouse: fine-tune on 696 normal cells → eval on 7859 tumor cells

Usage:
    python finetune_binned_dev.py --checkpoint <best.pt> --dataset scone --device cuda:0
    python finetune_binned_dev.py --checkpoint <best.pt> --dataset a375 --device cuda:0
    python finetune_binned_dev.py --checkpoint <best.pt> --dataset mouse --device cuda:0
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

import anndata as ad
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))

from model_binned_dev import BinnedDevModel


def bin_ratio_targets(cn, lengths, bin_size):
    """Per-bin ratio targets. Returns (bin_ratios, bin_valid, chunk_mean).

    Inlined from `train_binned_dev.py` so this script is self-contained.
    """
    B, S = cn.shape
    n_bins = S // bin_size
    mask = torch.arange(S, device=cn.device).unsqueeze(0) < lengths.unsqueeze(1)
    valid = (cn > -0.5) & mask
    safe_cn = cn.clone()
    safe_cn[~valid] = 0.0
    counts = valid.float().sum(dim=1).clamp(min=1)
    chunk_mean = safe_cn.sum(dim=1) / counts

    ratios = safe_cn / chunk_mean.unsqueeze(1).clamp(min=0.1)
    ratios[~valid] = 0.0

    usable = n_bins * bin_size
    ratios_trim = ratios[:, :usable].view(B, n_bins, bin_size)
    valid_trim = valid[:, :usable].view(B, n_bins, bin_size)
    bin_count = valid_trim.float().sum(dim=2)
    bin_sum = (ratios_trim * valid_trim.float()).sum(dim=2)
    bin_ratios = bin_sum / bin_count.clamp(min=1)
    bin_valid = bin_count >= 3

    return bin_ratios, bin_valid, chunk_mean

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
LOG_DIR = PROJECT_ROOT / "logs" / "separated"
BASE_DIR = PROJECT_ROOT / "v6" / "separated"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("finetune")


class SimpleChunkDataset(Dataset):
    """Minimal dataset: chunks from pre-loaded expression + GT."""

    def __init__(self, X_log, gt_cn, chr_ranges, max_chunk, coverage="random"):
        self.X_log = X_log
        self.gt_cn = gt_cn
        self.chr_ranges = chr_ranges
        self.max_chunk = max_chunk
        self.coverage = coverage
        self.n_cells = X_log.shape[0]
        self.n_chrs = len(chr_ranges)

    def __len__(self):
        if self.coverage == "full":
            return self.n_cells * self.n_chrs
        return self.n_cells

    def __getitem__(self, idx):
        if self.coverage == "full":
            ci = idx // self.n_chrs
            chi = idx % self.n_chrs
        else:
            ci = idx
            chi = np.random.randint(0, self.n_chrs)

        cs, ce = self.chr_ranges[chi]
        chr_size = ce - cs
        if chr_size > self.max_chunk:
            offset = np.random.randint(0, chr_size - self.max_chunk + 1)
            start, end = cs + offset, cs + offset + self.max_chunk
            length = self.max_chunk
        else:
            start, end = cs, ce
            length = chr_size

        expr = np.zeros(self.max_chunk, dtype=np.float32)
        expr[:length] = self.X_log[ci, start:end]
        cn = np.full(self.max_chunk, -1.0, dtype=np.float32)
        cn[:length] = self.gt_cn[ci, start:end]

        return torch.from_numpy(expr), torch.from_numpy(cn), length


def get_chr_ranges(adata):
    bounds = adata.var["chr_boundary"].values.astype(bool)
    starts = np.nonzero(bounds)[0]
    if len(starts) == 0 or starts[0] != 0:
        starts = np.concatenate([[0], starts])
    ends = list(starts[1:]) + [adata.n_vars]
    return list(zip(starts.tolist(), [int(e) for e in ends]))


def load_data(dataset_name, data_dir):
    """Load dataset and split into train/eval portions based on dataset type."""
    file_name = "mouse_benchmarking" if dataset_name == "mouse_chr_split" else dataset_name
    h5ad_path = data_dir / f"{file_name}.h5ad"
    a = ad.read_h5ad(str(h5ad_path))

    X = a.X
    X_dense = X.toarray().astype(np.float32) if sp.issparse(X) else np.asarray(X, dtype=np.float32)
    X_log = np.log1p(X_dense)
    n_cells, n_genes = X_log.shape

    # GT CN
    cn_profiles = a.uns.get("cn_profiles", {})
    cn_matrix = a.uns.get("cn_matrix", None)
    cn_cell_ids = a.uns.get("cn_cell_ids", None)
    gt_cn = np.zeros((n_cells, n_genes), dtype=np.float32)
    id_to_row = {c: i for i, c in enumerate(cn_cell_ids)} if cn_cell_ids is not None else {}
    for ci in range(n_cells):
        if "cn_profile" in a.obs.columns and cn_profiles:
            pn = str(a.obs["cn_profile"].values[ci])
            if pn in cn_profiles:
                gt_cn[ci] = np.asarray(cn_profiles[pn], dtype=np.float32)
                continue
        if cn_matrix is not None and cn_cell_ids is not None:
            cid = a.obs.index[ci]
            if cid in id_to_row:
                gt_cn[ci] = cn_matrix[id_to_row[cid]].astype(np.float32)
                continue
        gt_cn[ci] = a.var["cn_ground_truth"].values.astype(np.float32)
    gt_cn = np.where(np.isnan(gt_cn), -1.0, gt_cn)

    chr_ranges = get_chr_ranges(a)

    if dataset_name == "scone_gbm":
        # Fine-tune on normal (reference) cells, eval on tumor
        is_normal = a.obs["cn_role"].values == "reference"
        train_idx = np.where(is_normal)[0]
        eval_idx = np.where(~is_normal)[0]
        logger.info("scone: %d normal (train) + %d tumor (eval)", len(train_idx), len(eval_idx))

    elif dataset_name == "mouse_benchmarking":
        # Fine-tune on normal (reference) cells, eval on tumor
        is_normal = a.obs["cn_role"].values == "reference"
        train_idx = np.where(is_normal)[0]
        eval_idx = np.where(~is_normal)[0]
        logger.info("mouse: %d normal (train) + %d tumor (eval)", len(train_idx), len(eval_idx))

    elif dataset_name == "mouse_chr_split":
        # event olan kromozomlar → test
        # stable kromozomlar → train
        event_chrs = {"chr14", "chr15", "chr3", "chr7"}
        chromosomes = a.var["chromosome"].values

        event_gene_mask = np.array([c in event_chrs for c in chromosomes])
        stable_gene_mask = ~event_gene_mask

        # chr_ranges'i stable ve event olarak ayır
        bounds = a.var["chr_boundary"].values.astype(bool)
        starts = np.nonzero(bounds)[0]
        if len(starts) == 0 or starts[0] != 0:
            starts = np.concatenate([[0], starts])
        ends = list(starts[1:]) + [a.n_vars]

        stable_chr_ranges = []
        event_chr_ranges = []
        for s, e in zip(starts, ends):
            chrom = chromosomes[s]
            if chrom in event_chrs:
                event_chr_ranges.append((int(s), int(e)))
            else:
                stable_chr_ranges.append((int(s), int(e)))

        # reference is the normal cells.
        is_normal = a.obs["cn_role"].values == "reference"
        normal_idx = np.where(is_normal)[0]
        
        logger.info(f"mouse_chr_split: Training on {len(normal_idx)} normal cells across stable chromosomes.")
        
        return {
            "X_log_train": X_log[normal_idx],
            "gt_cn_train": gt_cn[normal_idx],
            "chr_ranges_train": stable_chr_ranges,
            "X_log_eval": X_log, 
            "gt_cn_eval": gt_cn,
            "chr_ranges_eval": event_chr_ranges,
            "n_genes": n_genes,
        }
    elif dataset_name == "a375_reference":
        # Fine-tune on chr 1-2 (all cells), eval on all chromosomes
        # Use train split cells
        split_mask = a.obs["split"].values == "train"
        cell_idx = np.where(split_mask)[0]
        # For training: only use first 2 chromosomes
        train_chr_ranges = chr_ranges[:2]
        eval_chr_ranges = chr_ranges
        logger.info("a375: %d cells, train on %d chrs, eval on %d chrs",
                    len(cell_idx), len(train_chr_ranges), len(eval_chr_ranges))
        return {
            "X_log_train": X_log[cell_idx], "gt_cn_train": gt_cn[cell_idx],
            "chr_ranges_train": train_chr_ranges,
            "X_log_eval": X_log[cell_idx], "gt_cn_eval": gt_cn[cell_idx],
            "chr_ranges_eval": eval_chr_ranges,
            "n_genes": n_genes,
        }
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    return {
        "X_log_train": X_log[train_idx], "gt_cn_train": gt_cn[train_idx],
        "chr_ranges_train": chr_ranges,
        "X_log_eval": X_log[eval_idx], "gt_cn_eval": gt_cn[eval_idx],
        "chr_ranges_eval": chr_ranges,
        "n_genes": n_genes,
    }


def evaluate_simple(model, X_log, gt_cn, chr_ranges, bin_size, device, max_chunk):
    """Quick eval: raw per-window ratio metrics."""
    n_cells = X_log.shape[0]
    all_pred, all_gt = [], []

    with torch.no_grad():
        for cs, ce in chr_ranges:
            for ws in range(cs, ce, max_chunk // 2):
                we = min(ws + max_chunk, ce)
                n_ub = (we - ws) // bin_size
                if n_ub < 2:
                    continue
                usable = n_ub * bin_size
                chunk = np.zeros((n_cells, max_chunk), dtype=np.float32)
                chunk[:, :usable] = X_log[:, ws:ws + usable]
                lengths = np.full(n_cells, usable, dtype=np.int64)

                for c0 in range(0, n_cells, 256):
                    c1 = min(c0 + 256, n_cells)
                    bp, _ = model(
                        torch.from_numpy(chunk[c0:c1]).to(device),
                        torch.from_numpy(lengths[c0:c1]).to(device),
                    )
                    pred_bins = bp[:, :n_ub].cpu().numpy()

                    gt_w = gt_cn[c0:c1, ws:ws + usable].reshape(c1 - c0, n_ub, bin_size)
                    vm = gt_w > -0.5
                    bc_ = vm.sum(axis=2)
                    sg = np.where(vm, gt_w, 0.0).sum(axis=2) / np.maximum(bc_, 1)
                    all_v = gt_cn[c0:c1, ws:ws + usable] > -0.5
                    nv = all_v.sum(axis=1)
                    wm = np.where(all_v, gt_cn[c0:c1, ws:ws + usable], 0.0).sum(axis=1) / np.maximum(nv, 1)
                    gr = sg / wm[:, None].clip(min=0.1)
                    mask = (bc_ >= 3) & (wm[:, None] > 0.1) & np.isfinite(pred_bins)
                    all_pred.append(pred_bins[mask])
                    all_gt.append(gr[mask])

                if we == ce:
                    break

    ap = np.concatenate(all_pred).astype(np.float64)
    ag = np.concatenate(all_gt).astype(np.float64)
    pear = float(np.corrcoef(ap, ag)[0, 1]) if ap.std() > 1e-8 and ag.std() > 1e-8 else 0
    mae = float(np.abs(ap - ag).mean())
    pc = np.ones_like(ap, dtype=int); pc[ap < 0.75] = 0; pc[ap > 1.25] = 2
    gc = np.ones_like(ag, dtype=int); gc[ag < 0.75] = 0; gc[ag > 1.25] = 2
    f1s = []
    for c in (0, 1, 2):
        tp = ((pc == c) & (gc == c)).sum()
        fp = ((pc == c) & (gc != c)).sum()
        fn = ((pc != c) & (gc == c)).sum()
        p_ = tp / max(tp + fp, 1e-8)
        r_ = tp / max(tp + fn, 1e-8)
        f1s.append(2 * p_ * r_ / max(p_ + r_, 1e-8))
    mf1 = float(np.mean(f1s))
    return pear, mae, mf1, len(ap)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--dataset", required=True, choices=["scone_gbm", "a375_reference", "mouse_benchmarking", "mouse_chr_split"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--data-dir", default="data/combined/v6")
    ap.add_argument("--ft-epochs", type=int, default=20)
    ap.add_argument("--ft-lr", type=float, default=1e-5)
    ap.add_argument("--coverage", default="random")
    args = ap.parse_args()

    device = torch.device(args.device)
    data_dir = Path(args.data_dir)

    # Load checkpoint
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    bs, mc = cfg["bin_size"], cfg["max_chunk"]
    logger.info("Base checkpoint: %s (bin=%d, mc=%d, epoch=%d)", args.checkpoint, bs, mc, ckpt["epoch"])

    model = BinnedDevModel(
        bin_size=bs, max_chunk=mc,
        d_model=cfg.get("d_model", 128), n_heads=cfg.get("n_heads", 4),
        n_layers=cfg.get("n_layers", 4), dim_ff=cfg.get("dim_ff", 512),
        dropout=cfg.get("dropout", 0.1),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    # Load data
    data = load_data(args.dataset, data_dir)

    # Zero-shot eval (before fine-tuning)
    model.eval()
    pear0, mae0, mf10, n0 = evaluate_simple(
        model, data["X_log_eval"], data["gt_cn_eval"],
        data["chr_ranges_eval"], bs, device, mc,
    )
    logger.info("ZERO-SHOT eval on %s: pearson=%.4f  mae=%.4f  macro_f1=%.4f  (n=%d)",
                args.dataset, pear0, mae0, mf10, n0)

    # Fine-tuning
    train_ds = SimpleChunkDataset(
        data["X_log_train"], data["gt_cn_train"],
        data["chr_ranges_train"], mc, coverage=args.coverage,
    )
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=0, drop_last=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.ft_lr, weight_decay=0.01)

    logger.info("Fine-tuning: %d samples, %d epochs, lr=%.1e, coverage=%s",
                len(train_ds), args.ft_epochs, args.ft_lr, args.coverage)

    for epoch in range(args.ft_epochs):
        model.train()
        losses = []
        for expr, cn, length in train_loader:
            expr = expr.to(device)
            cn = cn.to(device).float()
            length = length.to(device)
            bin_pred, bin_lengths = model(expr, length)
            bin_gt, bin_valid, _ = bin_ratio_targets(cn, length, bs)
            if not bin_valid.any():
                continue
            loss = F.smooth_l1_loss(bin_pred[bin_valid], bin_gt[bin_valid])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())

        avg_loss = sum(losses) / len(losses) if losses else 0

        # Eval every 5 epochs
        if (epoch + 1) % 5 == 0 or epoch == 0 or epoch == args.ft_epochs - 1:
            model.eval()
            pear, mae, mf1, n = evaluate_simple(
                model, data["X_log_eval"], data["gt_cn_eval"],
                data["chr_ranges_eval"], bs, device, mc,
            )
            logger.info("  epoch %2d: train_loss=%.4f  eval pearson=%.4f  mae=%.4f  macro_f1=%.4f",
                        epoch + 1, avg_loss, pear, mae, mf1)
        else:
            logger.info("  epoch %2d: train_loss=%.4f", epoch + 1, avg_loss)

    # Final eval
    model.eval()
    pear_f, mae_f, mf1_f, n_f = evaluate_simple(
        model, data["X_log_eval"], data["gt_cn_eval"],
        data["chr_ranges_eval"], bs, device, mc,
    )
    logger.info("")
    logger.info("FINAL: zero-shot pearson=%.4f → fine-tuned pearson=%.4f  (Δ=%+.4f)",
                pear0, pear_f, pear_f - pear0)
    logger.info("FINAL: zero-shot macro_f1=%.4f → fine-tuned macro_f1=%.4f  (Δ=%+.4f)",
                mf10, mf1_f, mf1_f - mf10)

    # Save fine-tuned checkpoint
    ft_dir = BASE_DIR / "checkpoints" / "dev" / f"ft_{args.dataset}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    ft_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch": args.ft_epochs,
        "model_state_dict": model.state_dict(),
        "config": cfg,
        "ft_dataset": args.dataset,
        "ft_lr": args.ft_lr,
        "ft_epochs": args.ft_epochs,
        "zero_shot_pearson": pear0,
        "finetuned_pearson": pear_f,
    }, ft_dir / "best.pt")
    logger.info("Saved to %s", ft_dir / "best.pt")


if __name__ == "__main__":
    main()
