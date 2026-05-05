"""LoRA fine-tuning for BinnedDevModel on mouse dataset."""
from __future__ import annotations

import sys
import logging
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
import anndata as ad
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_binned_dev import BinnedDevModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("finetune_lora")


class LoRALinear(nn.Module):
    """Orijinal Linear'ı dondurup üstüne A*B ekler."""
    
    def __init__(self, original_linear: nn.Linear, rank: int = 4, alpha: float = 16.0):
        super().__init__()
        self.original = original_linear
        self.original.weight.requires_grad = False  # dondur
        if self.original.bias is not None:
            self.original.bias.requires_grad = False

        in_features = original_linear.in_features
        out_features = original_linear.out_features
        device = original_linear.weight.device

        self.lora_A = nn.Parameter(torch.randn(rank, in_features) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        self.scale = alpha / rank  # scaling faktörü

    def forward(self, x):
        lora_A = self.lora_A.to(x.device)
        lora_B = self.lora_B.to(x.device)
        return self.original(x) + (x @ lora_A.T @ lora_B.T) * self.scale


def apply_lora_to_model(model: BinnedDevModel, rank: int = 4, alpha: float = 16.0):
    """Transformer bloklarındaki Linear katmanları LoRA ile değiştir."""
    
    for param in model.parameters():
        param.requires_grad = False
    
    for block in model.backbone.blocks:
        # Attention: qkv ve out_proj
        block.attn.qkv = LoRALinear(block.attn.qkv, rank=rank, alpha=alpha)
        block.attn.out_proj = LoRALinear(block.attn.out_proj, rank=rank, alpha=alpha)
        
        old_ffn = block.ffn
        block.ffn[0] = LoRALinear(old_ffn[0], rank=rank, alpha=alpha)
        block.ffn[3] = LoRALinear(old_ffn[3], rank=rank, alpha=alpha)
    
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    logger.info("LoRA uygulandı: %d / %d parametre eğitiliyor (%.1f%%)",
                trainable, total, 100 * trainable / total)
    return model


class MouseChrSplitDataset(Dataset):
    """Stable kromozomlardan chunk'lar — tüm hücreler."""
    
    def __init__(self, X_log, gt_cn, stable_chr_ranges, max_chunk):
        self.X_log = X_log
        self.gt_cn = gt_cn
        self.chr_ranges = stable_chr_ranges
        self.max_chunk = max_chunk
        self.n_cells = X_log.shape[0]

    def __len__(self):
        return self.n_cells * len(self.chr_ranges)

    def __getitem__(self, idx):
        ci = idx // len(self.chr_ranges)
        chi = idx % len(self.chr_ranges)
        
        cs, ce = self.chr_ranges[chi]
        chr_size = ce - cs
        
        if chr_size > self.max_chunk:
            offset = np.random.randint(0, chr_size - self.max_chunk + 1)
            start = cs + offset
            length = self.max_chunk
        else:
            start = cs
            length = chr_size

        expr = np.zeros(self.max_chunk, dtype=np.float32)
        expr[:length] = self.X_log[ci, start:start + length]
        cn = np.full(self.max_chunk, -1.0, dtype=np.float32)
        cn[:length] = self.gt_cn[ci, start:start + length]

        return torch.from_numpy(expr), torch.from_numpy(cn), length


def bin_ratio_targets(cn, lengths, bin_size):
    B, S = cn.shape
    mask = torch.arange(S, device=cn.device).unsqueeze(0) < lengths.unsqueeze(1)
    valid = (cn > -0.5) & mask
    safe_cn = cn.clone()
    safe_cn[~valid] = 0.0
    counts = valid.float().sum(dim=1).clamp(min=1)
    chunk_mean = safe_cn.sum(dim=1) / counts
    ratios = safe_cn / chunk_mean.unsqueeze(1).clamp(min=0.1)
    ratios[~valid] = 0.0
    usable = (S // bin_size) * bin_size
    ratios_trim = ratios[:, :usable].view(B, -1, bin_size)
    valid_trim = valid[:, :usable].view(B, -1, bin_size)
    bin_count = valid_trim.float().sum(dim=2)
    bin_sum = (ratios_trim * valid_trim.float()).sum(dim=2)
    bin_ratios = bin_sum / bin_count.clamp(min=1)
    bin_valid = bin_count >= 3
    return bin_ratios, bin_valid, chunk_mean


def get_chr_ranges_by_type(adata):
    """Stable ve event kromozomları ayır."""
    event_chrs = {"chr14", "chr15", "chr3", "chr7"}
    chromosomes = adata.var["chromosome"].values
    bounds = adata.var["chr_boundary"].values.astype(bool)
    starts = np.nonzero(bounds)[0]
    if len(starts) == 0 or starts[0] != 0:
        starts = np.concatenate([[0], starts])
    ends = list(starts[1:]) + [adata.n_vars]

    stable, event = [], []
    for s, e in zip(starts, ends):
        chrom = chromosomes[s]
        (event if chrom in event_chrs else stable).append((int(s), int(e)))
    
    logger.info("Stable chr: %d, Event chr: %d", len(stable), len(event))
    return stable, event


def evaluate(model, X_log, gt_cn, chr_ranges, bin_size, max_chunk, device):
    """Pearson correlation hesapla."""
    model.eval()
    all_pred, all_gt = [], []
    n_cells = X_log.shape[0]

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

                for c0 in range(0, n_cells, 64):
                    c1 = min(c0 + 64, n_cells)
                    bp, _ = model(
                        torch.from_numpy(chunk[c0:c1]).to(device),
                        torch.from_numpy(lengths[c0:c1]).to(device),
                    )
                    pred_bins = bp[:, :n_ub].cpu().numpy()
                    gt_w = gt_cn[c0:c1, ws:ws + usable].reshape(c1-c0, n_ub, bin_size)
                    vm = gt_w > -0.5
                    bc_ = vm.sum(axis=2)
                    sg = np.where(vm, gt_w, 0.0).sum(axis=2) / np.maximum(bc_, 1)
                    nv = (gt_cn[c0:c1, ws:ws+usable] > -0.5).sum(axis=1)
                    wm = np.where(gt_cn[c0:c1, ws:ws+usable] > -0.5,
                                  gt_cn[c0:c1, ws:ws+usable], 0.0).sum(axis=1) / np.maximum(nv, 1)
                    gr = sg / wm[:, None].clip(min=0.1)
                    mask = (bc_ >= 3) & (wm[:, None] > 0.1) & np.isfinite(pred_bins)
                    all_pred.append(pred_bins[mask])
                    all_gt.append(gr[mask])

    ap = np.concatenate(all_pred).astype(np.float64)
    ag = np.concatenate(all_gt).astype(np.float64)
    if ap.std() < 1e-8 or ag.std() < 1e-8:
        return 0.0
    return float(np.corrcoef(ap, ag)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--h5ad", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-4)  
    ap.add_argument("--rank", type=int, default=4)
    ap.add_argument("--alpha", type=float, default=16.0)
    args = ap.parse_args()

    device = torch.device(args.device)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    bs, mc = cfg["bin_size"], cfg["max_chunk"]
    model = BinnedDevModel(
        bin_size=bs, max_chunk=mc,
        d_model=cfg.get("d_model", 128), n_heads=cfg.get("n_heads", 4),
        n_layers=cfg.get("n_layers", 4), dim_ff=cfg.get("dim_ff", 512),
        dropout=0.0,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)          

    model = apply_lora_to_model(model, rank=args.rank, alpha=args.alpha)

    a = ad.read_h5ad(args.h5ad)
    X = a.X
    X_dense = X.toarray().astype(np.float32) if sp.issparse(X) else np.asarray(X, dtype=np.float32)
    X_log = np.log1p(X_dense)
    
    gt_cn = np.zeros((a.n_obs, a.n_vars), dtype=np.float32)
    cn_profiles = a.uns.get("cn_profiles", {})
    for ci in range(a.n_obs):
        if "cn_profile" in a.obs.columns and cn_profiles:
            pn = str(a.obs["cn_profile"].values[ci])
            if pn in cn_profiles:
                gt_cn[ci] = np.asarray(cn_profiles[pn], dtype=np.float32)
                continue
        gt_cn[ci] = a.var["cn_ground_truth"].values.astype(np.float32)
    gt_cn = np.where(np.isnan(gt_cn), -1.0, gt_cn)

    stable_chrs, event_chrs = get_chr_ranges_by_type(a)
    all_chrs = stable_chrs + event_chrs  # Eğitimde her şeyi görsün ki aradaki farkı anlasın

    # =====================================================================
    # 1. STRICT TRAIN / TEST SPLIT (Sızıntıyı Önleyen Kısım)
    # =====================================================================
    n_total_cells = X_log.shape[0]
    np.random.seed(42) # Her çalışmada aynı ayrımı yapmak için sabit seed
    shuffled_indices = np.random.permutation(n_total_cells)
    
    split_idx = int(n_total_cells * 0.8) # %80 Eğitim, %20 Sınav
    train_idx = shuffled_indices[:split_idx]
    val_idx = shuffled_indices[split_idx:]
    
    X_log_train, gt_cn_train = X_log[train_idx], gt_cn[train_idx]
    X_log_val, gt_cn_val = X_log[val_idx], gt_cn[val_idx] # Modelin asla görmeyeceği sınav kağıtları
    
    logger.info("=== Veri Bölündü (Train/Val Split) ===")
    logger.info(f"Toplam Hücre: {n_total_cells}")
    logger.info(f"Eğitim (Train): {len(train_idx)} hücre")
    logger.info(f"Sınav (Validation): {len(val_idx)} hücre")

    # =====================================================================
    # 2. ZERO-SHOT BASELINE (Sadece %20'lik Sınav Verisiyle Test)
    # =====================================================================
    logger.info("=== Zero-shot baseline (Sadece Görülmemiş %20'lik Val Seti) ===")
    pear_stable = evaluate(model, X_log_val, gt_cn_val, stable_chrs, bs, mc, device)
    pear_event  = evaluate(model, X_log_val, gt_cn_val, event_chrs,  bs, mc, device)
    logger.info("Val Stable chr Pearson: %.4f", pear_stable)
    logger.info("Val Event  chr Pearson: %.4f", pear_event)

    # =====================================================================
    # 3. DATALOADER (Sadece %80'lik Train Verisi ve Tüm Kromozomlar)
    # =====================================================================
    train_ds = MouseChrSplitDataset(X_log_train, gt_cn_train, all_chrs, mc)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True,
                              num_workers=0, drop_last=True)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=0.01
    )

    # =====================================================================
    # 4. EĞİTİM DÖNGÜSÜ (TRAINING LOOP)
    # =====================================================================
    logger.info("Fine-tuning başlıyor: %d epoch", args.epochs)
    for epoch in range(args.epochs):
        model.train()
        losses = []
        for expr, cn, length in train_loader:
            expr, cn, length = expr.to(device), cn.to(device).float(), length.to(device)
            bin_pred, _ = model(expr, length)
            bin_gt, bin_valid, _ = bin_ratio_targets(cn, length, bs)
            if not bin_valid.any():
                continue
            loss = F.smooth_l1_loss(bin_pred[bin_valid], bin_gt[bin_valid])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()
            losses.append(loss.item())

        avg_loss = np.mean(losses) if losses else 0

        # Testi de KOPYA ÇEKMEDEN sadece Val setiyle (X_log_val) yapıyoruz:
        if (epoch + 1) % 2 == 0 or epoch == args.epochs - 1:
            p_stable = evaluate(model, X_log_val, gt_cn_val, stable_chrs, bs, mc, device)
            p_event  = evaluate(model, X_log_val, gt_cn_val, event_chrs,  bs, mc, device)
            logger.info("Epoch %2d | loss=%.4f | val_stable=%.4f | val_event=%.4f",
                        epoch+1, avg_loss, p_stable, p_event)
        else:
            logger.info("Epoch %2d | loss=%.4f", epoch+1, avg_loss)

    # =====================================================================
    # 5. MODELİ KAYDET (Emekler boşa gitmesin!)
    # =====================================================================
    save_path = "../checkpoints/mouse_lora_finetuned.pt"
    torch.save({
        "model_state_dict": model.state_dict(),
        "config": cfg 
    }, save_path)
    logger.info(f"Efsane model başarıyla kaydedildi: {save_path}")
    logger.info("Bitti.")


if __name__ == "__main__":
    main()