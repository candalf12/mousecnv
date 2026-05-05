import sys
import torch
import numpy as np
import anndata as ad
import scipy.sparse as sp
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_binned_dev import BinnedDevModel
from finetune_lora import apply_lora_to_model, get_chr_ranges_by_type, evaluate

device = torch.device("cuda:0")

# Model yükle
ckpt = torch.load("../checkpoints/mouse_lora_finetuned.pt",
                   map_location=device, weights_only=False)
cfg = ckpt["config"]
bs, mc = cfg["bin_size"], cfg["max_chunk"]
model = BinnedDevModel(
    bin_size=bs, max_chunk=mc,
    d_model=cfg.get("d_model", 128), n_heads=cfg.get("n_heads", 4),
    n_layers=cfg.get("n_layers", 4), dim_ff=cfg.get("dim_ff", 512),
    dropout=0.0,
).to(device)
model = apply_lora_to_model(model, rank=4, alpha=16.0)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

# Data yükle
a = ad.read_h5ad("../mouse_benchmarking.h5ad")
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

# Aynı seed ile val idx'i yeniden üret
np.random.seed(42)
n_cells = a.n_obs
shuffled = np.random.permutation(n_cells)
val_idx = shuffled[int(n_cells * 0.8):]

X_log_val = X_log[val_idx]
gt_cn_val  = gt_cn[val_idx]

stable_chrs, event_chrs = get_chr_ranges_by_type(a)

# Val hücrelerinde ref vs tümör ayrımı
cn_role_val = a.obs["cn_role"].values[val_idx]
is_ref   = cn_role_val == "reference"
is_tumor = ~is_ref
print(f"Val: {is_tumor.sum()} tümör, {is_ref.sum()} referans")

p_tumor = evaluate(model, X_log_val[is_tumor], gt_cn_val[is_tumor],
                   event_chrs, bs, mc, device)
p_ref   = evaluate(model, X_log_val[is_ref],   gt_cn_val[is_ref],
                   event_chrs, bs, mc, device)

print(f"Tumor event Pearson: {p_tumor:.4f}")
print(f"Ref   event Pearson: {p_ref:.4f}")
print("Ref yüksekse sızıntı var — ref diploid olduğu için event'te düşük olmalı")