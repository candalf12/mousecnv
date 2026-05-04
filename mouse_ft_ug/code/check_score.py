import torch
import anndata as ad
import numpy as np

print("Veriler yükleniyor, metrik hesaplanıyor...")

# 1. Kalibre edilmiş tahminlerimizi (SVD sonrası) yüklüyoruz
pred_data = torch.load("../eval_output_calibrated_v2.pt", map_location="cpu", weights_only=False)
# Tahminler sözlük içindeyse çıkar, direkt tensor ise numpy'a çevir
if isinstance(pred_data, dict) and "predicts" in pred_data:
    pred = pred_data["predicts"].numpy()
else:
    pred = pred_data.numpy()

# 2. Ground Truth (Gerçek biyolojik değerler)
adata = ad.read_h5ad("../mouse_benchmarking.h5ad")
gt = adata.layers["gt_cn"]

# 3. Sadece veri olan (NaN olmayan) yerlerdeki korelasyona bak
mask = ~np.isnan(gt)
score = np.corrcoef(pred[mask], gt[mask])[0, 1]

print("\n" + "="*40)
print(f"FINAL PEARSON SKORU: {score:.4f}")
print("="*40 + "\n")