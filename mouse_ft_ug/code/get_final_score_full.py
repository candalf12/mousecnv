import torch
import anndata as ad
import numpy as np
import pandas as pd

# 1. Yeni Kalibre Edilmiş Tahminleri Yükle
d = torch.load('../eval_output_full_calibrated.pt', map_location='cpu', weights_only=False)
pred = d['predicted_cn_ratios_calibrated']
pred = pred.numpy() if hasattr(pred, 'numpy') else pred

# 2. H5AD Verisini Yükle
a = ad.read_h5ad('../mouse_benchmarking.h5ad')
mat = a.uns['cn_matrix']

# 3. Profilleri Eşleştir
if isinstance(mat, pd.DataFrame):
    gt = mat.loc[a.obs['cn_profile']].values
else:
    profs = list(a.uns['cn_profiles'])
    pidx = {p: i for i, p in enumerate(profs)}
    idx = [pidx[p] for p in a.obs['cn_profile']]
    gt = np.array(mat)[idx]

# 4. Skoru Hesapla
m = ~np.isnan(gt) & ~np.isnan(pred)
score = np.corrcoef(pred[m], gt[m])[0,1]

print("\n" + "="*45)
print(f"---> FINAL PEARSON SKORU: {score:.4f} <---")
print("="*45 + "\n")
