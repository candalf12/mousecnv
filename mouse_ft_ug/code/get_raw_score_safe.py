import torch
import anndata as ad
import numpy as np
import pandas as pd

# 1. HAM Tahminleri Yükle
d = torch.load('../eval_output_full.pt', map_location='cpu', weights_only=False)

# 2. İçindeki doğru sayısal matrisi bul (8555 satırlı olan)
pred = None
for k, v in d.items():
    if hasattr(v, 'shape') and len(v.shape) == 2 and v.shape[0] == 8555:
        pred = v
        break

if pred is None:
    pred = d['predicts']

pred = pred.numpy() if hasattr(pred, 'numpy') else pred

# 3. H5AD Verisini Yükle
a = ad.read_h5ad('../mouse_benchmarking.h5ad')
mat = a.uns['cn_matrix']

# 4. Profilleri Eşleştir
if isinstance(mat, pd.DataFrame):
    gt = mat.loc[a.obs['cn_profile']].values
else:
    profs = list(a.uns['cn_profiles'])
    pidx = {p: i for i, p in enumerate(profs)}
    idx = [pidx[p] for p in a.obs['cn_profile']]
    gt = np.array(mat)[idx]

# 5. Tipleri zorla Float yap ki isnan patlamasın
pred = np.array(pred, dtype=float)
gt = np.array(gt, dtype=float)

# 6. Skoru Hesapla
m = ~np.isnan(gt) & ~np.isnan(pred)
score = np.corrcoef(pred[m], gt[m])[0,1]

print("\n" + "="*45)
print(f"---> HAM (SVD'SİZ) PEARSON SKORU: {score:.4f} <---")
print("="*45 + "\n")
