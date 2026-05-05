import torch
import numpy as np
import anndata as ad
from pathlib import Path
import sys

# Kendi model dosyalarını import et
from model_binned_dev import BinnedDevModel
from finetune_lora import apply_lora_to_model, evaluate

def check_leakage():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ckpt_path = "../checkpoints/mouse_lora_finetuned.pt"
    h5ad_path = "../mouse_benchmarking.h5ad"

    # 1. Modeli ve Ağırlıkları Yükle
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg = ckpt["config"]
    model = BinnedDevModel(
        bin_size=cfg["bin_size"], max_chunk=cfg["max_chunk"],
        d_model=cfg.get("d_model", 128), n_heads=cfg.get("n_heads", 4),
        n_layers=cfg.get("n_layers", 4), dim_ff=cfg.get("dim_ff", 512)
    ).to(device)
    
    # LoRA'yı uygula ve ağırlıkları bas
    model = apply_lora_to_model(model, rank=4)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # 2. Veriyi Yükle
    a = ad.read_h5ad(h5ad_path)
    X_log = np.log1p(a.X.toarray() if hasattr(a.X, "toarray") else a.X)
    
    # Tümör ve Ref hücrelerini ayır (Genelde obs['cell_type'] veya benzeri bir sütun olur)
    # Eğer sütun ismin farklıysa burayı düzelt (örn: 'status' veya 'is_tumor')
    is_ref = a.obs['cn_role'].str.contains('ref', case=False).values
    
    # Sadece Ref (Sağlıklı) hücreleri alalım
    X_ref = X_log[is_ref]
    
    # Kanserli (Event) kromozom aralıklarını al
    event_chrs = {"chr14", "chr15", "chr3", "chr7"}
    chromosomes = a.var["chromosome"].values
    bounds = a.var["chr_boundary"].values.astype(bool)
    starts = np.nonzero(bounds)[0]
    if len(starts) == 0 or starts[0] != 0: starts = np.concatenate([[0], starts])
    ends = list(starts[1:]) + [a.n_vars]

    event_ranges = []
    for s, e in zip(starts, ends):
        if chromosomes[s] in event_chrs:
            event_ranges.append((int(s), int(e)))

    # 3. TEST: Sağlıklı hücrelerde kanser tahmini yapılıyor mu?
    print("\n=== SIizinti Kontrol Testi ===")
    # gt_cn olarak her şeyi 1.0 (diploid) kabul eden sahte bir hedef veriyoruz
    gt_flat = np.ones((X_ref.shape[0], a.n_vars), dtype=np.float32)
    
    # Eğer model gerçekten öğrenmişse, sağlıklı hücrenin event chr skoru 
    # gerçek kanser profiliyle (gt_cn) DÜŞÜK korelasyon vermeli.
    pear_ref_on_event = evaluate(model, X_ref, gt_flat, event_ranges, cfg["bin_size"], cfg["max_chunk"], device)
    
    print(f"Saglikli hucrelerin Kanserli Bolge Skoru: {pear_ref_on_event:.4f}")
    
    if pear_ref_on_event > 0.8:
        print("DIKKAT: SIZINTI VAR! Model RNA'ya bakmiyor, sadece pozisyon ezberlemis.")
    else:
        print("TEBRIKLER: SIZINTI YOK. Model gercekten hucreler arasi farki goruyor.")

if __name__ == "__main__":
    check_leakage()