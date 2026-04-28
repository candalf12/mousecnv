# Mouse fine-tuning — UG handoff

**Task:** fine-tune our V6 CN transformer on the mouse benchmarking dataset and evaluate it properly under the release inference pipeline (V2_cell cell-wide chain). Compare to the 4 competitor tools (SCEVAN, CopyKAT, inferCNVpy, CopyVAE) whose numbers are already computed.

This folder is **self-contained** — you should be able to work entirely inside it without touching anything in `release/` or the rest of the repo. The code files were copied from `release/code/` on 2026-04-24. Feel free to modify anything here.

---

## What's in this folder

```
mouse_ft_ug/
├── README.md                        ← this file
├── CONTEXT.md                       ← what we've tried, what didn't work, what the open question is
├── mouse_benchmarking.h5ad          ← symlink to the dataset (see §"Data" below)
├── code/
│   ├── model.py                     ← shared backbone (MaskedConvStemTransformer)
│   ├── model_binned_dev.py          ← the main model (BinnedDevModel)
│   ├── eval_cellwide.py             ← V2_cell chain inference + eval (produces the release numbers)
│   ├── finetune_binned_dev.py       ← self-contained fine-tune script (see CONTEXT.md)
│   └── ref_calibration.py           ← optional post-hoc calibration (SVD + winsor)
├── checkpoints/
│   └── baseline_bs8_mc1024.pt       ← zero-shot base model (released); retrain FT from this
├── comparison/
│   └── mouse_benchmarking_comparison.csv  ← current all-tools comparison numbers (see §"Competitor numbers")
└── docs/                            ← reserved for your notes
```

---

## Environment

Use the conda env at `/data6/mert_gencturk/scrna/env` (python 3.12, pytorch, anndata, scipy, sklearn):

```bash
source /data1/mertgencturk/miniconda3/etc/profile.d/conda.sh
conda activate /data6/mert_gencturk/scrna/env
```

GPUs: see `gpustat`. Titan RTX (cuda:1, cuda:7) have 24 GB each; 2080 Ti (cuda:0, cuda:2-6) have 11 GB each. **Always check a GPU is free** before claiming it — this is a shared cluster. Set `CUDA_DEVICE_ORDER=PCI_BUS_ID` before `CUDA_VISIBLE_DEVICES=<N>` or the indices won't match gpustat.

---

## Data

`mouse_benchmarking.h5ad` (1.3 GB) is a symlink to `/data6/mert_gencturk/scrna/data/combined/v6/mouse_benchmarking.h5ad`. Don't copy it, just use the symlink.

Contents:
- **8,555 cells** total: 7,859 tumor (T989 aneuploid from Schmid et al. 2025 *Nat Commun*) + 696 euploid eT reference cells
- **5,855 genes** (mouse GENCODE vM33 / GRCm39)
- `adata.obs["cn_role"]` — `"tumor"` vs `"reference"`
- `adata.obs["split"]` — `"mouse_holdout"` for both groups (zero-shot set)
- GT in `adata.var["cn_ground_truth"]` — AneuFinder v1.30.0 pseudobulk CN from a 47-cell scWGS reference, projected to every cell of the same class
- Chromosome info in `adata.var["chr_boundary"]`, `chromosome`, `start`, `end`

---

## What you need to produce

### Primary deliverables

1. **Fine-tune from the release base**: run `finetune_binned_dev.py --checkpoint checkpoints/baseline_bs8_mc1024.pt --dataset mouse_benchmarking --data-dir . --device cuda:N`. This trains on the 696 reference cells and saves a new fine-tuned checkpoint. Rename it to `checkpoints/ft_mouse.pt`.

2. **V2_cell chain predictions on the fine-tuned checkpoint**: run `eval_cellwide.py --checkpoint checkpoints/ft_mouse.pt --h5ad mouse_benchmarking.h5ad --eval --output ft_mouse_v2cell.pt --device cuda:N`. This is the paper-facing inference pipeline — record pooled pearson, AUROC_loss, AUROC_gain, per-cell pearson mean.

3. **Comparison table**: append a row to `comparison/mouse_benchmarking_comparison.csv` named e.g. `ours_V2_cell_ft` with your fine-tuned V2_cell numbers.

4. **Writeup**: 1-page `.md` reporting the fine-tuned V2_cell numbers vs the 4 competitors + our zero-shot + calibrated. Specifically say whether fine-tuning + V2_cell beats CopyKAT-no-ref (best competitor at 0.164 pearson) *and* whether it beats our calibrated-zero-shot (0.192) — if not, fine-tuning is not worth claiming and the paper's mouse story stays as-is.

### Stretch (if you want)

5. **Try different FT strategies**: previous attempts used 696 euploid reference cells as training, eval on 7,859 tumor. You could also try:
   - FT on a few chromosomes only (like the a375 experiment — see CONTEXT.md)
   - FT on all cells for a few steps (very short domain adaptation)
   - FT with a much smaller LR (1e-6 instead of 1e-5)

6. **Stack FT + calibration**: run `ref_calibration.py` on the fine-tuned V2_cell predictions using the 696 refs. Does FT + calibration stack, or do they fight? (scone showed they stack; mouse unknown.)

---

## How to run eval

The production inference is `eval_cellwide.py`. It takes any checkpoint + any h5ad:

```bash
cd /data6/mert_gencturk/scrna/handoffs/mouse_ft_ug

# Zero-shot baseline (should reproduce the existing ours_V2_cell row in the comparison CSV: pearson 0.153)
python code/eval_cellwide.py \
    --checkpoint checkpoints/baseline_bs8_mc1024.pt \
    --h5ad mouse_benchmarking.h5ad \
    --output zero_shot.pt \
    --eval \
    --device cuda:0

# After you've fine-tuned:
python code/eval_cellwide.py \
    --checkpoint checkpoints/ft_mouse.pt \
    --h5ad mouse_benchmarking.h5ad \
    --output ft_v2cell.pt \
    --eval \
    --device cuda:0
```

The output `.pt` contains `cell_ids`, `predicted_cn_ratios` (n_cells × n_genes), `bin_profile`, `metrics` dict (pooled pearson, spearman, AUROC_loss, AUROC_gain, per-cell stats). Full output format described in `release/docs/METHODOLOGY.md` if you need it.

**Metrics to report**: `pooled_pearson`, `auroc_loss`, `auroc_gain`, `per_cell_pearson_mean`. These match the columns in `comparison/mouse_benchmarking_comparison.csv`.

---

## Competitor numbers (already computed, don't rerun)

From `comparison/mouse_benchmarking_comparison.csv`:

| tool | ref mode | pearson | AUROC_loss | AUROC_gain | pcell mean |
|---|---|---|---|---|---|
| **ours V2_cell (zero-shot)** | none | 0.153 | 0.469 | **0.759** | 0.150 |
| **ours V2_cell + calibration** | 696 refs post-hoc | **0.192** | 0.571 | 0.712 | 0.193 |
| SCEVAN | 696 refs auto | 0.119 | 0.488 | 0.628 | 0.110 |
| SCEVAN (tumor-only) | none | 0.120 | 0.487 | 0.611 | 0.106 |
| CopyKAT | 696 refs explicit | 0.128 | 0.600 | 0.646 | 0.116 |
| CopyKAT (tumor-only) | none | **0.164** | **0.614** | 0.675 | — |
| CopyVAE | N/A (mouse unsupported) | — | — | — | — |
| inferCNVpy | none | −0.006 | 0.499 | 0.495 | −0.001 |

**The bar to clear**: beat CopyKAT-no-ref (0.164 pearson). Our calibrated-zero-shot already does this (0.192). The question is whether V2_cell inference on `ft_mouse.pt` beats even the calibrated version.

---

## Fine-tune script (if you need to retrain)

From inside the handoff dir (important: use `--data-dir .` so it finds the symlinked h5ad):

```bash
cd /data6/mert_gencturk/scrna/handoffs/mouse_ft_ug
python code/finetune_binned_dev.py \
    --checkpoint checkpoints/baseline_bs8_mc1024.pt \
    --dataset mouse_benchmarking \
    --data-dir . \
    --device cuda:0
```

Trains on the 696 reference cells and reports periodic per-window eval on the 7,859 tumor cells.

Output: a new checkpoint saved under `v6/separated/checkpoints/dev/ft_mouse_benchmarking_<timestamp>/best.pt` relative to this handoff dir (the script hardcodes that path structure — don't worry about it, the file is there). Copy or rename it to `checkpoints/ft_mouse_new.pt` for clarity.

**Important**: this script uses the old "per-window" eval (not V2_cell chain). The numbers it prints during training are NOT directly comparable to the competitor numbers above. Use `eval_cellwide.py` on the saved checkpoint for the real comparison.

---

## Open questions

See `CONTEXT.md` for the full story of what's been tried and what the remaining mystery is.

The one-line summary: previous fine-tuning lifted the per-window pearson from 0.007 (zero-shot) to ~0.48, but that was measured with the old per-window eval — never under the V2_cell chain that the release uses. Zero-shot V2_cell gets 0.153, calibrated 0.192. **Fine-tune from scratch + V2_cell eval is unmeasured.** That's your task.

---

## Contact

If you hit anything weird, poke the Claude Code session on this machine or leave a note — don't silently work around a failure; most of the gotchas are documented somewhere.
