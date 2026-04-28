# Mouse fine-tuning — what we've tried and what's open

## TL;DR

Mouse is our weakest benchmark (cross-species). Zero-shot V2_cell pearson is 0.153; calibrated with 696 eT refs it's 0.192. Both beat every competitor. Previous fine-tuning runs lifted *per-window* pearson to ~0.48 but that number is not comparable to the V2_cell chain metrics the release uses — nobody has ever measured fine-tuned output under V2_cell. You're fine-tuning from the release base and running the V2_cell chain on the result, answering whether FT + V2_cell beats our zero-shot calibrated (0.192) and the best competitor (CopyKAT-no-ref, 0.164).

---

## Background — why mouse is hard

1. **Cross-species**: training was on 5 human cell-line datasets (~42k cells with DepMap bulk CN). Mouse has different gene count (5,855 vs ~8k-14k in training), different chromosome set (19 + X/Y vs 22 + X/Y), different expression distribution, different CN profile (T989 mean CN 2.10, mostly-neutral).

2. **Weak GT**: mouse GT comes from AneuFinder pseudobulk on a 47-cell scWGS reference — not per-cell like scone. All tumor cells share the same GT vector. This limits what "per-cell pearson" can even reach.

3. **Cell-line training didn't cover the regime**: our training mix is aneuploid human cell lines. Mouse T989 is mouse-specific aneuploidy. Nothing in training is a positive example for it.

---

## What we've tried (chronological)

### 1. Zero-shot evaluation (Apr 12-13)

- Ran inference on mouse without any adaptation.
- Per-window pearson ~0.007 (noise level), macro_f1 0.33 (chance).
- Conclusion: zero-shot per-window CN prediction on mouse is not viable.

### 2. V2_cell cell-wide chain on zero-shot base (Apr 15-20)

- The V2_cell inference pipeline (bidirectional + inter-chromosome LSQ) recovers cell-wide structure even when per-window signal is weak.
- Pearson jumps 0.007 → **0.153** gene-level pooled. AUROC_gain holds at 0.76.
- AUROC_loss stays near chance (0.47).
- This is the current "ours_V2_cell" number in `comparison/mouse_benchmarking_comparison.csv`.
- Key insight: the chain uses only same-cell information; it doesn't learn anything new about mouse. The signal that exists in per-window output was just too noisy to see at per-window resolution.

### 3. Reference-cell post-hoc calibration (Apr 20-21)

- 696 eT euploid T-cells are present in the input h5ad. The release `ref_calibration.py` runs a winsor + SVD-k=2 bias-mode removal using them.
- Pearson 0.153 → **0.192** gene-level, AUROC_loss 0.469 → 0.571.
- Same calibration code as scone (hyperparameters fixed across datasets — not tuned per-dataset).
- This is our current headline mouse number and beats every competitor variant.

### 4. Fine-tuning with `finetune_binned_dev.py` (Apr 13-14)

- Script trains on the 696 reference cells (20 epochs, lr=1e-5, coverage="full").
- Per-window eval on the 7,859 tumor cells went from zero-shot 0.007 → ~0.41-0.48 pearson depending on the base checkpoint.
- Best-case: `bdev_bs32_mc512_20260413_181949` base → FT → epoch 10 eval pearson 0.479.
- BUT these are the old per-window metrics, NOT the cell-wide V2_cell metrics we now use for the paper.
- **Never re-evaluated under V2_cell after fine-tuning.** Prior FT checkpoints have been discarded — your job is to retrain from the current release base (`baseline_bs8_mc1024.pt`) and measure under V2_cell.

### 5. Variants attempted (all logged in `/data6/mert_gencturk/scrna/logs/tmux/ft_mouse_*.log`)

- FT on all 8555 cells → overfits rapidly, per-window eval decent but V2_cell chain breaks (probably bridge LSQ becomes unstable)
- FT on first 5 chromosomes only → similar to the 696-refs FT, no advantage
- FT on chromosome 2 only → didn't generalise
- FT with 25% of training cells → similar to full FT
- Longer training (50+ epochs) → loss keeps dropping but eval plateaus by epoch 10

---

## What didn't work (negative findings — useful to document)

### Different base checkpoints

We tried FT from 8 different bin_size × max_chunk base checkpoints (bs8/16/32/64 × mc512/1024). All converged to similar per-window pearson (0.41-0.48). Base choice doesn't matter much for mouse FT — the signal we're adding comes from the 696 refs, not from the prior.

### Adversarial / distribution-matching losses

We considered adding a domain-adversarial head (GRL) during FT to push mouse features toward the training distribution. Not tried — judged too risky without a way to verify it wouldn't corrupt the human-side predictions. Deferred.

### Mouse-only pretraining

If we had enough labelled mouse scRNA-seq (which we don't), we could train from scratch on mouse. Given only 8,555 cells + one tumor line, this is infeasible — and would lose the cross-species transfer property anyway.

### SCEVAN-style reference subtraction at inference time

Not tried. SCEVAN and CopyKAT use refs to subtract a diploid baseline in expression space before running CNV inference. Our post-hoc calibration (`ref_calibration.py`) does a structurally similar thing in *prediction* space, which is more conservative. Could try a pre-inference expression-space subtraction as an ablation.

---

## The open question (your task)

**After fine-tuning from the current release base, does V2_cell chain inference on the fine-tuned checkpoint give us better mouse pearson than the zero-shot V2_cell + post-hoc calibration (0.192)?**

Possible outcomes:

1. **FT + V2_cell > 0.192** — great. FT adds something the calibration can't. Mouse becomes a solid result.
2. **FT + V2_cell ≈ 0.192** — calibration was doing the same thing as FT all along. Mouse story unchanged.
3. **FT + V2_cell < 0.192** — FT learned something that conflicts with the chain's assumptions. The chain's cross-chromosome LSQ might be disrupted by FT-shifted per-window outputs. If this happens, we need to understand why.

Secondary questions if time:

- Does FT + V2_cell + calibration give the best of all three? (probably yes if outcome 1)
- Does a smaller FT lr (1e-6) preserve V2_cell-friendliness better than the 1e-5 we used?
- Does FT on just a handful of chromosomes (fewer than 5) still help, and is it more V2_cell-friendly?

---

## Files we have for reference

- `logs/tmux/ft_mouse_*.log` on the main repo — all past FT runs with full training logs. Grep for "FINAL" to find per-run end states.
- `v6/separated/CHANGELOG.md` (release-adjacent) — architecture history with timestamps.
- `release/docs/METHODOLOGY.md` §5 — full V2_cell pipeline description.
- `release/docs/REF_CALIBRATION.md` — calibration details with the exact hyperparameters we used.
- `release/docs/DATA.md` §3.5 — mouse dataset description including the "ongoing" status note.

---

## A word on rigour

Don't hill-climb on the 0.192 number. Every FT variant needs an honest V2_cell eval against the fixed GT. Don't report per-window metrics as if they were V2_cell metrics — they're not comparable, and the paper uses V2_cell for everything else.

If none of your FT variants beat 0.192, that's a valid result — the calibration is doing enough and FT adds no marginal value on mouse. In that case the mouse story in the paper stays as-is and we move on.
