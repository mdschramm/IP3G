---
layout: section
---

<div class="kicker">Backup</div>

# Appendix

---

# A1 · Training-time monitoring · A2 · Deliberately not run

<div class="grid grid-cols-2 gap-8">
<div>

### Monitoring

- **Diffusion**: EDM2 loss with learned log-variance; warmup 1.5k + cosine LR; per-layer activation mean/std; weight magnitude and per-step change; `gn_risk` (closeness to FP16 GroupNorm failure); loss scale as an overflow signal; FP16 gradient underflow share; EMA sample grids
- **CNN classifiers**: train/val curves, early stopping (patience 5, best weights restored)
- **Training loss doesn't measure sample quality.** The GTEx curve is flat from about step 7,500, which is why M5 runs on periodic checkpoints.

</div>
<div>

### Not run

- IP3G Table 5 augmentation test: needs a held-out split during GTEx generator training
- IP3G Table 6 ARI/NMI: no counterpart in a conditional model
- Viñas S_TF-TG (transcription-factor / target-gene) metric
- Survival and race as covariates: real signal, but outcome conditioning and ancestry need their own framing

<img src="/figures/extracted/gtex_axis1_0.png" class="fig mt-3" style="max-height: 170px" />
<div class="figcap">GTEx CNN accuracy by epoch: early-stopped at 13 (best at 8).</div>

</div>
</div>

---

# S14 · Realism, safety, and the controls that prove the harness works

| Metric | How |
|---|---|
| Decoded-vector statistics | per-gene mean and std correlation, mean \|Δ\|, out-of-range share, non-finite, exact-zero fraction, global moments, row sums |
| Mode collapse | intra-class diversity ratio: spread of synthetic ÷ spread of real, per class |
| Memorization | nearest-neighbour ratio: synthetic-to-nearest-real ÷ real-to-nearest-real |
| Distribution centre | RMS per pixel between synthetic and real class-mean images |
| **Negative control** | the same harnesses on a 4-step model: TSTR AUC **0.477** (chance), per-gene r **0.007** |
| Split integrity | `split_indices.npz` asserted at every stage; rows matched by `sample_id` |

---

# A3 · Data paths and splits

<div class="grid grid-cols-[1fr_1fr] gap-8">
<div>

```mermaid {scale: 0.62}
flowchart TB
  RAW["raw GTEx / TCGA / RNAseqDB"] --> P["output/preprocessing/<br/>shared, read-only"]
  P -->|"128×128×16 default"| D["shortest path"]
  P -->|"other W×H×C"| T["tagged subdir<br/>never overwrites production"]
  P -->|"RUN_DATASET"| N["tcga/ · rnaseqdb/ nested"]
```

</div>
<div>

<DTable k="S36.splits" cols="mode:Split mode|train:>Train|test:>Test|shared:>Shared donors" />

</div>
</div>

---

# A4 · All 30 Table 4 tissues, sorted worst-for-us first

<Table4 k="S24.tissues" />

---

# A5 · The full guidance-sweep table

<DTable k="S28b.table" cols="w:>w|f54:>Fidelity 54|f50:>Trained 50|brain:>Brain 13|other:>Other 41|sdist:>S_dist|sdend:>S_dend ↓|f1:>TSTR F1|auc:>TSTR AUC|ge90:>≥ 90%" />

<p class="figcap">Real reference: S_dist 0.938 ± 0.018 · S_dend 0.274 ± 0.028 · TSTR F1 0.900 · AUC 0.997.</p>
