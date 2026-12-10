---
layout: section
---

<div class="kicker">Donor covariate conditioning (M7)</div>

# Sex, age, stage and grade as controls

<p class="muted">Run 1: 8 attributes at w = 1.0 · Run 2: a separately trained model on a leak-free donor split (6,899 / 2,248, 0 shared donors).</p>

---

# Four donor-level facts, joined from three clinical tables

<div class="grid grid-cols-[1fr_1.1fr] gap-8 items-start">
<div>

```mermaid {scale: 0.6}
flowchart LR
  G1["GTEX_phenotype"] --> J["covariate_join"]
  G2["GTEx subject file<br/>(age)"] --> J
  T["TCGA-CDR<br/>Liu et al. 2018"] --> J
  J --> L["labels.csv<br/>+ sex · age · stage · grade"]
  L --> A8["A = 4 → 8<br/>embedding tables"]
```

<DTable k="S20.rows" cols="c:Covariate|levels:Levels|cov:>Coverage|tum:>Of tumours" dense class="mt-3" />

</div>
<div>

- **Two sentinels, not one.** "unknown" means not recorded; "not applicable" means the concept doesn't apply (GTEx donors have no stage). Merged, that level would just mean "is GTEx".
- **Histological type excluded**: subtype explains 78.4% of it. Stage and grade explain only ~5% of each other.
- **A retrain, not a fine-tune**: +6,400 parameters, 30k steps in 8 h 40 m. Fidelity plateaued by step 15,000.

</div>
</div>

<!--
S20 — Two model changes for A = 8: divide by √A not A; 5% of rows drop every attribute at once.
Age binned by decade because GTEx publishes nothing finer. Stage is the union of ajcc_pathologic_tumor_stage and clinical_stage (near-disjoint; union lifts TCGA coverage 82.7% → 90.7%).
18,592,369 parameters total.
-->

---

# How much covariate signal does real data carry? (the ceiling)

<div class="grid grid-cols-[1.1fr_1fr] gap-8 items-center">
<div>
<HBars k="S32.lift" :labelW="150" />
</div>
<div>

- **Model-free**: donor-grouped folds, AUC against an 8-draw permuted-label null, per tissue × condition × subtype cell
- **Never accuracy vs majority**: imbalanced cells made that metric call stage null and age weak, when both carry signal
- **The encoding costs the covariates nothing**: the M3.5 round trip is within 0.005 AUC of real on all four

</div>
</div>

<!--
S32 — Except on the CNN arm for sex: a CNN over images gets 0.83 AUC on sex where an MLP over decoded vectors gets 0.97.
All four chrY genes share one pixel, and convolution smears a one-pixel signal. That's a representation limit, not a generator one.
Age has rank signal but little absolute signal: ridge regression on real expression beats guessing the median age in only 9 of 17 cells.
-->

---

# Counterfactual: flip one covariate. Does expression move like real data?

<div class="grid grid-cols-[1fr_1.15fr] gap-8 items-center">
<div>

```mermaid {scale: 0.6}
flowchart LR
  N["same noise<br/>(seeded via TF)"] --> A["codes · sex = F"]
  N --> B["codes · sex = M"]
  A --> DA["decode"] --> SH["synthetic shift Δ_syn"]
  B --> DB["decode"] --> SH
  R["real within-cell<br/>shift Δ_real"] --> CMP["cosine(Δ_syn, Δ_real)<br/>‖Δ_syn‖ / ‖Δ_real‖"]
  SH --> CMP
```

- **A classifier can't answer this**: a model that only reproduces the marginal passes TSTR without learning what the covariate does

</div>
<div>

<Heatmap k="S33" :max="1" :decimals="2" />

- **Direction is right for grade, sex and stage.** Noise-corrected, grade ≈ +0.89 and sex ≈ +0.86.
- **Magnitude is undershot everywhere**, which points to overall conditioning strength rather than any single table
- **Grade is learned best despite the worst coverage (27%)**

</div>
</div>

<!--
S33 — Matched pairs: same noise, same codes except one covariate, decoded to genes. Medians over the canonical cells, 64 pairs each.
Age and grade embedding tables grew identically during training (max weight ×5.13 vs ×5.12). Age's weakness is the thin real signal, not starved conditioning.
EXPECT: "Weren't these numbers different last time?" Yes. The first gate seeded only NumPy while the sampler draws noise from TensorFlow, so each arm got fresh noise,
pulling every cosine toward zero. The fixed gate seeds TensorFlow and reports both noise floors. Old values (grade 0.706, sex 0.394) are void.
-->

---

# Sex as the positive control: the chrY pixel

<img src="/figures/rendered/chrY_pixel.png" class="fig" style="max-height: 175px" />
<div class="figcap">Kidney clear-cell carcinoma, channel 0. The circled pixel holds all four chrY genes (RPS4Y1, DDX3Y, KDM5D, EIF1AY), resolved from the VM-built <code>gene_pixel_channel.npy</code>. Numbers give the mean of channels 0–3 there.</div>

<div class="grid grid-cols-[1.1fr_1fr] gap-8 mt-2">
<div>
<DTable k="S34.rows" cols="m:kirc covariate grid|real:>Real|w1:>w = 1.0|w2:>w = 2.0" dense />
</div>
<div>

- **At w = 1** the per-sample chrY distribution matches real, **including the real overlap between the sexes**. At w = 2 it overshoots by 12–25% and erases that overlap: a caricature.
- **The honest weakness**: outside chrY, the per-sample sex signal at w = 1 is weak (probe 0.667 vs 0.930), even though its direction is right (+0.68)

</div>
</div>

<!--
S34 — Four chrY genes land on one uncollided pixel, so a model could ace sex by learning one pixel. That pixel is also the cheapest check that the clinical join is right.
The coordinates are not portable between t-SNE runs — (38,70) in the local artifacts, (36,69) in the VM-built ones; the figure uses the VM layout because every synthetic array was generated in it.
-->

---

# Ordinal covariates, and the guidance decision for M7

<div class="grid grid-cols-[1fr_1.1fr] gap-8 items-start">
<div>

<StatRow k="S35.stats" :cols="3" small />

<LineChart k="S35.stage" :height="220" label-values />

- A **plain lookup table** still learned an ordered stage axis (noise-corrected cosine +0.80) and an ordered, compressed age axis

</div>
<div>

<img src="/figures/existing/umap_A8_kirc_gradegrid_w1.png" class="fig" style="max-height: 150px" />
<img src="/figures/existing/umap_A8_kirc_gradegrid_w2.png" class="fig mt-1" style="max-height: 150px" />
<div class="figcap">kirc grade grids, w = 1 (top) vs w = 2 (bottom). At w = 2 synthetic grade samples separate <em>better</em> than real ones (probe 0.850 vs 0.724) and cover only half the real cloud.</div>

- **The 8-attribute TSTR regression was guidance, not attribute count**: going from w = 2 to 1 shrinks the gaps

</div>
</div>

<!--
S35 — Every earlier comparison changed attribute count and w at once. Run 1 isolated it.
From w = 2.0 to 1.0, TSTR gaps shrink: grade −0.035 → −0.013 (CNN) and −0.060 → −0.013 (MLP); stage and age improve on both arms; the tissue MLP gap falls from −0.055 to −0.017.
Sex on vectors is the one row that gets worse (−0.118 → −0.131).
Stage: synthetic shift 11.3 → 18.1 → 25.7 for 1, 2, 3 steps — ∝ d^0.74 (real d^1.0). Age ∝ d^0.30 (real d^0.90).
-->

---

# Leak-free check: the findings hold with no donor on both sides

<div class="grid grid-cols-[1fr_1fr_0.9fr] gap-5 items-start">
<GapArrows k="S36.rows" field="cnn" title="CNN on images: macro-F1 gap" :min="-0.06" />
<GapArrows k="S36.rows" field="mlp" title="MLP on decoded vectors: macro-F1 gap" :min="-0.14" />
<div>

<DTable k="S36.splits" cols="mode:Split|train:>Train|test:>Test|shared:>Shared donors" dense />

- **Leak ≤ 0.008 everywhere** except age on vectors (+0.040), the attribute where a classifier can recognise a donor
- On images, every gap with signal **widens by 0.002–0.009**. All the moves point the same way, so cite the donor rows.
- **Tissue stays ~6× better than Viñas; condition becomes a tie**

</div>
</div>

<!--
S36 — Leak = real-trained macro-F1 on the Viñas split minus on the donor split (571 shared donors vs 0).
Each change is within ~2× the seed spread, but they all go the same way: seeing test donors' other samples gave the generator a small, real advantage.
MLP grade widens beyond noise, so treat the Viñas-split grade figure as optimistic. The MLP age gap narrows because, under the Viñas split, the real classifier was partly memorising donors.
Reproducibility: 12 of 18 counterfactual contrasts agree within 0.05 cosine on the independent retrain (median |Δ| 0.019). Grade (5/6) and sex (3/4) reproduce; age moves ±0.12 per cell, so keep age claims qualitative.
EXPECT: "Isn't Viñas's number also leaky?" Yes: their split isn't donor-grouped either. So "≈ 6× better on tissue, matches on condition" is the conservative claim.
-->
