---
layout: section
---

<div class="kicker">Comparison literature</div>

# RNAseqDB and Viñas et al.

---

# RNAseqDB: GTEx and TCGA through one pipeline

<p class="muted small -mt-2">Wang et al. 2018, Scientific Data · ComBat batch correction per tissue cluster · 52 files</p>

<StatRow k="S5.stats" />

<div class="grid grid-cols-[1.2fr_1fr] gap-8 mt-4">
<div>

- ComBat drops zero-variance genes **separately per cluster**, so the 52 files carry **12 different gene lists**
- We take the **intersection**, which matches Viñas's 18,154 exactly. A zero-filled union would turn "gene X is 0 in every liver sample" into a perfect tissue tell.
- Shipped as linear FPKM. We apply **log2(FPKM+1), clipped at 20**, because the files contain 884 values above 10⁶ (ComBat blow-ups, max 4.8×10¹¹).

</div>
<div>

```mermaid {scale: 0.62}
flowchart TB
  F["52 ComBat files"] --> L["12 gene lists"]
  L -->|"∩ intersection"| G["18,154 genes<br/>(= Viñas)"]
  L -.->|"∪ union, zero-filled"| X["❌ zeros leak tissue"]
  G --> P["log2(FPKM+1), clip 20"]
```

</div>
</div>

<!--
S5 — GTEx and TCGA reprocessed through one pipeline and batch-corrected with ComBat, per tissue cluster. 52 files, 9,147 samples.
ComBat drops zero-variance genes separately per cluster, so the 52 files carry 12 different gene lists. Their intersection is 18,154 genes, which is Viñas's number exactly.
Intersection, not union: zero-filling the union would make "gene X is 0 in every liver sample" a perfect tissue tell.
Shipped as linear FPKM. log2(FPKM+1) and clip at 20: 884 values above 10^6 (ComBat blow-ups, max 4.8×10^11).
-->

---

# Viñas et al. 2022: a conditional GAN directly on expression vectors

<div class="grid grid-cols-[1fr_1fr] gap-8 mt-2">
<div>

- Trained on 75% of RNAseqDB, scored on the **2,287 held-out samples**
- **Their measures:** γ S_dist / S_dend (do synthetic gene–gene distances correlate with real ones?) and **TSTR** with an MLP(64, 64) over 5 runs
- **What we copy:** corpus, gene set, the 75/25 procedure (donor leak included), and their metric code
- **Where we differ:** image encoding, diffusion generator, and macro-F1 as the headline statistic

</div>
<div>

### Their published result

<DTable k="S6.rows" cols="r:|syn:>Synthetic|real:>Real" />

</div>
</div>

<!--
S6 — Conditional GAN directly on expression vectors, trained on 75% of RNAseqDB; scored on the 2,287 held-out samples.
Their measures: γ S_dist and S_dend and TSTR with an MLP(64, 64), 5 runs.
What we copy: corpus, gene set, 75/25 procedure (including its donor leak), their metric code.
Where we differ: image encoding, diffusion generator, macro-F1 as the headline statistic.
-->
