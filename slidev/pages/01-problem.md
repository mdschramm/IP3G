---
layout: default
---

# Generate realistic, conditioned expression profiles from real data

<div class="grid grid-cols-[1fr_1.1fr] gap-8 mt-1">
<div>

- **Why:** to augment rare classes, share data without patient records, and benchmark classifiers
- Expression vectors have no spatial structure, yet the strongest generators are image models. A **DeepInsight-style layout** gives the data a structure those models can use.
- **Three things to show:** class fidelity, distributional fidelity, usefulness as training data

</div>
<div>
<DTable k="S2.corpora" cols="name:Corpus|samples:>Samples|classes:Classes|vs:Compared against" dense />
</div>
</div>

```mermaid {scale: 0.6}
flowchart LR
  A["GTEx · TCGA · RNAseqDB<br/>log2 expression"] --> B["gene t-SNE layout<br/>fixes each gene's pixel"]
  B --> C["128×128×16 image"]
  C --> D["EDM2 U-Net<br/>conditioned"]
  D --> E["synthetic image"]
  E --> G1["CNN fidelity<br/>IP3G protocol"]
  E --> F["decode → genes"]
  F --> G2["γ S_dist · TSTR<br/>Viñas protocol"]
  F --> G3["counterfactual<br/>covariate shifts"]
  classDef ours fill:#2B4C9B,color:#fff,stroke:#2B4C9B
  class C,D ours
```

<!--
S2 — Goal: synthetic RNA-seq profiles conditioned on phenotype and covariates.
Expression vectors have no spatial structure; the strongest generators are image models. DeepInsight-style encoding gives the data
a layout those models can use. Three things to show: class fidelity, distributional fidelity, usefulness as training data.

The diagram is the road map for the rest of the talk; the two filled boxes are what's new here.
GTEx genes: 39,728 after filter. TCGA: same gene rows as GTEx (byte-identical Xena Toil recompute). RNAseqDB: 18,154.
-->
