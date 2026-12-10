---
theme: default
title: IP3G — Diffusion for Gene Expression Images
info: |
  Advisor presentation. A conditional EDM2 diffusion model on a 16-channel DeepInsight-style
  encoding, compared against IP3G (GTEx, TCGA) and Viñas et al. (RNAseqDB).
  Slide numbering follows the talk guide (S1–S37, appendix A1–A3).
colorSchema: auto
transition: slide-left
mdc: true
lineNumbers: false
drawings:
  persist: false
fonts:
  sans: Public Sans
  serif: Spectral
  mono: JetBrains Mono
  weights: '400,500,600,700'
layout: cover
class: cover-slide
---

<div class="kicker">IP3G · advisor presentation · 2026</div>

# Conditional diffusion for gene-expression images

<p class="lead">On the 16-channel encoding, a conditional EDM2 model beats IP3G on its own measures for GTEx and TCGA. On RNAseqDB, swapping real training data for synthetic costs about a sixth of what it costs with Viñas et al.'s GAN, and the model accepts sex, age, stage and grade as controls.</p>

<ThemedFig src="/figures/rendered/tissue_signatures" img-style="max-height: 150px" class="mt-6" />
<div class="figcap">Tissue signatures (class mean − all-tissue mean), real above synthetic: GTEx, w = 3.</div>

<!--
S1 — Title and thesis. Thesis in one sentence:
a conditional EDM2 diffusion model on a 16-channel image encoding beats IP3G on its own measures for GTEx and TCGA.
On the combined corpus, synthetic data stands in for real training data at about a sixth of the tissue-classification
cost of Viñas et al.'s GAN on a leak-free split, and the same model takes sex, age, stage and grade as controls.

The strip under the title is the whole project in one picture: the red/blue pattern is what makes each tissue
that tissue, and the synthetic row reproduces it.
-->

---
src: ./pages/01-problem.md
---

---
src: ./pages/02-background.md
---

---
src: ./pages/03-literature.md
---

---
src: ./pages/04-encoding.md
---

---
src: ./pages/05-metrics.md
---

---
src: ./pages/06-training.md
---

---
src: ./pages/07-ip3g.md
---

---
src: ./pages/08-guidance.md
---

---
src: ./pages/09-vinas.md
---

---
src: ./pages/10-covariates.md
---

---
src: ./pages/11-close.md
---

---
src: ./pages/99-appendix.md
---
