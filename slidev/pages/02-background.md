---
layout: section
---

<div class="kicker">Background</div>

# DeepInsight, IP3G, and the numbers to beat

---

# DeepInsight → IP3G in one picture

<div class="grid grid-cols-[300px_1fr] gap-6 items-center">
<div>
<img src="/figures/existing/tsne_rotated_bbox.png" class="fig" style="max-height: 300px" />
<div class="figcap">t-SNE over <em>genes</em> fixes each gene's pixel. A convex hull and a rotation crop the layout to 128×128.</div>
</div>
<div>

```mermaid {scale: 0.68}
flowchart LR
  T["gene t-SNE<br/>+ hull / rotate"] --> I["128² single-channel<br/>image"]
  I --> G["WGAN-GP<br/>+ InfoGAN"]
  Z["latent code c"] --> G
  G --> S["synthetic image"]
  S --> Q["Q-network<br/>recovers c"]
  Q --> N["each code named<br/>afterwards by<br/>classifier majority vote"]
```

- IP3G finds phenotype codes **without labels**, then names them
- Our `gan/` baseline reproduces the architecture, but every comparison uses **IP3G's own reported numbers**

</div>
</div>

<!--
S3 — t-SNE over genes fixes each gene's pixel; convex hull and rotation crop it to a 128×128 single-channel image.
IP3G: WGAN-GP + InfoGAN; a Q-network discovers phenotype codes without labels; each code is named afterwards by classifier majority vote.
Our GAN baseline in gan/ reproduces this architecture. Use IP3G's reported numbers for comparisons.
-->

---

# The baseline scorecard

<p class="muted small -mt-2">Ravaee et al. 2024, J. Theor. Biol. 577</p>

<DTable k="S4.rows" cols="m:Measure|src:IP3G source|v:Reported value" />

<!--
S4 — Full row values if asked:
CNN on real GTEx images (Table B.7): acc 0.919 · prec 0.942 · rec 0.905 · F1 0.923 (kNN acc 0.89).
CNN on real TCGA images (Table 3): acc 0.930 · prec 0.941 · rec 0.927 · F1 0.934 (kNN acc 0.92).
Generated-image confidence GTEx: Table 4 (30 tissues printed) IP3G mean 91.8; WGAN-GP per tissue 88.1.
TCGA: 22 phenotypes above 0.7 confidence (Fig. 8 / C.15).
Augmentation (Table 5): TCGA CNN 0.88 → 0.94, SVM 0.91 → 0.92 · GTEx CNN 0.81 → 0.87, SVM 0.89 → 0.90.
ARI/NMI (Table 6): TCGA 0.64 / 0.63 · GTEx 0.80 / 0.85.
EXPECT: Why not Tables 5 and 6? Table 6 scores unsupervised discovery, which a label-conditioned model doesn't do. Table 5 needs a split held out while the generator trains. GTEx has no label file for the split helper yet, so the GTEx generator trained on the full corpus, the same as IP3G's GAN.
-->
