---
theme: default
title: Diffusion IP3G — 10-minute talk
info: |
  Condensed 10-minute version of the advisor deck (slides.md). Same components and
  data/talk.json: keys prefixed C are specific to this deck, S keys are shared.
  Run: npx slidev condensed.md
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

<div class="kicker">IP3G · 10-minute talk · 2026</div>

# Conditional diffusion for gene-expression images

<p class="lead">More tissue classes, mapped back to real gene vectors, with donor covariates as controls. Compared against IP3G on GTEx and TCGA, and Viñas et al. on RNAseqDB.</p>

<ThemedFig src="/figures/rendered/tissue_signatures" img-style="max-height: 150px" class="mt-6" />
<div class="figcap">Tissue signatures (class mean − all-tissue mean), real above synthetic: GTEx, w = 3.</div>

<!--
~10 s. One sentence: a class-conditioned diffusion model on a 16-channel gene image produces more classes than IP3G,
decodes back to gene vectors, and accepts covariates.

blues vs reds: 
	- red + blue -
	- ligher higher magnitude, dark center
	- not all-tissue mean, just mean across 7 shown tissues
-->

---

# IP3G: turn expression vectors into images, then use an image GAN

<div class="grid grid-cols-[300px_1fr] gap-6 items-center">
<div>
<img src="/figures/existing/tsne_rotated_bbox.png" class="fig" style="max-height: 290px" />
<div class="figcap">t-SNE over <em>genes</em> fixes each gene's pixel; a hull and rotation crop the layout to 128×128.</div>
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

- **Goal:** synthetic expression profiles per tissue or cancer type, for augmentation and data sharing
- InfoGAN finds phenotype codes **without labels**, then names them by majority vote
- **Scored by a CNN's confidence** on the generated images (Table 4, Fig. 9 GTEx; Fig. 8 TCGA)

</div>
</div>

<!--
~45 s (trim target). Ravaee et al. 2024, J. Theor. Biol.
DeepInsight-style layout: t-SNE over genes fixes each gene's pixel. IP3G trains a WGAN-GP with an InfoGAN code;
the Q-network makes each code recoverable from the image, so codes become phenotypes without labels.
Each code is named after the fact by the classifier's majority vote over its samples.
-->

---

# Three objectives

<div class="grid grid-cols-3 gap-5">
<div class="panel">

### 1 · More classes

<StatRow k="C2.coverage" :cols="1" small />

<p class="small">Label-conditioned generation: every class can be requested, so none depends on an unsupervised code happening to find it.</p>

</div>
<div class="panel">

### 2 · Back to genes

<StatRow k="C2.reversible" :cols="2" small />

<img src="/figures/rendered/encoding_channels.png" class="fig" style="max-height: 95px" />

<p class="small">IP3G's single channel can't be inverted; what's needed downstream are <b>genes</b>, not images. 16 channels give each gene its own slot.</p>

</div>
<div class="panel">

### 3 · Covariates

<DTable k="S20.rows" cols="c:Covariate|levels:Levels|cov:>Coverage" dense />

<p class="small">Donor-level facts injected into the same conditioning path as tissue.</p>

</div>
</div>

<!--
~1 min.
1. IP3G's Fig. 9 gives a confident code to only 35 of 54 GTEx tissues; TCGA 22 of 33. The rest are never produced.
2. At 128×128×1, 96.8% of genes share a pixel, so the image can't be decoded back to a gene vector. Ours: rank genes per pixel,
   top 15 get their own channel, overflow averaged in channel 15. Round trip: 99.928% of genes exact (13 of 18,154 lossy on RNAseqDB).
   Caveat if asked: synthetic decoded vectors have fewer exact zeros (3% vs 6.5%).
3. Sex, age (decade), stage, grade — joined from three clinical tables. Results are a teaser on the last slide.


 1. Added to the first layer (diffusion/diffusion_model.py:741)
  - The mask is passed into the network as a fourth input, alongside the noisy image, the noise level and the class label.
  - A 1×1 convolution turns it into feature maps, which are added to the first layer's features.
  - That convolution has no bias, so a 0 slot adds exactly nothing and a 1 slot adds a learned signal.
  - The effect is that every layer can tell real gene slots from empty ones. Without this, an empty slot and a gene that happens to be
    near zero look the same.

  2. Multiplied into the output (diffusion_model.py:817)
  - The network's prediction is multiplied by the mask, slot by slot.
  - Whatever it predicts at an empty slot is multiplied by 0, so the output there is always exactly 0.
  - The model can't put values in empty slots even by accident.

  3. Excluded from the loss (diffusion/diffusion_train.py:185)
  - The per-slot error is multiplied by the mask, summed, and divided by the number of occupied slots rather than all 262,144.
  - Empty slots contribute 0 error and don't count toward the average.
  - So the loss is the average error over real gene slots only. The 85% of slots that are structurally empty don't dilute it, and the
    model gets no credit for "predicting" zeros there.
  - One related detail: the noisy training input is also multiplied by the mask before it enters the model (:171), so the model never sees
    noise in empty slots.

  4. Reapplied after every sampler step (diffusion/diffusion_edm_sample.py:118, 149, 160, 163)
  - Generation starts from random noise, and that noise is masked first, so it only exists in occupied slots.
  - Each Heun step is an update of the form x ← x + step × slope. After each update, x is multiplied by the mask again, once after the
    Euler half-step and once after the correction.
  - The final image is masked once more after clipping.
  - This is a safeguard. Numerical drift or the guidance arithmetic can't leave non-zero values in empty slots, so decoding only ever
    reads slots that correspond to a gene.
-->

---

# Encode: rank genes by tissue ANOVA, one gene per channel slot

<img src="/figures/rendered/encoding_structure.png" class="fig" style="max-height: 245px; margin: 0 auto" />

<div class="grid grid-cols-[1.1fr_1fr] gap-6 mt-2 items-center">
<div>

```mermaid {scale: 0.5}
flowchart LR
  P["genes sharing<br/>pixel (x, y)"] --> R["rank by ANOVA F<br/>across tissues"]
  R -->|"ranks 1–15"| C["channels 0–14<br/>one gene each · exact"]
  R -->|"rank 16+"| O["channel 15<br/>average of the rest"]
  C --> S["per-channel max<br/>scaling → [0, 1]"]
  O --> S
```

</div>
<div class="small">

- $F = \frac{\text{between-tissue variance}}{\text{within-tissue variance}}$ per gene; the most discriminative gene at each pixel gets channel 0
- **The same images train the CNN and the diffusion model**
- **85% of the 262,144 slots hold no gene.** These structural zeros are masked, never generated: added to the first layer (no bias), multiplied into the output, excluded from the loss, re-applied after every sampler step

</div>
</div>

<!--
- 28 of the pixels have exactly 1 gene mapped and don't do avg (hence why 387 differs from 415)

~1 min. compute_gene_importance_order (preprocessing/image_preprocessing.py): one-way ANOVA F per gene across the 54 tissues.
At each pixel, genes are placed in descending F: channel 0 is the most discriminative, so the channels the model sees most
densely carry the most tissue signal. Channels thin out fast (8,581 → 105 positions). The median-F curve rises again in the
deepest channels because only crowded pixels reach them, and crowded pixels are more discriminative (S7 finding).
Overflow genes (channel 15) are the least informative at their pixel, median F 52.
85% of the 128×128×16 tensor is structurally empty. Without the mask the model would spend capacity (and loss) predicting zeros,
and noise added there would leak into neighbours through convolutions.
-->

---

# Decode: every gene has an address, so the round trip is nearly lossless

<div class="grid grid-cols-[1.3fr_1fr] gap-6">
<div>

$$
\hat g = \text{image}\,[\,p_x(g),\ p_y(g),\ c(g)\,] \times \text{scale}[\,c(g)\,]
$$

<p class="small -mt-2">One gather with the saved gene → (pixel, channel) map. <b>Same function for real and synthetic images.</b> A real image is checked gene by gene against the sample it came from (below); a synthetic image has no source sample, so it is checked as a population (Viñas slides).</p>

<img src="/figures/existing/reconstruction_fidelity.png" class="fig" style="max-height: 175px" />
<div class="figcap">GTEx real → image → real: channels 0–14 return at r = 1; only the 387 genes sharing a channel-15 slot are averaged.</div>

</div>
<div>

<img src="/figures/rendered/training_loss.png" class="fig" style="max-height: 165px; margin: 0 auto" />

$$
\mathcal L = \frac{1}{N_\text{occ}}\sum_{\text{occupied}} \Big(\tfrac{\lVert F_\theta - F^\star\rVert^2}{e^{u(\sigma)}} + u(\sigma)\Big)
$$

<div class="small">

- Diffusion training loss, GTEx: **masked** to occupied slots; negative because of the learned log-variance $u(\sigma)$
- Flat from ~7.5k of 30k steps. It scores **one denoising step**, not finished samples, so sample quality is measured directly: fidelity, γ, TSTR

</div>
</div>
</div>

<StatRow k="C3.decode" :cols="5" small />

<!--
~1 min. reconstruct_gene_vectors (preprocessing/gene_vector_reconstruction.py): image[:, px, py, ch] * channel_scales[ch], vectorised.
Lossy only where 2+ genes share the overflow slot at one pixel: 387 of 39,728 GTEx genes (the 28 alone in channel 15 are exact);
13 of 18,154 on RNAseqDB. Those overflow genes keep about half their variance (mean R² ≈ 0.5), 99.5% of total variance overall.
The round trip leaves Viñas's own metrics unchanged: γ S_dist 0.99996, TSTR macro-F1 0.9531 vs 0.9546 on raw vectors — this is the
ceiling every synthetic result is read against.
Known limitation if asked: overflow pairs are not co-expressed (r = 0.053), because channels are assigned by importance, not correlation.
Decoded synthetic data has fewer exact zeros than real (3% vs 6.5%): a continuous model fills the point mass at zero.
Loss panel, if asked: each step noises a real image at one random σ and scores a single denoise. Generation chains many of those
from pure noise, with guidance, so a flat loss means the one-step task stopped improving, not that samples are good — hence the sample metrics.
-->


---

# How a class enters the model

<div class="grid grid-cols-[1.35fr_1fr] gap-6 items-center">
<div>

```mermaid {scale: 0.95}
flowchart LR
  C["tissue label c<br/>54 GTEx · 34 TCGA"] --> E["label embedding<br/>(256-d)"]
  N["null token ∅<br/>10% of training rows"] -.-> E
  S["noise level σ"] --> T["time embedding"]
  E --> P(("+"))
  T --> P
  P --> A["AdaGN scale + shift<br/>in every U-Net block"]
  X["noisy image x"] --> U["U-Net<br/>[32, 64, 128, 256]<br/>18.6M params"]
  M["occupancy mask"] --> U
  A --> U
  U --> F["F(x; σ, c)"]
```

</div>
<div>

- The label is **not** an input channel: it **modulates every block's normalization** (AdaGN), the same way σ does
- **Label dropout** swaps c for a null token in 10% of rows, so **one network learns both** F(x; σ, c) and F(x; σ, ∅). Guidance needs both.
- The occupancy mask from the encoding slide rides along as a fourth input

</div>
</div>

<!--
AdaGN? adaptive group normalization injects conditional information into U-net blocks
	1. normalize spatial features within channel groups
	2. scale and shift using learned parameters from conditional embedding. ADAGN(h,y) = y_s x GroupNorm(h) + y_b



~30 s (trim target). RNAseqDB uses the factorized version of the same path: one embedding table per attribute
(tissue, condition, subtype, source, sex, age, stage, grade), each with its own null token, summed and divided by √A.
That is how covariates get in — same mechanism, more tables.
-->

---

# EDM: the denoiser is a weighted average of its input and the network

<div class="grid grid-cols-[1fr_1.15fr] gap-6">
<div>

$$
D_\theta(x;\sigma) = \underbrace{c_\text{skip}(\sigma)}_{\sigma_d^2/(\sigma^2+\sigma_d^2)}\,x \;+\; \underbrace{c_\text{out}(\sigma)}_{\sigma\sigma_d/\sqrt{\sigma^2+\sigma_d^2}}\,F_\theta(c_\text{in}x;\ \sigma, c)
$$

<LineChart k="C4.weights" xk="C4.x" x-title="noise level σ (log scale)" :height="210" />

- **Low σ:** trust the input, the net adds a small correction. **High σ:** the input is noise, the net's prediction is the answer.
- Training loss $\lVert D_\theta(y+\sigma\varepsilon) - y\rVert^2$ is scaled so **every σ has unit-weight targets**

</div>
<div>
<img src="/figures/rendered/edm_decomposition.png" class="fig" />
<div class="figcap">One real GTEx lung sample noised to four σ (channel 0). Numbers under the middle columns are c_skip and c_out. At σ = 0.05 D is almost all input; at σ = 2.5 it is almost all network.</div>
</div>
</div>

<!--
F_θ there is the U-Net, and it is the same F_θ that appears in slide 5's loss. D is not trained directly. D is a fixed blend of the
  noisy input and whatever F outputs.
  F* is the target for F, derived from D's target. We want D to output the clean image y. Set D = y and solve for F:
    F* = (y − c_skip·x) / c_out


~1 min. σ_data = 0.171, the measured std of occupied pixels. The two weights cross at σ = σ_data.
c_out is plotted divided by σ_data so both share a 0–1 axis.
Sampling: 40-step Heun ODE from σ = 80 to 0, applying D at every step.
EDM2 adds magnitude-preserving layers and a learned per-σ log-variance; not needed for this talk.
-->

---

# Classifier-free guidance: one dial for the class signal

<div class="grid grid-cols-[0.85fr_1.25fr] gap-6 items-center">
<div>

$$
\tilde F = F(x;\sigma,\varnothing) + w\,\big(F(x;\sigma,c) - F(x;\sigma,\varnothing)\big)
$$

- **w = 0**: unconditional, any tissue
- **w = 1**: the conditional model as trained
- **w > 1**: extrapolate *past* the conditional, along "class minus average"
- Same starting noise in every column: only w changes

</div>
<div>
<ThemedFig src="/figures/rendered/guidance_interp" />
<div class="figcap">Top: one sample, same noise, only w changes. Below: region mean − mean of four brain regions, 16 samples per cell. "CNN k/16" = samples the tissue classifier labels as the prompted region. At w = 0 the label is ignored: both rows are unconditional samples from all of GTEx, mostly non-brain, so they sit far from the brain baseline. Putamen climbs to 16/16; Substantia nigra never gets past 6.</div>
</div>
</div>

<!--
~1 min. Guidance pushes along (conditional − unconditional), i.e. away from the all-tissue average,
not away from the nearest neighbouring class. That distinction comes back on the brain slide.

Why w = 0 is so intense.
  - The four brain regions in the baseline make up under 5% of the training samples. An unconditional batch of 16 is therefore mostly
    lung, blood, muscle, skin and similar tissues, plus maybe one brain sample.
-->

---

# Three corpora, two baselines

<DTable k="S2.corpora" cols="name:Corpus|samples:>Samples|classes:Classes|genes:Genes|vs:Compared against" dense />

<img src="/figures/extracted/sample_grid.png" class="fig mt-4" style="max-height: 230px; margin: 0 auto" />
<div class="figcap" style="text-align: center">Synthetic TCGA samples, one per cancer type (channel 0). Every corpus shares this layout: the t-SNE fixes each gene's pixel.</div>

<!--
~30 s (first slide to fold into the next one if over time).
GTEx and TCGA: one flat label, compared against IP3G with IP3G's own protocol (frozen CNN, matched to their Table 2).
RNAseqDB: GTEx + TCGA through one pipeline, factorized labels, compared against Viñas et al. with their metrics.
-->

---

# vs IP3G: more classes, and more of them faithful

<div class="grid grid-cols-2 gap-8">
<div>
<BarCompare k="C7.gtex" :decimals="1" />
<p class="small">Sign test, 35 shared tissues: 18 higher · 8 lower · 9 tied</p>
</div>
<div>
<BarCompare k="S28.chart" :decimals="1" />
<p class="small">Sign test, 22 shared types: <N k="S28.sign" /></p>
</div>
</div>

- **B** = classes both produce · **C** = only diffusion produces · **A** = all classes, IP3G's missing ones scored 0%. *A is our framing, not a number IP3G reports.*
- **Not the same metric:** IP3G's confidence (Eq. 6) checks agreement with a code's own majority label; our fidelity checks the **prompted** label, 100 samples per class at w = 3

<!--
~1.25 min. GTEx numbers: fine-tuned checkpoint, run of 2026-09-13 (S23/S25). Mean fidelity over all 54 = 89.9%.
TCGA: losses are anatomically adjacent pairs (Rectum → Colon 0%, Kidney chromophobe → clear-cell 54%, Cholangiocarcinoma → Liver 24%).
EXPECT "Is your fidelity their confidence?" No; ours is stricter, see second bullet.
-->

---

# Where IP3G wins: neighbouring brain regions

<div class="grid grid-cols-[0.9fr_1fr_0.9fr] gap-5">
<div>

<Heatmap k="S28d" only="0" delta dense />

</div>
<div>

<DTable k="C8.ceiling" cols="t:Tissue|real:>CNN on real|ours:>Ours w=3|ip3g:>IP3G" dense />
<p class="figcap">"CNN on real" = the scoring CNN on real samples (train + val, so an upper bound). IP3G = Table 4; — = not in Table 4.</p>

</div>
<div class="small">

- On Table 4's 7 brain regions: **IP3G 86.5 vs ours 76.7**
- **InfoGAN maximizes how much the code reveals about the image** → mode-seeking, **prototypical** samples that are easy to classify
- Diffusion at w = 1 **covers the real spread**, including where real regions overlap
- **The ruler is short:** the CNN gets Substantia nigra right on only 63% of *real* samples
- **Selection:** in Fig. 9 IP3G produces only 6 of 13 brain regions; the 7 it misses have no score

</div>
</div>

<!--
~1.5 min. Left: version of the guidance heatmap (sweep run, fidelity at w = 1…5 and the change).
Brain gains +31 points from w = 1 to 5; everything else +6. Putamen 14 → 94%, past the CNN's 83% on real Putamen:
guidance makes samples *easier to classify than real data* — the same trade InfoGAN makes implicitly.
Three never move (Substantia nigra, plus GE junction and Ectocervix outside the brain): three of the four classes
the CNN handles worst on real data. Guidance amplifies (cond − uncond); with no learned difference from the neighbour,
there is nothing to amplify.
Table uses the 2026-09-13 run; heatmap uses the sweep run; they differ by sampling noise (e.g. Ectocervix 1% vs 0%).
-->

---

# Metrics reward different things, and guidance trades between them

<div class="grid grid-cols-3 gap-4">
<LineChart k="S28b.fidelity" xk="S28b.w" x-title="guidance scale w" :height="230" />
<LineChart k="S28b.tstr" xk="S28b.w" x-title="guidance scale w" :height="230" />
<LineChart k="S28b.sdist" xk="S28b.w" x-title="guidance scale w" :height="230" />
</div>

<div class="grid grid-cols-2 gap-6 mt-2 small">
<div class="panel">

**Per-sample sharpness** · CNN fidelity, IP3G confidence: "does each sample land inside its class?" Sharpening **helps**.

</div>
<div class="panel">

**Whole-distribution match** · γ S_dist, TSTR (Viñas): "does the synthetic set have the real spread?" Sharpening **hurts**.

</div>
</div>

<p class="small mt-2">So <b>w is chosen per metric</b>: w = 3 for the IP3G comparison, w = 1 against Viñas.</p>

<!--
The coefficient S_dist
 measures whether the pairwise distances between genes from the real data are correlated with those from the synthetic data.

~1 min. GTEx, one checkpoint, six w. From w = 1 to 5: fidelity 79.9 → 91.8%, TSTR macro-F1 0.781 → 0.618, S_dist 0.802 → 0.758.
Each extra fidelity point costs 25× more TSTR F1 at w = 4 than at w = 1.
This is the same axis as the brain slide: IP3G's confidence is a sharpness metric.
-->

---

# vs Viñas (1/2): decoded gene vectors match the real distribution

<div class="grid grid-cols-[1fr_1.1fr] gap-8 items-start">
<div>

<HBars k="S29.ratio" :labelW="140" />

<DTable k="S29.rows" cols="m:RNAseqDB, 2,287 test samples|sdist:>γ S_dist|sdend:>γ S_dend" dense />

<p class="small">Gene vectors against gene vectors: our images are <b>decoded back to 18,154 genes</b> before scoring.</p>

</div>
<div>

<img src="/figures/rendered/rnaseqdb_real_vs_synth.png" class="fig" style="max-height: 200px" />

<StatRow k="S31.stats" :cols="2" small />

</div>
</div>

<!--
The bound is the S_dist score that two sets of real samples get against each other. Two different groups of real samples never match
  perfectly, because each is a finite sample, so a synthetic set can't be expected to score 1.0 either. The bound is the realistic ceiling:

  1. Shuffle the real samples and split them into two disjoint halves.
  2. Score half A against half B with exactly the same S_dist code used for real vs synthetic.
  3. Repeat with 5 random splits, then report the mean and standard deviation: 0.9710 ± 0.0028.

 1. Split: RNAseqDB is split the same way as in Viñas: 6,860 training samples and 2,287 test samples. The diffusion model only trained on
     the 6,860.
  2. Labels: each real test sample has 8 label values: tissue, condition, subtype, source, sex, age, stage and grade. Each set of 8 labels
     is used once as the conditioning for one synthetic sample. Only the labels are used, never the expression values. That way the
     synthetic set has exactly the same mix of tissues, tumor/normal status and other attributes as the real test set. Otherwise S_dist
     would partly measure a difference in that mix rather than sample quality.
  3. Sampling: each sample starts from random noise and runs 40 denoising steps with guidance w = 1.0, using the model's EMA checkpoint.
  4. Decode: each image is decoded back to 18,154 gene values.
  5. Score: both sets are standardized with the real data's per-gene mean and standard deviation. S_dist and S_dend are then computed
     across all 18,154 genes.

~1 min. γ S_dist = correlation of real and synthetic gene–gene distance matrices, Viñas's own code.
Read against each method's real-vs-real bound: ours 0.9528 / 0.9710 = 0.981; Viñas 0.920 / 0.947 = 0.971.
Absolute numbers differ in sample count and gene set, so lead with the ratio.
Decoded realism: per-gene means r = 0.9999, stds 0.981. Exception: a continuous model fills the point mass at zero
(3% exact zeros vs 6.5% real) — on the next-steps list.
-->

---

# vs Viñas (2/2): synthetic data as a stand-in for real training data

<div class="grid grid-cols-[1.3fr_1fr] gap-8 items-center">
<div>
<HBars k="S30.gaps" :labelW="270" />
</div>
<div>

- **TSTR:** train on synthetic, test on real, minus the same classifier trained on real
- **Tissue gap 3–6× smaller than Viñas.** The MLP row uses their classifier on decoded vectors, so **the generator is the only difference**
- **Tumor vs normal:** <N k="S30.condition" />
- Donor split: no donor on both sides, the conservative row
- Viñas reported: tissue AUC / F1 0.988 / 0.922 synthetic vs 0.999 / 0.986 real

</div>
</div>

<!--
~1 min. Tissue macro-F1 gap: ours CNN on images −0.011, ours MLP(64,64) on decoded vectors −0.021, Viñas GAN −0.064,
encoding ceiling −0.0015. Say "matches" on condition, not "beats".
EXPECT "Your real-trained F1 is below theirs": they most likely report weighted F1; compare gaps, not absolutes.
-->

---

# Takeaways and next

- **vs IP3G:** every class on request, and more of them faithful (GTEx 89.9% across 54, TCGA 92.1% across 33). IP3G is sharper on the brain regions it does produce: a sharpness-versus-coverage trade
- **vs Viñas:** decoded gene vectors match the real distribution, and replace real training data at a fraction of the GAN's cost
- **Next, covariates:** sex, age, stage and grade are already conditioning inputs. The sex control works (below). The open question is how to score covariates whose real signal is weaker.

<img src="/figures/rendered/chrY_pixel.png" class="fig mt-3" style="max-height: 230px; margin: 0 auto" />
<div class="figcap" style="text-align: center">Kidney (KIRC), female vs male: real, synthetic w = 1, w = 2. The circled chrY pixel separates sex at 99.5% on real data, and the model reproduces it.</div>

<!--
~45 s. Covariate scoring is unsettled: measure the real-data ceiling first (AUC lift over a permuted null),
then ask whether flipping one covariate moves expression the way real data does (shared-noise counterfactual).
Sex is the positive control; chrY-excluded cosine is the real test.
Other next steps: exact-zero point mass; brain conditioning (factorized brain group + region, or per-class w).
-->

---
layout: section
---

<div class="kicker">Appendix · not presented</div>

# Backup

---

# A · GTEx per-tissue fidelity at w = 3

<StatRow k="S23.stats" />

<SortedColumns k="S23.fidelity" title="Per-tissue fidelity at w = 3, sorted (100 samples each)" :annotate="8"
  :groups="[{ k: 'S23.brain', tone: 'warn', name: '13 brain regions' }, { k: 'S23.finetuned', tone: 'bad', name: '4 fine-tuned in later' }]" />

---

# B · All 30 Table 4 tissues vs IP3G and WGAN-GP

<div class="grid grid-cols-[1.1fr_1fr] gap-8">
<div>
<BarCompare k="S24.chart" :decimals="1" />
<DTable k="S24.rows" cols="m:Same 30 tissues|mean:>Mean|median:>Median|ge90:>≥ 90%" dense class="mt-2" />
</div>
<div>

- **Sign test vs IP3G:** <N k="S24.sign_ip3g" /><br/>**vs WGAN-GP:** <N k="S24.sign_wgan" />
- Brain is where IP3G is relatively strongest: 86.5 against our 76.7

</div>
</div>

---

# C · Rare tissues (4–9 real samples)

<img src="/figures/rendered/rare_tissue.png" class="fig" />

<DTable k="S27.rows" cols="t:Tissue|n:>n real|before:>Before|after:>After fine-tune" dense />

---

# D · Model size and training cost vs Viñas

<div class="grid grid-cols-2 gap-8 mt-2">
<div>
<HBars k="C9.params" :labelW="220" />
</div>
<div>
<HBars k="C9.time" :labelW="250" />
</div>
</div>

- **Viñas is a 3-layer MLP** (71 → 256 → 256 → 18,154 genes); 98% of its generator sits in the last layer. **Ours is a 2× larger U-Net** over 128×128×16 images.
- \* Viñas time: their exact update rule (5 critic + 1 generator step per batch) timed on a laptop GPU, 17.8 s per epoch; it early-stops on a test-set γ score, so the epoch count is unknown. Our time is a measured T4 run.
- **Sampling is the bigger gap:** one MLP forward pass per Viñas sample vs ~80 guided U-Net evaluations (40 Heun steps) per ours

<!--
Counts: Viñas generator summed from their released checkpoint (4,749,868); critic rebuilt from their make_discriminator (4,715,587). Ours 18,589,041.
Hardware caveat: the laptop GPU ran our U-Net ~60x slower than the T4, so Viñas's laptop timing is likely an upper bound on a T4.
Their early stopping selects on gamma against x_test, the same set they then report on.
-->
