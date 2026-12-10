---
layout: section
---

<div class="kicker">Core part 1</div>

# Training the diffusion model

---

# EDM formulation

<div class="grid grid-cols-[1fr_1.1fr] gap-8">
<div>

- Additive noise $x + \sigma\varepsilon$ with $\ln\sigma \sim \mathcal N(-1.77,\ 1.2^2)$, centred on the measured $\sigma_\text{data} = 0.171$ (RNAseqDB 0.176)
- Preconditioning makes the network predict a residual with **unit-weight target at every σ**:

$$
D_\theta(x;\sigma) = c_\text{skip}(\sigma)\,x + c_\text{out}(\sigma)\,F_\theta\big(c_\text{in}(\sigma)\,x;\ c_\text{noise}(\sigma)\big)
$$

- EDM2 loss with a learned per-σ log-variance · **40-step Heun ODE** sampler · classifier-free guidance

</div>
<div>
<img src="/figures/existing/diffusion_noise_journey_sample_100.png" class="fig" />
<div class="figcap">The forward process on a real GTEx image, from σ = 0 to σ = 5 (channel 0).</div>

<img src="/figures/extracted/gtex_axis1_1.png" class="fig mt-3" style="max-height: 150px" />
<div class="figcap">EDM2 loss and the warmup–cosine LR over the full 30k-step GTEx run.</div>
</div>
</div>

<!--
S15 — Additive noise x + σε; ln σ ~ N(−1.77, 1.2), centred on the measured σ_data = 0.171 (RNAseqDB 0.176).
Preconditioning c_skip, c_out, c_in, c_noise: the network predicts a residual whose target has unit weight at every σ.
EDM2 loss with a learned per-σ log-variance; 40-step Heun ODE sampler; classifier-free guidance.
Note the loss curve is flat from ~step 7,500 — training loss says nothing about sample quality (appendix A1).
-->

---

# What failed first, and the magnitude-preserving fix

<div class="grid grid-cols-[230px_1fr] gap-6">
<div>
<img src="/figures/existing/run1_step35000.png" class="fig" style="max-height: 200px" />
<div class="figcap">Run 1 at step 35,000: saturated output, no structure.</div>
<StatRow k="S16.stats" :cols="2" small />
</div>
<div class="text-tight">

- Activation magnitudes grew unchecked, and then **FP16 GroupNorm failed numerically**: at magnitude ≈5,000 the FP16 step is ≈5, so deviations from the mean round to zero
- A **magnitude explosion**, not a gradient explosion: gradients were already clipped (clipnorm 1.0)

<div class="text-xs">

| EDM2 component | What it does |
|---|---|
| MPConv2D / MPLinear | each filter renormalized to unit norm every forward pass |
| MPSiLU | SiLU ÷ 0.596 preserves variance |
| MP residual | $((1-t)x + t h)/\sqrt{(1-t)^2+t^2}$, $t = 0.3$ |
| QK-norm attention | caps logits whatever the weight scale |
| Isolated log-var head | branches from σ only |
| Precision guards | FP32 GroupNorm + EMA · activation clip ±256 |

</div>
</div>
</div>

<!--
S16 + S17 merged.
Run 1: 117M parameters for ~8k images (≈14,700 params per image vs ~700 for CIFAR-10 DDPM); no structure by step 37,500.
Mean activation 4.2 → 23.6, loss 0.09 → 0.248 by step 1,600.
FP16 GroupNorm: at magnitude ≈5,000 the FP16 step is ≈5, so deviations from the mean round to zero and the block outputs ≈2x, cascading.
Result: loss scale held at 32,768 through the final 30k-step runs — no overflow.
Figures for the activation magnitudes live in vault notes "2026-05-26 Activation Magnitude Spikes" and "2026-05-07 Run 1-3 History" (not yet pulled into the deck).
-->

---

# Fitting the model to gene images

```mermaid {scale: 0.85}
flowchart LR
  M["occupancy mask"] -->|"① added to first features<br/>(no bias → empty pixels add 0)"| U
  X["noisy image x_σ"] --> U["U-Net [32, 64, 128, 256]<br/>attention at 16² only<br/>AdaGN, zero-init modulation"]
  U -->|"② × mask"| O["denoised output"]
  O -->|"③ loss on occupied pixels only"| L["EDM2 loss"]
```

<StatRow k="S18.stats" class="mt-6" />

<!--
S18 — Occupancy mask enters three places: added to the first features (no bias, so empty positions add exactly zero), multiplied into the output, and restricting the loss to occupied positions.
Right-sized U-Net: channels [32, 64, 128, 256], attention only at the 16×16 bottleneck, AdaGN with zero-initialized modulation.
30,000 steps × batch 32 on a Tesla T4, mixed FP16; ≈8.2–8.5 h per run.
-->

---

# Injecting covariates: flat labels vs factorized conditioning

<div class="grid grid-cols-[1.3fr_1fr] gap-6 items-center">
<div>

```mermaid {scale: 0.75}
flowchart LR
  subgraph F["RNAseqDB · factorized (A = 8)"]
    direction TB
    a1["tissue · 15"] & a2["condition · 2"] & a3["subtype · 20"] & a4["source · 2"] & a5["sex"] & a6["age"] & a7["stage"] & a8["grade"]
  end
  F -->|"each with its own null token<br/>Σ / √A"| C["+ time embedding"]
  G["GTEx / TCGA · one flat label<br/>54 or 34 classes"] --> C
  C --> B["AdaGN in every U-Net block"]
```

</div>
<div>

- Each attribute is **dropped independently** during training, so partial prompts ("lung, tumor, any subtype") are trained for and guidance works per attribute
- **5% of rows drop every attribute at once**: independent dropout alone almost never reaches the all-null row that CFG needs
- Guidance scale **does not transfer**: w = 1 for RNAseqDB, w = 3 for GTEx. *Measured next.*

</div>
</div>

<!--
S19 — GTEx and TCGA: one flat label embedding (54 or 34 classes), added to the time embedding.
RNAseqDB: factorized conditioning, one embedding table per attribute (tissue 15, condition 2, subtype 20), each with its own null token. Combined, added to the time embedding, fed to every block through AdaGN.
A=8 changes (also S20): divide by √A not A, so the conditioning signal doesn't shrink against the time embedding (4→8 would have cost 29% of it);
uncond_rate 0.05 — rows with ≥ A−1 of A nulled occur ~3,550 times per 30k-step run at A=4 but 0.7 times at A=8.
Guidance: w = 1.0 best for RNAseqDB's coarse 15 tissues; GTEx's fine-grained 54 tissues are reported at w = 3.0. The two were tuned on different metrics; S28a–S28e measure the trade-off directly.
-->
