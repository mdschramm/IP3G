# Diffusion Model Architecture

Conditional image generation on 128×128 GTEx gene expression images (16 channels by
default; resolution and channel count are both configurable — see
`preprocessing/artifact_paths.py`).
54 tissue/disease classes + 1 unconditional token for classifier-free guidance.
Architecture family: EDM2 (Karras et al. 2023) U-Net with magnitude-preserving (MP) layers.

---

## 1. EDM Preconditioning and Loss Target

*Source: `diffusion_utils.py:prepare_batch_conditional_edm`, `diffusion_train.py:train_step`*

### Forward process

Additive noise — not the DDPM multiplicative mixture:

```
x_t = x_0 + σ·ε,    ε ~ N(0, I)
```

At training, σ is drawn from a truncated log-normal:

```
ln(σ) ~ N(P_mean=-1.77, P_std=1.2),   σ ∈ [0.002, 80.0]
```

`exp(P_mean) ≈ 0.171 ≈ σ_data`, so the distribution is centred near the data scale,
concentrating gradient signal where the denoiser is most uncertain. (Already re-centred
from the EDM2 paper default P_mean=-2.0 to match this dataset's measured σ_data — see
§8 item 7.)

### Preconditioning scalars

All are deterministic functions of σ and the measured data standard deviation
σ_data = 0.1709 (128×128×16 config; recompute from `sigma_data.json` if width, height,
or channel count change):

| Scalar | Formula | Purpose |
|--------|---------|---------|
| `c_in` | 1/√(σ²+σ_data²) | Scale model input to unit RMS |
| `c_skip` | σ_data²/(σ²+σ_data²) | Skip weight → 1 at low σ (nearly clean input) |
| `c_out` | σ·σ_data/√(σ²+σ_data²) | Residual weight → 0 at low σ |
| `c_noise` | ln(σ)/4 | Compressed time signal passed to the sinusoidal embedding |

### Denoised estimate

The model `F_θ` does not directly predict the denoised image. The denoised estimate is:

```
D(x_t, σ, c) = c_skip · x_t  +  c_out · F_θ(c_in · x_t,  c_noise,  c)
```

At low σ, c_skip → 1 and c_out → 0, so D ≈ x_t (the nearly-clean input passes through).
At high σ, c_skip → 0 and c_out → σ_data, so D ≈ σ_data · F_θ (the model carries everything).

### Training target for F_θ

Solving D = x_0 for F_θ:

```
F_target = (x_0  −  c_skip · x_t) / c_out
```

This parameterisation makes the effective per-sample loss weight `w(σ) · c_out²(σ) = 1`
at every noise level, so plain MSE on `F_θ` is correctly weighted without any
explicit σ-dependent multiplier.

### Loss (EDM2 adaptive uncertainty)

```
L = E[ ‖F_θ − F_target‖²  / exp(logvar)  +  logvar ]
```

`logvar` is a learned per-σ scalar produced by a separate head (see §3).
It is safety-clamped to [−10, 5] before use so a single bad batch cannot cause
irreversible divergence. The upper bound is tighter because large positive logvar
collapses the loss to a constant independent of the prediction.

---

## 2. Conditioning

*Source: `diffusion_model.py:TimeAndClassEmbedding`, `AdaGN`*

### Conditioning vector construction

```
c_noise  →  get_sinusoidal_embeddings(c_noise, emb_dim)
                      ↓
          MPLinear(emb_dim×4) → MPSiLU → MPLinear(emb_dim)    [time_mlp]
                      ⊕
class_label  →  Embedding(num_classes+1, emb_dim)              [+1 = unconditional token]
                      ↓
          conditioning  (B, emb_dim)  — broadcast into every ResNetBlock
```

The unconditional token is class index 54 (= `num_classes`). During training, 10% of
labels are replaced by this token (classifier-free guidance dropout), enabling CFG at
inference without a separate unconditional model.

### AdaGN — Adaptive Group Normalization

Inside each ResNetBlock, features are modulated by the conditioning vector:

```
h = GroupNorm(x)                             # float32, avoids FP16 cancellation in (x−μ)/σ
[scale_raw, shift] = MLP(conditioning)       # zero-initialised weights (adaLN-Zero)
output = cast((1 + scale_raw) · h + shift, x.dtype)
```

**Zero initialisation** of the MLP kernel means `scale_raw = 0` at init, giving an identity
passthrough. Conditioning learns to deviate from identity only when the loss requires it,
preventing early instability (DiT adaLN-Zero pattern).

### Occupancy mask conditioning

A third conditioning signal, separate from the time/class vector above: the per-pixel
occupancy mask (1 where a gene actually maps to that pixel, 0 elsewhere — produced
alongside `resized_expressions.npy` by `preprocessing.prepare_training_data`). It's
projected into feature space and added right after the initial convolution:

```
h = MPConv2D(ch[0], 3)(x_noisy)
h = h + MPConv2D(ch[0], 1, use_bias=False)(occupancy_mask)
```

`use_bias=False` so unoccupied positions contribute exactly zero, not a learned offset —
the model can only receive positive evidence that a pixel is real, never a bias term that
would leak information into structurally-empty positions. See §3 for the matching
output-side enforcement and §6 for how the mask is used during sampling.

---

## 3. Network Architecture

*Source: `diffusion_model.py:build_unet`*

### Inputs and outputs

```
Inputs:  x_noisy        (B, 128, 128, 16)  float32  — c_in-scaled noisy image
         timesteps      (B,)               float32  — c_noise = ln(σ)/4
         class_labels   (B,)               int32    — tissue class or unconditional token
         occupancy_mask (B, 128, 128, 16)  float32  — 1 at real gene-pixel positions, 0 elsewhere

Outputs: F_pred         (B, 128, 128, 16)  — denoising residual (see §1); hard-masked to
                                              0 at unoccupied positions (see below)
         logvar         (B, 1, 1, 1)       — per-σ log variance (broadcasts over spatial dims)
```

Shapes shown are the current default (128×128×16); all four scale with whatever
`image_size`/`in_channels` the active config specifies.

### U-Net structure (remote/diagnostic config: channels = [32, 64, 128, 256])

```
x_noisy                                    occupancy_mask
  └─ MPConv2D(ch[0], 3)                          │
       └─ + MPConv2D(ch[0], 1, no bias) ◄─────────┘   [additive mask conditioning, §2]
       └─ Encoder level 0  (128×128, ch=32)
            num_res_blocks × ResNetBlock
            [SelfAttention if resolution in attention_resolutions]
            clip(h, ±act_clip)
            → skip_0
            └─ Downsample (stride-2 MPConv2D) → 64×64
       └─ Encoder level 1  (64×64, ch=64)   ... → skip_1 → 32×32
       └─ Encoder level 2  (32×32, ch=128)  ... → skip_2 → 16×16
       └─ Encoder level 3  (16×16, ch=256)  ... → skip_3  [no downsample at last level]
            └─ Bottleneck
                 ResNetBlock → SelfAttention → ResNetBlock
       └─ Logvar head (parallel, from c_noise only):
            MPFourier(128) → MPLinear(1) → Reshape(1,1,1)
       └─ Decoder level 3  (16×16)  cat(skip_3); ResNetBlocks; Attention; clip
       └─ Decoder level 2  (32×32)  Upsample; cat(skip_2); ResNetBlocks; clip
       └─ Decoder level 1  (64×64)  Upsample; cat(skip_1); ResNetBlocks; clip
       └─ Decoder level 0  (128×128) Upsample; cat(skip_0); ResNetBlocks; clip
            └─ GroupNorm(f32) → MPSiLU → MPConv2D(in_channels, 3) → ×occupancy_mask → F_pred
```

Attention resolutions in the remote/diagnostic config: {16} (bottleneck only).
`act_clip = 256.0` clamps encoder and decoder block outputs to prevent rare FP16 overflow
spikes from propagating through skip connections.

### Hard occupancy enforcement

The final output is multiplied by the occupancy mask before being returned:
`output = F_pred × occupancy_mask`. Paired with the masked loss in
`diffusion_train.py:train_step` (which sums the loss only over occupied positions), this
guarantees the model never predicts anything at structurally-unoccupied channels and is
never penalized for whatever it outputs there — the mask is enforced architecturally,
not just encouraged by the loss.

### Logvar head isolation

The logvar head branches from `c_noise` (the time input), **not** from the spatial bottleneck
features. This is critical: logvar should encode uncertainty as a function of noise level σ
alone. Branching from the decoder entangles it with spatial content, causing Adam to overshoot
logvar negative near peak LR and driving `MSE / exp(logvar)` → 1e8.

---

## 4. Magnitude-Preserving (MP) Design

*Source: `diffusion_model.py:MPConv2D`, `MPLinear`, `MPSiLU`, `ResNetBlock`, `SelfAttention`*

### Motivation

Without MP, conv/linear weight norms grow alongside activations during training.
Observed in diagnostic runs: mean activation 4.2 → 23.6, loss 0.09 → 0.248 at step 1600,
root-caused to unconstrained weight growth amplifying features through each layer.

### MPConv2D / MPLinear — on-the-fly weight normalisation

```
ŵ_i = w_i / (‖w_i‖₂ + ε),    ε = 1e-4
```

Applied per output filter (column of the weight matrix). Weights are trained normally
via gradient descent; normalisation is applied only during the forward pass and is never
inverted. This matches EDM2 Config D (§B.4).

### MPSiLU — activation variance preservation

```
MPSiLU(x) = SiLU(x) / 0.596
```

0.596 = E[SiLU(x)²]^{1/2} for x ~ N(0,1). Dividing by this constant keeps output
variance ≈ input variance, completing the MP chain through non-linearities.

### ResNetBlock — asymmetric magnitude-preserving residual sum

```
output = ((1 − t) · x_skip  +  t · h_residual)  /  √((1−t)² + t²)
```

with `t = res_balance = 0.3`. The denominator normalises so that output variance equals
input variance for uncorrelated equal-magnitude branches. t = 0.3 gives a 70/30
skip/residual split (EDM2 default). This is more conservative than the symmetric t = 0.5
case and prevents early residual branches from dominating before they have been trained.

### SelfAttention — magnitude-preserving residual

```
output = (x  +  attention_output)  ×  2^{−0.5}
```

Division by √2 preserves variance when `x` and `attention_output` are uncorrelated and
of equal magnitude, which they are at initialisation (attention of GroupNorm output ≈ 1).

### QKNorm — attention logit stabilisation

After the MHA projections produce Q and K of shape (B, seq_len, heads, head_dim),
LayerNorm is applied along `axis=-1` (per head, per position):

```
Q̂ = LayerNorm(Q),    K̂ = LayerNorm(K)    [both float32]
scores = Q̂ · K̂ᵀ / √head_dim
```

Without this, attention logits scale as ‖W_q‖ · ‖W_k‖, which grows quadratically with
weight magnitude and collapses softmax to a hard argmax — freezing attention gradients.
QK-norm caps logit magnitude at ~√head_dim regardless of weight scale.
Reference: Zhai et al. 2022, "Scaling ViT to 22B Parameters."

---

## 5. Training

*Source: `diffusion_train.py`*

| Hyperparameter | Diagnostic config (remote, A100) | Local config (Mac) |
|---|---|---|
| Steps | 30,000 | 1,000 |
| Batch size | 32 | 8 |
| Optimizer | AdamW(β₁=0.9, β₂=0.99, wd=0.01, clipnorm=1.0) | same |
| LR schedule | warmup(1.5k) + cosine decay | warmup(50) + flat |
| Base LR | 3e-4 | 3e-4 |
| EMA decay | 0.9995 | 0.99 |
| Mixed precision | FP16 + LossScaleOptimizer | FP16 + LossScaleOptimizer — deliberately kept on (not disabled) so Metal-specific FP16 issues surface locally before they cost A100 hours |
| CFG dropout | 10% | 10% |

All 54 GTEx classes are trained, including the 4 with <10 samples (Bladder, Cervix–Ecto/
Endocervix, Fallopian Tube) that an earlier version of this pipeline excluded outright. A
separate `finetune_excluded` mode (below) exists to continue a checkpoint trained before this
change specifically on those 4 classes, without a full retrain.

There is no separate "remote" config — `diagnostic` (full remote architecture, bounded step count) is what actually
runs on the A100; a `CONFIG_REMOTE` with an open-ended 500k-step schedule existed at one point but was unused/stale
and has been removed from `diffusion_config.py`.

**EMA** shadow weights are maintained in float32. The update `(1 − decay) ≈ 1e-4`
underflows in FP16, which would cause the shadow to never move. EMA weights are
swapped in for sample generation intervals and restored afterwards.

**Diagnostics** (configurable interval, default 500 steps for diagnostic mode):
- Per-group mean/max weight magnitude and inter-step weight delta
- Per-layer mean/std activation magnitude and FP16 GroupNorm precision risk ratio
- Per-group gradient L2 norm and FP16 underflow fraction
- Loss scale value (from LossScaleOptimizer)
- AdaGN scale_raw magnitude (healthy ≈ 0; growing past 2 warrants attention)

### 5.1 `finetune_excluded` — teaching an existing checkpoint the 4 dropped classes

`CONFIG_FINETUNE_EXCLUDED` (spread from `CONFIG_DIAGNOSTIC`, so the architecture matches exactly)
continues a diagnostic checkpoint at `learning_rate=3e-5` (10x lower than the base run) for
3,000 steps, on a small class-balanced pool rather than the full corpus: every sample from the
4 target classes repeated `target_oversample=20` times, plus `rehearsal_per_class=15` real
samples from every one of the other 50 classes. The oversample gives the 4 new classes real
gradient signal; the rehearsal keeps the shared U-Net backbone seeing the full distribution
instead of drifting toward memorizing ~24 images. Requires `--resume <checkpoint>` — the mode
raises if it isn't given, since fine-tuning from random init defeats the point. GTEx-only:
RNAseqDB never excluded any classes, so `get_config('finetune_excluded')` raises there too.

With only 4-9 real examples per target class, treat generalization claims for these classes
skeptically — `evaluation/diagnostics/diffusion_sample_fidelity_analysis.py --mode memorization` (nearest-
neighbor distance to the real training set) is the check that actually answers whether the
model learned the class or just memorized its handful of examples.

---

## 6. Sampling — EDM Heun ODE

*Source: `diffusion_edm_sample.py`*

### σ schedule (Karras et al. 2022 §5)

```
σ_i = (σ_max^{1/ρ}  +  i/(N−1) · (σ_min^{1/ρ} − σ_max^{1/ρ}))^ρ,    i = 0…N−1
```

with ρ = 7, σ_max = 80, σ_min = 0.002, N = 40 (inference default). The schedule is
appended with 0 for the final clean-image step. ρ = 7 allocates more steps near σ_min
where fine-grained details emerge and the model is most sensitive to step size.

### Initial sample

```
x ~ N(0, σ_max² · I)
```

At σ = 80 >> σ_data = 0.1709, the data signal is negligible: x_t ≈ σ·ε, so this is the
correct marginal distribution of the forward process. After scaling: `c_in · x ~ N(0, I)`.

### Occupancy masking during sampling

The initial noise, and the state after every Euler/Heun step, is masked to the same
occupancy pattern used in training: `x = x * occupancy_mask` (`sample_edm_batch` in
`diffusion_edm_sample.py`). This keeps structural zeros exactly zero throughout the ODE
trajectory rather than relying on the network to learn them from noise at every step. If
no mask is supplied, sampling falls back to a dense all-ones mask (backward-compatible
with single-channel, unmasked checkpoints).

Note the scope: this forces zeros only at pixel-channels holding **no gene**. It says
nothing about genes that are simply *unexpressed* in a sample — those are ordinary
low-value predictions, and the model under-produces them (§9).

### Per-step denoiser (`_denoise`)

1. Compute c_skip, c_out, c_in, c_noise from σ (identical formulae to training)
2. Scale input: `x_in = c_in · x`  (unit RMS for the model)
3. **Concatenated CFG forward pass** — cond and uncond in a single batch of size 2N:

```
[F_uncond; F_cond] = F_θ([x_in; x_in], [c_noise; c_noise], [uncond_labels; cond_labels])
F_cfg = F_uncond  +  w · (F_cond − F_uncond)
```

4. Denoised estimate: `D = c_skip · x  +  c_out · F_cfg`
5. ODE direction: `d = (x − D) / σ`

The logvar output is discarded at sampling time (`F_both, _ = model(...)`).

### Heun 2nd-order integration (Algorithm 1, Karras 2022)

```
for (σ_i, σ_{i+1}) in zip(sigmas[:-1], sigmas[1:]):

    d_i = (x − D(x, σ_i)) / σ_i                           # ODE direction at start of step
    x_euler = x + (σ_{i+1} − σ_i) · d_i                   # Euler predictor

    if σ_{i+1} > 0:
        d_next = (x_euler − D(x_euler, σ_{i+1})) / σ_{i+1}  # ODE direction at end of step
        x = x + (σ_{i+1} − σ_i) · (d_i + d_next) / 2     # Heun corrector (average slopes)
    else:
        x = x_euler                                         # Final step: corrector divides by 0
```

Heun achieves O(h²) local truncation error vs O(h) for Euler, so 40 Heun steps gives
quality comparable to ~200 Euler steps. The final step skips the corrector because
`d_next = (x − D) / 0` is undefined.

### Classifier-free guidance

CFG is applied to the raw model output F_θ before preconditioning reconstruction:

```
F_cfg = F_uncond  +  w · (F_cond − F_uncond)
D = c_skip · x  +  c_out · F_cfg
```

Applying CFG to F_θ (not to D directly) is consistent with training and avoids
amplifying the guidance signal through the c_out scaling factor.

### Guidance scale is not a universal constant

`w` trades per-sample class fidelity against population match, and the right point on that
trade-off depends on both the corpus and the metric. GTEx (`diffusion_config.py`'s flat
`num_classes=54` conditioning path) is reported at `w=3.0`; RNAseqDB (the factorized
multi-attribute path, §2's `class_labels: [B, A]` case) at `w=1.0`, chosen by a sweep on
γ-distributional and TSTR metrics (see `CLAUDE.md`'s M5 milestone).

**GTEx sweep (2026-10-19).** The fine-tuned GTEx EMA checkpoint
(`finetune_excluded`, run `20260913_162004`) was scored at six values of `w`, 40 Heun steps.
Per-class fidelity uses 100 samples per class and the frozen real-data CNN. γ and TSTR come
from `evaluation/gates/synthetic_fidelity.py`, composition-matched to the 1,963-sample
stratified test slice. γ uses a seeded 18,000-gene subset (identical at every `w`), and TSTR
is an MLP(64,64), 5 runs, on 51 tissues (3 single-sample classes dropped).

| `w` | fidelity, all 54 | trained 50 | 13 brain | other 41 | γ S_dist | γ S_dend | TSTR macro-F1 | TSTR AUC | NN ratio |
|---|---|---|---|---|---|---|---|---|---|
| 1.0 | 79.9% | 83.5% | 54.2% | 88.0% | **0.802** | 0.313 | **0.781** | **0.994** | 1.03 |
| 1.5 | 83.8% | 86.7% | 61.8% | 90.8% | 0.802 | 0.321 | 0.774 | 0.992 | 1.01 |
| 2.0 | 86.2% | 89.0% | 68.0% | 92.0% | 0.798 | 0.343 | 0.770 | 0.991 | 1.02 |
| 3.0 | 88.9% | 91.5% | 76.5% | 92.9% | 0.788 | 0.317 | 0.731 | 0.986 | 1.03 |
| 4.0 | 90.9% | 93.5% | 83.3% | 93.2% | 0.775 | 0.375 | 0.652 | 0.982 | 1.06 |
| 5.0 | **91.8%** | **94.3%** | **85.3%** | **93.9%** | 0.758 | 0.315 | 0.618 | 0.977 | 1.12 |

The reference rows are a real-vs-real bound of S_dist 0.938 ± 0.018 and S_dend 0.274 ± 0.028.
A real-trained TSTR on the same slice scores macro-F1 0.900 and AUC 0.997.

- **Fidelity rises monotonically, with shrinking returns.** It gains +6.3 points from `w` 1→2,
  +2.7 from 2→3, +1.9 from 3→4 and +0.9 from 4→5.
- **The gain is almost all brain.** The 13 brain regions gain 31 points (Putamen 14→94%,
  Hippocampus 43→98%); the other 41 tissues gain 6. Guidance cannot rescue classes the model
  never separated: Substantia nigra stays at 12–21%, Cervix–Ectocervix at 0–3% and
  Esophagus–GE junction at 18–25% at every `w`.
- **Population metrics fall monotonically, with growing cost.** TSTR F1 loses 0.011 from
  1→2, 0.039 from 2→3, 0.079 from 3→4 and 0.034 from 4→5. Per fidelity point gained, that is
  0.002, 0.014, 0.041 and 0.036 F1. S_dist is flat to `w=2` and then falls 0.045 by `w=5`.
  S_dend has no trend; its spread is within one bound s.d.
- **No memorization or collapse.** The nearest-neighbour ratio stays ≥ 1 and rises at high
  `w`, so high-`w` samples sit farther from the training data. The median intra-class
  diversity ratio stays in 0.95–0.98.
- **Caveat.** This checkpoint trained on the whole corpus, so absolute S_dist and TSTR are
  optimistic. Comparisons across `w` remain fair because every `w` shares the same leak.

**Reading.** Guidance costs population match on both corpora (RNAseqDB S_dist 0.953→0.943 from
`w` 1→2). What differs is what it buys. RNAseqDB's 15 coarse tissues are already separable at
`w=1`, so guidance is pure cost there. GTEx's flat 54-way softmax packs 13 brain sub-regions
close together, and guidance is what separates them. `w=3.0` stays the GTEx reporting point
for the IP3G comparison, because that comparison is a per-prompt fidelity metric. It sits
past the cheap part of the curve (`w≤2`), whose TSTR is within noise of `w=1`, and before
the steep part (`w≥4`). For synthetic training data, prefer `w≈2`.

The earlier two-point check on the pre-rebalancing checkpoint agrees with this sweep. It scored
`w=3.0` at 88.3%/95.4% (all 54 / trained 50) and `w=1.0` at 77.9%/84.1%. **For any new corpus
or conditioning scheme, re-run the sweep on both metric families** rather than reusing a value
tuned elsewhere. Per-`w` CSVs and M5 JSONs: `gs://mark-ip3g-data/output/evaluation/guidance_sweep/`.

---

## 7. Key Differences from the Original Papers

### vs. EDM (Karras et al. 2022, arXiv:2206.00364)

| Aspect | EDM paper | This implementation |
|--------|-----------|---------------------|
| Network | Standard U-Net + GroupNorm | MP-U-Net: MPConv2D, MPLinear, MPSiLU throughout |
| Loss weighting | Fixed `w(σ) = (σ²+σ_data²)/(σ·σ_data)²` via preconditioning | EDM2 adaptive logvar head; per-σ uncertainty is learned |
| Attention | Standard MHA | QKNorm MHA; prevents logit explosion from weight growth |
| Residual | Plain `x + h` | Asymmetric MP sum `((1−t)x + th) / ‖(1−t, t)‖`, t=0.3 |
| Conditioning | Unconditional or class via label embedding | AdaGN with zero-init MLP (adaLN-Zero); class + time fused |
| Precision | Float32 | Mixed FP16; GroupNorm, gradient penalty, logvar arithmetic stay FP32 |
| Sampling | 2nd-order Heun ODE | Same (Algorithm 1); concatenated CFG forward pass for efficiency |
| Logvar head | Not present (fixed loss weighting) | Separate MPFourier → MPLinear head isolated from spatial features |

### vs. EDM2 (Karras et al. 2023, arXiv:2312.02696)

| Aspect | EDM2 paper | This implementation |
|--------|------------|---------------------|
| Time embedding | MPFourier → main conditioning path | Sinusoidal embeddings → MPLinear MLP; MPFourier only for logvar head |
| Conditioning layer | Adaptive LayerNorm (AdaLN) | Adaptive GroupNorm (AdaGN) — better for spatial features at small channel counts |
| Data domain | Natural images (CIFAR-10, ImageNet) at multiple resolutions | Multichannel gene expression images (16-channel × 128×128 default); resolution and channel count are both config-driven |
| σ_data | ~0.5 (natural images) | 0.1709 (measured from GTEx dataset, 128×128×16 config — recompute per config via `sigma_data.json`) |
| Structural masking | Not present (dense images) | Occupancy mask conditions the input, hard-zeroes the output, and restricts the training loss to real (non-structural-zero) positions — needed because gene-expression images are majority empty (§2, §3) |
| Network scale | Hundreds of channels; very deep | channels=[32,64,128,256]; 3 ResNet blocks per level |
| Weight normalisation | Per-filter unit-norm, Config D, ε=1e-4 | Same (MPConv2D/MPLinear) |
| Logvar head | MPFourier → MPLinear scalar | Same design; branch isolation from spatial features is explicit |
| Sparse attention | Not present | Abandoned — `SparseSelfAttention` (top-k multiplicative gating) is still present in `diffusion_model.py` but `use_sparse_attention` is `False` in every config; plain `SelfAttention` is what actually runs |
| Unconditional token | Mapped null label | Class index 54 (= num_classes) |
| EMA | β=0.9999 | Same; shadow weights in float32 to avoid fp16 underflow of (1−β) = 1e-4 |
| CFG forward pass | Separate cond/uncond calls | Single concatenated 2N batch; halves kernel launches |

---

## 8. Suggested Next Steps

Ordered by where the project actually stands, not just each item's individual merit.
`build_unet()` did not construct successfully at *any* resolution until 2026-08-28:
`tf.cast` was applied directly to the `mask_input` KerasTensor placeholder outside any
layer's `call()`, which the installed Keras 3.10 rejects under the Functional API (fixed —
now `keras.ops.cast`, `diffusion_model.py:644,720`). Per the commit history, the masked
architecture has never completed a validated training run. Items below that assume a
working baseline are sequenced after that prerequisite, not before it.

A separate open item — the synthetic dropout-rate deficit measured in M6b — is written up
in **§9** rather than as a numbered step here, because it is a mechanism plus an
undecided option space rather than a single action.

### Do first

**0. Complete one successful training run on the current masked architecture.**
Confirm loss decreases, the EMA/mixed-precision/AdaGN diagnostics (§5) stay in their
healthy ranges, and a sampled image round-trips sensibly through the occupancy mask
(§2, §3, §6). This is a prerequisite for most of Tier 2 and all of Tier 3 below —
items 3, 4, 6, 8, 9, and 10 each need either a validated baseline to compare against
or a trained model to generate/distil from — not an independent item on the list.

### Tier 1 — safe, cheap, valuable regardless of what else changes

**1. EMA of Adam second moments** *(training)*
Currently only weight EMA is tracked. Adam's second moment accumulates from scratch
after every resume, causing a warm-up period with effectively too-large step sizes.
Saving and restoring optimizer state alongside the EMA checkpoint removes this —
contained, low-risk, and a direct payoff for a project that resumes/restarts training
frequently (see commit history).

**2. Class-frequency-weighted CFG dropout** *(training)*
Now that no class is excluded, the smallest classes have as few as 4 samples, and they —
along with the n=28–60 tail (e.g. class 34, n=28) — train under the same flat 10%
unconditional dropout rate as classes with hundreds of samples, which may be far too
aggressive for them specifically. A per-class rate proportional to 1/√n would protect
rare-class CFG signal without touching common classes. Cheap, well-scoped, and directly
testable once a baseline run exists to compare against — more urgent now than when this
item was first written, since the n<10 tail used to be excluded entirely and now trains
under this same flat rate.

### Tier 2 — real value, sequence after a validated baseline

**3. Channel attention at bottleneck** *(architecture)*
Add squeeze-excitation or channel-MHA at the 16×16 bottleneck to capture cross-gene
correlations that spatial MHA misses. More motivated now than when originally proposed:
a correlation check on the 16-channel scheme's overflow channel found its collapsed
(averaged) genes are barely correlated with each other (median r≈0.05, close to the
random-gene-pair baseline of ~0.07) — a channel-attention mechanism is one plausible way
to let the model exploit gene co-expression structure that pixel-averaging currently
just discards.

**4. FID / KID against held-out real images** *(evaluation)*
The current evaluation pipeline (classifier confidence / class fidelity) measures how
well generated images are classified, not how realistic they look as distributions.
Literal Inception-based FID doesn't transfer to this domain — there's no meaningful
gene-expression feature extractor pretrained elsewhere. Adapt it instead: use the
existing trained tissue classifier's penultimate-layer activations as the feature space
for a Fréchet distance.

**5. MPFourier for main time conditioning** *(architecture)*
Replace `get_sinusoidal_embeddings` with `MPFourier` (already implemented for the logvar
head) in the main `TimeAndClassEmbedding` path. Completes the MP chain end-to-end and
matches EDM2 Config D exactly. Contained to `TimeAndClassEmbedding.build`; safe to bundle
into a later cleanup pass rather than treat as urgent.

### Tier 3 — defer

**6. AdaGN → Adaptive LayerNorm (AdaLN)** *(architecture)*
EDM2 recommends AdaLN over AdaGN — it normalises over all channels rather than groups,
removing the float32 GroupNorm casting overhead. Real risk: the codebase carries visible
scar tissue from past instability (§4 Motivation, QKNorm, act_clip, adaLN-Zero, fp32 EMA),
all tuned around AdaGN's current behaviour, and `res_balance` would likely need retuning
since the norm statistics change. Treat as a controlled experiment against a working
baseline, not a default swap.

**7. Re-center P_mean / P_std for GTEx** *(training)*
Partially done already: `diffusion_config.py` now sets `P_mean = -1.77`
(≈ ln(σ_data = 0.1709), not the EDM2 paper default of -2.0 — see §1). The remaining,
more sophisticated piece — fitting P_mean to the peak of the empirical
denoiser-MSE-vs-σ curve rather than just matching σ_data — is a refinement, not a
correctness fix, and premature while resolution/channel config may still change
(σ_data measured 0.1586–0.1603 for 256²/512² single-channel candidates evaluated
separately — close enough that neither choice needs dramatic rework).

**8. Evaluate stochastic SDE sampling** *(sampling)*
The deterministic ODE sampler (η=0) can accumulate early denoising errors; the EDM SDE
variant (η>0) injects noise per step and can recover from them. Plausibly useful for
reducing residual background fog in sparse images specifically — but is a sampling-time
optimisation for a model that doesn't yet have a completed training run to sample from.

**9. Consistency distillation** *(sampling)*
Song et al. 2023: an EDM-trained model can be distilled into a 1–4 step consistency
model (~20× faster than the current 40-step/80-eval Heun sampler). Requires a trained
model to distil from first — correctly sequenced last regardless of individual merit.

**10. MP ablation** *(evaluation)*
Retrain with standard Conv2D/Linear instead of MPConv2D/MPLinear to quantify their
contribution on this dataset specifically. Useful for a writeup, not for engineering
decisions — the documented instability incidents (§4) already constitute strong evidence
MP matters; a controlled ablation is confirmatory, not decision-blocking, and costs a
full retrain to run.

---

## 9. Dropout-Rate Fidelity — the Exact-Zero Deficit

*Sources: `diffusion_edm_sample.py:162` (the clip), `diffusion_utils.py:edm_sigma_schedule`,
`preprocessing/gene_vector_reconstruction.py:reconstruct_gene_vectors`,
`evaluation/gates/decoded_tstr.py:distribution_report`*

**Status: open, undecided.** This section records a measured discrepancy, the mechanism
behind it, and the options for addressing it. No option has been chosen, and none is
recommended here — the tradeoffs differ enough that the choice depends on what the
synthetic vectors are eventually used for (see "Scope" below).

### The observation

M6b (`evaluation/gates/decoded_tstr.py`, rnaseqdb, 6,860-sample replica at w = 1.0) decodes the
synthetic images back to gene vectors and compares them against the real gene matrix:

| Statistic | Synthetic | Real | |
|---|---|---|---|
| **exact zeros** | **3.173%** | **6.544%** | ← the discrepancy |
| per-gene mean, Pearson | 0.999817 | | |
| per-gene std, Pearson | 0.979320 | | |
| below real per-gene min | 0.0052% | | |
| above real per-gene max | 0.0422% | | |
| non-finite | 0.0000% | | |
| global mean | 6.8473 | 6.8398 | |
| mean row sum | 124,305 | 124,170 | |

Every other distributional check passes. The generator emits roughly **half** the exact
zeros the data has (3.173 / 6.544 = 48.5%), and deposits small positive values instead.

### It is not the occupancy mask

The natural first guess is that §6's sampling-time masking is failing. It is not, and it
cannot be: the occupancy mask forces structural zeros at pixel-channels holding **no
gene**, while `gene_pixel_channel` only ever indexes gene-*occupied* positions. Decode
never reads a masked slot, so mask-forced zeros cannot appear in this statistic at all.
The deficit is in **biological** zeros — genes genuinely not expressed in a sample.

### Mechanism

Decode is purely multiplicative — `gene_vectors = pixel_vals * channel_scales[ch]`, no
clip and no offset — so a decoded gene is exactly zero **iff its pixel-channel value is
exactly zero**. That relocates the question entirely to the sampler.

`edm_sigma_schedule` appends 0, so the final iteration takes the `σ_next == 0` branch
(§6). With `d_i = (x − D(x, σ_min))/σ_min`, the Euler step collapses to:

```
x_final = x + (0 − σ_min)·d_i = D(x, σ_min)
```

The sampler output *is* the denoiser's prediction — a neural network's continuous output.
The probability it equals exactly 0.0 is zero. Therefore:

> **Every exact zero in the synthetic data is a clipped negative prediction.**
> `tf.clip_by_value(x, 0.0, 1.0)` at `diffusion_edm_sample.py:162` is the only operation
> in the entire pipeline that can manufacture one.

(`denormalize` then maps 0 → 0 only because `DATA_MIN = 0` for this run. This is known
indirectly but soundly: decode is multiplicative, so a nonzero `DATA_MIN` would yield *no*
exact zeros whatsoever, and 3.173% are observed.)

The deeper cause is the training objective, not the sampler. EDM trains the denoiser under
L2 (§1), so `D` learns **E[x₀ | x_σ]** — a conditional mean. The real per-gene marginal is
a mixture: a point mass at 0 (gene off) plus continuous positive density. **A
conditional-mean estimator cannot reproduce a point mass.** It returns a smooth value
straddling zero, and whether a given should-be-zero pixel lands at exactly 0 is just which
side of zero the prediction fell on. If that error is near-symmetric, ~half get clipped —
which is what 48.5% is consistent with.

Two corollaries worth recording:

- **This is not the model failing to know which genes are off.** If it did not know, the
  zeros would be in the wrong *places* and per-gene mean Pearson would not be 0.999817.
  The model has learned where the near-zero mass sits; it cannot emit a point mass there.
- **More ODE steps or a smaller `σ_min` will not help.** The obstruction is the objective,
  not discretization error.

### One confound, bounded

`distribution_report` compares decoded synthetic against the **raw** gene matrix
(`config.data_path`), which never passes through the image encoding. So part of the gap
could in principle be an encoding artifact rather than a generator one: a real zero sharing
an overflow-channel pixel with a nonzero gene decodes to the pixel average, not to zero.

This is bounded and small. Per M3.5, only **13 of 18,154 genes (0.072%)** share an overflow
slot; every other gene owns a dedicated pixel-channel where a real zero maps to pixel 0 and
decodes back to exactly 0. The confound can account for ~0.07 percentage points at most,
not the observed 3.37.

### Diagnostics that would settle it

1. **Decode the real images and count exact zeros.** Decisive, cheap, needs no model. If
   the result is ≈6.5%, the encoding is exonerated and the whole deficit is the generator;
   if it is ≈3%, the collision analysis above is wrong.
2. **Histogram synthetic values in `(0, ε)` against real.** Prediction: an excess of small
   positive mass matching the zero deficit.
3. **For genes zero in ≥90% of real samples, inspect the synthetic spread.** Tight and
   centred near zero supports the conditional-mean account; wide or offset means something
   else is happening.

### Options

Not ordered by preference — each buys something different.

**A. Zero-indicator channel** *(architecture + preprocessing)*
Add a channel carrying a per-gene "is-off" logit that the model generates alongside the
values; threshold it at decode and zero those genes. Gives the diffusion model a place to
put a discrete decision without leaving continuous space, and reuses the existing
multi-channel layout and decode-time masking machinery (§2, §3, §6). Costs a preprocessing
change, a channel-count change (invalidating `sigma_data` and the existing checkpoint), and
a retrain.

**B. Two-part / zero-inflated output head** *(training objective)*
The principled version, and what scRNA-seq generative models (scVI and relatives) do with
ZINB likelihoods: predict a Bernoulli dropout probability per gene alongside the magnitude,
sample the indicator, then the value. Correct by construction rather than by calibration.
Largest change — it modifies the loss (§1), which currently depends on the plain-MSE/
unit-weight property that EDM preconditioning provides.

**C. Per-gene threshold calibrated to the real dropout rate** *(post-processing)*
Snap decoded values below a per-gene τ to zero, τ chosen so synthetic dropout matches the
real per-gene rate. Hours, not a retrain, and requires no architecture change. But it
repairs the *statistic* without repairing the *density* — it would have to be reported as a
calibration step, not as a modelling result.

### Scope — what this does and does not affect

**Does not affect M6 / M6b.** A classifier is indifferent to whether a gene reads 0.0 or
0.03; the TSTR numbers stand as reported. This is precisely why
`distribution_report` exists next to `tstr_scores` in `decoded_tstr.py` — a generator can
score well on TSTR while emitting vectors that are not credible expression data, and only
the distributional checks catch that.

**Does affect** any use of these vectors *as expression data*: differential expression,
dropout-rate analysis, or anything treating zeros as biologically meaningful. Decide this
before the synthetic corpus is used for a downstream biological claim rather than as
classifier training rows.

---

## 10. TCGA Corpus Compatibility (Preprocessing + Diffusion Config)

*Source: `preprocessing/preprocess_data.py`, `preprocessing/prepare_training_data.py`,
`diffusion/diffusion_config.py:get_config`*

TCGA (`RUN_DATASET=tcga`) was added to `preprocessing/` as a second corpus that reuses GTEx's
flat single-softmax image pipeline directly — it is not RNAseqDB-shaped (see CLAUDE.md's
"Factorized Conditioning" section): one fine-grained classification target
(`_primary_disease`, 33 cancer types), not several factorized attributes. Its raw RSEM file
shares GTEx's exact gene row set and ordering (58,581 genes, same UCSC Xena Toil recompute,
confirmed by a byte-for-byte diff), so `calculate_data`, `load_samples`, image creation,
occupancy masking, and sigma_data computation are all unchanged and dataset-agnostic already.
Only the raw file names and the two phenotype-column indices needed to become dataset-aware
(done — see CLAUDE.md's "TCGA Support" section for the column-mapping table and the two bugs
it exposed and fixed: a blank-phenotype-field mapping and an output-directory collision that
would have overwritten GTEx's shared preprocessing artifacts).

**`diffusion_train.py`/`get_config()` are now adjusted for TCGA.** `get_config()` used to
decide whether to apply the RNAseqDB factorized-conditioning overlay (§2's `class_labels`
becoming `[B, A]` instead of `[B]`) by checking `DEFAULT_CONFIG.dataset != GTEX_DATASET` — true
for *any* non-GTEx corpus, TCGA included, even though TCGA needs the flat path GTEx uses, not
the factorized one. As written before this fix, `RUN_DATASET=tcga python -m
diffusion.diffusion_train` would have tried to read an `output/preprocessing/tcga/
attribute_vocab.json` that TCGA's preprocessing never produces, and failed with
`FileNotFoundError` before a single training step.

Fixed with an explicit `FACTORIZED_DATASETS = {"rnaseqdb"}` registry in `diffusion_config.py`,
so the distinction is "RNAseqDB-shaped" (named explicitly) vs. "everything else, including
GTEx" — not the previous two-way `== / != GTEX_DATASET` check that conflated "non-GTEx" with
"factorized." `get_config()` now applies `_factorized_overlay` only for datasets in that set,
and a new `_flat_dataset_overlay` for every other non-GTEx dataset:

```
get_config(mode)
  │
  ├─ dataset == GTEX_DATASET           → config unchanged (CONFIG_LOCAL / CONFIG_DIAGNOSTIC as-is)
  ├─ dataset in FACTORIZED_DATASETS    → _factorized_overlay   (RNAseqDB: [B, A] class_labels)
  └─ else (TCGA, or any future flat corpus) → _flat_dataset_overlay (GTEx-shaped: [B] class_labels)
```

`_flat_dataset_overlay` keeps GTEx's label contract (one `y_primary_disease_or_tissue.npy`,
`class_labels` stays `[B]`) and corrects only what's actually corpus-specific:

- **`num_classes`**: `CONFIG_LOCAL`/`CONFIG_DIAGNOSTIC` hardcode GTEx's `54` as a literal. A
  different flat corpus has a different class count (TCGA: 33 cancer types + 1 `NA` = 34), so
  this is now read back from the real `y_primary_disease_or_tissue.npy` shape that
  `prepare_training_data.py` wrote, rather than assumed — which would otherwise silently build
  a wrong-sized `Embedding(num_classes+1, emb_dim)` layer (§2) and either crash on an
  out-of-range label index or, worse, run without erroring and learn a nonsensical mapping.
  Missing that file raises `FileNotFoundError` with the exact command to build it first —
  mirroring `_factorized_overlay`'s existing behavior for a missing `attribute_vocab.json`,
  rather than silently falling back to 54.
- **`sigma_data`/`P_mean`**: re-measured from the corpus's own `sigma_data.json` when present
  (same reasoning as `_factorized_overlay` — §1's 0.1709 is a GTEx measurement, not a constant).
- **`checkpoint_dir`/`sample_dir`**: nested under `output/diffusion/{mode}/tcga/`, matching how
  RNAseqDB and every other model-output directory in this repo nests a non-default corpus (see
  CLAUDE.md's `model_output_dir`).

Verified with a synthetic fixture (a fake 10×34 `y_primary_disease_or_tissue.npy` and a
`sigma_data.json` written under a scratch `RUN_DATASET=tcga_test`, deleted after the check) since
no real TCGA preprocessing has been run yet: `num_classes` read back as `34` (not GTEx's `54`),
`sigma_data`/`P_mean` picked up the fixture's measured value, `checkpoint_dir`/`sample_dir`
nested correctly for both `local` and `diagnostic` modes, `attributes` stayed `None` (flat path,
not factorized), and `finetune_excluded` still correctly refuses TCGA (GTEx-only concept, and
now with a dataset-name-parameterized error message instead of one hardcoded to mention only
RNAseqDB). `RUN_DATASET=gtex` and `RUN_DATASET=rnaseqdb` were both regression-checked unchanged
(54 classes / flat vs. 15 tissue classes / 4 factorized attribute tables respectively).

A real retrain on TCGA still needs actual preprocessing run first (`RUN_DATASET=tcga python -m
preprocessing.prepare_training_data` — not run this pass) so `_flat_dataset_overlay` has a real
`y_primary_disease_or_tissue.npy` and `sigma_data.json` to read, and should double check class
balance once that exists: TCGA's smallest classes (45–48 samples for cholangiocarcinoma /
diffuse large B-cell lymphoma) are much better populated than GTEx's 4–9-sample
excluded-then-included tail (§5, §5.1), so `finetune_excluded`-style rehearsal training likely
is not needed — but this has not been verified against TCGA's actual class counts after the
mean-expression gene filter.
