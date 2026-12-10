---
layout: section
class: feature
---

<span class="feature-tag">Highlight · measured 2026-10-19</span>

<div class="kicker">The guidance trade-off</div>

# One checkpoint, six guidance scales, both metric families

<p class="muted">Per-sample fidelity keeps rising with w while population metrics keep falling, and each extra point of fidelity costs more than the last.</p>

---
class: feature
---

<span class="feature-tag">S28a</span>

# Why sweep: two corpora, two w values, two kinds of metric

<div class="grid grid-cols-[1.05fr_1fr] gap-8">
<div>

$$
\tilde F = F_\text{uncond} + w\,\big(F_\text{cond} - F_\text{uncond}\big)
$$

- **w = 1**: no extra guidance. **w > 1**: every sample is pushed further toward its class.
- **Per-sample fidelity** (IP3G) asks only whether a sample lands inside its class, so sharpening **helps**
- **S_dist and TSTR** (Viñas) need the class's whole spread, so sharpening **hurts**
- Until now corpus and metric were confounded. **Is GTEx's w = 3 just a sharpening artifact?**

</div>
<div>

| Design | |
|---|---|
| Checkpoint | fine-tuned GTEx EMA (run 20260913_162004) · 40 Heun steps |
| Grid | w = 1, 1.5, 2, 3, 4, 5 |
| Per-sample arm | 100 × 54 → frozen CNN fidelity · diversity · NN memorization |
| Population arm | 1,963 composition-matched samples → γ on 18,000 genes · TSTR MLP, 5 runs, 51 tissues |
| Cost | ≈ 3 h 50 min per w on a T4 · 23 h total, no failures |

<p class="small mt-3">Three possible outcomes: both families favour w ≈ 3, they disagree, or both are flat. <b>The result is the second, and it can be quantified.</b></p>

</div>
</div>

<!--
S28a — Until now, GTEx's w = 3 rested on two fidelity points (88.3% vs 77.9%), while RNAseqDB's w = 1 came from a population-metric sweep.
Corpus and metric were confounded. The obvious question: is GTEx's w = 3 just a sharpening artifact?
Population arm: 1,963 samples composition-matched to the stratified test slice → γ S_dist / S_dend on a fixed 18,000-gene subset;
TSTR MLP(64, 64), 5 runs, 51 tissues (3 single-sample classes dropped); real-vs-real bound computed once.
Cost: 2 h 20 min generation, 1 h 20 min γ + TSTR per w.
-->

---
class: feature
---

<span class="feature-tag">S28b</span>

# Fidelity climbs while TSTR and S_dist fall, and the gap widens past w = 2

<StatRow k="S28b.stats" small />

<div class="grid grid-cols-3 gap-3 mt-1">
<LineChart k="S28b.fidelity" xk="S28b.w" x-title="guidance scale w" :height="250" />
<LineChart k="S28b.tstr" xk="S28b.w" x-title="guidance scale w" :height="250" />
<LineChart k="S28b.sdist" xk="S28b.w" x-title="guidance scale w" :height="250" />
</div>

<div class="figcap">Shaded column: w = 3, the reporting point. Whiskers: s.d. over 5 TSTR runs. Dashed lines: references measured on real data.</div>

<!--
S28b — Every fidelity column rises at every step. TSTR F1 and AUC fall at every step, and so does S_dist after w = 1.5.
S_dend has no trend: its spread is about one bound s.d.
The pipeline reproduces: w = 3 scores 88.9% here against the 89.9% in S23 — resampling noise on 100 samples per class.
Full table in the appendix (A5) if asked.
-->

---
class: feature
---

<span class="feature-tag">S28c</span>

# The cost per fidelity point rises 25× between w = 1 and w = 4

<div class="grid grid-cols-[1.25fr_1fr] gap-8 items-center">
<div>
<KneeScatter k="S28c.points" />
</div>
<div>

<DTable k="S28c.steps" cols="s:w step|gain:>Fidelity|loss:>TSTR F1|rate:>F1 / point" dense />

- **Up to w = 2 fidelity is almost free**: 6 points for −0.011, inside run-to-run s.d.
- **Past w = 3** each point costs **≈ 0.04 F1**. w = 3 sits at the knee.
- **Best w depends on the purpose**: 3–4 for per-prompt fidelity, **≈ 2 for training data**

</div>
</div>

<!--
S28c — the slide that carries the whole argument; land it.
Up to w = 2, fidelity is almost free: six points for a TSTR change (−0.011) that sits inside the run-to-run s.d. (0.01–0.02).
Past w = 3, each fidelity point costs about 0.04 macro-F1, 25 times the early rate. w = 3 sits at the knee.
For per-prompt fidelity (IP3G's measure), w = 3–4. For synthetic training data (Viñas's measure), w ≈ 2, which keeps 86% fidelity at w = 1's TSTR.
-->

---
class: feature
---

<span class="feature-tag">S28d</span>

# The gain is almost all brain, and guidance can't create a separation

<div class="grid grid-cols-[1fr_1fr_0.8fr] gap-5">
<div>
<Heatmap k="S28d" only="0" delta dense />
</div>
<div>
<Heatmap k="S28d" only="1,2" delta dense />

- **Brain +31 points, everything else +6**
- **Three never move**: Substantia nigra, Ectocervix, GE junction. Guidance amplifies (cond − uncond): **with no learned difference, there is nothing to amplify.**

</div>
<div>
<ThemedFig src="/figures/rendered/guidance_strip" />
<div class="figcap">Columns are guidance scale w. Right: brain-region signatures (region mean − mean of the four). At w = 1 the Putamen and Caudate signatures are faint, and w = 3 restores them.</div>
</div>
</div>

<!--
S28d — Brain regions gain 31 points against 6 for everything else. Putamen 14 → 94%, Hippocampus 43 → 98%, Frontal cortex 43 → 91%.
These are the boundaries a flat 54-way label makes hard, and guidance is what sharpens them.
Three tissues don't move at any w: Substantia nigra (12–21%), Cervix – Ectocervix (0–3%), Esophagus – GE junction (18–25%).
Fine-tuned tissues behave like the rest: Fallopian Tube 46 → 99% and Bladder 65 → 89% from 5–9 real samples.
Link to S24: on Table 4's 7 brain tissues we score 73.7% at w = 3 and 81.7% at w = 5, against IP3G's 86.5. Raising w closes most of that gap. Substantia nigra accounts for the rest.
The 35 tissues not shown sit at 88–100% at every w.
Signature panel: same w=1 and w=3 diagnostic arrays as the fidelity numbers; not shared-noise pairs.
-->

---
class: feature
---

<span class="feature-tag">S28e</span>

# What it doesn't cost, how it squares with RNAseqDB, and the decision

<StatRow k="S28e.stats" />

<div class="grid grid-cols-[1.15fr_1fr] gap-8 mt-2">
<div>

- **The corpora don't disagree.** Guidance costs population match on both, but only GTEx gets something for it: RNAseqDB's 15 coarse tissues already separate at w = 1, and GTEx's 13 brain regions need the push.
- **Decision:** **w = 3 for the IP3G comparison** (per-prompt, the last point before the steep part) · **report the curve** · **w ≈ 2 for synthetic training data** · **never carry w** to a new corpus or metric without re-sweeping both families

</div>
<div>

<Callout type="caveat">The GTEx generator trained on all samples, so absolute S_dist and TSTR are optimistic and not comparable to the RNAseqDB numbers. Comparisons <em>across w</em> are fair: every w shares the same leak.</Callout>

</div>
</div>

<!--
S28e — NN ratio 1.01–1.12, rising with w: high-w samples sit farther from training data, so no memorization.
Median diversity ratio 0.95–0.98 at every w: no mode collapse. S_dist change w 1 → 2: −0.004 GTEx / −0.010 RNAseqDB.
Caveats: γ uses a fixed 18,000 of 39,728 genes (a full matrix is 12.6 GB). Most of the S_dist gap to the bound (0.80 vs 0.94) is the model, not guidance: guidance moves it by at most a third of that gap.
"Isn't picking w on the reported metric optimistic?" Mildly. Non-brain 23: we beat IP3G's 93.4 at every w from 1.5 up (97.0 → 99.4). All 30: we beat its 91.8 only from w = 3 up (93.2, 94.9, 95.3; w = 2 gives 91.0).
EXPECT: "Why not report w = 5?" +3 fidelity points at TSTR F1 0.62. On the non-brain 23 we beat IP3G from w = 1.5 up, but on all 30 only from w = 3 up, so the headline depends on guidance in brain.
-->
