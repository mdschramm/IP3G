---
layout: section
---

<div class="kicker">Extending DeepInsight</div>

# The 16-channel encoding

---

# At 128×128×1, almost every gene shares a pixel

<StatRow k="S7.stats" />

<div class="grid grid-cols-[1fr_1fr] gap-6 items-start mt-2">
<div>
<img src="/figures/existing/collision_hist_128x1.png" class="fig" style="max-height: 230px" />
<div class="figcap">Genes per occupied pixel. 39,728 GTEx genes land on only 8,581 of 16,384 pixels.</div>
</div>
<div>

- A synthetic image is useful as expression data **only if it decodes back to genes**, and collisions make the decoding ambiguous
- Collided pixels are **more** tissue-discriminative than singletons (higher median ANOVA F, p < 0.01), so dropping them isn't an option

<img src="/figures/existing/collision_disc_128x1.png" class="fig mt-2" style="max-height: 150px" />

</div>
</div>

<!--
S7 — 39,728 GTEx genes onto 16,384 pixels: only 8,581 pixels are used.
A synthetic image is only useful as expression data if it can be decoded back to genes; collisions make that ambiguous.
Collided pixels are more tissue-discriminative than singletons (higher median ANOVA F, p < 0.01), so we can't simply drop them.
-->

---

# Design: rank genes per pixel, give the top 15 their own channel

```mermaid {scale: 0.55}
flowchart LR
  P["genes sharing pixel (x, y)"] --> R["rank by ANOVA F (tissue)"]
  R -->|"ranks 1–15"| C["channels 0–14 · one gene each · exact"]
  R -->|"rank 16+"| O["channel 15 · average of the rest"]
  C --> S["per-channel max scaling → 0–1"]
  O --> S
  S --> A["+ occupancy mask · gene→(pixel, ch) map · channel scales"]
```

<img src="/figures/rendered/encoding_channels.png" class="fig mt-1" style="max-height: 200px; margin: 0 auto" />
<div class="figcap text-center">One real GTEx lung sample, all 16 channels. Deeper channels get sparser: only pixels with that many colliding genes light up.</div>

<StatRow k="S8.stats" small class="mt-2" />

<!--
S8 — Genes at each pixel are ordered by ANOVA F-statistic for tissue. Ranks 1–15 get channels 0–14 exactly; everything beyond averages into channel 15.
Each channel is scaled to [0, 1] by its own max. Three side artifacts travel with the images: occupancy mask, gene→(pixel, channel) map, per-channel scales.
That makes the encoding exactly invertible for every gene outside channel 15.
If asked: GTEx/TCGA files arrive already log2(x+1) from Xena (no log applied by us); RNAseqDB gets log2(FPKM+1) + clip in our loader. Decoded vectors are in log2 units.
-->

---

# Why not just raise the resolution?

<div class="grid grid-cols-[1fr_1.1fr] gap-8 items-start">
<div>

<HBars k="S9.collided" :labelW="150" />

- Random gene pairs correlate at r ≈ 0.075. Single-channel collisions are **genuinely co-expressed**, so averaging them is defensible.
- Our channel-15 overflow pairs are **not** (r = 0.053, 17% negative), because channels are assigned by importance rather than correlation. A known limitation of the encoding.

<img src="/figures/existing/overflow_analysis.png" class="fig mt-2" style="max-height: 140px" />
<div class="figcap">Who gets averaged (GTEx): overflow genes pile up at low tissue F-statistic, because each pixel's least informative genes go to channel 15.</div>

</div>
<div>

<DTable k="S9.rows" cols="cfg:Config|var:>Variance kept|r:>Colliding-pair r|train:Trainable today?" dense />

<img src="/figures/existing/reconstruction_fidelity.png" class="fig mt-3" style="max-height: 150px" />
<div class="figcap">Round-trip fidelity, GTEx 128×128×16: channels 0–14 are exact; the 387 overflow genes in channel 15 keep about half their variance.</div>

</div>
</div>

<!--
S9 — Resolution alone doesn't fix collisions until 512², and attention at 64² then needs 8–34 GB — not trainable on a T4.
Random gene pairs correlate at r ≈ 0.075; single-channel collisions are genuinely co-expressed, so averaging them is defensible.
Our channel-15 overflow pairs are not (r = 0.053, 17% negative): channels are assigned by importance, not by correlation. Name this weakness before someone else does.
Overflow figure (GTEx): 387 of 39,728 genes (1.0%) are averaged; their F-statistics pile up near 0 (Mann-Whitney p = 2e-34). Rank is within a pixel, so a fairly informative gene in a crowded pixel can still land in channel 15 — that's the red tail. x-axis clipped at F = 500.
-->

---

# The encoding ceiling (M3.5): real → image → real, no model

<div class="grid grid-cols-[1.1fr_1fr] gap-8 items-center mt-4">
<div>

```mermaid {scale: 0.72}
flowchart LR
  R["real RNAseqDB<br/>9,147 samples"] --> E["encode<br/>128×128×16"] --> D["decode"] --> M["Viñas metrics"]
  R --> M
```

- Every RNAseqDB sample makes the round trip and gets scored with Viñas's own metrics. **6 of 6 gate checks pass.**
- **Every generated result that follows is read against this row**, not against 1.0

</div>
<div>
<StatRow k="S10.stats" :cols="2" />
</div>
</div>

<!--
S10 — Every RNAseqDB sample round-tripped through the encoding and scored with Viñas's own metrics. Gate passed 6 of 6 checks.
Every generated result later is read against this row, not against 1.0.
-->
