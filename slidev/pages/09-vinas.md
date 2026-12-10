---
layout: section
---

<div class="kicker">Diffusion vs Viñas on RNAseqDB</div>

# Synthetic data as a stand-in for real training data

<p class="muted">8-attribute model at w = 1.0, trained on the 6,860-sample train split only. Leak-free donor-split rows are cited wherever both exist.</p>

---

# TSTR protocol: the train/test boundary is asserted, not hoped for

```mermaid {scale: 0.7}
flowchart LR
  S["make_split()<br/>single definition"] --> TR["train split<br/>6,860 real"]
  S --> TE["test split<br/>2,287 real · never seen"]
  TR --> GEN["EDM2 generator<br/>--split vinas | donor"]
  GEN --> SPL["split_indices.npz<br/>persisted beside checkpoint"]
  GEN --> REP["synthetic replica<br/>6,860 rows, matched by sample_id"]
  SPL -.->|"asserted"| REP
  REP --> C1["classifier trained on synthetic"]
  TR --> C2["classifier trained on real"]
  C1 --> EV["evaluate both on TEST"]
  C2 --> EV
  TE --> EV
  EV --> GAP["headline = gap<br/>synthetic − real"]
  classDef hl fill:#2B4C9B,color:#fff,stroke:#2B4C9B
  class GAP hl
```

<!--
Protocol slide, supports S29–S31 (from the M6 section of CLAUDE.md / S13).
make_split is the single definition of the boundary; four call sites share it. The trainer persists split_indices.npz so the replica generator asserts it matches.
A replica built against a different partition would train the classifier on synthesized test samples and report an excellent, meaningless number.
--split is not optional for M6: a checkpoint trained without it has seen the whole corpus.
-->

---

# Distributional fidelity (M5), and the model wants no guidance

<div class="grid grid-cols-[1.1fr_1fr] gap-8 items-start">
<div>

<DTable k="S29.rows" cols="m:|sdist:>γ S_dist|sdend:>γ S_dend" />

- **Read each result against its own bound.** The absolute numbers differ in sample count and gene set, so lead with the ratio.
- **w = 1.0 beats w = 2.0 by 3.6σ** of the bound: guidance trades away the diversity γ measures. S_dend ties within its spread (0.011).

</div>
<div>

<HBars k="S29.ratio" :labelW="140" />

<img src="/figures/rendered/rnaseqdb_real_vs_synth.png" class="fig mt-2" style="max-height: 210px" />

</div>
</div>

<!--
S29 — Ours, 8 attributes, w = 1.0, all 2,287 test samples: S_dist 0.9528, S_dend 0.211. Real-vs-real bound 0.9710 ± 0.0028.
Same model at w = 2.0: 0.9426 / 0.222. Viñas GAN 0.920 / 0.215 (their bound 0.947).
Ratio to own bound: ours 0.981, Viñas 0.971.
-->

---

# Headline: replacing real training data costs a sixth as much on tissue

<div class="grid grid-cols-[1.35fr_1fr] gap-8 items-center">
<div>
<HBars k="S30.gaps" :labelW="270" />
</div>
<div>

- **M6b is the controlled comparison**: same MLP, same gene-vector representation, same split procedure, so **the generator is the only difference**. Tissue gap is 3–8× smaller than Viñas, depending on arm and split.
- **Condition (tumor vs normal) ties** Viñas on the leak-free split: <N k="S30.condition" />
- Viñas's own split doesn't group donors either, so **the donor rows are the conservative comparison**

</div>
</div>

<!--
S30 — Tissue macro-F1 gap: ours CNN on images, donor split −0.0106 (−0.0084 Viñas split); ours MLP on decoded vectors, donor split −0.0212 (−0.0166 Viñas split);
Viñas GAN −0.0638; encoding ceiling (M3.5) −0.0015.
Condition: −0.0046 vs −0.0046 on the leak-free split (−0.0028 on the Viñas split). Near-saturated for everyone. Say "matches", not "beats".
-->

---

# Decoded vectors look like expression data, with one exception

<StatRow k="S31.stats" />

<div class="mt-6">

- **The exception:** a continuous diffusion model fills the **point mass at zero** with small positive values
- No effect on TSTR, but it matters if the vectors are used as expression data
- Unchanged across 4 vs 8 attributes and across both splits. **On the next-steps list.**

</div>

<!--
S31 — 0.9999 per-gene mean correlation; 0.981 per-gene std correlation; < 0.05% outside real per-gene range (4-attribute model);
exact zeros 3.0–3.4% synthetic vs 6.5% real.
-->
