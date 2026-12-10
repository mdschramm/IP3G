---
layout: default
---

# Takeaways, threats to validity, next steps

<div class="grid grid-cols-3 gap-5 mt-3 text-sm">
<div class="panel">

### What holds

- The 16-channel encoding keeps **99.5% of variance**
- **Beats IP3G** on Table 4 and coverage, both corpora
- Tissue TSTR cost **≈ ⅙ of Viñas's**, leak-free; condition matches
- Grade, sex, stage move expression **the right way**
- Guidance is a **measured trade-off**: +12 fidelity for −0.16 TSTR F1

</div>
<div class="panel">

### Caveats

- A different encoding from IP3G (16 channels vs 1)
- The GTEx / TCGA generators saw the full corpus (as IP3G's did)
- Fig. 9 values were read by eye
- Macro vs weighted F1
- Viñas-split donor leak **measured**: ≤ 0.008 (age on vectors +0.040)

</div>
<div class="panel">

### Next

- Stronger covariate magnitude (0.1–0.6× real)
- A **per-attribute** guidance scale
- Fix the **exact-zero deficit**
- A Table 5-style **augmentation** test
- **Halve training** (converged by step 15,000)

</div>
</div>

<!--
S37 — One minute. Read the left column, point at the middle column, end on "Next".
-->
