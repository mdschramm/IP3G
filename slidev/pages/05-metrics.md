---
layout: section
---

<div class="kicker">How fidelity is measured</div>

# Each score has a measured ceiling, never 1.0

---

# A ladder of questions, each read against the one below

<div class="grid grid-cols-[1.6fr_1fr] gap-6 items-center">
<div>
<Ladder />
<div class="figcap">Read bottom-up. The shaded rungs need no model: they set the referent.</div>
</div>
<div>

- Results against **IP3G** use **class fidelity**; results against **Viñas** use **distributional fidelity + TSTR**
- The two families pull in **opposite directions** under guidance (S28)
- Only the counterfactual asks whether a covariate *does* what it does in real data

</div>
</div>

<!--
S11 — Define every measure once here; results slides then point back. No score is read against 1.0; each has a measured ceiling or bound.
Layers: encoding ceiling (M3.5), label ceiling (M7 covariate ceiling, S32), class fidelity (CNN, IP3G protocol),
distributional fidelity (γ S_dist, S_dend, Viñas §5.2), usefulness (TSTR, Viñas §5.2.2),
realism and safety (decoded statistics, diversity, nearest neighbour), counterfactual (M7, S33).
-->

---

# Class fidelity · distributional fidelity · TSTR

<div class="grid grid-cols-2 gap-6">
<div class="panel">

### Class fidelity (IP3G protocol)

- `Classifier.py` **matched to IP3G's Table 2** (kernel 15; 32→256→512→768); stratified 75/25
- 100 samples per class at w = 3, scored by the frozen CNN: **the fraction labelled as the prompted class**
- Coverage framings **B / C / A**: classes both methods produce / only we produce / all classes, with IP3G's missing ones at 0%

</div>
<div class="panel">

### Distribution + usefulness (Viñas protocol)

- **γ S_dist / S_dend**: correlation between real and synthetic gene–gene distance matrices, using their code (speed-ups verified identical)
- **TSTR (M6)**: train on the 6,860-sample synthetic replica, test on 2,287 real; the headline is **the gap** to a real-trained classifier
- **M6b**: the same replica decoded to gene vectors, MLP(64, 64) as in Viñas

</div>
</div>

<!--
S12 + S13 merged.
S12: Real-data CNN acc/prec/rec/F1; early stopping patience 5. Paired statistics: sign test, Spearman/Pearson, brain vs non-brain split.
Confusion diagnostics: class-centroid correlation percentile, softmax entropy, within/between spread ratio.
"Why is precision higher than recall?" Both Keras metrics are averaged per batch, not sklearn's; comparable to IP3G only because IP3G's code computes them the same way.
S13: γ bound = real vs real on disjoint halves, 5 runs, same n. SDCC = (γ real tree − γ synthetic tree)² — our diagnostic, not in Viñas.
TSTR metrics: macro-OvR AUC, macro-F1, weighted F1, accuracy; 5 seeds.
S14 (realism, safety, negative control) moved to the appendix.
EXPECT: "Is your fidelity the same as their confidence?" Ours is stricter: it checks the true prompted label, where Eq. 6 only checks agreement with a code's majority label.
EXPECT: "Your real-trained F1 is far below theirs." An MLP on our real vectors gets macro-F1 0.955 vs their 0.986, but our weighted F1 (0.98) is close. They most likely report weighted F1. Compare gaps.
-->
