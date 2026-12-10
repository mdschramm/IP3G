# Before presenting (from the talk guide's "Before you present" list, plus deck items)

- [ ] Add the Table 4 comparison (S24) to the GTEx comparison page so 94.0 / 91.8 / 88.1 have a citable source (on-slide reminder on S24).
- [ ] Reconcile "36 of 52" (paper text) with "35 of 54" (Fig. 9 transcription) via Fig. C.16 (on-slide reminder on S25).
- [ ] Pull the activation-magnitude figures for S16 from the vault (`2026-05-26 Activation Magnitude Spikes`, `2026-05-07 Run 1-3 History`).
- [ ] Fix the docstring in `create_multichannel_expression_images_from_tsne`: input is log2 values, not "RSEM counts".
- [ ] Update any wording that says "beats Viñas on condition" → "matches" (the deck already says matches).
- [ ] Remove the two `Callout type="todo"` boxes once resolved.

## Regenerating figures

    python -m evaluation.diagnostics.fetch_talk_samples      # ~10 min, byte-range reads from GCS
    python -m evaluation.diagnostics.render_talk_figures     # writes public/figures/rendered/

Numbers on slides come from `data/talk.json` (keyed by talk-guide slide id).
