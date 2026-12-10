# Evaluation and Validation

How to validate a trained classifier, GAN, or diffusion model, and where the scripts that do it
live.

## Overview

`evaluation/` is split by how often a script gets run:

- **`evaluation/gates/`** — recurring validation. Run these against every relevant training run;
  they're the standing pass/fail (or at least pass/investigate-further) checks.
- **`evaluation/diagnostics/`** — one-off investigations. Written to answer a specific question
  (why are these two classes confused? does this preprocessing config lose more genes?) and run
  by hand when something needs deeper digging, not on every run.
- **`evaluation.py`**, **`vinas_metrics.py`**, **`test_vinas_equivalence.py`** stay at the top
  level of `evaluation/` — `evaluation.py` is the single most-used script (accuracy/confidence/mAP
  across all three model types); `vinas_metrics.py` is the shared metrics library the `gates/`
  scripts build on, and `test_vinas_equivalence.py` is its regression test.

Every script here writes under `output/evaluation/...` (via
`preprocessing.artifact_paths.PreprocessingConfig.evaluation_dir`, which nests by dataset/config
tag the same way the rest of the pipeline's output dirs do) — nothing should write into
`evaluation/` itself.

## Validating a classifier run

```bash
python -m evaluation.evaluation --mode accuracy
python -m evaluation.evaluation --mode confidence
```

If the classifier was trained on synthetic data as part of a train-on-synthetic (TSTR)
comparison, see "Validating a diffusion run" below instead — that's a different report, not a
plain accuracy check.

If per-class accuracy is uneven or two specific classes keep getting confused for each other:

```bash
python -m evaluation.diagnostics.diffusion_difficult_classes --mode all
```

## Validating a GAN run

```bash
python -m evaluation.evaluation --mode map --source gan
```

For a qualitative spot-check (does a class actually look like the tissue it's supposed to be):

```bash
python -m evaluation.diagnostics.visualize_gan_samples
```

## Validating a diffusion run

Run in this order — each step reads against the one before it:

0. **`evaluation/gates/covariate_ceiling.py`** (M7) — the *label*-side ceiling, where M3.5 is the
   encoding-side one. Model-free, CPU, minutes. For each (tissue, condition, subtype) cell and
   each conditioned covariate it measures how well REAL data separates that covariate, by AUC
   against a multi-draw permuted-label null. Run it before training: it is the referent every
   synthetic covariate number is read against, and it selects which cells a covariate sweep can
   resolve at all.

   It also catches the failure mode nothing else does. A model that emits convincingly distinct
   stage I and stage IV profiles in a cell where real data barely separates them is hallucinating,
   and without a measured ceiling that reads as the best result in the table.

   **Never score a covariate by accuracy against the majority class** — conditional cells are
   imbalanced (lung/luad stage is 392 early vs 103 late), so a genuinely discriminating classifier
   scores below the majority baseline and reads as null. That metric gave the wrong answer twice
   while this work was being planned.

   ```bash
   RUN_DATASET=rnaseqdb python -m evaluation.gates.covariate_ceiling
   ```

1. **`evaluation/gates/roundtrip_fidelity.py`** (M3.5) — the encoding-fidelity ceiling. Run once
   per preprocessing config, before training even starts: it measures how much fidelity the
   image encoding itself loses (real → image → real), independent of any model. Every later
   diffusion score should be read against this ceiling, not against 1.0.

   ```bash
   python -m evaluation.gates.roundtrip_fidelity --width 128 --height 128 --channels 16
   ```

2. **`evaluation/gates/synthetic_fidelity.py`** (M5) — synthetic vs. real, same Viñas et al. §5.2
   metrics as the M3.5 gate, run against a trained checkpoint's generated samples.

   ```bash
   RUN_DATASET=rnaseqdb python -m evaluation.gates.synthetic_fidelity \
       --checkpoint <path-to-ema-checkpoint>.weights.h5
   ```

3. **`evaluation.py --mode map --source diffusion`** — per-class fidelity via latent→phenotype
   mAP, the same check used for GAN.

4. **`evaluation/gates/tstr_report.py`** (M6) / **`evaluation/gates/decoded_tstr.py`** (M6b) —
   train-on-synthetic-test-on-real: is a classifier trained on synthetic samples as good as one
   trained on real ones? M6b additionally decodes the replica back to gene vectors first, closer
   to Viñas et al.'s own procedure. Both require a checkpoint trained with `--split vinas` (see
   `CLAUDE.md`'s M6 section) — a checkpoint trained on the full corpus has seen the test set and
   every number downstream is meaningless.

   ```bash
   RUN_DATASET=rnaseqdb python -m evaluation.gates.tstr_report
   RUN_DATASET=rnaseqdb python -m evaluation.gates.decoded_tstr \
       --synthetic-dir <path-to-replica> --mode diagnostic
   ```

5. **`evaluation/gates/covariate_counterfactual.py`** (M7) — the measurement a classifier cannot
   make. TSTR is satisfied by a generator that only reproduces the corpus marginal: if "male"
   samples look like the average male, a classifier scores perfectly whether or not the model
   learned what sex *does* to expression within a fixed tissue. This generates matched pairs that
   differ in one attribute **from the same noise**, decodes both, and compares the synthetic delta
   against the real within-cell delta by cosine and norm ratio.

   For `sex` it reports the cosine twice, with and without the four chrY genes — all four land on
   a single uncollided pixel (which one depends on the t-SNE run: (38,70) locally, (36,69) on the
   VM), so a model can score near-perfectly on sex by learning that pixel alone. The chrY-excluded
   number is the real test. The gate works in gene space, after reconstruction, so it is unaffected
   by which pixel they occupy.

   ```bash
   RUN_DATASET=rnaseqdb python -m evaluation.gates.covariate_counterfactual \
       --checkpoint <ema>.weights.h5 --cells kidney/tumor/kirc --covariates sex,age
   ```

6. **`evaluation/diagnostics/umap_real_vs_synthetic.py`** — the sample-level figure from Viñas
   et al.'s `example_synthetic_data.ipynb`, extended with a panel per covariate. Every other
   t-SNE in this repo is the *gene*-level embedding that fixes pixel positions; this is the
   sample-level "do synthetic samples land where real ones do" question. Combinations the corpus
   never contains are drawn with an open marker.

   ```bash
   RUN_DATASET=rnaseqdb python -m evaluation.diagnostics.umap_real_vs_synthetic \
       --synthetic-dir <grid-or-replica>          # --method tsne avoids the umap-learn dep
   ```

If a guidance-scale choice needs justifying, or samples look suspiciously uniform or suspiciously
close to specific training examples:

```bash
python -m evaluation.diagnostics.diffusion_sample_fidelity_analysis --mode all --guidance-scale <w>
python -m evaluation.diagnostics.visualize_diffusion_samples
```

## When a metric looks wrong

These are independent of any trained model and useful for isolating whether a problem is in the
preprocessing/encoding step rather than the model itself:

| Script | What it checks |
|---|---|
| `evaluation.diagnostics.pixel_collision_analysis` | How many genes collide onto the same pixel at a given width/height/channels, and whether collision pixels are still discriminative |
| `evaluation.diagnostics.gene_reconstruction_analysis` | Reconstruction fidelity for a given preprocessing config — exact vs. collision-averaged gene accounting |
| `evaluation.diagnostics.diffusion_preprocessing_eval` | Visualizes the EDM2 forward-noising process on real preprocessed samples |
| `evaluation.diagnostics.explore_data` | Ad-hoc dataset exploration — class balance, example images, pixel-value distribution |

Both `pixel_collision_analysis` and `gene_reconstruction_analysis` take the same
`--width/--height/--channels` flags as `preprocessing.prepare_training_data`, for comparing
alternate preprocessing configs (see `CLAUDE.md`'s "Evaluating and Comparing Preprocessing
Configurations").

## Shared library

`vinas_metrics.py` is the adapter over the pinned third-party Viñas et al. metrics implementation
(`external/`) that every `gates/` script builds on. After touching it, or the `external/`
submodule it wraps, re-run its regression test:

```bash
python -m evaluation.test_vinas_equivalence
```
