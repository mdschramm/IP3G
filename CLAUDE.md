# IP3G — GTEx Gene Expression Image Generation

## Project Overview
Generates synthetic gene expression images from GTEx tissue samples using GAN and diffusion models. Input: normalized RNA-seq counts + tissue phenotype metadata. Output: 128×128 images representing per-tissue expression profiles.

Pipeline: GTEx raw data → preprocessing → image representation → GAN or diffusion training → evaluation

## Module Structure

| Module | Entry point | Purpose |
|--------|-------------|---------|
| `preprocessing/` | `prepare_training_data.py` | Normalize GTEx data → `.npy` arrays + images |
| `gan/` | `model.py` | WINFOGAN training and generation |
| `classifer/` | `Classifier.py` | Tissue-type classifier (intentional typo — leave as-is, all imports match) |
| `diffusion/` | `diffusion_train.py` | EDM2 (Karras et al.) U-Net training; `diffusion_edm_sample.py` for inference — see `diffusion/ARCHITECTURE.md` for full model details |
| `evaluation/` | `evaluation.py` | Accuracy, confidence, mAP metrics on trained models. Recurring validation gates live in `evaluation/gates/`, one-off investigative scripts in `evaluation/diagnostics/` — see `evaluation/evaluation_and_validation.md` for which to run against which type of training run |
| `explorer/` | `control.py` (laptop), `server.py` (VM) | Interactive UI for the RNAseqDB A=8 model: on-the-fly generation, real-vs-synthetic t-SNE, per-sample image + gene-vector pages, VM on/off and live container logs — see "Explorer" below |

## Data Flow

```
GTEx/TCGA raw files (GTEX_phenotype, gtex_RSEM_*, gtex_gene_*, TCGA_phenotype_*, tcga_RSEM_*)
  └─ preprocessing/ ──► output/preprocessing/          # shared, read-only for all models
       └─ gan/          ──► output/gan/{local|remote}/
       └─ diffusion/    ──► output/diffusion/{local|diagnostic}/     # no "remote" mode — see Key Configuration
       └─ classifer/    ──► output/classifier/{local|remote}/
            └─ evaluation/ reads classifier + model outputs
```

Preprocessing paths and image shape (width/height/channels) are centralized in
`preprocessing/artifact_paths.py` (`PreprocessingConfig` / `DEFAULT_CONFIG`) — every module above
imports from it rather than hardcoding paths. The default config (128×128×16) resolves to the
existing unsuffixed `output/preprocessing/` paths; any other width/height/channels combination
resolves to a tagged subdirectory instead — `output/preprocessing/{W}x{H}x{C}/` and
`output/evaluation/{W}x{H}x{C}/` — so alternate configurations (e.g. built for a preprocessing
comparison) never collide with or overwrite the production artifacts.

## Running Locally (sanity checks, low epoch counts)

Run from project root with the `dataexplr` conda environment:

```bash
python -m preprocessing.prepare_training_data
python -m gan.model --train --refresh --epochs 5
python -m gan.model --generate --samples-per-class 10
python -m classifer.Classifier
python -m diffusion.diffusion_train --mode local
python -m diffusion.diffusion_edm_sample --mode local --checkpoint output/diffusion/local/checkpoints/diffusion_model_final.weights.h5 --generate-dataset --samples-per-class 10
python -m evaluation.evaluation --mode accuracy
python -m evaluation.evaluation --mode map
```

Before a real local training run (especially diffusion, which loads the full feature array into
RAM), sanity-check that it fits your machine's memory rather than assuming it does — see
"Local memory feasibility" below.

## Evaluating and Comparing Preprocessing Configurations

`preprocessing/prepare_training_data.py` accepts `--width/--height/--channels` (default
128/128/16, i.e. production) to build an alternate-resolution/channel dataset — used, for
example, to compare the production 16-channel scheme against single-channel candidates at other
resolutions:

```bash
python -m preprocessing.prepare_training_data --width 256 --height 256 --channels 1
```

The t-SNE embedding and gene-importance ranking are size/channel-independent and are always
reused from the shared `output/preprocessing/` artifacts — only the size-dependent outputs
(resized images, occupancy mask, gene→pixel→channel map, per-channel scales) get rebuilt, into
the config's tagged subdirectory (see Data Flow above).

Two evaluation scripts, both parameterized the same way, analyze the result:

```bash
python -m evaluation.diagnostics.pixel_collision_analysis --width 256 --height 256 --channels 1        # gene/pixel collision counts + discrimination power
python -m evaluation.diagnostics.gene_reconstruction_analysis --width 256 --height 256 --channels 1     # reconstruction fidelity; exact vs. collision-averaged gene accounting
```

`evaluation/diagnostics/diffusion_preprocessing_eval.py` (no size/channel args — always runs
against `DEFAULT_CONFIG`) visualizes the EDM2 forward-noising process on real preprocessed
samples, independent of any trained model.

## TCGA Support (flat single-target corpus, same pipeline as GTEx)

`RUN_DATASET=tcga` runs through the *same* `preprocessing/prepare_training_data.py` entry
point GTEx uses. TCGA is not RNAseqDB-shaped — it has one fine-grained classification target,
not several factorized attributes — it just ships different raw files with a different
phenotype column layout:

| | GTEx | TCGA |
|---|---|---|
| RSEM file | `gtex_RSEM_Hugo_norm_count` | `tcga_RSEM_Hugo_norm_count` |
| Phenotype file | `GTEX_phenotype` | `TCGA_phenotype_denseDataOnlyDownload.tsv` |
| Gene rows | 58,581 genes, Hugo symbols | **identical, same order** — both are from the UCSC Xena Toil recompute, confirmed by a byte-for-byte diff of the gene-symbol column |
| Primary label → `y_primary_disease_or_tissue.npy` | `body_site_detail` (col 1) — 54 tissue classes | `_primary_disease` (col 3) — 33 cancer types + 1 `NA` (1 RSEM sample has no phenotype row) |
| Secondary label → `y_primary_site.npy` | `_primary_site` (col 2) — 32 classes | `sample_type` (col 2) — tumor/normal/metastatic/etc., 7 classes + `NA` |

`preprocessing/preprocess_data.py` resolves the raw file names and the two phenotype-column
indices from a small per-dataset table (`_RAW_SOURCES`), keyed by the same
`RUN_DATASET`/`DEFAULT_DATASET` mechanism `artifact_paths.py` already uses. No new entry point
and no `--dataset` flag were added, consistent with the RUN_DATASET convention below.

```bash
RUN_DATASET=tcga python -m preprocessing.prepare_training_data
```

Verified without running the full pipeline (a remote job was using the machine at the time):
gene rows are byte-identical and in identical order between the two RSEM files (`diff` = 0
lines across all 58,581 rows), the RSEM matrix has a uniform column count with no non-numeric
values and no duplicate sample IDs in either file, and 10,534/10,535 TCGA RSEM sample columns
join to a phenotype row by exact sample-ID string match (the 1 unmatched sample falls back to
`"NA"`, the same fallback GTEx's `get_phenotypes` already uses for any unmapped ID).

Two adjustments were necessary to make this work, both in `preprocessing/`:
- **Blank-field fix** (`preprocess_data.py:generate_phenotype_mapping`): ~72 TCGA samples have
  an empty `sample_type` field. A blank field previously became the literal phenotype value
  `""`, which would show up as a spurious extra class; it now maps to `"NA"`, the same as a
  missing sample ID. GTEx never has blank fields in either of its two label columns, so this is
  a no-op there.
- **Output-directory fix** (`prepare_training_data.py`): the shared, size/channel-independent
  artifacts (`data.npy`, `samples.npy`, `tsne_results.npy`, `y_primary_disease_or_tissue.npy`,
  etc.) were written to the literal `SHARED_DIR` module constant instead of
  `config.dataset_dir`. That was silently correct for GTEx (`dataset_dir == SHARED_DIR` there)
  and never triggered for RNAseqDB, which has its own separate `prepare_rnaseqdb_data.py` entry
  point and never calls this function — but TCGA is the first dataset to actually reach this
  code path through `prepare_training_data.py`, and without the fix its `data.npy` etc. would
  have landed in (and overwritten) the shared GTEx directory. Now uses `config.dataset_dir`, so
  TCGA nests under `output/preprocessing/tcga/` like every other non-default dataset.

**Diffusion training is now wired up too** (`diffusion/diffusion_config.py`). `get_config()`
used to decide whether to apply RNAseqDB's factorized-conditioning overlay by checking
`DEFAULT_CONFIG.dataset != GTEX_DATASET` — true for any non-GTEx corpus, TCGA included, so it
would have tried to load an `attribute_vocab.json` that TCGA's (flat, GTEx-shaped)
preprocessing never produces and raised `FileNotFoundError`. Fixed with an explicit
`FACTORIZED_DATASETS = {"rnaseqdb"}` registry: `get_config()` now applies the factorized
overlay only for datasets in that set, and a new `_flat_dataset_overlay` for every other
non-GTEx dataset (currently just TCGA) — it keeps GTEx's label contract (`class_labels` stays
`[B]`, not `[B, A]`) and only corrects what's actually corpus-specific: `num_classes` (read
back from the real `y_primary_disease_or_tissue.npy` shape rather than assuming GTEx's
hardcoded 54), the measured `sigma_data`/`P_mean`, and nesting `checkpoint_dir`/`sample_dir`
under `output/diffusion/{mode}/tcga/`. See `diffusion/ARCHITECTURE.md` §10 for the detailed
account, including the synthetic-fixture test that exercised this path before any real TCGA
preprocessing existed.

```bash
RUN_DATASET=tcga python -m diffusion.diffusion_train --mode local
```

**Still not adjusted — not requested this pass:**
- `classifer/ClassiferSmall.py`'s `LABEL_FILE_BY_DATASET` has no `"tcga"` entry — it fails
  cleanly with an explicit error today rather than silently misbehaving; adding
  `"tcga": "y_primary_disease_or_tissue.npy"` would enable it.
- `gan/model.py` was not audited for RUN_DATASET/dataset-directory support at all.

## Factorized Conditioning and Synthetic Evaluation (RNAseqDB)

With `RUN_DATASET=rnaseqdb`, `diffusion_config.get_config()` overlays a factorized
conditioning spec read from `attribute_vocab.json` — one embedding table per attribute
(tissue/condition/subtype/source), each with its own null token — and re-reads the corpus's
measured `sigma_data`. The GTEx flat single-softmax path is untouched and still builds, so the
existing GTEx checkpoint stays loadable. `class_labels` is `[B]` on the flat path and `[B, A]`
on the factorized one; the model keeps the same four inputs either way.

**Guidance scale (`--guidance-scale` / `w` in CFG sampling) does not transfer between GTEx and
RNAseqDB.** `w` trades per-sample class fidelity against population match, so each corpus and
each metric family needs its own measured value, not a shared default. RNAseqDB's factorized
15-way tissue conditioning found `w=1.0` best on γ-distributional and TSTR metrics (M5). A
six-point GTEx sweep (w ∈ {1, 1.5, 2, 3, 4, 5}, fine-tuned checkpoint) found the following:
- fidelity rises from 79.9% to 91.8%, almost all of it in the 13 brain regions (54% → 85%;
  other tissues 88% → 94%);
- TSTR macro-F1 falls from 0.781 to 0.618 and S_dist from 0.802 to 0.758, both at an
  accelerating rate beyond `w=2`;
- there is no memorization (NN ratio ≥ 1) and no collapse.

GTEx stays at `w=3.0` for the IP3G comparison, which is a per-prompt fidelity metric; for
synthetic training data prefer `w≈2`. Re-run a sweep on *both* metric families for any new
corpus or conditioning scheme. See `diffusion/ARCHITECTURE.md` §6 for the table.

```bash
# bounded local probe — mmap + evenly-spaced gather, so the 9.6GB array is never resident
RUN_DATASET=rnaseqdb python -m diffusion.diffusion_train --mode local \
    --max-samples 64 --steps 4 --scratch-dir /tmp/probe

# M5: synthetic vs real, Vinas et al. §5.2 metrics, composition-matched to the test split
RUN_DATASET=rnaseqdb python -m evaluation.gates.synthetic_fidelity \
    --checkpoint output/diffusion/local/rnaseqdb/checkpoints/diffusion_model_ema.weights.h5
```

`evaluation/gates/synthetic_fidelity.py` (M5) reuses `evaluation/vinas_metrics.py` — the same
harness as the M3.5 gate (`evaluation/gates/roundtrip_fidelity.py`), with synthetic data in place of
roundtripped real data. It drops M3.5's per-gene sections, which only mean something for paired
data, and keeps the distributional ones. **M3.5's numbers are M5's ceiling**: the encoding
already loses 0.072% of genes to pixel collisions before any model is involved, so read an M5
score against that ceiling rather than against 1.0. Both scripts take the train/test split from
`classifer/training_data.py:make_split`, so an M5 number and a classifier number refer to the
same held-out samples.

### M6 — train on synthetic, test on real (Viñas §5.2.2)

`make_split` is the single definition of the train/test boundary, and four call sites now share
it: `diffusion_train.py --split`, `generate_synthetic_replica.py`, `synthetic_fidelity.py`, and
`ClassiferSmall.py`. `mode="vinas"` cuts `int(0.75 × 9147) = 6860` train / **2287** test — the
same test-set size the paper reports. The trainer persists `split_indices.npz` beside
`norm_constants.json` so the replica generator can *assert* it matches rather than recompute and
hope; a replica built against a different partition would train the classifier on synthesized
test samples and report an excellent, meaningless number.

**`--split` is not optional for M6.** A checkpoint trained without it has seen the whole corpus,
and every TSTR number derived from it is void. It defaults to `none` so the GTEx flat path (no
`labels.csv`) is unchanged.

```bash
# 1. train on the 75% train split only  (remote; ~140 epochs over 6,860 samples)
RUN_DATASET=rnaseqdb python -m diffusion.diffusion_train --mode diagnostic --split vinas

# 2. synthetic replica of that same train split — 7.2 GB, memmap-written, resumable
RUN_DATASET=rnaseqdb python -m diffusion.generate_synthetic_replica \
    --checkpoint <ema>.weights.h5 --mode diagnostic --guidance-scale 2.0

# 3. four classifier runs: {tissue,condition} x {real,synthetic}, 5 seeds each
RUN_DATASET=rnaseqdb python -m classifer.ClassiferSmall --split vinas --attribute tissue \
    --runs 5 --out-suffix real_tissue
RUN_DATASET=rnaseqdb python -m classifer.ClassiferSmall --split vinas --attribute tissue \
    --runs 5 --out-suffix synth_tissue \
    --synthetic-dir output/diffusion/diagnostic/rnaseqdb/synthetic_w2

# 4. the comparison table
RUN_DATASET=rnaseqdb python -m evaluation.gates.tstr_report

# 5. M6b — the same replica decoded back to gene vectors, MLP(64,64) as in the paper
RUN_DATASET=rnaseqdb python -m evaluation.gates.decoded_tstr \
    --synthetic-dir output/diffusion/diagnostic/rnaseqdb/synthetic_w1 --mode diagnostic
```

### M6b — TSTR on decoded gene vectors

M6's CNN row differs from Viñas in the generator *and* the classifier family *and* the data
representation, so a gap between the two numbers cannot be attributed to any one of them.
`evaluation/gates/decoded_tstr.py` removes two: it runs the same replica back through
`reconstruct_gene_vectors` and hands the resulting `[N, 18154]` vectors to the same
`vinas_metrics.tstr_scores` MLP(64,64) harness, leaving the generator as the difference. It also
prints per-gene mean/variance agreement and the fraction of synthetic values outside the real
per-gene range — a generator can score well on TSTR while emitting vectors that are plainly not
expression data, since a classifier only needs the classes to stay separable.

Two things it does that M5's TSTR does not: the training rows are the decoded replica of the
**6,860-sample train split** and the test rows are the **2,287 real held-out samples** (M5 splits
a 512-sample slice internally and never touches the held-out set), and replica rows are matched to
corpus rows **by `sample_id`**, not by position — a bounded probe replica holds evenly-spaced rows,
so a positional assumption is wrong there and would pair correctly-shaped vectors with the wrong
labels. It standardizes on real *train* statistics, where M3.5 and M5 use whatever real slice they
hold; the difference is tiny but it is the leak-free choice and the output JSON records it.

`--synthetic-dir` swaps the *training* rows only; validation always stays on the real arrays at
`val_idx`. `ClassiferSmall`'s compiled `f1_m` is a batch-summed micro-F1 — under a one-hot
softmax that is arithmetically identical to accuracy — so `--runs` reports a separate sklearn
`final_report()` with macro-F1, weighted-F1 and macro-OvR AUC, matching
`vinas_metrics.tstr_scores`'s convention so CNN and MLP numbers can sit in the same table.

Three caveats belong on every M6 row and `tstr_report.py` prints them: the `vinas` split does not
group by donor (571 donors appear on both sides — inherent to reproducing their procedure, which
used the plain `split_train_test()`, not the patient-aware `split_train_test_v2()` in the same
utils file); the encoding loses 0.072% of genes before any model is involved, so M3.5's TSTR row
is the ceiling; and `sigma_data` was measured over the full corpus during preprocessing, so the
EDM preconditioning constant carries a whiff of test data. `make_split(mode="donor")` exists for
the leak-free rerun and is deliberately not used here.

### M7 — donor-level covariates: sex, age, stage, grade

`FACTORIZED_ATTRIBUTES` is now **8 wide**: the original four plus `sex`, `age`,
`stage`, `grade`. The first four come from filenames and TCGA barcodes; these four are
donor-level clinical facts joined on by `preprocessing/covariate_join.py` from three
tables — `GTEX_phenotype` (in repo), `Survival_SupplementalTable_S1_20171025_xena_sp`
(in repo, TCGA-CDR / Liu et al. 2018), and
`GTEx_Analysis_v8_Annotations_SubjectPhenotypesDS.txt` (repo root, public, ~20 KB,
fetched — GTEx's only source of age).

| covariate | levels | corpus coverage | AUC lift on real data | cells with signal |
|---|---|---|---|---|
| `sex` | female/male + unknown | 99.84% | +0.431 median | 21/21 |
| `age` | 7 decade bins + unknown | 99.39% | +0.197 median | 14/18 |
| `stage` | I/II/III/IV + 2 sentinels | 61.0% (90.8% of tumors) | +0.127 median | 12/15 |
| `grade` | low/high + 2 sentinels | 27.0% (40.2% of tumors) | +0.213 median | 6/6 |

**`histological_type` is deliberately excluded** — it is 78.4% explained by `subtype`
(and `subtype` 88.7% explained by it), so it buys a table and no new axis. `stage` and
`grade` by contrast explain only ~5% of each other and 14%/33% of `subtype`: genuinely
orthogonal. `stage` is the **union** of `ajcc_pathologic_tumor_stage` and
`clinical_stage`, which are near-disjoint (641 of 6,825 rows carry both) because cervix
and uterus are clinically staged while breast/lung/kidney are pathologically staged;
the union lifts TCGA coverage from 82.7% to 90.7%.

**Two sentinels, not one.** `unknown` means the value exists and was not recorded;
`not_applicable` means the concept does not apply. GTEx donors are non-diseased, so
every GTEx row is `not_applicable` for stage and grade — collapsing the two would make
that level a proxy for `source == "gtex"` and the stage table would partly learn "is
this GTEx". Both are real vocabulary values, distinct from the CFG null token, exactly
as `subtype == "none"` is.

**Age is binned by decade because GTEx publishes nothing finer.** Age is ordinal with no
natural threshold, so bin as finely as both halves support and aggregate afterwards:
`<40`, `<50` and `>=70` are all recoverable as unions of decades. `>=65` is not, because
60-69 straddles it — the accepted cost.

```bash
# labels only: skips t-SNE and image construction, leaves the 9.6 GB array untouched.
# --force is required, or the cached branch re-reads the OLD labels.csv and
# build_vocab raises KeyError: 'sex'.
RUN_DATASET=rnaseqdb python -m preprocessing.prepare_rnaseqdb_data --stages 1-4 --force --no-download
```

#### Two model-side changes came with A=8

- **`FactorizedConditioning` now normalizes by `sqrt(A)`, not `A`.** A plain mean shrinks
  the attribute signal as `1/sqrt(A)` relative to the fixed-size time embedding — going
  4→8 would have cost 29% of it and halved each table's share. Dividing by `sqrt(A)`
  holds the total constant for any A; only the per-attribute share falls (0.500 → 0.354).
- **`apply_factorized_dropout` takes `uncond_rate`** (default 0.0; 0.05 for RNAseqDB).
  Independent per-attribute dropout reaches the all-null row — plain CFG's negative side —
  with probability `dropout_rate^A`, and barely visits its neighbourhood either: rows with
  >= A-1 of A nulled occur ~3,550 times per 30k-step run at A=4 but **0.7 times** at A=8.
  0.05 rather than 0.10 because the effective per-attribute rate is
  `uncond_rate + (1-uncond_rate)*dropout_rate`, so 0.05 gives 0.145 — inside the
  function's own 0.15 default and close to the A=4 run's 0.10.

Both change conditioning scale, so **the existing A=4 checkpoint is not loadable or
resumable**. A=8 is a retrain.

#### New entry points

```bash
# M7 ceiling — how much covariate signal the REAL data carries, per cell. No model.
# Run BEFORE training: it sets the referent for every synthetic number and picks the
# demo cells. AUC against a multi-draw permuted null, never accuracy-vs-majority.
RUN_DATASET=rnaseqdb python -m evaluation.gates.covariate_ceiling

# arbitrary covariate combinations — the only way to ask for one. generate_dataset_edm
# builds rank-1 labels and crashes on a factorized checkpoint; generate_synthetic_replica
# only copies real label rows.
RUN_DATASET=rnaseqdb python -m diffusion.generate_covariate_grid \
    --checkpoint <ema>.weights.h5 --fix tissue=kidney,condition=tumor,subtype=kirc \
    --sweep sex,age --n 50

# does flipping ONE covariate move expression the way real data moves? A classifier
# cannot answer this — it is satisfied by a model that reproduces only the marginal.
RUN_DATASET=rnaseqdb python -m evaluation.gates.covariate_counterfactual \
    --checkpoint <ema>.weights.h5 --cells kidney/tumor/kirc --covariates sex,age
# ordinal diagnostic: every level pair, not just the widest span; --out-suffix keeps
# a variant run from overwriting the canonical covariate_counterfactual_<tag>_w<g>.json
RUN_DATASET=rnaseqdb python -m evaluation.gates.covariate_counterfactual \
    --checkpoint <ema>.weights.h5 --cells kidney/tumor/kirc --covariates stage \
    --all-pairs stage --out-suffix stagepairs

# sample-level real-vs-synthetic embedding (the Viñas notebook figure). Needs umap-learn,
# now pinned; --method tsne avoids the new dependency.
RUN_DATASET=rnaseqdb python -m evaluation.diagnostics.umap_real_vs_synthetic \
    --synthetic-dir output/diffusion/diagnostic/rnaseqdb/covariate_grid_w2
# --paired-panels: real filled / synthetic hollow per level, plus a <png>_knn.json with
# kNN agreement and a train-real/test-synthetic linear probe (real CV AUC as referent).
# --exclude-chry drops the chrY genes and their |r|>0.3 correlates first.
RUN_DATASET=rnaseqdb python -m evaluation.diagnostics.umap_real_vs_synthetic \
    --synthetic-dir output/diffusion/diagnostic/rnaseqdb/covariate_grid_w2 \
    --real-filter tissue=kidney,condition=tumor,subtype=kirc \
    --paired-panels sex,grade --exclude-chry --output <png>
```

#### Running a variant without overwriting the canonical results

Every gate writes fixed names, so a second replica, split or checkpoint needs these:

- `diffusion_train` refuses a fresh run into a `checkpoint_dir` that already holds
  `diffusion_model_*.weights.h5`; use `--scratch-dir` (or `--overwrite` deliberately).
- `generate_synthetic_replica` refuses an `--output-dir` holding a different replica
  (it used to "start over", destroying it); `--restart` overwrites.
- `ClassiferSmall --run-dir NAME` puts weights/metrics/plots in a subdirectory.
- `tstr_report --metrics-dir <variant> --real-metrics-dir <canonical> --out-suffix X`
  reuses canonical real rows, and refuses rows whose `split` disagrees.
- `decoded_tstr`, `synthetic_fidelity` and `covariate_counterfactual` take `--out-suffix`.
  `decoded_tstr` reads the split record beside the checkpoint named in the replica's
  `progress.json`, so a `--scratch-dir` model (e.g. the donor split) verifies correctly.
- `load_model` reads `norm_constants.json` beside the checkpoint first.

**The counterfactual's "shared noise" must be seeded through TensorFlow.** The sampler
draws with `tf.random.normal`, which `np.random.seed` does not touch; the gate's first
version seeded only NumPy, so every arm got fresh noise, cosines were pulled toward 0 and
norm ratios inflated by a ~20-unit noise floor. Results from before the fix are kept as
`*_unsharednoise.json` and should not be cited. (`set_seed` also clears TF's kernel cache,
so each arm now rebuilds the compiled sampler step once — seconds against minutes per arm.
New code should pass `seed=` to `generate_conditioned_batch` instead; see "Sampling speed"
under Explorer.) The gate now also records `norm_syn`,
`norm_real`, both noise floors and a noise-corrected cosine per contrast — a ratio alone
cannot distinguish "learned the axis and compresses it" from "moves a constant step".

**Sex is the positive control, and is reported twice.** Four chrY genes (`RPS4Y1`,
`DDX3Y`, `KDM5D`, `EIF1AY`) survive the gene filter and the t-SNE layout puts all four on
**a single uncollided pixel, channels 0-3**. The *coordinates* depend on the t-SNE run and
are not portable — (38,70) in the local artifacts, (36,69) in the ones built on the VM —
so always resolve them from `gene_pixel_channel.npy`, never hardcode them. The
co-location itself reproduces across both. A single threshold there classifies sex at 99.5% on
real data, so a model can ace a sex classifier by learning one pixel. Remove those four
genes and every correlate above |r|=0.3 and real data still reaches 85% (majority 52.7%)
— so the counterfactual gate reports sex cosine **with and without** the chrY genes, and
the chrY-excluded number is the real test. That pixel is also the cheapest join check
there is: it must separate the new `sex` column at >=99% or the join is wrong.

**`CONFIG_DIAGNOSTIC` now keeps periodic checkpoints** (`save_interval: 5_000`,
`keep_periodic_checkpoints: True`), each with an EMA snapshot beside it, because every
gate loads EMA weights. This is the only way to learn whether `num_steps` was right: EDM
training loss plateaus by ~step 7,500 on this architecture (the stored 75k-step GTEx
curve is flat from there to the end) and says nothing about sample quality, and
`WarmupCosineSchedule` decays LR to zero at `num_steps`, so a finished run cannot be
extended. Run M5 bounded against each checkpoint to get a convergence curve.

**Deferred:** survival (OS/PFI/DSS — real signal, median AUC lift +0.151 and 14 usable
cells at a 3-year landmark, but conditioning on an outcome is a different claim and the
landmark forces a bad coverage/balance trade) and race (86.6% coverage, strong lifts, but
the signal is largely genetic-ancestry eQTL structure and needs framing this pass does
not attempt).


## Explorer (interactive RNAseqDB generation and comparison)

Two processes. `explorer/server.py` runs **on the VM** in an `ip3g-explorer` container. It
keeps the following loaded:
- the real corpus (`data.npy`, about 0.7 GB)
- the `synthetic_A8_w1` replica, decoded once to `[6860, 18154]` and cached under
  `output/diffusion/diagnostic/rnaseqdb/explorer/_cache/`
- the A=8 EMA checkpoint

`explorer/control.py` runs **on the laptop** and needs no TensorFlow. It serves the UI at
`http://127.0.0.1:8700`, starts and stops the VM, launches containers through `run_remote`,
holds an SSH tunnel to the server's port (8765), and streams `docker logs -f` into the page.

```bash
pip install -r explorer/requirements.txt          # fastapi + uvicorn; the Docker image installs it too
python -m explorer.control                        # opens the browser
# then on the Control page: Start VM -> Prepare VM -> Start server -> Open tunnel
```

- **The server port is published on the VM's loopback only** (`-p 127.0.0.1:8765:8765`) and
  reached through the tunnel. It is never exposed publicly. `run_remote` takes an optional
  `DOCKER_EXTRA_ARGS` for this, so the canonical mount list is not copied.
- **Generated sets** go to `output/diffusion/diagnostic/rnaseqdb/explorer/<name>/` in the replica
  format: `resized_expressions.npy`, `labels.csv`, `y_<attr>.npy`, plus `decoded_genes.npy` and a
  `manifest.json` recording w, steps, seed and the checkpoint `[size, mtime]`. `--synthetic-dir`
  gates and `umap_real_vs_synthetic` read them unchanged.
  - *Grid* mode reuses `generate_covariate_grid.build_grid`: unspecified attributes get the null
    token.
  - *Match real* mode copies all eight attributes from real rows matching a filter.
  - The form's dropdowns cascade in attribute order (tissue → condition → subtype → source →
    sex → age → stage → grade). Each lists only levels that occur in real samples with the
    earlier choices, with counts, from `/api/facets`. Kidney offers kich/kirc/kirp, prostate
    offers male only, and normal offers subtype `none`. Changing an earlier choice clears later
    ones that no longer fit. Grid requests also drop swept combinations with zero real support
    unless `allow_extrapolation` is set: the model accepts kidney + luad (attributes are embedded
    independently), but it never saw that combination, so the output is a blend, not biology.
  - The same cascade drives the Datasets page filters, counted over that dataset's own labels
    (`/api/datasets/<id>/facets`, read from `labels.csv` without loading the set). Match-real
    warns when asked for more samples than match, since rows then repeat. The t-SNE form shows
    samples per tissue for each ticked source, mutes tissues a source has none of, and disables
    a fourth source.
- **Covariate comparison** (t-SNE page, second tab). Real samples are compared with the replica
  named first in `--replica`, and only that replica. One cell (tissue · condition · subtype) is
  split into two groups of one covariate (sex, age, stage or grade), e.g. kirc female vs male or
  brca stage I vs III + IV. An optional "more filters" section holds other attributes fixed.
  - `/api/compare/meta` sends both datasets' labels as facet codes once per visit, so the counts
    panel shows every group's real and replica size, and the points the plot will hold, before
    anything runs.
  - The embedding is fitted on the cell alone (chrY excluded by default for sex). Beside it:
    real 5-fold CV AUC (the ceiling), train-real/test-replica AUC, and kNN group agreement,
    reusing `umap_real_vs_synthetic`'s `linear_probe` and `knn_agreement`.
  - Nothing is generated here; the replica already holds every cell at about 75% of the real
    count, because it copies the train split's labels.
  - Generation passes `seed=` to the sampler, which draws each row's starting noise statelessly
    from (seed, row index). Re-running a seed reproduces the set byte for byte, verified on
    Metal, and batch size does not change which noise a row gets. Sets made before 2026-12-09
    used global-seed noise; their manifests have no `noise` key.
- **Sampling speed.** Every sample costs 79 network calls (40 Heun steps) whatever its size. The
  sampler compiles each step with `tf.function` and skips the unconditional CFG half at w=1,
  where `F_u + w(F_c - F_u)` is just `F_c`. Measured on the T4 on 2026-12-09:

  | request | before | after |
  |---|---|---|
  | 1-2 samples, w=1 | ~80 s | 7 s |
  | 2 samples, w=2 | — | 14 s |
  | batch 32, w=1 | 1.94 s/sample | 0.84 s/sample |
  | batch 32, w=2 | 1.94 s/sample | 1.64 s/sample |

  The server's warm-up stage takes 65 s on the T4. Outputs match the old sampler to about
  2e-3 (values average 0.35), and chrY still separates sex. Two traps cost more than the
  sampler itself:
  - `tf.random.set_seed` clears TF's kernel cache, so the next call rebuilds the compiled step
    (15.6 s on Metal). Code that samples repeatedly in one process should pass `seed=` instead.
    `generate_synthetic_replica` never seeds, so it gets the full speedup.
  - The compiled step is specialized per batch shape on first use (~30 s on Metal). The
    explorer pads every chunk to batch 8 or 32 and compiles both during a "sampler warm-up"
    startup stage. Metal holds only about two variants before they evict each other, so do not
    add more shapes.
- **The full-replica button** launches `generate_synthetic_replica` as a separate `ip3g-replica`
  container into `explorer/replica_<name>`. Relaunching with the same settings resumes it. Both
  containers set `TF_FORCE_GPU_ALLOW_GROWTH=true` so they can share the T4.
- **t-SNE** fits one embedding over all sources together, using only *exact* genes
  (`compute_exact_mask`). Real rows come straight from `data.npy`, while synthetic rows are
  decoded, and the collision-averaged overflow genes are approximate only on the decoded side.
  Tissues are shown one panel each rather than as 15 colours, because a scatter keeps at most
  three colours distinguishable. Colour encodes the source (real / up to two synthetic sets),
  shape encodes tumor/normal, and fill encodes real versus synthetic.
- **Local dev without the VM.** The laptop's RNAseqDB layout is not the model's (see M7, chrY
  pixel). Copy the checkpoint, `norm_constants.json` and `split_indices.npz` from
  `gs://mark-ip3g-data/output/diffusion/diagnostic/rnaseqdb/checkpoints/` into a directory, and
  assemble a layout dir: `output/talk_figures/vm_artifacts/rnaseqdb/*.npy` plus the VM's
  `sigma_data.json`. Then run:
  ```bash
  RUN_DATASET=rnaseqdb python -m explorer.server --checkpoint <dir>/diffusion_model_ema.weights.h5 \
      --layout-dir <layout-dir> --replica none --replica-root <scratch>
  ```
  The server warns that the two layouts differ. Synthetic sets are decoded with the model's
  layout, and real images are displayed with their own. On Metal the warm-up stage takes about
  2 minutes, and a request of up to 8 samples at w=1 takes about 50 s once warm (90 s for the
  first). Metal keeps evicting the compiled variants, so it gains far less than the T4 should.

## Running Remotely (Tesla T4 on GCP)

The VM is `n1-highmem-4` (4 vCPU, 26 GB RAM) with a single **Tesla T4, 15 GB VRAM** — not
an A100, despite what earlier notes in this file said. Size batch and model memory against
15 GB.

Source `gcloud_helpers` first — the QUICK REFERENCE block at the top of that file lists the exact commands in order. See `workflows.md` for full step-by-step walkthroughs including first-time VM setup.

Slash commands available in Claude Code: `/deploy`, `/train`, `/logs`, `/sync`, `/eval`

## Key Configuration

- `RUN_MODE` env var: `"local"` (default) or `"remote"` — controls the output subdirectory for **gan** and **classifer**. Diffusion does not read `RUN_MODE`; it selects its config via `diffusion_train.py --mode {local,diagnostic}` instead (`diffusion_config.py: get_config()`).
- `RUN_DATASET` env var: `"gtex"` (default), `"tcga"`, or `"rnaseqdb"` — selects the source corpus. Read once in `preprocessing/artifact_paths.py`, so **no entry point takes a `--dataset` flag**; setting the env var re-points both the preprocessing artifacts that get read and the model output directory that gets written. `gtex` and `tcga` both run through `preprocessing/prepare_training_data.py` (see "TCGA Support" above) — `rnaseqdb` is structurally different and has its own `prepare_rnaseqdb_data.py` entry point instead. Every non-default corpus nests inside the existing directories (`output/preprocessing/tcga/`, `output/preprocessing/rnaseqdb/`, `output/classifier/remote/rnaseqdb/`) so the VM bind-mounts and recursive rsyncs in `gcloud_helpers` pick it up with no changes. `GTEX_DATASET` in that module is a **structural constant, not a default** — it marks which corpus owns the unsuffixed paths and must never be overridden, or a non-GTEx run would resolve to `output/preprocessing/` and overwrite the GTEx artifacts.
- Output dirs: `output/{module}/{local|remote}/` for gan/classifier; `output/diffusion/{local|diagnostic}/` for diffusion. A `remote` diffusion config existed at one point but was unused/stale and was removed — `diagnostic` (full remote architecture, bounded step count) is what actually runs remotely.
- Preprocessing output: `output/preprocessing/` for the default (128×128×16) config; other configs use tagged subdirectories (see Data Flow above). No local/remote split — shared, read-only input for all downstream modules.
- Mixed precision: GAN disables it locally and enables it remotely (`RUN_MODE` check in `gan/model.py`). Diffusion deliberately enables it **locally too** (`CONFIG_LOCAL['mixed_precision'] = True` in `diffusion_config.py`) so Metal-specific FP16 issues surface on a cheap local run before they cost VM GPU hours — this is intentional, not a bug.
- `jit_compile=False` on GAN compile — disables XLA JIT; required on both Metal and the T4. Enabling it under mixed_float16 on the remote GPU causes mode collapse at ~epoch 663 (XLA op fusion changes float16 numerical trajectory).

### Local memory feasibility

`diffusion_train.py` loads the full feature array into RAM as one `np.load(...).astype(np.float32, copy=False)`
call — the `copy=False` matters: without it, `.astype()` unconditionally copies even when the
array is already float32 on disk, transiently doubling that array's footprint (~8.2GB → ~16.5GB
for the current 128×128×16 dataset) before Python can free the original. On a 16GB Mac that's a
real OOM/thrash risk. Before trusting a new local config (a different resolution/channel count,
or a bigger batch size), don't just estimate — run a short bounded probe: copy the real config,
drop `num_steps` to ~5 and `sample_interval`/`diag_interval`/`save_interval` to something huge
so periodic sampling/diagnostics don't fire, point `checkpoint_dir`/`sample_dir` at a scratch
directory, and call `diffusion_train.train(config)` directly under `/usr/bin/time -l` (macOS) to
read real peak RSS — cheap (a few minutes), and it exercises the actual data-loading, model-build,
and train-step code path instead of a hand-estimated one.

## Important Notes

- The folder name `classifer/` is a typo but is consistent everywhere (imports, Dockerfile, tests). Do not rename.
- `SparseSelfAttention` (`diffusion/diffusion_model.py`) is abandoned — the class is still in the file (multiplicative top-k gating, not bool masking, to avoid a Metal BroadcastTo kernel bug with bool tensors) but `use_sparse_attention` is `False` in every config, so plain `SelfAttention` is what actually runs. See `diffusion/ARCHITECTURE.md` §7.
- Keras 3's Functional API rejects raw `tf.*` ops applied directly to a `KerasTensor` placeholder outside a `Layer.call()` (e.g. `tf.cast(mask_input, ...)` at model-definition time) — use `keras.ops.*` instead (e.g. `keras.ops.cast`). This previously blocked `build_unet()` from constructing at any resolution; fixed in `diffusion_model.py`'s occupancy-mask conditioning.
- The container `ENTRYPOINT` is `python -u -P`. The `-P` (PYTHONSAFEPATH) is load-bearing:
  a script run by *path* that sits directly alongside `evaluation.py` — e.g.
  `evaluation/test_vinas_equivalence.py` — would, without `-P`, put that directory first on
  `sys.path`, where `evaluation/evaluation.py` shadows the `evaluation` **package** and any
  `from evaluation import <sibling>` dies with `ImportError: cannot import name ... from
  'evaluation' (/app/evaluation/evaluation.py)`. (Scripts nested under `evaluation/gates/` or
  `evaluation/diagnostics/` no longer sit next to `evaluation.py`, so running one of *those* by
  path doesn't reproduce this particular failure — but the repo still standardizes on `-P` +
  package-qualified imports rather than depending on directory layout to avoid it.) Every
  import in this repo is package-qualified and `PYTHONPATH=/app` resolves them, so nothing
  needs the script dir on the path. Locally, run modules with `python -m` (as the docs do) and
  the same shadowing never arises.
- `VM_OUTPUT_BASE` in `gcloud_helpers` is the **absolute** path `/home/mschramm/output`, overridable from
  the environment. It used to be `'$HOME/output'`, expanded on the VM, which resolved to the home of
  whoever ran `gcloud compute ssh`. A collaborator logging in under their own account would then
  have mounted their own empty home instead of the data. Every container runs under `sudo`, so any
  user can read it.
- Shell state (e.g. `conda activate dataexplr`) does not persist across separate non-interactive tool invocations in some automation contexts (including Claude Code's Bash tool). When commands run each in their own subshell, prefer the explicit interpreter path — `~/miniconda3/envs/dataexplr/bin/python` — over relying on activation.

## What to Ignore

- `legacy/` — old notebooks and deprecated scripts from before the module refactor. Do not read or modify.
- `legacy/assistantplans/` — Claude planning documents from earlier sessions, outdated.
- `output/` — generated artifacts, not tracked in git.
- `__pycache__/` — Python bytecode cache.
