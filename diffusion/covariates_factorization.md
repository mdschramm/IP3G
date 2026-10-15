# RNAseqDB Covariate Factorization — Reference

How `tissue`/`condition`/`subtype`/`source` are derived, encoded, and wired into
the diffusion model's conditioning + guidance. This covers only the
**factorized** path — see `ARCHITECTURE.md` §2-§3 for the flat GTEx/TCGA path
these ideas sit alongside.

## 1. Which corpora carry which covariates

| | GTEx | TCGA | RNAseqDB |
|---|---|---|---|
| Label shape | one flat 54-way target | one flat 34-way target | 4 independent attributes |
| Covariates | — | — | `tissue`, `condition`, `subtype`, `source` |
| `class_labels` into the model | `[B]` | `[B]` | `[B, 4]` |
| Embedding | `TimeAndClassEmbedding` (1 table) | same | `FactorizedConditioning` (1 table/attribute) |
| Tuned guidance scale `w` | 3.0 | not re-tuned | 1.0 |

Only RNAseqDB uses the multi-attribute scheme (`diffusion_config.py:186`,
`FACTORIZED_DATASETS = {"rnaseqdb"}`). GTEx and TCGA both flow through the same
single-softmax label contract (`class_labels` stays rank-1).

## 2. Where the four covariates come from

`preprocessing/rnaseqdb_loader.py:93` — `ATTRIBUTES = ("tissue", "condition", "subtype", "source")`.

None of them are read from a clinical/phenotype file. All four are derived
purely from **the matrix filename** and, for TCGA, **the sample barcode**
(`rnaseqdb_loader.py:label_rows`, `parse_filename`, `_tcga_condition_from_barcode`):

```
filename  "{code}-rsem-fpkm-{kind}.txt.gz"
              │
              ├─ code = tissue code (GTEx) or TCGA cancer code
              └─ kind ∈ {"gtex", "tcga-t", "tcga-n"}
                              │
        kind == "gtex"  ──►  tissue=code, condition="normal", source="gtex", subtype="none"
        kind == "tcga-*" ─►  tissue=TCGA_TO_TISSUE[code], source="tcga",
                              condition = "tumor" if kind=="tcga-t" else "normal"
                              subtype = code if condition=="tumor" else "none"
                              │
                              ▼ (TCGA only) cross-checked against the barcode itself:
                        barcode field 4 (sample-type code): 01-09→tumor, 10-19→normal
                        must AGREE with the filename-derived condition, or the loader raises
```

### Worked example — TCGA

- **filename**: `blca-rsem-fpkm-tcga-t.txt.gz`
- **barcode**: `TCGA-GU-A42P-01A-11R-A23W-07` (the exact illustrative barcode used in
  `_tcga_condition_from_barcode`'s own docstring)

| step | source | value |
|---|---|---|
| `parse_filename()` | filename | `code="blca"`, `kind="tcga-t"` |
| `tissue` | `TCGA_TO_TISSUE["blca"]` | `"bladder"` |
| `source` | `kind` branch | `"tcga"` |
| `condition` | `kind == "tcga-t"` | `"tumor"` |
| `subtype` | `condition == "tumor"` → keep the code | `"blca"` |
| barcode check | field 4 of barcode = `"01A"` → `int("01")=1 < 10` | → `"tumor"` ✓ matches filename |

Row written to `labels.csv`: `sample_id=TCGA-GU-A42P-01A-11R-A23W-07, tissue=bladder, condition=tumor, subtype=blca, source=tcga`.

### Worked example — GTEx

- **filename**: `liver-rsem-fpkm-gtex.txt.gz`
- **sample id**: `GTEX-1117F-0426-SM-5EGHI` (a real SAMPID — confirmed against the
  `GTEX_phenotype` file checked into the repo root, see §3)

| step | source | value |
|---|---|---|
| `parse_filename()` | filename | `code="liver"`, `kind="gtex"` |
| `tissue` | `kind == "gtex"` branch | `"liver"` |
| `condition` | fixed | `"normal"` |
| `source` | fixed | `"gtex"` |
| `subtype` | fixed | `"none"` (`SUBTYPE_NONE`) |

No barcode consistency check runs for GTEx rows — that check only applies when `source == "tcga"`.

## 3. `sex` / `age` / `stage` / `grade` — IMPLEMENTED (M7)

> **This section described the gap before it was closed.** All four covariates are
> now live: `ATTRIBUTES` and `FACTORIZED_ATTRIBUTES` are 8 wide, the join lives in
> `preprocessing/covariate_join.py`, and CLAUDE.md's "M7" section carries the
> measured coverage, the orthogonality analysis that excluded `histological_type`,
> and the `sqrt(A)` / `uncond_rate` changes that A=8 required. What follows is the
> original analysis of what was missing, kept because the join keys and the
> reasoning about data sources are still exactly right.

Not implemented (at the time of writing). The only trace in the codebase is a forward-looking line in
`preprocessing/label_frame.py:7`: *"tissue, condition, subtype, source, **and
later sex and age**"*. There is no `"sex"` in `ATTRIBUTES`, no `y_sex.npy`, no
vocab entry — a repo-wide grep for `sex` turns up nothing else.

The reason it's missing rather than just unused: **the RNAseqDB loader never
joins any clinical/phenotype table at all** — tissue/condition/subtype/source
come entirely from filenames and barcodes (§2). Sex isn't in either of those,
so adding it means pulling in an external metadata source and joining it onto
the label frame by sample ID, for both halves of the corpus:

**GTEx half — already available locally, just unused.** The raw
`GTEX_phenotype` file checked into the repo root (read by
`preprocessing/preprocess_data.py`, columns indexed there for the flat GTEx
pipeline) already carries sex per sample:

```
$ head -2 GTEX_phenotype
Sample                       body_site_detail (SMTSD)   _primary_site    _gender   _patient    _cohort
GTEX-1117F-0226-SM-5GZZ7     Adipose - Subcutaneous      Adipose Tissue   female    GTEX-1117F  GTEX
```

`preprocess_data.py`'s own comment even flags this: *"The TCGA phenotype file
has no analogue of GTEx's `_gender`/`_patient`/`_cohort` columns, but nothing
here reads those"* (`preprocess_data.py:52-53`) — true for the flat pipeline,
and equally true for `rnaseqdb_loader.py`, which never opens this file at all.
Join key: the `Sample` column is the full SAMPID (matches RNAseqDB's GTEx
sample ids directly); `_patient` (e.g. `GTEX-1117F`) is the subject-level id,
useful if a future `age` covariate comes from a separate subject-annotation
file instead.

**TCGA half — needs the external table you linked:**

> https://xenabrowser.net/datapages/?dataset=Survival_SupplementalTable_S1_20171025_xena_sp&host=https%3A%2F%2Fpancanatlas.xenahubs.net

This is the curated clinical resource from **Liu et al. 2018, *Cell*, "An
Integrated TCGA Pan-Cancer Clinical Data Resource (TCGA-CDR)"**
(https://doi.org/10.1016/j.cell.2018.02.052). Fetching the underlying TSV
(`.../download/Survival_SupplementalTable_S1_20171025_xena_sp`) confirms its
header includes, among others:

```
sample  _PATIENT  cancer type abbreviation  age_at_initial_pathologic_diagnosis
gender  race  ajcc_pathologic_tumor_stage  vital_status  ...  OS  OS.time  ...
```

e.g. row 1: `TCGA-OR-A5J1-01  TCGA-OR-A5J1  ACC  58  MALE  WHITE  Stage II ...`

**Join keys, and how they map onto the barcodes RNAseqDB already carries as
`sample_id`:**

| Xena column | format | how to derive it from an RNAseqDB `sample_id` |
|---|---|---|
| `_PATIENT` | 12-char patient barcode, e.g. `TCGA-OR-A5J1` | first 3 hyphen-fields of the full barcode: `"-".join(barcode.split("-")[:3])` — e.g. `TCGA-GU-A42P-01A-11R-A23W-07` → `TCGA-GU-A42P` |
| `sample` | patient barcode + 2-digit sample-type code, e.g. `TCGA-OR-A5J1-01` | first 3 fields + the first 2 characters of field 4: `TCGA-GU-A42P-01A...` → `TCGA-GU-A42P-01` |

`_PATIENT` is the safer join key here: it's patient-level (one row per
participant, whereas a participant can contribute multiple aliquots/samples),
and it's exactly the truncation `_tcga_condition_from_barcode` already parses
field 4 out of — no new barcode-parsing logic needed, just a shorter slice.

**What adding `sex` would take**, once the join is in place: add `"sex"` to
`ATTRIBUTES` in `rnaseqdb_loader.py`, populate it in `label_rows()` (`"female"/"male"`
for GTEx from `_gender`, `"FEMALE"/"MALE"`→normalized from the Xena `gender`
column for TCGA), and nothing else — `build_vocab`/`one_hot`/
`FactorizedConditioning`/`apply_factorized_dropout` are all already generic
over the attribute list (§4-§6 below), so a 5th embedding table falls out
automatically once the column exists in `labels.csv` and gets added to
`FACTORIZED_ATTRIBUTES` in `diffusion_config.py:176`.

## 4. Preprocessing transform: strings → training input

```
labels.csv (sample_id, tissue, condition, subtype, source)        [strings]
        │
        ▼  label_frame.build_vocab()  — sorted(unique values) per attribute, frozen once
attribute_vocab.json   {"tissue": [15 sorted strings], "condition": [2], "subtype": [20], "source": [2]}
        │
        ▼  label_frame.one_hot()  — one file per attribute, written by prepare_rnaseqdb_data.py
y_tissue.npy (9147,15)   y_condition.npy (9147,2)   y_subtype.npy (9147,20)   y_source.npy (9147,2)
        │
        ▼  label_frame.load_attribute_codes()  — read at train/sample time, NOT preprocessing time
class_labels = stack([one_hot.argmax(axis=1) for each attribute])   →  [N, 4] int32
```

Column order in the `[N, 4]` array is a hard contract fixed by
`FACTORIZED_ATTRIBUTES = ('tissue', 'condition', 'subtype', 'source')`
(`diffusion_config.py:176`) — column *a* always indexes embedding table *a*.
The **null token** for attribute *a* is `vocab_size_a` (one past the last real
code) and is deliberately excluded from the vocabulary itself: for `subtype`,
code 19 might mean *"none, this is a normal sample"* (a fact about the
sample), while the null token 20 means *"I'm telling you nothing about
subtype"* — CFG dropout replaces with the latter, never the former.

## 5. Interface with the U-Net (`diffusion_model.py:FactorizedConditioning`)

```
      t_input (c_noise, scalar)                 class_labels [B,4] int32
             │                                          │
   sinusoidal embed → MPLinear→MPSiLU→MPLinear   ┌──────┴──────┬──────────┬─────────┐
             │                              emb_tissue   emb_condition emb_subtype emb_source
        time_emb [B,D]                       (15+1 rows)   (2+1)        (20+1)      (2+1)
             │                                     │            │           │           │
             │                                     └─────┬──────┴─────┬─────┘
             │                                    average of the 4 lookups → attr_emb [B,D]
             └───────────────────┬─────────────────────────┘
                                  ▼
                  conditioning = time_emb + attr_emb        [B, D]
                                  │
                broadcast into every ResNetBlock's AdaGN, exactly as the flat path does
```

Averaging (not summing) the 4 embeddings keeps the conditioning vector's scale
independent of attribute count — summing 4 unit-scale embeddings would grow
like √4 and silently invalidate the tuned `res_balance`/learning rate.
Everything downstream of `conditioning` (AdaGN, ResNetBlocks, attention) is
identical between the flat and factorized paths — `build_unet` only branches
on which embedding layer builds this one vector.

## 6. CFG dropout — per-attribute, not per-row

`diffusion_utils.py:apply_factorized_dropout`:

```
Flat (GTEx/TCGA)                          Factorized (RNAseqDB)
─────────────────                         ───────────────────────
w.p. 10%: replace the WHOLE label         EACH of the 4 attributes independently,
with the single null token                w.p. 10% each: tissue→null / condition→null /
                                           subtype→null / source→null

→ model learns 2 regimes                  → model learns 2^4 = 16 regimes:
  (fully conditioned / fully null)          any subset of attributes known, rest null
```

Independent per-attribute dropout is required for per-attribute guidance to
work at all (§7): row-level dropout would only ever show the model the two
endpoints, so a guidance query that nulls just one attribute would be asking
about a combination the model never trained on.

## 7. Guidance during sampling (`diffusion_edm_sample.py`)

Same Heun ODE sampler, same CFG formula, for both paths:

```
F_cfg = F_uncond + guidance_scale · (F_cond − F_uncond)
```

What differs is what the "uncond" side means:

- **default**: `uncond_labels` = every attribute nulled — the direct analog of
  flat CFG's "everything specified" vs "nothing specified."
- **per-attribute isolation** (`sample_edm_batch(..., uncond_labels=...)`):
  pass a row that nulls *only one* attribute while the rest stay at their real
  conditioned values. `F_cond − F_uncond` then isolates that one attribute's
  direction — e.g. push toward `"tumor"` without also dragging the sample
  toward whichever tissue dominates the tumor population, because tissue is
  held fixed on both sides of the subtraction. `factorized_monitoring_labels`
  (`diffusion_train.py:426`) uses this during training to sanity-check that
  the tissue table has learned something (sweeping tissue while nulling
  everything else). `generate_synthetic_replica.py` (M6) currently only
  exercises the default all-null-vs-all-conditioned mode.

## 8. Guidance scale does not transfer between conditioning schemes

RNAseqDB's factorized 15-tissue conditioning found `w=1.0` optimal (M5 sweep).
GTEx's flat 54-tissue conditioning needs `w=3.0` — using `w=1.0` there
regresses fidelity from 88.3%/95.4% to 77.9%/84.1%, worst in GTEx's
closely-related tissue clusters (10 brain regions, colon/esophagus subtypes),
which need sharper CFG to stay separable than RNAseqDB's coarser partition
does. Re-verify empirically for any new corpus or conditioning scheme; see
`ARCHITECTURE.md` §6 and `CLAUDE.md`'s "Factorized Conditioning" section.

## References

- Code: `preprocessing/rnaseqdb_loader.py`, `preprocessing/label_frame.py`,
  `diffusion/diffusion_config.py`, `diffusion/diffusion_model.py`,
  `diffusion/diffusion_utils.py`, `diffusion/diffusion_edm_sample.py`,
  `diffusion/diffusion_train.py`
- GTEx sex/subject metadata (already in-repo, unused by RNAseqDB): `GTEX_phenotype`
  (repo root), columns `Sample, body_site_detail (SMTSD), _primary_site, _gender, _patient, _cohort`
- TCGA clinical covariates (sex, age, and more), needed for RNAseqDB's TCGA half:
  https://xenabrowser.net/datapages/?dataset=Survival_SupplementalTable_S1_20171025_xena_sp&host=https%3A%2F%2Fpancanatlas.xenahubs.net
  — Liu et al. 2018, *Cell*, "An Integrated TCGA Pan-Cancer Clinical Data
  Resource (TCGA-CDR)", https://doi.org/10.1016/j.cell.2018.02.052
