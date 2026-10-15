#!/usr/bin/env python
"""
M7 gate — does flipping ONE covariate move expression the way real data moves?

WHY A CLASSIFIER CANNOT ANSWER THIS
    A classifier trained on synthetic samples is satisfied by a generator that
    merely reproduces the corpus marginal. If "male" samples look like the
    average male and "female" like the average female, a classifier scores
    perfectly — while the model may have learned nothing about what sex DOES to
    expression within a fixed tissue and condition.

    The question that matters for a covariate-conditioned generator is
    counterfactual: hold everything else fixed, flip one attribute, and ask
    whether the sample moves in the direction real data moves. That is what
    this measures.

HOW
    For each cell and covariate, generate matched pairs identical in every code
    except the swept attribute AND STARTING FROM THE SAME NOISE, decode both
    back to gene vectors, and compare

        delta_syn  = mean(level B) - mean(level A)        [synthetic]
        delta_real = mean(level B) - mean(level A)        [real, same cell]

    by cosine similarity (is it the right direction?) and by the norm ratio
    ||delta_syn|| / ||delta_real|| (is it the right magnitude?). Shared noise
    matters: without it the pair difference is dominated by sampling variance
    and the cosine is attenuated toward zero for reasons that have nothing to
    do with conditioning.

    The sampler draws its starting noise with tf.random, so sharing it means
    seeding TensorFlow before each arm. Runs before that fix seeded only
    numpy, which tf.random ignores: their two arms had independent noise, and
    their cosines and norm ratios carry exactly the attenuation described
    above. Do not compare them with runs that record `noise_floor_syn`.

BOTH DELTAS CARRY A NOISE FLOOR, AND IT IS RECORDED
    delta_real is a difference of two sample means, so even with no covariate
    effect its norm is about sqrt(tr(S)(1/n_lo + 1/n_hi)) for the pooled
    within-level covariance S. delta_syn has the analogous floor from the
    spread of the per-pair differences. Each entry stores both norms, both
    floors and the signal fraction 1 - floor^2/norm^2 of each delta. Where
    both deltas are at least half signal, `cosine_disattenuated` corrects the
    cosine for that noise; elsewhere it is null rather than a wild estimate.

    cos ~ 1, ratio ~ 1   the covariate is encoded
    cos ~ 1, ratio << 1  right direction, under-expressed -- weak conditioning
    cos ~ 0              the attribute token moves nothing meaningful
    ratio >> 1           over-expressed; usually too much guidance

SEX IS REPORTED TWICE, AND THE SECOND NUMBER IS THE REAL ONE
    Four chrY genes (RPS4Y1, DDX3Y, KDM5D, EIF1AY) survive the gene filter and
    the t-SNE layout places all four on a single uncollided pixel, channels 0-3.
    (Which pixel depends on the t-SNE run and is not portable between
    preprocessing builds -- resolve it from gene_pixel_channel.npy if you ever
    need the coordinates. This gate works in gene space, after reconstruction,
    so it does not.) A model can score near-perfectly on sex by learning that
    one pixel. The
    chrY-excluded cosine asks whether it learned anything else -- real data
    still separates sex at ~0.85 AUC with every chrY gene and close correlate
    removed, so there is a genuine autosomal signal to reproduce or miss.

AGE AND STAGE ARE ORDINAL, SO DISTANCE SHOULD MATTER
    A plain embedding table treats '20-29' and '30-39' (or stage I and II) as
    unrelated tokens. If the table has learned a DIRECTION rather than
    memorising levels, adjacent-level deltas should be smaller than distant
    ones and should point the same way. --all-pairs age,stage reports every
    level pair so that monotonicity is checkable rather than assumed. With
    shared noise each level's arm is identical across the pairs it joins, so
    it is generated once per cell and reused.

USAGE
    RUN_DATASET=rnaseqdb python -m evaluation.gates.covariate_counterfactual \
        --checkpoint <ema>.weights.h5 --mode diagnostic \
        --cells kidney/tumor/kirc,breast/tumor/brca --covariates sex,age

    RUN_DATASET=rnaseqdb python -m evaluation.gates.covariate_counterfactual \
        --checkpoint <ema>.weights.h5 --cells kidney/tumor/kirc \
        --covariates stage --all-pairs stage --out-suffix stagepairs
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

from preprocessing.artifact_paths import PreprocessingConfig
from preprocessing.covariate_join import NOT_APPLICABLE, UNKNOWN
from preprocessing.gene_vector_reconstruction import (load_reconstruction_artifacts,
                                                      reconstruct_gene_vectors)
from preprocessing.label_frame import load_vocab

SENTINELS = (UNKNOWN, NOT_APPLICABLE)
CHRY_GENES = ("RPS4Y1", "DDX3Y", "KDM5D", "EIF1AY")

# Which level pair to contrast per covariate. age defaults to the widest
# available span rather than a fixed pair, because which bins a cell actually
# populates varies; --all-pairs overrides this with the full matrix.
DEFAULT_PAIRS = {
    "sex": ("female", "male"),
    "stage": ("I", "IV"),
    "grade": ("low", "high"),
}

# The vocabulary is sorted alphabetically, which happens to be the ordinal
# order for age and stage but puts grade's 'high' before 'low'.
LEVEL_ORDER = {"grade": ("low", "high")}

# A delta must be at least this fraction signal (by squared norm) before its
# cosine is corrected for noise; below it the correction divides by ~0.
MIN_SIGNAL_FRAC = 0.5


def cosine(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else float("nan")


def signal_fraction(norm, floor):
    return max(0.0, 1.0 - (floor / norm) ** 2) if norm > 0 else 0.0


def real_delta(vectors, frame_idx, frame, covariate, lo, hi):
    """mean(hi) - mean(lo) over the REAL samples of one cell, plus its noise floor.

    `vectors` holds ONLY this cell's decoded rows, positionally aligned with
    `frame_idx`, so the selection has to be a positional mask. Indexing it with
    the corpus-global ids in `frame_idx` reads off the end of the array (or,
    worse on a large cell, silently picks the wrong rows).

    The floor is the expected norm of the delta under no covariate effect:
    sqrt(tr(S_pooled) * (1/n_lo + 1/n_hi)).
    """
    values = frame[covariate].to_numpy()[frame_idx]
    a = np.flatnonzero(values == lo)
    b = np.flatnonzero(values == hi)
    if len(a) < 2 or len(b) < 2:
        return None, len(a), len(b), None
    va, vb = vectors[a], vectors[b]
    ss = ((va - va.mean(0)) ** 2).sum() + ((vb - vb.mean(0)) ** 2).sum()
    trace_pooled = ss / (len(a) + len(b) - 2)
    floor = float(np.sqrt(trace_pooled * (1.0 / len(a) + 1.0 / len(b))))
    return (vb.mean(0) - va.mean(0)), len(a), len(b), floor


def paired_delta(v_lo, v_hi):
    """Mean per-pair difference and the norm of its standard error.

    Row i of each arm starts from the same noise, so the per-pair differences
    are the unit of replication, not the two arms separately.
    """
    diffs = v_hi - v_lo
    n = len(diffs)
    se2 = ((diffs - diffs.mean(0)) ** 2).sum() / (n - 1) / n
    return diffs.mean(0), float(np.sqrt(se2))


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--mode", choices=("local", "diagnostic"), default="diagnostic")
    p.add_argument("--cells", required=True,
                   help="comma-separated tissue/condition/subtype cells, as the "
                        "covariate_ceiling gate names them")
    p.add_argument("--covariates", default="sex,age,stage,grade")
    p.add_argument("--n", type=int, default=64, help="matched pairs per contrast")
    p.add_argument("--guidance-scale", type=float, default=2.0)
    p.add_argument("--num-steps", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--all-pairs", default="",
                   help="comma-separated covariates to contrast across EVERY level pair "
                        "instead of the default single pair (e.g. age,stage)")
    p.add_argument("--out-suffix", default="",
                   help="appended to the output filename, so a variant run does not "
                        "overwrite the canonical result")
    p.add_argument("--min-per-arm", type=int, default=10,
                   help="Minimum REAL samples per level for a contrast to be used. The "
                        "real delta is a difference of two means, so a 2-sample arm gives "
                        "a reference vector that is mostly sampling noise and a cosine "
                        "against it means nothing. Levels below this are skipped when "
                        "choosing the span; if no pair qualifies the widest available is "
                        "used and flagged.")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    import tensorflow as tf

    from diffusion.diffusion_config import get_config
    from diffusion.diffusion_edm_sample import generate_conditioned_batch, load_model

    all_pairs = {c.strip() for c in args.all_pairs.split(",") if c.strip()}
    config = get_config(args.mode)
    attribute_sizes = config.get("attributes")
    if not attribute_sizes:
        raise SystemExit("Needs the factorized path (RUN_DATASET=rnaseqdb).")
    names = [n for n, _ in attribute_sizes]

    pcfg = PreprocessingConfig()
    vocab = load_vocab(pcfg.attribute_vocab_path)
    frame = pd.read_csv(pcfg.labels_path)
    gpc, scales = load_reconstruction_artifacts(pcfg.artifact_dir)
    gene_symbols = [str(g) for g in np.load(pcfg.gene_symbols_path, allow_pickle=True)]
    chry = np.array([gene_symbols.index(g) for g in CHRY_GENES if g in gene_symbols])
    keep_mask = np.ones(len(gene_symbols), bool)
    keep_mask[chry] = False

    real_images = np.load(pcfg.resized_expressions_path, mmap_mode="r")
    model = load_model(config, args.checkpoint)

    print("=" * 96)
    print("COVARIATE COUNTERFACTUAL — matched pairs, shared noise, decoded to genes")
    print("=" * 96)
    print(f"  checkpoint : {args.checkpoint}")
    print(f"  guidance   : w={args.guidance_scale}  steps={args.num_steps}  "
          f"{args.n} pairs per contrast")

    results = {}
    for cell in args.cells.split(","):
        parts = cell.strip().split("/")
        if len(parts) != 3:
            raise SystemExit(f"cell {cell!r} must be tissue/condition/subtype")
        tissue, condition, subtype = parts
        in_cell = np.flatnonzero(
            (frame["tissue"] == tissue) & (frame["condition"] == condition)
            & (frame["subtype"] == subtype))
        if len(in_cell) < 10:
            print(f"\n  {cell}: only {len(in_cell)} real samples, skipping")
            continue

        # Decode the cell's real images once; every contrast in it reuses this.
        real_vectors = reconstruct_gene_vectors(
            np.asarray(real_images[in_cell], dtype=np.float32), gpc, scales)
        base = {"tissue": tissue, "condition": condition, "subtype": subtype}
        print(f"\n{'-' * 96}\n{cell}  ({len(in_cell)} real samples)\n{'-' * 96}")

        arms = {}

        def decoded_arm(row):
            """Generate (once per cell) and decode one arm from the shared seed."""
            key = tuple(row)
            if key not in arms:
                tf.random.set_seed(args.seed)
                np.random.seed(args.seed)
                imgs = generate_conditioned_batch(
                    model, config, np.repeat(np.array([row], dtype=np.int32), args.n, 0),
                    guidance_scale=args.guidance_scale, num_steps=args.num_steps,
                    batch_size=args.batch_size, verbose=False)
                arms[key] = reconstruct_gene_vectors(imgs, gpc, scales)
            return arms[key]

        for covariate in (c.strip() for c in args.covariates.split(",")):
            levels = [v for v in LEVEL_ORDER.get(covariate, vocab[covariate])
                      if v not in SENTINELS]
            counts = {v: int((frame[covariate].to_numpy()[in_cell] == v).sum())
                      for v in levels}
            # Levels with enough real support to define a stable mean, and the
            # weaker >=2 fallback used only if nothing clears the bar.
            solid = [v for v in levels if counts[v] >= args.min_per_arm]
            present = [v for v in levels if counts[v] >= 2]
            if len(present) < 2:
                print(f"  {covariate:6s} — fewer than 2 populated levels here")
                continue
            usable = solid if len(solid) >= 2 else present
            thin = usable is present
            if covariate in all_pairs:
                pairs = [(a, b) for i, a in enumerate(usable) for b in usable[i + 1:]]
            elif covariate == "age":
                pairs = [(usable[0], usable[-1])]
            else:
                lo, hi = DEFAULT_PAIRS[covariate]
                pairs = [(lo, hi)] if lo in usable and hi in usable else [
                    (usable[0], usable[-1])]
            if thin:
                print(f"  {covariate:6s} — NOTE no level reaches --min-per-arm "
                      f"{args.min_per_arm}; falling back to the widest pair with >=2. "
                      f"Read the result as indicative only.")

            for lo, hi in pairs:
                d_real, n_lo, n_hi, floor_real = real_delta(real_vectors, in_cell, frame,
                                                            covariate, lo, hi)
                if d_real is None:
                    continue
                # Matched pairs: identical codes except `covariate`, identical noise.
                rows = []
                for level in (lo, hi):
                    assignment = dict(base, **{covariate: level})
                    rows.append([vocab[n].index(assignment[n]) if n in assignment else size
                                 for n, size in attribute_sizes])
                d_syn, floor_syn = paired_delta(decoded_arm(rows[0]), decoded_arm(rows[1]))

                norm_syn = float(np.linalg.norm(d_syn))
                norm_real = float(np.linalg.norm(d_real))
                sf_syn = signal_fraction(norm_syn, floor_syn)
                sf_real = signal_fraction(norm_real, floor_real)
                cos = cosine(d_syn, d_real)
                entry = {
                    "levels": [lo, hi], "n_real_low": n_lo, "n_real_high": n_hi,
                    "underpowered": bool(min(n_lo, n_hi) < args.min_per_arm),
                    "n_pairs": args.n,
                    "cosine": cos,
                    "norm_ratio": norm_syn / norm_real if norm_real > 0 else float("nan"),
                    "norm_syn": norm_syn,
                    "norm_real": norm_real,
                    "noise_floor_syn": floor_syn,
                    "noise_floor_real": floor_real,
                    "signal_frac_syn": sf_syn,
                    "signal_frac_real": sf_real,
                    "cosine_disattenuated": (cos / np.sqrt(sf_syn * sf_real)
                                             if min(sf_syn, sf_real) >= MIN_SIGNAL_FRAC
                                             else None),
                }
                line = (f"  {covariate:6s} {lo:>8} -> {hi:<8} "
                        f"cos={cos:+.3f}  |syn|/|real|={entry['norm_ratio']:.3f}  "
                        f"|syn|={norm_syn:.1f} (floor {floor_syn:.1f})  "
                        f"|real|={norm_real:.1f} (floor {floor_real:.1f})  "
                        f"(real n {n_lo}/{n_hi})")
                if covariate == "sex" and len(chry):
                    entry["cosine_excl_chry"] = cosine(d_syn[keep_mask], d_real[keep_mask])
                    entry["chry_delta_syn"] = float(d_syn[chry].mean())
                    entry["chry_delta_real"] = float(d_real[chry].mean())
                    line += (f"\n  {'':6s} excluding the 4 chrY genes: "
                             f"cos={entry['cosine_excl_chry']:+.3f}   "
                             f"chrY Δ syn={entry['chry_delta_syn']:+.2f} "
                             f"real={entry['chry_delta_real']:+.2f}")
                print(line)
                results.setdefault(cell, {}).setdefault(covariate, []).append(entry)

    os.makedirs(pcfg.evaluation_dir, exist_ok=True)
    suffix = f"_{args.out_suffix}" if args.out_suffix else ""
    out = os.path.join(pcfg.evaluation_dir,
                       f"covariate_counterfactual_{pcfg.tag}_w{args.guidance_scale:g}{suffix}.json")
    with open(out, "w") as fh:
        json.dump({"config": vars(args), "results": results}, fh, indent=2)
    print(f"\n  wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
