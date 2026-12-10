#!/usr/bin/env python
"""
M7 gate — how much covariate signal the REAL data carries, per conditional cell.

WHY THIS RUNS BEFORE TRAINING
    Every synthetic covariate number needs a referent. "A classifier reads
    stage off our synthetic samples at AUC 0.71" means nothing until you know
    that real samples give 0.77 in that cell and 0.53 in another. This is the
    labels-side analogue of M3.5: M3.5 bounds what the image ENCODING can
    preserve, this bounds what the LABELS can express, and a generative score
    is read against both rather than against 1.0.

    It also catches the failure mode nothing else would. A model that emits
    convincingly distinct stage I and stage IV profiles in a cell where real
    data barely separates them is not succeeding, it is hallucinating. Without
    a measured ceiling that looks like the best result in the table.

    And it is what selects the demo cells: the ranked output says which
    (tissue, subtype) cells can support a covariate sweep at all.

WHY AUC AND A PERMUTED NULL, NEVER ACCURACY-VS-MAJORITY
    Accuracy against the majority class gave the wrong answer twice while this
    work was being planned. Conditional cells are imbalanced -- lung/luad stage
    is 392 early against 103 late -- so a genuinely discriminating classifier
    still scores below the majority baseline and reads as null. AUC is
    threshold-free and insensitive to class balance.

    The permuted-label null is the floor the pipeline itself produces when
    there is provably no signal, and it is NOT always 0.5: with donor-grouped
    folds and small cells a single draw scatters by +/-0.1. Hence several draws
    and a reported band, with "signal" meaning the real AUC clears the band's
    upper edge rather than merely clearing 0.5.

WHY LOGISTIC REGRESSION IS THE DEFAULT ESTIMATOR
    This is a ceiling question -- how much signal exists -- and with p >> n
    (18,154 genes against a few hundred samples per cell) a regularized linear
    model is the better probe. An MLP(64,64) on that shape overfits and
    understates the ceiling. --estimator mlp reuses vinas_metrics.tstr_scores
    instead, for rows that must sit directly beside the M5/M6b TSTR numbers.

USAGE
    RUN_DATASET=rnaseqdb python -m evaluation.gates.covariate_ceiling
    RUN_DATASET=rnaseqdb python -m evaluation.gates.covariate_ceiling \
        --covariates stage,grade --min-per-class 30 --null-draws 8
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

from classifer.training_data import donor_of
from preprocessing.artifact_paths import PreprocessingConfig
from preprocessing.covariate_join import COVARIATES, NOT_APPLICABLE, UNKNOWN

SENTINELS = (UNKNOWN, NOT_APPLICABLE)

# The binary contrast measured for each covariate. Levels absent from a cell
# are simply not present; a cell is skipped unless both arms clear
# --min-per-class.
#
# age deliberately leaves 60-69 out of both arms. Age is ordinal with no natural
# threshold, and lift grows with the width of the gap between the arms, so a
# no-gap median split understates it. The gap makes the contrast comparable
# across cells with different age distributions. The threshold-free regression
# reported alongside is the measure that does not depend on this choice at all.
CONTRASTS = {
    "sex":   ("female", ("female",),                          ("male",)),
    "age":   ("young_vs_old", ("20-29", "30-39", "40-49", "50-59"), ("70-79", "80+")),
    "stage": ("early_vs_late", ("I", "II"),                   ("III", "IV")),
    "grade": ("low_vs_high", ("low",),                        ("high",)),
}

# Bin midpoints for the threshold-free age regression. 80+ is open-ended;
# 85 is the convention used for the top bracket of a decade-binned variable.
AGE_MIDPOINTS = {"20-29": 24.5, "30-39": 34.5, "40-49": 44.5, "50-59": 54.5,
                 "60-69": 64.5, "70-79": 74.5, "80+": 85.0}


def subsample_genes(n_genes: int, max_genes: int | None) -> np.ndarray:
    """Evenly-spaced gene stride.

    Not a random subset and not the top-k by variance: a stride is reproducible
    without reading the data, and an importance-ranked subset would bias a
    ceiling upward by selecting on the very signal being measured.
    """
    if not max_genes or max_genes >= n_genes:
        return np.arange(n_genes)
    return np.arange(0, n_genes, int(np.ceil(n_genes / max_genes)))[:max_genes]


def _auc_logistic(X, y, groups, n_splits, seed):
    """Mean donor-grouped fold AUC, ignoring folds that cannot produce one.

    Donor grouping can hand a fold a single-class test set — likely in a small
    cell, and near-certain for at least one of several permuted draws. sklearn
    returns NaN for those rather than raising, and a single NaN would otherwise
    poison the mean and the whole null band with it. nanmean drops them; the
    caller tracks how many draws survived.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    clf = make_pipeline(StandardScaler(),
                        LogisticRegression(max_iter=3000, C=0.1, random_state=seed))
    folds = min(n_splits, len(np.unique(groups)))
    scores = cross_val_score(clf, X, y, cv=GroupKFold(folds), groups=groups,
                             scoring="roc_auc", n_jobs=-1, error_score=np.nan)
    return float(np.nanmean(scores)) if np.isfinite(scores).any() else float("nan")


def _auc_mlp(X, y, groups, n_splits, seed):
    """One donor-grouped fold through vinas_metrics.tstr_scores' MLP(64,64)."""
    from sklearn.model_selection import GroupKFold
    from evaluation.vinas_metrics import tstr_scores
    folds = min(n_splits, len(np.unique(groups)))
    aucs = []
    for tr, te in GroupKFold(folds).split(X, y, groups):
        if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
            continue                      # see _auc_logistic's docstring
        aucs.append(tstr_scores(X[tr], y[tr], X[te], y[te],
                                n_runs=1, seed=seed)["mean"]["auc"])
    return float(np.mean(aucs)) if aucs else float("nan")


def evaluate_contrast(X, y, groups, estimator, n_splits, null_draws, seed):
    """Real AUC plus the permuted-label null band for one cell x covariate."""
    score = _auc_mlp if estimator == "mlp" else _auc_logistic
    auc = score(X, y, groups, n_splits, seed)
    nulls = [score(X, np.random.RandomState(seed + 1000 + d).permutation(y),
                   groups, n_splits, seed)
             for d in range(null_draws)]
    valid = [v for v in nulls if np.isfinite(v)]

    # Fewer than three usable draws cannot support a band. Say so rather than
    # emit a number: a cell this thin is exactly where a spurious "SIGNAL"
    # would be most tempting and least justified.
    if not np.isfinite(auc) or len(valid) < 3:
        return {"auc": auc, "null_mean": None, "null_std": None,
                "null_upper95": None, "lift": None, "signal": False,
                "null_draws": null_draws, "null_draws_valid": len(valid),
                "unscoreable": True}

    mean, std = float(np.mean(valid)), float(np.std(valid))
    upper = mean + 1.96 * std
    return {
        "auc": auc,
        "null_mean": mean,
        "null_std": std,
        "null_upper95": upper,
        "lift": auc - mean,
        "signal": bool(auc > upper),
        "null_draws": null_draws,
        "null_draws_valid": len(valid),
        "unscoreable": False,
    }


def age_regression(X, age_levels, groups, n_splits, seed):
    """Threshold-free age signal: predict the bin midpoint, score by Spearman.

    Age is ordinal, so any single dichotomisation understates it and the
    measured effect then depends on where the cut was put. This does not cut at
    all. MAE is reported against an always-predict-median baseline so the
    number is readable as "years of error removed".
    """
    from scipy.stats import spearmanr
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    target = np.array([AGE_MIDPOINTS[a] for a in age_levels], dtype=float)
    folds = min(n_splits, len(np.unique(groups)))
    pred = cross_val_predict(make_pipeline(StandardScaler(), Ridge(alpha=1000.0)),
                             X, target, cv=GroupKFold(folds), groups=groups, n_jobs=-1)
    rho, pval = spearmanr(pred, target)
    return {
        "spearman_rho": float(rho),
        "p_value": float(pval),
        "mae_years": float(np.abs(pred - target).mean()),
        "mae_baseline_years": float(np.abs(target - np.median(target)).mean()),
        "n": int(len(target)),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--covariates", default=",".join(COVARIATES))
    p.add_argument("--min-per-class", type=int, default=30,
                   help="Minimum samples in BOTH arms for a cell to be scored.")
    p.add_argument("--max-genes", type=int, default=3000,
                   help="Evenly-spaced gene stride. 0 uses all 18,154 (much slower).")
    p.add_argument("--null-draws", type=int, default=8,
                   help="Permuted-label repeats. Below ~8 the band is unreliable.")
    p.add_argument("--splits", type=int, default=5, help="Donor-grouped CV folds.")
    p.add_argument("--estimator", choices=("logistic", "mlp"), default="logistic")
    p.add_argument("--cell-by", default="tissue,condition,subtype",
                   help="Columns defining a conditional cell.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--height", type=int, default=128)
    p.add_argument("--channels", type=int, default=16)
    args = p.parse_args()

    config = PreprocessingConfig(width=args.width, height=args.height,
                                 channels=args.channels)
    frame = pd.read_csv(config.labels_path)
    X_all = np.load(config.data_path, mmap_mode="r")
    genes = subsample_genes(X_all.shape[1], args.max_genes)
    donors = frame["sample_id"].map(donor_of).to_numpy()
    cell_cols = [c for c in args.cell_by.split(",") if c in frame.columns]
    covariates = [c for c in args.covariates.split(",") if c in frame.columns]

    print("=" * 100)
    print(f"COVARIATE CEILING — {config.dataset} — real data, no model")
    print("=" * 100)
    print(f"  corpus      : {X_all.shape[0]} samples x {X_all.shape[1]} genes "
          f"({len(genes)} used)")
    print(f"  cells by    : {cell_cols}")
    print(f"  estimator   : {args.estimator}   donor-grouped {args.splits}-fold   "
          f"{args.null_draws} null draws")
    print(f"  min per arm : {args.min_per_class}")

    results, rows = {}, []
    for covariate in covariates:
        contrast, low, high = CONTRASTS[covariate]
        results[covariate] = {"contrast": contrast, "low": list(low),
                              "high": list(high), "cells": {}}
        print(f"\n{'-' * 100}\n{covariate}  —  {contrast}  "
              f"({'/'.join(low)} vs {'/'.join(high)})\n{'-' * 100}")
        print(f"  {'cell':28s} {'n':>5} {'low':>5} {'high':>5} {'AUC':>7} "
              f"{'null95':>14} {'lift':>7}  verdict")

        scored = False
        for cell, idx in frame.groupby(cell_cols, sort=False).groups.items():
            idx = np.asarray(idx)
            values = frame[covariate].to_numpy()[idx]
            lo = idx[np.isin(values, low)]
            hi = idx[np.isin(values, high)]
            if min(len(lo), len(hi)) < args.min_per_class:
                continue
            sel = np.concatenate([lo, hi])
            y = np.concatenate([np.zeros(len(lo), int), np.ones(len(hi), int)])
            order = np.argsort(sel)
            sel, y = sel[order], y[order]
            X = np.asarray(X_all[sel][:, genes], dtype=np.float32)
            stats = evaluate_contrast(X, y, donors[sel], args.estimator,
                                      args.splits, args.null_draws, args.seed)
            stats.update(n=int(len(sel)), n_low=int(len(lo)), n_high=int(len(hi)))

            if covariate == "age":
                informative = idx[~np.isin(values, SENTINELS)]
                if len(informative) >= 4 * args.min_per_class:
                    stats["regression"] = age_regression(
                        np.asarray(X_all[informative][:, genes], dtype=np.float32),
                        frame[covariate].to_numpy()[informative],
                        donors[informative], args.splits, args.seed)

            name = "/".join(str(c) for c in (cell if isinstance(cell, tuple) else (cell,)))
            results[covariate]["cells"][name] = stats
            rows.append({"covariate": covariate, "cell": name, **stats})
            if stats.get("unscoreable"):
                band, lift, verdict = f"{'—':>14}", f"{'—':>7}", "unscoreable (thin cell)"
            else:
                band = f"[{stats['null_mean']:.3f},{stats['null_upper95']:.3f}]"
                lift = f"{stats['lift']:+7.3f}"
                verdict = "SIGNAL" if stats["signal"] else "within noise"
            print(f"  {name:28s} {stats['n']:5d} {len(lo):5d} {len(hi):5d} "
                  f"{stats['auc']:7.3f} {band:>14} {lift}  {verdict}")
            if "regression" in stats:
                r = stats["regression"]
                print(f"  {'':28s} threshold-free: rho={r['spearman_rho']:+.3f} "
                      f"(p={r['p_value']:.1e})  MAE={r['mae_years']:.1f}y vs "
                      f"{r['mae_baseline_years']:.1f}y baseline  n={r['n']}")
            scored = True
        if not scored:
            print(f"  (no cell has >= {args.min_per_class} in both arms)")

    print(f"\n{'=' * 100}\nRANKED — the cells a covariate sweep can actually resolve\n{'=' * 100}")
    ranked = sorted((r for r in rows if r["signal"] and r.get("lift") is not None),
                    key=lambda r: -r["lift"])
    print(f"  {'covariate':10s} {'cell':28s} {'n':>5} {'AUC':>7} {'lift':>7}")
    for r in ranked[:25]:
        print(f"  {r['covariate']:10s} {r['cell']:28s} {r['n']:5d} "
              f"{r['auc']:7.3f} {r['lift']:+7.3f}")
    print(f"\n  {len(ranked)} of {len(rows)} scored (cell, covariate) pairs clear "
          f"their permuted-label band.")

    os.makedirs(config.evaluation_dir, exist_ok=True)
    out = os.path.join(config.evaluation_dir, f"covariate_ceiling_{config.tag}.json")
    with open(out, "w") as fh:
        json.dump({"config": vars(args), "dataset": config.dataset,
                   "n_genes_used": int(len(genes)), "results": results}, fh, indent=2)
    print(f"\n  wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
