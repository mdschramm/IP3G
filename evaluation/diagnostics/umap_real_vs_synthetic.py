#!/usr/bin/env python
"""
Sample-level 2D embedding of real vs synthetic expression, coloured by covariate.

The figure Viñas et al.'s example_synthetic_data.ipynb produces, extended with
the covariate axes. Their notebook stacks real and generated expression, runs
one `umap.UMAP().fit_transform` over the combined matrix, and plots it twice —
once coloured real/synthetic, once by tissue. This does the same and adds a
panel per conditioned covariate.

WHY THIS DID NOT ALREADY EXIST HERE
    Every t-SNE in this repo is the GENE-level embedding that fixes pixel
    positions (preprocessing/image_preprocessing.py:get_tsne_data). That answers
    "where does each gene live in the image". This is the sample-level question
    — "do synthetic samples land where real ones do" — and nothing computed it.

WHY ONE EMBEDDING OVER THE STACKED MATRIX, NOT TWO
    Fitting real and synthetic separately would produce two incomparable
    coordinate systems, and any apparent overlap would be an artifact of each
    fit independently filling its own space. The combined fit is the only
    version where "the clouds overlap" means anything.

READING IT
    Real and synthetic interleaved within each tissue cluster is the good case.
    Synthetic forming its own satellite cluster, or collapsing to a tighter blob
    inside the real cloud, are the two classic failures — mode collapse shows as
    the second. The covariate panels answer a different question: whether the
    structure the model was conditioned on is visible at all in the output.

    Combinations the corpus never contains are drawn with an open marker. A
    figure that does not separate interpolation from extrapolation is claiming
    more than it measured.

PAIRED PANELS AND kNN AGREEMENT
    --paired-panels sex,grade draws one panel per covariate coloured by level,
    real filled and synthetic hollow, so "synthetic females land on real
    females" can be read directly. Because a 2-D embedding can mislead, the same
    question is also answered numerically and written to a JSON beside the PNG.
    Two measures, because a covariate shift small next to per-sample variation
    barely moves neighbourhoods even in real data. A linear probe, fitted to real
    levels and scored on synthetic ones, against real 5-fold CV AUC. And kNN agreement:
    for each synthetic sample, the fraction of its k nearest REAL neighbours
    (50-PC space of the standardized gene vectors, not the embedding) that share
    its level, averaged per level and then across levels. The real->real number
    on the same space is the referent; the level mix is the chance floor.

    --exclude-chry drops the four chrY genes and every gene correlated above
    |r|=0.3 with their mean on the real set, the same control the counterfactual
    gate uses. With chrY in, sex separation is one pixel; without it, it is the
    distributed signal.

USAGE
    RUN_DATASET=rnaseqdb python -m evaluation.diagnostics.umap_real_vs_synthetic \
        --synthetic-dir output/diffusion/diagnostic/rnaseqdb/covariate_grid_w2

    RUN_DATASET=rnaseqdb python -m evaluation.diagnostics.umap_real_vs_synthetic \
        --synthetic-dir output/diffusion/diagnostic/rnaseqdb/covariate_grid_w2 \
        --real-filter tissue=kidney,condition=tumor,subtype=kirc \
        --panels source --paired-panels sex --exclude-chry --output <png>
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

from evaluation.gates.covariate_counterfactual import CHRY_GENES
from preprocessing.artifact_paths import PreprocessingConfig
from preprocessing.covariate_join import NOT_APPLICABLE, UNKNOWN
from preprocessing.gene_vector_reconstruction import (load_reconstruction_artifacts,
                                                      reconstruct_gene_vectors)

_SUBMODULE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "external", "adversarial-gene-expression",
)


def vinas_scatter():
    """The reference implementation's own scatter helper.

    plot_tsne_2d passes data straight through when its second dimension is
    already 2, so it works unchanged on a precomputed UMAP embedding — which is
    exactly how their notebook uses it, despite the name.
    """
    if _SUBMODULE not in sys.path:
        sys.path.insert(0, _SUBMODULE)
    import utils as vinas
    return vinas.plot_tsne_2d


def embed(matrix, method, seed):
    if method == "umap":
        try:
            import umap
        except ImportError:
            raise SystemExit(
                "umap-learn is not installed in this environment.\n"
                "  pip install umap-learn==0.5.7      (it is pinned in requirements.txt)\n"
                "Or pass --method tsne to use scikit-learn's t-SNE, which needs no "
                "new dependency but is not the algorithm the reference figure used."
            )
        return umap.UMAP(random_state=seed).fit_transform(matrix)
    from sklearn.manifold import TSNE
    return TSNE(n_components=2, random_state=seed, init="pca").fit_transform(matrix)


SENTINELS = (UNKNOWN, NOT_APPLICABLE, "<null>")


def chry_exclusion(real_vectors, gene_symbols, threshold=0.3):
    """Gene mask dropping the chrY genes and their real-data correlates."""
    keep = np.ones(real_vectors.shape[1], bool)
    chry = [gene_symbols.index(g) for g in CHRY_GENES if g in gene_symbols]
    if not chry:
        return keep, 0
    score = real_vectors[:, chry].mean(axis=1)
    x = real_vectors - real_vectors.mean(axis=0)
    sd = x.std(axis=0)
    zs = (score - score.mean()) / (score.std() or 1.0)
    r = np.zeros(real_vectors.shape[1])
    ok = sd > 0
    r[ok] = (x[:, ok] * zs[:, None]).mean(axis=0) / sd[ok]
    keep &= np.abs(r) <= threshold
    keep[chry] = False
    return keep, int((~keep).sum())


def knn_agreement(real_x, syn_x, real_lv, syn_lv, k=15, n_pcs=50, seed=0):
    """Fraction of each synthetic sample's k nearest real neighbours sharing its
    level, balanced across levels, against the real->real figure on the same space."""
    from sklearn.decomposition import PCA
    from sklearn.neighbors import NearestNeighbors

    rmask = ~np.isin(real_lv, SENTINELS)
    smask = ~np.isin(syn_lv, SENTINELS)
    levels = sorted(set(real_lv[rmask]) & set(syn_lv[smask]))
    if len(levels) < 2 or rmask.sum() <= k:
        return None
    r, s = real_x[rmask], syn_x[smask]
    rl, sl = real_lv[rmask], syn_lv[smask]
    mu, sd = r.mean(axis=0), r.std(axis=0)
    sd[sd == 0] = 1.0
    pca = PCA(n_components=min(n_pcs, len(r) - 1, r.shape[1]), random_state=seed)
    r_p = pca.fit_transform((r - mu) / sd)
    s_p = pca.transform((s - mu) / sd)
    nn = NearestNeighbors(n_neighbors=k + 1).fit(r_p)

    def balanced(idx_rows, own):
        hit = (rl[idx_rows] == own[:, None]).mean(axis=1)
        per = {lv: float(hit[own == lv].mean()) for lv in levels if (own == lv).any()}
        return per, float(np.mean(list(per.values())))

    _, idx = nn.kneighbors(r_p)
    real_per, real_bal = balanced(idx[:, 1:], rl)          # drop self
    _, idx = nn.kneighbors(s_p, n_neighbors=k)
    keep = np.isin(sl, levels)
    syn_per, syn_bal = balanced(idx[keep], sl[keep])
    share = {lv: float((rl == lv).mean()) for lv in levels}
    return {"k": k, "n_pcs": int(pca.n_components_), "levels": levels,
            "n_real": int(len(rl)), "n_synthetic": int(keep.sum()),
            "synthetic_balanced": syn_bal, "real_balanced": real_bal,
            "chance_balanced": float(np.mean(list(share.values()))),
            "synthetic_vs_real_ratio": syn_bal / real_bal if real_bal else None,
            "synthetic_per_level": syn_per, "real_per_level": real_per,
            "real_level_share": share}


def linear_probe(real_x, syn_x, real_lv, syn_lv, seed=0):
    """Train on real, score on synthetic: macro one-vs-rest AUC of a logistic model
    fitted to the real levels, applied to the synthetic samples' requested levels.
    The real 5-fold CV AUC on the same genes is the referent. kNN asks whether the
    level dominates a sample's neighbourhood, which a small shift never does; this
    asks whether synthetic samples move along the direction that separates real ones."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    rmask, smask = ~np.isin(real_lv, SENTINELS), ~np.isin(syn_lv, SENTINELS)
    levels = sorted(set(real_lv[rmask]) & set(syn_lv[smask]))
    if len(levels) < 2:
        return None
    rmask &= np.isin(real_lv, levels)
    smask &= np.isin(syn_lv, levels)
    counts = [int((real_lv[rmask] == lv).sum()) for lv in levels]
    if min(counts) < 5:
        return None
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=2000))

    def auc(y, prob):
        if len(levels) == 2:
            return float(roc_auc_score(y == levels[1], prob[:, 1]))
        return float(roc_auc_score(y, prob, multi_class="ovr", labels=levels))

    cv = StratifiedKFold(n_splits=min(5, min(counts)), shuffle=True, random_state=seed)
    real_cv = auc(real_lv[rmask], cross_val_predict(model, real_x[rmask], real_lv[rmask],
                                                    cv=cv, method="predict_proba"))
    model.fit(real_x[rmask], real_lv[rmask])
    trts = auc(syn_lv[smask], model.predict_proba(syn_x[smask]))
    return {"levels": levels, "real_cv_auc": real_cv, "train_real_test_synthetic_auc": trts,
            "n_real": int(rmask.sum()), "n_synthetic": int(smask.sum())}


def paired_scatter(ax, coords, n_real, real_lv, syn_lv, field, method):
    """Real filled, synthetic hollow, one colour per level; sentinels grey."""
    import matplotlib.pyplot as plt
    levels = sorted(set(real_lv) | set(syn_lv), key=lambda v: (v in SENTINELS, v))
    cmap = plt.get_cmap("tab10")
    for i, lv in enumerate(levels):
        colour = "0.75" if lv in SENTINELS else cmap(i % 10)
        r = np.flatnonzero(real_lv == lv)
        sy = n_real + np.flatnonzero(syn_lv == lv)
        if len(r):
            ax.scatter(coords[r, 0], coords[r, 1], s=6, color=colour,
                       label=f"real {lv} ({len(r)})")
        if len(sy):
            ax.scatter(coords[sy, 0], coords[sy, 1], s=22, facecolors="none",
                       edgecolors=[colour], linewidths=0.8,
                       label=f"synthetic {lv} ({len(sy)})")
    ax.set_title(f"{method.upper()} — {field}: real (filled) vs synthetic (hollow)")
    ax.legend(fontsize=6, markerscale=1.5, loc="best", framealpha=0.8)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--synthetic-dir", required=True,
                   help="a covariate grid or synthetic replica: resized_expressions.npy "
                        "+ labels.csv")
    p.add_argument("--method", choices=("umap", "tsne"), default="umap")
    p.add_argument("--panels", default="source,tissue,sex,age,stage,grade")
    p.add_argument("--max-real", type=int, default=2000,
                   help="evenly-spaced real samples to embed alongside the synthetic set")
    p.add_argument("--max-genes", type=int, default=4000)
    p.add_argument("--output", default=None)
    p.add_argument("--real-filter", default="",
                   help="restrict the REAL set to one cell, e.g. "
                        "tissue=kidney,condition=tumor,subtype=kirc. Without this the "
                        "real set is spread over the whole corpus, so a single-cell "
                        "synthetic grid is compared against mostly-unrelated tissues "
                        "and 'do synthetic samples land on real ones' cannot be read.")
    p.add_argument("--paired-panels", default="",
                   help="covariates to draw as real-filled / synthetic-hollow panels "
                        "and score by kNN agreement, e.g. sex,grade")
    p.add_argument("--exclude-chry", action="store_true",
                   help="drop the chrY genes and their |r|>0.3 correlates before "
                        "embedding and kNN")
    p.add_argument("--knn-k", type=int, default=15)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    config = PreprocessingConfig()
    gpc, scales = load_reconstruction_artifacts(config.artifact_dir)

    real_frame = pd.read_csv(config.labels_path)
    real_images = np.load(config.resized_expressions_path, mmap_mode="r")
    # Restrict BEFORE subsampling: filtering after np.linspace would thin an
    # already-thin cell to almost nothing.
    pool = np.arange(len(real_frame))
    if args.real_filter:
        mask = np.ones(len(real_frame), bool)
        for pair in args.real_filter.split(","):
            k, _, v = pair.partition("=")
            k, v = k.strip(), v.strip()
            if k not in real_frame.columns:
                raise SystemExit(f"--real-filter: no such column {k!r}")
            mask &= real_frame[k].to_numpy().astype(str) == v
        pool = np.flatnonzero(mask)
        if len(pool) == 0:
            raise SystemExit(f"--real-filter matched 0 real samples: {args.real_filter}")
        print(f"  real set restricted to {args.real_filter} -> {len(pool)} samples")
    take = pool[np.linspace(0, len(pool) - 1,
                            min(args.max_real, len(pool))).astype(int)]
    real_vectors = reconstruct_gene_vectors(
        np.asarray(real_images[take], dtype=np.float32), gpc, scales)
    real_frame = real_frame.iloc[take].reset_index(drop=True)

    syn_frame = pd.read_csv(os.path.join(args.synthetic_dir, "labels.csv"))
    syn_images = np.load(os.path.join(args.synthetic_dir, "resized_expressions.npy"),
                         mmap_mode="r")
    syn_vectors = reconstruct_gene_vectors(
        np.asarray(syn_images, dtype=np.float32), gpc, scales)

    genes = np.arange(real_vectors.shape[1])
    n_dropped = 0
    if args.exclude_chry:
        symbols = [str(g) for g in np.load(config.gene_symbols_path, allow_pickle=True)]
        keep, n_dropped = chry_exclusion(real_vectors, symbols)
        genes = genes[keep]
        print(f"  --exclude-chry: dropped {n_dropped} genes (chrY + |r|>0.3 correlates)")
    if args.max_genes and args.max_genes < len(genes):
        genes = genes[::int(np.ceil(len(genes) / args.max_genes))]
    stacked = np.vstack([real_vectors[:, genes], syn_vectors[:, genes]])

    print(f"  real {real_vectors.shape[0]} + synthetic {syn_vectors.shape[0]} "
          f"= {stacked.shape[0]} samples x {len(genes)} genes")
    print(f"  embedding with {args.method}...")
    coords = embed(stacked, args.method, args.seed)
    n_real = len(real_vectors)

    # One row per panel field; "source" is the real/synthetic panel itself.
    panels = [f for f in args.panels.split(",")
              if f == "source" or f in real_frame.columns]
    paired = [f for f in args.paired_panels.split(",") if f and f in real_frame.columns]
    panels += [f"paired:{f}" for f in paired]
    extrapolated = (syn_frame["extrapolated"].to_numpy()
                    if "extrapolated" in syn_frame.columns
                    else np.zeros(len(syn_frame), bool))

    scatter = vinas_scatter()
    cols = 3
    rows = int(np.ceil(len(panels) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5.4 * rows), squeeze=False)

    for ax, field in zip(axes.ravel(), panels):
        plt.sca(ax)
        if field.startswith("paired:"):
            name = field.split(":", 1)[1]
            syn_lv = (syn_frame[name].to_numpy().astype(str) if name in syn_frame.columns
                      else np.array(["<null>"] * len(syn_frame)))
            paired_scatter(ax, coords, n_real, real_frame[name].to_numpy().astype(str),
                           syn_lv, name, args.method)
            continue
        if field == "source":
            labels = np.array(["real"] * n_real + ["synthetic"] * len(syn_frame))
        else:
            labels = np.concatenate([
                real_frame[field].to_numpy().astype(str),
                (syn_frame[field].to_numpy().astype(str)
                 if field in syn_frame.columns
                 else np.array(["<null>"] * len(syn_frame))),
            ])
            # Sentinel levels say nothing about biology; greying them keeps the
            # colour scale on the levels the panel is actually about.
            labels = np.where(np.isin(labels, (UNKNOWN, NOT_APPLICABLE, "<null>")),
                              "n/a", labels)
        # plot_tsne_2d issues one plt.scatter per level and takes whatever
        # colours the axes cycle offers. The default cycle has 10, and tissue
        # has 15 levels — colon and esophagus_mus would come out the same blue.
        # Widening the cycle fixes it without touching the pinned submodule.
        n_levels = len(set(labels))
        if n_levels > 10:
            cmap = plt.get_cmap("tab20" if n_levels <= 20 else "hsv")
            ax.set_prop_cycle(color=[cmap(i / max(n_levels - 1, 1))
                                     for i in range(n_levels)])
        scatter(coords, labels, s=4)
        if extrapolated.any():
            idx = n_real + np.flatnonzero(extrapolated)
            ax.scatter(coords[idx, 0], coords[idx, 1], s=38, facecolors="none",
                       edgecolors="k", linewidths=0.7, label="extrapolated")
        ax.set_title(f"{args.method.upper()} — {field}")
        ax.legend(fontsize=6, markerscale=2, loc="best", framealpha=0.8)
    for ax in axes.ravel()[len(panels):]:
        ax.axis("off")

    fig.suptitle(
        f"Real ({n_real}) vs synthetic ({len(syn_frame)}) — "
        f"{args.method.upper()} over the stacked gene matrix", y=1.0)
    fig.tight_layout()
    out = args.output or os.path.join(
        config.evaluation_dir, f"{args.method}_real_vs_synthetic_{config.tag}.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"  wrote {out}")

    if paired:
        # kNN uses ALL kept genes, not the --max-genes thinning the embedding needs.
        all_genes = np.arange(real_vectors.shape[1])
        if args.exclude_chry:
            all_genes = all_genes[keep]
        report = {"synthetic_dir": args.synthetic_dir, "real_filter": args.real_filter,
                  "exclude_chry": args.exclude_chry, "genes_dropped": n_dropped,
                  "n_genes": int(len(all_genes)), "covariates": {}}
        for name in paired:
            if name not in syn_frame.columns:
                continue
            res = knn_agreement(real_vectors[:, all_genes], syn_vectors[:, all_genes],
                                real_frame[name].to_numpy().astype(str),
                                syn_frame[name].to_numpy().astype(str),
                                k=args.knn_k, seed=args.seed)
            probe = linear_probe(real_vectors[:, all_genes], syn_vectors[:, all_genes],
                                 real_frame[name].to_numpy().astype(str),
                                 syn_frame[name].to_numpy().astype(str), seed=args.seed)
            report["covariates"][name] = {"knn": res, "linear_probe": probe}
            if res:
                print(f"  kNN {name}: synthetic {res['synthetic_balanced']:.3f}  "
                      f"real->real {res['real_balanced']:.3f}  "
                      f"chance {res['chance_balanced']:.3f}")
            if probe:
                print(f"  probe {name}: train-real/test-synthetic AUC "
                      f"{probe['train_real_test_synthetic_auc']:.3f}  "
                      f"real CV AUC {probe['real_cv_auc']:.3f}")
        json_path = os.path.splitext(out)[0] + "_knn.json"
        with open(json_path, "w") as fh:
            json.dump(report, fh, indent=2)
        print(f"  wrote {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
