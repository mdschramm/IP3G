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

USAGE
    RUN_DATASET=rnaseqdb python -m evaluation.diagnostics.umap_real_vs_synthetic \
        --synthetic-dir output/diffusion/diagnostic/rnaseqdb/covariate_grid_w2
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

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
    if args.max_genes and args.max_genes < len(genes):
        genes = np.arange(0, len(genes), int(np.ceil(len(genes) / args.max_genes)))
    stacked = np.vstack([real_vectors[:, genes], syn_vectors[:, genes]])

    print(f"  real {real_vectors.shape[0]} + synthetic {syn_vectors.shape[0]} "
          f"= {stacked.shape[0]} samples x {len(genes)} genes")
    print(f"  embedding with {args.method}...")
    coords = embed(stacked, args.method, args.seed)
    n_real = len(real_vectors)

    # One row per panel field; "source" is the real/synthetic panel itself.
    panels = [f for f in args.panels.split(",")
              if f == "source" or f in real_frame.columns]
    extrapolated = (syn_frame["extrapolated"].to_numpy()
                    if "extrapolated" in syn_frame.columns
                    else np.zeros(len(syn_frame), bool))

    scatter = vinas_scatter()
    cols = 3
    rows = int(np.ceil(len(panels) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5.4 * rows), squeeze=False)

    for ax, field in zip(axes.ravel(), panels):
        plt.sca(ax)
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
