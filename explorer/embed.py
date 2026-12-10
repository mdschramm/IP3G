"""Sample-level t-SNE of real vs synthetic gene vectors.

One embedding over the stacked matrix, never one per source — separate fits
give incomparable coordinates (umap_real_vs_synthetic.py makes the same point).

Features are restricted to EXACT genes: real rows come straight from data.npy
while synthetic rows are decoded, and the collision-averaged overflow genes are
only approximate on the decoded side. Keeping them would hand t-SNE a small
systematic real/synthetic difference the model did not produce.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np

from evaluation.diagnostics.umap_real_vs_synthetic import (chry_exclusion, knn_agreement,
                                                           linear_probe)
from explorer.store import apply_filter

MAX_SOURCES = 3       # a scatter keeps at most three colours distinguishable
# Covariate comparison: a cell is fixed on these, one covariate is split into two groups.
COMPARE_CELL = ("tissue", "condition", "subtype")
COMPARE_COVARIATES = ("sex", "age", "stage", "grade")
GROUPS = ("A", "B")
_CACHE: dict[str, dict] = {}
_CACHE_KEEP = 8


def _source_rows(store, source, tissues, condition, max_n, rng):
    """(dataset, row indices) for one source spec: 'real', 'real:train', or a set id."""
    ds_id, _, split = source.partition(":")
    ds = store.get(ds_id)
    filters = {}
    if tissues:
        filters["tissue"] = list(tissues)
    if condition in ("normal", "tumor"):
        filters["condition"] = [condition]
    if split:
        if "split" not in ds.labels:
            raise ValueError(f"{ds_id} has no split column")
        filters["split"] = [split]
    rows = np.flatnonzero(apply_filter(ds.labels, filters))
    if len(rows) > max_n:
        rows = np.sort(rng.choice(rows, size=max_n, replace=False))
    return ds, rows


def feature_mask(store, exclude_chry):
    # Real rows come from data.npy, exact for every gene; only the decoded side loses any.
    mask = store.model_layout.exact.copy()
    if exclude_chry:
        real = store.real.genes
        sample = real[np.linspace(0, len(real) - 1, min(3000, len(real))).astype(int)]
        keep, _ = chry_exclusion(sample, store.gene_symbols)
        mask = mask & keep
    return mask


def run_tsne(job, store, req):
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    key = hashlib.sha1(json.dumps(req, sort_keys=True).encode()).hexdigest()
    if key in _CACHE:
        return _CACHE[key]

    sources = list(dict.fromkeys(req.get("sources") or ["real"]))
    if len(sources) > MAX_SOURCES:
        raise ValueError(f"at most {MAX_SOURCES} sources per map")
    rng = np.random.default_rng(int(req.get("seed", 0)))
    max_n = int(req.get("max_per_source", 1500))
    job.update(0.02, "selecting samples")
    picks = [(src, *_source_rows(store, src, req.get("tissues"), req.get("condition"),
                                 max_n, rng)) for src in sources]
    total = sum(len(r) for _, _, r in picks)
    if total < 10:
        raise ValueError(f"only {total} samples match; widen the filter")

    job.update(0.08, "building features")
    fmask = feature_mask(store, bool(req.get("exclude_chry")))
    X = np.vstack([ds.genes[rows][:, fmask] for _, ds, rows in picks]).astype(np.float32)
    X -= X.mean(axis=0)
    n_pcs = min(50, X.shape[0] - 1, X.shape[1])
    job.update(0.15, f"PCA to {n_pcs} components over {fmask.sum():,} genes")
    Z = PCA(n_components=n_pcs, random_state=0).fit_transform(X)

    perplexity = float(req.get("perplexity", 30))
    perplexity = min(perplexity, max(5.0, (len(Z) - 1) / 3))
    job.update(0.3, f"t-SNE on {len(Z):,} points (perplexity {perplexity:g})")
    coords = TSNE(n_components=2, perplexity=perplexity, init="pca",
                  random_state=int(req.get("seed", 0))).fit_transform(Z)

    columns = ["sample_id", *store.attributes]
    coords = coords.astype(np.float64).round(3)
    points = {"x": coords[:, 0].tolist(), "y": coords[:, 1].tolist(),
              "src": [], "dataset": [], "index": [], "synthetic": []}
    for c in columns:
        points[c] = []
    for src, ds, rows in picks:
        k = len(rows)
        points["src"] += [src] * k
        points["dataset"] += [ds.id] * k
        points["index"] += rows.tolist()
        points["synthetic"] += [ds.synthetic] * k
        for c in columns:
            vals = ds.labels[c].astype(str).to_numpy()[rows] if c in ds.labels \
                else np.full(k, "")
            points[c] += vals.tolist()
    result = {"points": points, "n_genes": int(fmask.sum()), "n": len(Z),
              "sources": sources, "counts": {src: len(r) for src, _, r in picks},
              "perplexity": perplexity, "request": req}
    if len(_CACHE) >= _CACHE_KEEP:
        _CACHE.pop(next(iter(_CACHE)))
    _CACHE[key] = result
    return result


def _cache_put(key, result):
    if len(_CACHE) >= _CACHE_KEEP:
        _CACHE.pop(next(iter(_CACHE)))
    _CACHE[key] = result


def compare_selection(ds, req, split=None):
    """{group: row indices} of one dataset for a covariate comparison.

    Rows must match the cell (tissue/condition/subtype), any "more filters" values,
    and the split if given; group A/B is membership of the covariate in that group's
    levels. Raises ValueError on a malformed request.
    """
    cell = {k: v for k, v in (req.get("cell") or {}).items() if v}
    if not cell.get("tissue") or not cell.get("condition"):
        raise ValueError("pick a tissue and a condition")
    if set(cell) - set(COMPARE_CELL):
        raise ValueError(f"cell attributes are {COMPARE_CELL}")
    cov = req.get("covariate")
    if cov not in COMPARE_COVARIATES:
        raise ValueError(f"covariate must be one of {COMPARE_COVARIATES}")
    extra = {k: v for k, v in (req.get("filters") or {}).items() if v}
    if set(extra) & ({cov} | set(COMPARE_CELL)):
        raise ValueError("more filters cannot fix the cell or the compared covariate")
    groups = req.get("groups") or {}
    levels = {g: [str(v) for v in groups.get(g) or []] for g in GROUPS}
    if not all(levels.values()):
        raise ValueError("both groups need at least one level")
    if set(levels["A"]) & set(levels["B"]):
        raise ValueError("a level cannot be in both groups")
    filters = {k: [v] for k, v in {**cell, **extra}.items()}
    if split:
        filters["split"] = [split]
    base = apply_filter(ds.labels, filters)
    values = ds.labels[cov].astype(str).to_numpy()
    return {g: np.flatnonzero(base & np.isin(values, levels[g])) for g in GROUPS}


def run_compare(job, store, replica_id, req):
    """Real vs the replica within one cell, coloured by two groups of one covariate.

    The embedding is fitted on the cell's samples only: over all tissues the tissue
    signal swamps any within-cell covariate. The same plotted samples feed the two
    referents from umap_real_vs_synthetic: kNN group agreement (real vs synthetic) and
    a linear probe trained on real groups and scored on synthetic ones, against the
    real 5-fold CV AUC, which is how separable the groups are in real data at all.
    """
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    key = "compare:" + hashlib.sha1(json.dumps([replica_id, req], sort_keys=True)
                                    .encode()).hexdigest()
    if key in _CACHE:
        return _CACHE[key]
    rng = np.random.default_rng(int(req.get("seed", 0)))
    cap = int(req.get("max_per_group", 500))
    split = req.get("real_split") if req.get("real_split") in ("train", "test") else None
    job.update(0.02, "selecting samples")
    real, syn = store.real, store.get(replica_id)
    picks, matched = [], {}
    for name, ds, sp in (("real", real, split), ("synthetic", syn, None)):
        sel = compare_selection(ds, req, sp)
        matched[name] = {g: int(len(r)) for g, r in sel.items()}
        for g in GROUPS:
            rows = sel[g]
            if len(rows) > cap:
                rows = np.sort(rng.choice(rows, size=cap, replace=False))
            picks.append((name, g, ds, rows))
    for name in ("real", "synthetic"):
        empty = [g for (n, g, _, r) in picks if n == name and len(r) == 0]
        if empty:
            raise ValueError(f"no {name} samples in group {', '.join(empty)}")

    job.update(0.08, "building features")
    fmask = feature_mask(store, bool(req.get("exclude_chry")))
    blocks = [ds.genes[rows][:, fmask].astype(np.float32) for _, _, ds, rows in picks]
    X = np.vstack(blocks)
    lv = np.concatenate([np.full(len(r), g) for _, g, _, r in picks])
    is_real = np.concatenate([np.full(len(r), n == "real") for n, _, _, r in picks])

    job.update(0.15, "kNN agreement and linear probe")
    metrics = {"knn": knn_agreement(X[is_real], X[~is_real], lv[is_real], lv[~is_real],
                                    seed=int(req.get("seed", 0))),
               "probe": linear_probe(X[is_real], X[~is_real], lv[is_real], lv[~is_real],
                                     seed=int(req.get("seed", 0)))}

    Xc = X - X.mean(axis=0)
    n_pcs = min(50, Xc.shape[0] - 1, Xc.shape[1])
    job.update(0.4, f"PCA to {n_pcs} components over {fmask.sum():,} genes")
    Z = PCA(n_components=n_pcs, random_state=0).fit_transform(Xc)
    perplexity = min(float(req.get("perplexity", 30)), max(5.0, (len(Z) - 1) / 3))
    job.update(0.55, f"t-SNE on {len(Z):,} points (perplexity {perplexity:g})")
    coords = TSNE(n_components=2, perplexity=perplexity, init="pca",
                  random_state=int(req.get("seed", 0))).fit_transform(Z)

    columns = ["sample_id", *store.attributes]
    coords = coords.astype(np.float64).round(3)
    points = {"x": coords[:, 0].tolist(), "y": coords[:, 1].tolist(), "src": [],
              "group": lv.tolist(), "dataset": [], "index": [], "synthetic": []}
    for c in columns:
        points[c] = []
    for name, _, ds, rows in picks:
        k = len(rows)
        points["src"] += [name] * k
        points["dataset"] += [ds.id] * k
        points["index"] += rows.tolist()
        points["synthetic"] += [name == "synthetic"] * k
        for c in columns:
            vals = ds.labels[c].astype(str).to_numpy()[rows] if c in ds.labels \
                else np.full(k, "")
            points[c] += vals.tolist()
    result = {"points": points, "n_genes": int(fmask.sum()), "n": len(Z),
              "perplexity": perplexity, "replica": replica_id, "matched": matched,
              "plotted": {n: {g: int(len(r)) for (m, g, _, r) in picks if m == n}
                          for n in ("real", "synthetic")},
              "metrics": metrics, "request": req}
    _cache_put(key, result)
    return result
