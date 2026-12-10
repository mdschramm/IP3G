"""Turn a generation request into label codes, sample them, write a set to disk.

Two ways to say what to generate:

    grid        fixed attributes + swept attributes, n per combination. Anything
                neither fixed nor swept gets its null token ("say nothing about
                it"), exactly as generate_covariate_grid does — and it reuses that
                script's build_grid/support_counts so the two agree on what a
                request means.
    match_real  real label rows matching a filter, all eight attributes copied.
                This is the replica's contract on a subset: the synthetic set has
                the covariate mix the real cell actually has, rather than one
                where every unspecified covariate is null.

The output directory has the replica's shape (resized_expressions.npy +
labels.csv + y_<attr>.npy), so umap_real_vs_synthetic and the gates read it with
--synthetic-dir unchanged.
"""

from __future__ import annotations

import json
import os
import shutil
import time

import numpy as np
import pandas as pd

from diffusion.generate_covariate_grid import build_grid, support_counts
from explorer.store import NAME_RE, NULL, apply_filter

DEFAULT_BATCH = 32
SMALL_BATCH = 8


def batch_bucket(m, batch):
    """Padded size for a chunk of m rows: SMALL_BATCH for small chunks, else batch.

    The compiled sampler step is specialized per batch shape on first use (~30 s on
    Metal; cuDNN autotuning on the T4), so arbitrary request sizes would each pay
    that. Two shapes, both compiled during server warm-up, keep every request warm.
    Not one shape per power of two: on Metal, twelve warmed variants (six shapes x
    w=1/w!=1) evicted each other and every step slowed ~3x. Padding a tiny request
    to 8 rows costs little, because small batches are overhead-bound, not compute-bound.
    """
    return min(SMALL_BATCH, batch) if m <= SMALL_BATCH else batch


def warm_shapes(batch=DEFAULT_BATCH):
    return sorted({batch_bucket(1, batch), batch})


class RequestError(ValueError):
    """A request the user can fix; reported as HTTP 400."""


def _grid(req, attribute_sizes, vocab, real_frame):
    fixed = {k: v for k, v in (req.get("fixed") or {}).items() if v not in (None, "", NULL)}
    swept = [s for s in (req.get("sweep") or []) if s]
    n_per = int(req.get("n_per_combo") or 1)
    try:
        codes, levels = build_grid(attribute_sizes, vocab, fixed, swept,
                                   bool(req.get("include_sentinels")))
    except SystemExit as exc:           # build_grid reports bad requests this way
        raise RequestError(str(exc)) from None
    counts = support_counts(real_frame, levels, list(fixed) + swept)
    # Attributes are embedded independently and summed, so the model accepts any
    # combination — kidney + luad included — but one with no real samples is a blend
    # of directions it never saw together, not biology. Drop those unless the request
    # asks for extrapolation explicitly; a sweep then crosses only the levels that
    # actually occur with the fixed attributes (kidney: kich/kirc/kirp/none, not 20).
    if not req.get("allow_extrapolation"):
        keep = [i for i, c in enumerate(counts) if c > 0]
        if not keep:
            raise RequestError(
                f"no real samples have {fixed or 'this combination'}; allow extrapolation "
                "to generate it anyway")
        dropped = len(counts) - len(keep)
        codes = codes[keep]
        levels = [levels[i] for i in keep]
        counts = [counts[i] for i in keep]
    else:
        dropped = 0
    rows = []
    for i, (readable, n_real) in enumerate(zip(levels, counts)):
        for k in range(n_per):
            rows.append({"sample_id": f"synth_{i:03d}_{k:04d}", **readable,
                         "real_support": n_real, "extrapolated": bool(n_real == 0)})
    frame = pd.DataFrame(rows)
    frame.attrs["dropped_combos"] = dropped
    return np.repeat(codes, n_per, axis=0), frame


def _match_real(req, attribute_sizes, real_frame, real_codes, rng):
    filters = {k: v for k, v in (req.get("filter") or {}).items() if v not in (None, "", [])}
    try:
        mask = apply_filter(real_frame, filters)
    except KeyError as exc:
        raise RequestError(f"unknown filter column {exc}") from None
    pool = np.flatnonzero(mask)
    if len(pool) == 0:
        raise RequestError(f"no real samples match {filters}")
    n = int(req.get("n") or 0)
    if n <= 0:
        raise RequestError("n must be positive")
    if req.get("sampling", "even") == "random":
        take = np.sort(rng.choice(pool, size=n, replace=n > len(pool)))
    else:
        # Evenly spaced through the pool (repeating it when n exceeds it): labels.csv
        # is grouped, so a head slice would cover one subtype and miss the rest.
        take = pool[np.linspace(0, len(pool) - 1, n).round().astype(np.int64)] \
            if n <= len(pool) else np.resize(pool, n)
    names = [a for a, _ in attribute_sizes]
    frame = real_frame.iloc[take][names].reset_index(drop=True)
    frame.insert(0, "sample_id", [f"synth_{k:05d}" for k in range(n)])
    frame["real_sample_id"] = real_frame["sample_id"].to_numpy()[take]
    return real_codes[take], frame


def build_request(req, attribute_sizes, vocab, real_frame, real_codes):
    mode = req.get("mode", "grid")
    rng = np.random.default_rng(int(req.get("seed", 0)))
    if mode == "grid":
        codes, frame = _grid(req, attribute_sizes, vocab, real_frame)
    elif mode == "match_real":
        codes, frame = _match_real(req, attribute_sizes, real_frame, real_codes, rng)
    else:
        raise RequestError(f"unknown mode {mode!r}")
    if len(codes) == 0:
        raise RequestError("the request expands to zero samples")
    if len(codes) > int(req.get("max_total", 20000)):
        raise RequestError(f"{len(codes)} samples requested; the explorer caps a set at "
                           "20,000 — launch a replica job for the full train split")
    return codes.astype(np.int32), frame


def validate_name(name, explorer_dir):
    if not name or not NAME_RE.match(name):
        raise RequestError("name: letters, digits, '_', '.', '-' only (max 64)")
    if os.path.exists(os.path.join(explorer_dir, name)):
        raise RequestError(f"a set named {name!r} already exists")


def write_one_hots(out_dir, codes, attribute_sizes):
    """y_<attr>.npy for every attribute no row left null, like the grid script."""
    for j, (name, size) in enumerate(attribute_sizes):
        col = codes[:, j]
        if (col >= size).any():
            continue
        one_hot = np.zeros((len(col), size), dtype=np.float32)
        one_hot[np.arange(len(col)), col] = 1.0
        np.save(os.path.join(out_dir, f"y_{name}.npy"), one_hot)


def run_generation(job, ctx, req, codes, frame):
    """GPU-lane job body. ctx is the server's loaded state (model, config, layout)."""
    from diffusion.diffusion_edm_sample import generate_conditioned_batch
    from diffusion.generate_synthetic_replica import _checkpoint_stat

    name = req["name"]
    out_dir = os.path.join(ctx.explorer_dir, name)
    os.makedirs(out_dir)
    guidance = float(req.get("guidance", 1.0))
    steps = int(req.get("steps", 40))
    batch = int(req.get("batch_size", DEFAULT_BATCH))
    seed = int(req.get("seed", 0))
    n = len(codes)
    shape = (n, *ctx.model_layout.mask.shape)
    manifest = {
        "status": "running", "n": n, "done": 0, "request": req,
        "guidance_scale": guidance, "num_steps": steps, "seed": seed,
        "noise": "stateless per row (seed, row)", "batch_size": batch,
        "checkpoint": os.path.abspath(ctx.checkpoint),
        "checkpoint_stat": _checkpoint_stat(ctx.checkpoint),
        "layout": ctx.model_layout.dir, "created": time.time(),
    }

    def save_manifest():
        with open(os.path.join(out_dir, "manifest.json"), "w") as fh:
            json.dump(manifest, fh, indent=2)

    save_manifest()
    t0 = time.time()
    try:
        images = np.lib.format.open_memmap(os.path.join(out_dir, "resized_expressions.npy"),
                                           mode="w+", dtype=np.float32, shape=shape)
        # Per-row stateless noise from (seed, row index): a seed reproduces the set
        # and batch size does not change which noise a row gets. Not
        # tf.random.set_seed — that clears TF's kernel cache, so every request
        # would rebuild the compiled sampler step.
        job.update(0.0, f"0/{n}")
        for i in range(0, n, batch):
            sl = slice(i, min(i + batch, n))
            m = sl.stop - sl.start
            b = batch_bucket(m, batch)
            chunk = codes[sl]
            if b > m:   # pad with copies of the last row; their outputs are dropped
                chunk = np.concatenate([chunk, np.repeat(chunk[-1:], b - m, axis=0)])
            images[sl] = generate_conditioned_batch(
                ctx.model, ctx.config, chunk, guidance_scale=guidance,
                num_steps=steps, batch_size=b, occupancy_mask=ctx.tf_mask,
                verbose=False, seed=seed, row_offset=sl.start)[:m]
            manifest["done"] = sl.stop
            elapsed = time.time() - t0
            job.update(sl.stop / n, f"{sl.stop}/{n} samples, "
                                    f"{elapsed / sl.stop:.2f}s per sample")
        images.flush()
        job.update(1.0, "decoding")
        genes = ctx.model_layout.decode_all(images)
        np.save(os.path.join(out_dir, "decoded_genes.npy"), genes)
        frame.to_csv(os.path.join(out_dir, "labels.csv"), index=False)
        write_one_hots(out_dir, codes, ctx.attribute_sizes)
        del images
    except BaseException:
        # A half-written set would sit in the listing looking like data. Cancelled
        # and failed runs leave nothing behind; the name becomes free again.
        shutil.rmtree(out_dir, ignore_errors=True)
        raise
    elapsed = time.time() - t0
    manifest.update(status="complete", done=n, seconds=round(elapsed, 1),
                    seconds_per_sample=round(elapsed / n, 3), finished=time.time())
    save_manifest()
    ctx.observe_rate(elapsed / n, batch, steps)
    job.message = f"{n} samples in {elapsed:.0f}s ({elapsed / n:.2f}s per sample)"
    return {"dataset": name, "n": n, "seconds": round(elapsed, 1)}

