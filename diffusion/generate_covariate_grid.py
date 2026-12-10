#!/usr/bin/env python
"""
Generate samples for an ARBITRARY covariate combination (M7).

WHY THIS IS A NEW SCRIPT AND NOT A FLAG ON SOMETHING EXISTING
    Neither existing entry point can express "a male kidney tumour in the 70-79
    bracket, stage III":

    · diffusion_edm_sample.generate_dataset_edm enumerates classes and builds
      rank-1 labels (np.full(n, c)). Against a factorized checkpoint, whose
      class_labels input is (A,), that is a shape error.
    · generate_synthetic_replica deliberately copies the real train split's
      label rows and SLICES the real one-hot arrays for its sidecars. Its whole
      contract is "same size and same label composition as the real data", which
      is right for TSTR and useless here: an arbitrary combination has no real
      rows to slice.

    generate_conditioned_batch is the right level to build on — it already takes
    an explicit [N, A] array and derives null tokens from the config.

WHAT UNSPECIFIED ATTRIBUTES DO
    Any attribute neither --fix'd nor --sweep't is set to its NULL TOKEN, i.e.
    "do not condition on this at all". That is distinct from conditioning on the
    real `unknown` or `not_applicable` levels, which are assertions about the
    sample. Asking for a kidney tumour without saying anything about stage is
    not the same as asking for one whose stage was never recorded.

ISOLATED GUIDANCE
    --isolate <attr> changes what the negative side of CFG means. By default the
    negative is the all-null row, so guidance pushes along the whole conditioning
    vector. With --isolate, the negative nulls ONLY that attribute and holds
    everything else at its conditioned value, so F_cond - F_uncond isolates that
    one attribute's direction — pushing toward "stage IV" without also dragging
    the sample toward whichever tissue dominates the stage IV population.

USAGE
    RUN_DATASET=rnaseqdb python -m diffusion.generate_covariate_grid \
        --checkpoint <ema>.weights.h5 --mode diagnostic \
        --fix tissue=kidney,condition=tumor,subtype=kirc \
        --sweep sex,age --n 50 --guidance-scale 2.0
"""

from __future__ import annotations

import argparse
import itertools
import json
import os

import numpy as np
import pandas as pd

from diffusion.diffusion_config import get_config
from diffusion.diffusion_edm_sample import generate_conditioned_batch, load_model
from preprocessing.artifact_paths import PreprocessingConfig
from preprocessing.covariate_join import NOT_APPLICABLE, UNKNOWN
from preprocessing.label_frame import load_vocab

SENTINELS = (UNKNOWN, NOT_APPLICABLE)


def parse_assignments(text):
    """'tissue=kidney,condition=tumor' -> {'tissue': 'kidney', ...}"""
    out = {}
    for piece in (p for p in (text or "").split(",") if p.strip()):
        if "=" not in piece:
            raise SystemExit(f"--fix expects name=value pairs, got {piece!r}")
        name, _, value = piece.partition("=")
        out[name.strip()] = value.strip()
    return out


def build_grid(attribute_sizes, vocab, fixed, swept, include_sentinels):
    """Every requested combination, as integer codes plus readable levels.

    Returns (codes [C, A] int32, levels list[dict]) where C is the number of
    combinations: the cross product of the swept attributes' vocabularies.
    """
    names = [name for name, _ in attribute_sizes]
    for name in list(fixed) + list(swept):
        if name not in names:
            raise SystemExit(f"{name!r} is not a conditioned attribute: {names}")
    overlap = set(fixed) & set(swept)
    if overlap:
        raise SystemExit(f"cannot both fix and sweep: {sorted(overlap)}")

    axes = []
    for name in swept:
        levels = [v for v in vocab[name]
                  if include_sentinels or v not in SENTINELS]
        if not levels:
            raise SystemExit(f"{name!r} has no non-sentinel levels to sweep")
        axes.append([(name, v) for v in levels])

    codes, levels_out = [], []
    for combo in (itertools.product(*axes) if axes else [()]):
        assignment = dict(fixed)
        assignment.update(dict(combo))
        row, readable = [], {}
        for name, vocab_size in attribute_sizes:
            if name in assignment:
                value = assignment[name]
                if value not in vocab[name]:
                    raise SystemExit(
                        f"{name}={value!r} not in its vocabulary: {vocab[name]}")
                row.append(vocab[name].index(value))
                readable[name] = value
            else:
                row.append(vocab_size)          # null token: "say nothing"
                readable[name] = "<null>"
        codes.append(row)
        levels_out.append(readable)
    return np.array(codes, dtype=np.int32), levels_out


def support_counts(frame, levels_out, specified):
    """How many REAL samples match each combination on the specified attributes.

    A combination with zero real support is not refused — extrapolation is a
    legitimate thing to ask a generative model for — but it is reported, because
    a figure that does not distinguish interpolation from extrapolation is
    claiming more than it measured.
    """
    counts = []
    for readable in levels_out:
        mask = np.ones(len(frame), dtype=bool)
        for name in specified:
            mask &= (frame[name].to_numpy() == readable[name])
        counts.append(int(mask.sum()))
    return counts


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--mode", choices=("local", "diagnostic"), default="diagnostic")
    p.add_argument("--fix", default="", help="name=value pairs, comma separated")
    p.add_argument("--sweep", default="", help="attributes to cross, comma separated")
    p.add_argument("--n", type=int, default=50, help="samples per combination")
    p.add_argument("--guidance-scale", type=float, default=2.0)
    p.add_argument("--num-steps", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--isolate", default=None,
                   help="null ONLY this attribute on the negative side of CFG, so "
                        "guidance isolates its direction instead of the whole vector")
    p.add_argument("--include-sentinels", action="store_true",
                   help="also sweep the unknown / not_applicable levels")
    p.add_argument("--output-dir", default=None)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    config = get_config(args.mode)
    attribute_sizes = config.get("attributes")
    if not attribute_sizes:
        raise SystemExit(
            "This corpus uses flat single-softmax conditioning; a covariate grid "
            "needs the factorized path (RUN_DATASET=rnaseqdb)."
        )
    pcfg = PreprocessingConfig()
    vocab = load_vocab(pcfg.attribute_vocab_path)
    frame = pd.read_csv(pcfg.labels_path)

    fixed = parse_assignments(args.fix)
    swept = [s.strip() for s in args.sweep.split(",") if s.strip()]
    codes, levels_out = build_grid(attribute_sizes, vocab, fixed, swept,
                                   args.include_sentinels)
    specified = list(fixed) + swept
    counts = support_counts(frame, levels_out, specified)

    out_dir = args.output_dir or os.path.join(
        os.path.dirname(os.path.abspath(args.checkpoint)), os.pardir,
        f"covariate_grid_w{args.guidance_scale:g}")
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 92)
    print(f"COVARIATE GRID — {len(levels_out)} combinations x {args.n} samples "
          f"= {len(levels_out) * args.n} images")
    print("=" * 92)
    print(f"  fixed     : {fixed or '(none)'}")
    print(f"  swept     : {swept or '(none)'}")
    print(f"  nulled    : {[n for n, _ in attribute_sizes if n not in specified]}")
    print(f"  guidance  : w={args.guidance_scale}  steps={args.num_steps}"
          f"{'  isolate=' + args.isolate if args.isolate else ''}")
    print(f"  output    : {out_dir}\n")
    print(f"  {'combination':58s} {'real n':>7}  support")
    for readable, n_real in zip(levels_out, counts):
        shown = ", ".join(f"{k}={readable[k]}" for k in specified)
        print(f"  {shown:58s} {n_real:7d}  "
              f"{'in-support' if n_real > 0 else 'EXTRAPOLATED'}")
    extrapolated = sum(1 for c in counts if c == 0)
    if extrapolated:
        print(f"\n  NOTE {extrapolated} of {len(counts)} combinations have no real "
              f"counterpart. They are generated, and flagged in labels.csv.")

    uncond = None
    if args.isolate:
        names = [n for n, _ in attribute_sizes]
        if args.isolate not in names:
            raise SystemExit(f"--isolate {args.isolate!r} not in {names}")
        j = names.index(args.isolate)
        uncond = np.repeat(codes, args.n, axis=0).copy()
        uncond[:, j] = attribute_sizes[j][1]        # null that column only

    per_row = np.repeat(codes, args.n, axis=0)
    np.random.seed(args.seed)
    model = load_model(config, args.checkpoint)
    print(f"\nGenerating {len(per_row)} images...")
    images = generate_conditioned_batch(
        model, config, per_row,
        guidance_scale=args.guidance_scale, num_steps=args.num_steps,
        batch_size=args.batch_size, uncond_labels=uncond,
    )

    np.save(os.path.join(out_dir, "resized_expressions.npy"), images)

    # labels.csv. `<null>` marks an attribute that was not conditioned on at all,
    # which is why this is written from the request rather than sliced from real
    # rows the way generate_synthetic_replica does.
    rows = []
    for i, (readable, n_real) in enumerate(zip(levels_out, counts)):
        for k in range(args.n):
            rows.append({"sample_id": f"synth_{i:03d}_{k:04d}", **readable,
                         "real_support": n_real,
                         "extrapolated": bool(n_real == 0)})
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "labels.csv"), index=False)

    # One-hots only for attributes actually conditioned on. A nulled attribute
    # has no valid one-hot — its code is vocab_size, one past the array's width —
    # and emitting an all-zero row would read downstream as a real label.
    for name, vocab_size in attribute_sizes:
        if name not in specified:
            continue
        j = [n for n, _ in attribute_sizes].index(name)
        one_hot = np.zeros((len(per_row), vocab_size), dtype=np.float32)
        one_hot[np.arange(len(per_row)), per_row[:, j]] = 1.0
        np.save(os.path.join(out_dir, f"y_{name}.npy"), one_hot)

    manifest = {
        "checkpoint": os.path.abspath(args.checkpoint),
        "guidance_scale": args.guidance_scale, "num_steps": args.num_steps,
        "isolate": args.isolate, "samples_per_combination": args.n,
        "fixed": fixed, "swept": swept,
        "nulled": [n for n, _ in attribute_sizes if n not in specified],
        "combinations": [{"levels": r, "real_support": c}
                         for r, c in zip(levels_out, counts)],
    }
    with open(os.path.join(out_dir, "grid_manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)

    print(f"\n  wrote {images.shape} to {out_dir}")
    print(f"  labels.csv, grid_manifest.json, and {len(specified)} y_<attr>.npy")
    print("\n  NOTE a covariate grid is not a training replica: its label "
          "composition is by construction\n       not the corpus's, so it is for "
          "counterfactual/UMAP analysis, not for --synthetic-dir TSTR.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
