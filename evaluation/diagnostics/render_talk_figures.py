"""Render the real-vs-synthetic image panels for the Slidev talk deck.

Reads the small .npz caches written by fetch_talk_samples.py and writes transparent PNGs into
slidev/public/figures/rendered/. Unoccupied pixels are masked out so the panels
sit on either slide theme; every panel crops to the occupied bounding box.

    python -m evaluation.diagnostics.render_talk_figures
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

INK = "#8A95A8"          # mid-grey: legible on both light and dark slides
ACCENT = "#E0B45A"
CMAP = plt.get_cmap("viridis").copy()
CMAP.set_bad(alpha=0.0)

GTEX_NAMES = {
    36: "Lung", 35: "Liver", 49: "Testis", 53: "Whole Blood", 11: "Cerebellum",
    17: "Putamen", 19: "Substantia nigra", 9: "Caudate", 31: "Fallopian Tube", 6: "Bladder",
}
RNA_TISSUES = ["bladder", "breast", "cervix", "colon", "esophagus_gas", "esophagus_muc",
               "esophagus_mus", "kidney", "liver", "lung", "prostate", "salivary",
               "stomach", "thyroid", "uterus"]


def load(cache, name):
    return dict(np.load(os.path.join(cache, name)))


def crop_box(mask, pad=2):
    mask = mask.any(-1) if mask.ndim == 3 else mask
    rows, cols = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    return (max(rows[0] - pad, 0), rows[-1] + pad + 1, max(cols[0] - pad, 0), cols[-1] + pad + 1)


def show(ax, img, mask, box, vmax=1.0):
    r0, r1, c0, c1 = box
    mask = mask[..., 0] if mask.ndim == 3 else mask   # channel 0 unless a channel mask is passed
    a = np.where(mask, img, np.nan)[r0:r1, c0:c1]
    ax.imshow(a, cmap=CMAP, vmin=0, vmax=vmax, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def label(ax, text, **kw):
    ax.set_title(text, color=INK, fontsize=kw.pop("size", 10), pad=kw.pop("pad", 3), **kw)


def save(fig, out, name):
    path = os.path.join(out, name)
    fig.savefig(path, dpi=200, transparent=True, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("wrote", path)


def encoding_channels(cache, mask, box, out):
    """One real GTEx lung sample, all 16 channels."""
    d = load(cache, "gtex_real.npz")
    x = d["X"][np.flatnonzero(d["y"] == 36)[0]]
    fig, axes = plt.subplots(2, 8, figsize=(16, 4.4))
    for k, ax in enumerate(axes.flat):
        ch = x[..., k]
        show(ax, ch, mask[..., k], box, vmax=max(float(ch.max()), 1e-6))
        label(ax, f"ch {k}" + (" · overflow avg" if k == 15 else " · rank 1" if k == 0 else ""))
    save(fig, out, "encoding_channels.png")


def real_vs_synth_gtex(cache, mask, box, out, classes=(36, 35, 49, 53, 11, 17, 19), n=4):
    real, syn = load(cache, "gtex_real.npz"), load(cache, "gtex_syn_w3.0.npz")
    fig, axes = plt.subplots(len(classes), 2 * n + 3, figsize=(2 * n + 3, len(classes) * 1.12),
                             gridspec_kw={"width_ratios": [1] * n + [0.25] + [1] * n + [0.25] + [1]})
    for r, c in enumerate(classes):
        R, S = real["X"][real["y"] == c][..., 0], syn["X"][syn["y"] == c][..., 0]
        for j in range(n):
            show(axes[r, j], R[j], mask, box)
            show(axes[r, n + 1 + j], S[j], mask, box)
        show(axes[r, -1], np.abs(R.mean(0) - S.mean(0)) * 4, mask, box)
        axes[r, n].axis("off"); axes[r, 2 * n + 1].axis("off")
        axes[r, 0].set_ylabel(GTEX_NAMES[c], color=INK, fontsize=10, rotation=0, ha="right", va="center")
    label(axes[0, n // 2 - 1], "real GTEx", loc="left", size=12, pad=6)
    label(axes[0, n + 1 + n // 2 - 1], "synthetic, w = 3", loc="left", size=12, pad=6)
    label(axes[0, -1], "|Δ mean| ×4", size=10, pad=6)
    save(fig, out, "real_vs_synth_gtex.png")


def guidance_strip(cache, mask, box, out, classes=(17, 9, 19, 11), cmap="RdBu_r", suffix=""):
    """Brain-region signatures (region mean minus the mean of these regions): real, w=1, w=3.

    Raw samples of neighbouring brain regions look identical by eye; the signature is
    what guidance amplifies, so that is what the panel shows.
    """
    srcs = [load(cache, f) for f in ("gtex_real.npz", "gtex_syn_w1.0.npz", "gtex_syn_w3.0.npz")]
    div = plt.get_cmap(cmap).copy(); div.set_bad(alpha=0.0)
    m = mask[..., 0]; r0, r1, c0, c1 = box
    fig, axes = plt.subplots(3, len(classes), figsize=(len(classes) * 1.6, 5.0))
    for r, (src, name) in enumerate(zip(srcs, ("real", "w = 1", "w = 3"))):
        means = {c: src["X"][src["y"] == c][..., 0].mean(0) for c in classes}
        base = np.mean(list(means.values()), axis=0)
        for j, c in enumerate(classes):
            ax = axes[r, j]
            ax.imshow(np.where(m, means[c] - base, np.nan)[r0:r1, c0:c1], cmap=div,
                      vmin=-0.12, vmax=0.12, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if r == 0:
                label(ax, GTEX_NAMES[c], size=10)
        axes[r, 0].set_ylabel(name, color=INK, fontsize=11, rotation=0, ha="right", va="center")
    save(fig, out, f"guidance_strip{suffix}.png")


def rare_tissue(cache, mask, box, out, n=5):
    real, syn = load(cache, "gtex_real.npz"), load(cache, "gtex_syn_w3.0.npz")
    fig, axes = plt.subplots(2, 2 * n + 1, figsize=(2 * n + 1, 2.5),
                             gridspec_kw={"width_ratios": [1] * n + [0.25] + [1] * n})
    for r, c in enumerate((31, 6)):
        R, S = real["X"][real["y"] == c][..., 0], syn["X"][syn["y"] == c][..., 0]
        for j in range(n):
            show(axes[r, j], R[j], mask, box) if j < len(R) else axes[r, j].axis("off")
            show(axes[r, n + 1 + j], S[j], mask, box)
        axes[r, n].axis("off")
        axes[r, 0].set_ylabel(GTEX_NAMES[c], color=INK, fontsize=10, rotation=0, ha="right", va="center")
    label(axes[0, 0], "real (all there is: 5 and 9)", loc="left", size=11, pad=6)
    label(axes[0, n + 1], "synthetic, w = 3", loc="left", size=11, pad=6)
    save(fig, out, "rare_tissue.png")


def tissue_signatures(cache, mask, box, out, classes=(36, 35, 49, 53, 11, 17, 19), cmap="RdBu_r", suffix=""):
    """Class mean minus the all-tissue mean, real vs synthetic: the tissue signal itself."""
    real, syn = load(cache, "gtex_real.npz"), load(cache, "gtex_syn_w3.0.npz")
    base_r = np.stack([real["X"][real["y"] == c][..., 0].mean(0) for c in classes]).mean(0)
    base_s = np.stack([syn["X"][syn["y"] == c][..., 0].mean(0) for c in classes]).mean(0)
    div = plt.get_cmap(cmap).copy(); div.set_bad(alpha=0.0)
    m = mask[..., 0]; r0, r1, c0, c1 = box
    fig, axes = plt.subplots(2, len(classes), figsize=(len(classes) * 1.5, 3.4))
    for j, c in enumerate(classes):
        for r, (src, base) in enumerate(((real, base_r), (syn, base_s))):
            sig = src["X"][src["y"] == c][..., 0].mean(0) - base
            ax = axes[r, j]
            ax.imshow(np.where(m, sig, np.nan)[r0:r1, c0:c1], cmap=div, vmin=-0.25, vmax=0.25,
                      interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
        label(axes[0, j], GTEX_NAMES[c], size=10)
    axes[0, 0].set_ylabel("real", color=INK, fontsize=11, rotation=0, ha="right", va="center")
    axes[1, 0].set_ylabel("synthetic", color=INK, fontsize=11, rotation=0, ha="right", va="center")
    save(fig, out, f"tissue_signatures{suffix}.png")


VM = "output/talk_figures/vm_artifacts/rnaseqdb"   # VM-built layout; the synthetic arrays use it


def rnaseqdb_panels(cache, out, n=4):
    mask = np.load(f"{VM}/pixel_occupancy_mask.npy").astype(bool)
    box = crop_box(mask)
    real, syn = load(cache, "rnaseqdb_real.npz"), load(cache, "rnaseqdb_syn_A8_w1.npz")
    classes = list(dict.fromkeys(syn["y"].tolist()))
    fig, axes = plt.subplots(len(classes), 2 * n + 1, figsize=(2 * n + 1, len(classes) * 1.12),
                             gridspec_kw={"width_ratios": [1] * n + [0.25] + [1] * n})
    for r, c in enumerate(classes):
        R = real["X"][(real["y"] == c) & (real["sex"] < 0)]
        S = syn["X"][syn["y"] == c]
        for j in range(n):
            show(axes[r, j], R[j][..., 0], mask, box)
            show(axes[r, n + 1 + j], S[j][..., 0], mask, box)
        axes[r, n].axis("off")
        axes[r, 0].set_ylabel(RNA_TISSUES[c].replace("_mus", " (musc.)"), color=INK, fontsize=10,
                              rotation=0, ha="right", va="center")
    label(axes[0, 0], "real RNAseqDB", loc="left", size=12, pad=6)
    label(axes[0, n + 1], "synthetic replica, w = 1", loc="left", size=12, pad=6)
    save(fig, out, "rnaseqdb_real_vs_synth.png")
    return mask, box


def chry_pixel(cache, out, mask, box, n=4):
    """kirc female vs male: real, synthetic w=1, synthetic w=2, with the chrY pixel circled."""
    gpc = np.load(f"{VM}/gene_pixel_channel.npy")
    sym = np.load(f"{VM}/gene_symbols.npy", allow_pickle=True)
    chry = gpc[np.isin(sym, ["RPS4Y1", "DDX3Y", "KDM5D", "EIF1AY"])]
    px, py = int(chry[0, 0]), int(chry[0, 1])
    assert (chry[:, :2] == [px, py]).all(), "chrY genes no longer share one pixel"
    real = load(cache, "rnaseqdb_real.npz")
    w1, w2 = load(cache, "kirc_grid_w1.npz"), load(cache, "kirc_grid_w2.npz")
    r0, r1, c0, c1 = box
    fig, axes = plt.subplots(2, 3 * n + 2, figsize=(3 * n + 1, 2.8),
                             gridspec_kw={"width_ratios": ([1] * n + [0.2]) * 2 + [1] * n})
    for r, s in enumerate(("female", "male")):
        srcs = (real["X"][real["sex"] == r][:n], w1["X"][w1["sex"] == r][:n], w2["X"][w2["sex"] == r][:n])
        for b, imgs in enumerate(srcs):
            for j, img in enumerate(imgs):
                ax = axes[r, b * (n + 1) + j]
                show(ax, img[..., 0], mask, box)
                v = float(img[px, py, :4].mean())
                ax.add_patch(Circle((py - c0, px - r0), 5, fill=False, lw=1.4, ec=ACCENT))
                ax.text(0.5, -0.08, f"{v:.2f}", transform=ax.transAxes, ha="center", va="top",
                        color=INK, fontsize=8)
        axes[r, n].axis("off"); axes[r, 2 * n + 1].axis("off")
        axes[r, 0].set_ylabel(s, color=INK, fontsize=10, rotation=0, ha="right", va="center")
    for b, t in enumerate(("real kirc", "synthetic w = 1", "synthetic w = 2")):
        label(axes[0, b * (n + 1)], t, loc="left", size=11, pad=6)
    save(fig, out, "chrY_pixel.png")


def sweep_heatmap_data(out_json="slidev/data/sweep_per_tissue.json"):
    """Per-tissue fidelity at every w (GTEx guidance sweep CSVs) for the Heatmap component."""
    import json
    d = {}
    for w in ("1.0", "1.5", "2.0", "3.0", "4.0", "5.0"):
        with open(f"output/talk_figures/sweep/diffusion_map_w{w}.csv") as f:
            d[w] = {int(r["class"]): float(r["fidelity"]) for r in csv.DictReader(f)}
    with open(out_json, "w") as f:
        json.dump(d, f)
    print("wrote", out_json)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache-dir", default="output/talk_figures/cache")
    p.add_argument("--out-dir", default="slidev/public/figures/rendered")
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    mask = np.load("output/preprocessing/pixel_occupancy_mask.npy").astype(bool)
    box = crop_box(mask)
    encoding_channels(a.cache_dir, mask, box, a.out_dir)
    real_vs_synth_gtex(a.cache_dir, mask, box, a.out_dir)
    guidance_strip(a.cache_dir, mask, box, a.out_dir)
    rare_tissue(a.cache_dir, mask, box, a.out_dir)
    tissue_signatures(a.cache_dir, mask, box, a.out_dir)
    # Dark-slide variants: "berlin" is diverging with a dark centre, so near-zero pixels
    # sink into the background instead of glowing white.
    tissue_signatures(a.cache_dir, mask, box, a.out_dir, cmap="berlin", suffix="_dark")
    guidance_strip(a.cache_dir, mask, box, a.out_dir, cmap="berlin", suffix="_dark")
    rmask, rbox = rnaseqdb_panels(a.cache_dir, a.out_dir)
    chry_pixel(a.cache_dir, a.out_dir, rmask, rbox)
    sweep_heatmap_data()


if __name__ == "__main__":
    main()
