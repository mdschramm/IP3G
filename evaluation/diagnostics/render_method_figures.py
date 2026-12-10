"""Render the two method figures for the condensed talk (slidev/condensed.md).

Unlike render_talk_figures.py, which only reads cached arrays, this samples from the
fine-tuned GTEx checkpoint, so it needs the weights locally:

    gsutil cp gs://mark-ip3g-data/output/diffusion/finetune_excluded/checkpoints/{diffusion_model_ema.weights.h5,norm_constants.json} \
        output/diffusion/finetune_excluded/checkpoints/
    python -m evaluation.diagnostics.render_method_figures

guidance_interp      Putamen and Substantia nigra from the SAME starting noise at
                     w = 0, 1, 2, 3, 5, scored by the frozen tissue CNN. Shows what the
                     guidance scale does to one sample and to the class signature.
edm_decomposition    One real sample noised to a few sigma, split into the two terms of
                     D = c_skip*x + c_out*F: the denoiser is a sigma-dependent weighted
                     average of its noisy input and the network's prediction.

encoding_structure   No model: occupied channels per pixel, positions per channel, and median
                     ANOVA F per channel, from the preprocessing artifacts. Fast:
                     python -m evaluation.diagnostics.render_method_figures --only encoding
training_loss        Crop of the masked EDM2 training-loss panel from the extracted GTEx figure.

Also prints the analytic c_skip / c_out curves as JSON for talk.json's C4 key.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from diffusion.diffusion_config import get_config
from diffusion.diffusion_edm_sample import load_model, sample_edm_batch
from diffusion.diffusion_utils import edm_preconditioning, edm_sigma_schedule
from evaluation.diagnostics.render_talk_figures import ACCENT, GTEX_NAMES, INK, crop_box, label, load, save, show

CHECKPOINT = "output/diffusion/finetune_excluded/checkpoints/diffusion_model_ema.weights.h5"
# The Sept 13 retrain that scored every GTEx fidelity number in the deck. The copy in
# output/classifier/remote/ may be older; check before pointing --classifier at it.
CLASSIFIER = "output/talk_figures/vm_artifacts/classifier_weights_only_20260913.keras"
BRAIN = (17, 9, 19, 11)          # Putamen, Caudate, Substantia nigra, Cerebellum
WS = (0.0, 1.0, 2.0, 3.0, 5.0)


def signature_axes(ax, img, m, box, cmap, lim=0.12):
    r0, r1, c0, c1 = box
    ax.imshow(np.where(m, img, np.nan)[r0:r1, c0:c1], cmap=cmap, vmin=-lim, vmax=lim,
              interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def sample_across_w(model, config, mask_tf, classes, n, seed):
    """{w: [len(classes)*n, H, W, C]}, every w drawn from the same initial noise."""
    sigmas = edm_sigma_schedule(sigma_max=config["sigma_max"], sigma_min=config["sigma_min"],
                                num_steps=40, rho=config.get("sigma_rho", 7))
    labels = np.repeat(np.asarray(classes, dtype=np.int32), n)
    out = {}
    for w in WS:
        # The sampler draws its starting noise with tf.random.normal, which np.random.seed
        # does not touch. Re-seeding TF before each call gives every w the same noise.
        tf.random.set_seed(seed)
        out[w] = sample_edm_batch(model, labels, config["num_classes"], sigmas,
                                  sigma_data=config["sigma_data"], guidance_scale=w,
                                  image_size=config["image_size"], occupancy_mask=mask_tf)
        print(f"  sampled w = {w}", flush=True)
    return out, labels


def classify(path, batches):
    from classifer.Classifier import f1_m, precision_m, recall_m
    tf.keras.mixed_precision.set_global_policy("float32")
    clf = tf.keras.models.load_model(path, custom_objects={"precision_m": precision_m,
                                                           "recall_m": recall_m, "f1_m": f1_m})
    assert clf.output_shape[-1] == 54, f"expected the 54-class GTEx classifier, got {clf.output_shape}"
    return {w: clf.predict(x, verbose=0).argmax(1) for w, x in batches.items()}


def guidance_interp(samples, labels, preds, cache, mask, box, out, classes, n,
                    cmap="RdBu_r", suffix=""):
    real = load(cache, "gtex_real.npz")
    m = mask[..., 0]
    div = plt.get_cmap(cmap).copy(); div.set_bad(alpha=0.0)
    # Baseline = mean of the four cached brain regions, as in render_talk_figures.guidance_strip,
    # so a signature shows what separates a region from its neighbours.
    base = np.mean([real["X"][real["y"] == c][..., 0].mean(0) for c in BRAIN], axis=0)

    cols = ["real"] + [f"w = {w:g}" for w in WS]
    fig, axes = plt.subplots(1 + len(classes), len(cols), figsize=(len(cols) * 1.55, 1.75 * (1 + len(classes))))
    first = classes[0]
    # Row 0: ONE sample of the first class, same noise, changing only w.
    show(axes[0, 0], real["X"][real["y"] == first][0, ..., 0], mask, box)
    for j, w in enumerate(WS, start=1):
        show(axes[0, j], samples[w][labels == first][0, ..., 0], mask, box)
    for j, name in enumerate(cols):
        label(axes[0, j], name, size=11)
    axes[0, 0].set_ylabel(f"one {GTEX_NAMES[first]}\nsample", color=INK, fontsize=10,
                          rotation=0, ha="right", va="center")

    for r, c in enumerate(classes, start=1):
        signature_axes(axes[r, 0], real["X"][real["y"] == c][..., 0].mean(0) - base, m, box, div)
        for j, w in enumerate(WS, start=1):
            sel = labels == c
            signature_axes(axes[r, j], samples[w][sel][..., 0].mean(0) - base, m, box, div)
            hit = int((preds[w][sel] == c).sum())
            axes[r, j].set_xlabel(f"CNN {hit}/{n}", color=INK, fontsize=10, labelpad=2)
        axes[r, 0].set_ylabel(f"{GTEX_NAMES[c]}\nsignature", color=INK, fontsize=10,
                              rotation=0, ha="right", va="center")
    save(fig, out, f"guidance_interp{suffix}.png")


def edm_decomposition(model, config, cache, mask, box, out, cls=36, sigmas=(0.05, 0.17, 0.6, 2.5), seed=0):
    """Rows: sigma. Columns: noisy x, c_skip*x, c_out*F, D, clean y."""
    real = load(cache, "gtex_real.npz")
    y = real["X"][real["y"] == cls][0]
    mk = mask.astype(np.float32)
    eps = np.random.default_rng(seed).standard_normal(y.shape).astype(np.float32) * mk
    sd = config["sigma_data"]

    cols = ["noisy input x", "c_skip · x", "c_out · F(x)", "denoised D", "clean y"]
    fig, axes = plt.subplots(len(sigmas), len(cols), figsize=(len(cols) * 1.7, len(sigmas) * 1.75))
    for r, s in enumerate(sigmas):
        c_skip, c_out, c_in, c_noise = edm_preconditioning(s, sd)
        x = (y + s * eps) * mk
        F, _ = model([tf.constant((c_in * x)[None], tf.float32),
                      tf.constant([c_noise], tf.float32),
                      tf.constant([cls], tf.int32),
                      tf.constant(mk[None])], training=False)
        F = np.asarray(tf.cast(F, tf.float32))[0] * mk
        terms = [x, c_skip * x, c_out * F, c_skip * x + c_out * F, y]
        for j, t in enumerate(terms):
            show(axes[r, j], t[..., 0], mask, box)
        axes[r, 0].set_ylabel(f"σ = {s:g}", color=INK, fontsize=11, rotation=0, ha="right", va="center")
        axes[r, 1].set_xlabel(f"{c_skip:.2f}", color=INK, fontsize=9, labelpad=2)
        axes[r, 2].set_xlabel(f"{c_out:.3f}", color=INK, fontsize=9, labelpad=2)
    for j, name in enumerate(cols):
        label(axes[0, j], name, size=10)
    save(fig, out, "edm_decomposition.png")


def encoding_structure(out):
    """How the 16-channel encoding fills its slots: occupancy map, positions and ANOVA F per channel."""
    mask = np.load("output/preprocessing/pixel_occupancy_mask.npy").astype(bool)
    gpc = np.load("output/preprocessing/gene_pixel_channel.npy")
    f = np.load("output/preprocessing/gene_f_stats.npy")
    n_ch = mask.shape[-1]
    ch = gpc[:, 2]
    per_ch = mask.reshape(-1, n_ch).sum(0)
    med_f = np.array([np.median(f[ch == k]) for k in range(n_ch)])
    print(f"  occupied {int(mask.sum()):,} of {mask.size:,} ({100 * mask.mean():.1f}%); per channel {per_ch.tolist()}")

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), gridspec_kw={"width_ratios": [1, 1.25, 1.25]})
    count = mask.sum(-1).astype(float)
    r0, r1, c0, c1 = crop_box(mask)
    cm = plt.get_cmap("viridis").copy(); cm.set_bad(alpha=0.0)
    im = axes[0].imshow(np.where(count > 0, count, np.nan)[r0:r1, c0:c1], cmap=cm, vmin=1, vmax=n_ch,
                        interpolation="nearest")
    axes[0].set_xticks([]); axes[0].set_yticks([])
    for sp in axes[0].spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.02, ticks=[1, 4, 8, 12, 16])
    cb.ax.tick_params(colors=INK, labelsize=9); cb.outline.set_visible(False)
    label(axes[0], "occupied channels per pixel", size=11)

    colors = ["#2B4C9B"] * (n_ch - 1) + [ACCENT]
    axes[1].bar(range(n_ch), per_ch, color=colors)
    axes[1].annotate(f"{per_ch[0]:,} pixels", (0, per_ch[0]), xytext=(1.2, per_ch[0] * 0.95), color=INK, fontsize=9)
    n_over = int((ch == n_ch - 1).sum())
    axes[1].annotate(f"ch {n_ch - 1}: {per_ch[-1]} px,\n{n_over} overflow genes", (n_ch - 1, per_ch[-1]),
                     xytext=(n_ch - 6.5, per_ch[0] * 0.35), color=INK, fontsize=9,
                     arrowprops={"arrowstyle": "->", "color": INK, "lw": 0.8})
    label(axes[1], "occupied positions per channel", size=11)

    axes[2].plot(range(n_ch - 1), med_f[:-1], "o-", color="#2B4C9B", ms=4)
    axes[2].plot([n_ch - 1], [med_f[-1]], "o", color=ACCENT, ms=6)
    axes[2].annotate(f"{med_f[0]:.0f}", (0, med_f[0]), xytext=(0.6, med_f[0]), color=INK, fontsize=9)
    axes[2].annotate(f"overflow {med_f[-1]:.0f}", (n_ch - 1, med_f[-1]), xytext=(n_ch - 6.5, med_f[-1] + 5),
                     color=INK, fontsize=9)
    label(axes[2], "median tissue ANOVA F per channel", size=11)

    for ax in axes[1:]:
        ax.set_xticks(range(0, n_ch, 3))
        ax.set_xlabel("channel (0 = highest F at its pixel)", color=INK, fontsize=9)
        ax.tick_params(colors=INK, labelsize=9)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(INK)
        ax.set_facecolor("none")
    fig.tight_layout()
    save(fig, out, "encoding_structure.png")


def training_loss(out, src="slidev/public/figures/extracted/gtex_axis1_1.png"):
    """Left panel (training loss) of the extracted GTEx loss + LR figure."""
    img = plt.imread(src)
    w = img.shape[1]
    plt.imsave(os.path.join(out, "training_loss.png"), img[:, : int(w * 0.485)])
    print("wrote", os.path.join(out, "training_loss.png"))


def weight_curves(sigma_data, sigmas=(0.002, 0.01, 0.05, 0.171, 0.5, 1, 5, 20, 80)):
    """c_skip and c_out against sigma, in LineChart's series format (x = log10 sigma)."""
    s = np.asarray(sigmas, dtype=np.float64)
    c_skip, c_out, _, _ = edm_preconditioning(s, sigma_data)
    return {
        "x": [round(float(v), 3) for v in np.log10(s)],
        "weights": {
            "title": f"Preconditioning weights, σ_data = {sigma_data:.3f}",
            "unit": "", "min": 0, "max": 1, "decimals": 2,
            "xLabels": [f"{v:g}" for v in s],
            "series": [
                {"name": "c_skip (input)", "tone": "accent", "y": [round(float(v), 3) for v in c_skip]},
                {"name": "c_out (network)", "tone": "warn", "y": [round(float(v) / sigma_data, 3) for v in c_out]},
            ],
            "_note": "c_out is shown divided by sigma_data so both curves share a 0-1 axis; c_out -> sigma_data as sigma -> inf.",
        },
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=CHECKPOINT)
    p.add_argument("--classifier", default=CLASSIFIER)
    p.add_argument("--cache-dir", default="output/talk_figures/cache")
    p.add_argument("--out-dir", default="slidev/public/figures/rendered")
    p.add_argument("--n", type=int, default=16, help="samples per class per w")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--cpu", action="store_true", help="hide GPUs (Metal FP16 fallback)")
    p.add_argument("--only", choices=("all", "encoding", "edm", "guidance"), default="all",
                   help="encoding needs no model and runs in seconds; guidance samples for ~25 min")
    a = p.parse_args()
    if a.cpu:
        tf.config.set_visible_devices([], "GPU")
    os.makedirs(a.out_dir, exist_ok=True)

    if a.only in ("all", "encoding"):
        encoding_structure(a.out_dir)
        training_loss(a.out_dir)
    if a.only == "encoding":
        return

    config = get_config("finetune_excluded")
    print(json.dumps(weight_curves(config["sigma_data"]), indent=1))

    mask = np.load("output/preprocessing/pixel_occupancy_mask.npy").astype(bool)
    box = crop_box(mask)
    model = load_model(config, a.checkpoint)

    if a.only in ("all", "edm"):
        edm_decomposition(model, config, a.cache_dir, mask, box, a.out_dir)
    if a.only == "edm":
        return

    classes = (17, 19)
    samples, labels = sample_across_w(model, config, tf.constant(mask.astype(np.float32)),
                                      classes, a.n, a.seed)
    preds = classify(a.classifier, samples)
    for w in WS:
        print(f"  w = {w:g}: " + ", ".join(
            f"{GTEX_NAMES[c]} {int((preds[w][labels == c] == c).sum())}/{a.n}" for c in classes))
    guidance_interp(samples, labels, preds, a.cache_dir, mask, box, a.out_dir, classes, a.n)
    guidance_interp(samples, labels, preds, a.cache_dir, mask, box, a.out_dir, classes, a.n,
                    cmap="berlin", suffix="_dark")


if __name__ == "__main__":
    main()
