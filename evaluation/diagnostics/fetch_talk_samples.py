"""Fetch a handful of rows from large .npy arrays in GCS without downloading them.

The talk figures need ~10 samples per tissue from arrays that are 5-9 GB each.
A .npy file is a short header followed by C-ordered rows of fixed size, so row i
lives at byte ``header_len + i * row_bytes`` and ``gsutil cat -r`` can read it
directly. Labels (small) are downloaded whole and used to pick the rows.

Writes one small .npz per source into --cache-dir; render_talk_figures.py reads them.

    python -m evaluation.diagnostics.fetch_talk_samples --cache-dir output/talk_figures/cache
"""
import argparse
import ast
import io
import os
import subprocess

import numpy as np

BUCKET = "gs://mark-ip3g-data/output"
GTEX_SYN = f"{BUCKET}/diffusion/diagnostic/samples"
RNA_SYN = f"{BUCKET}/diffusion/diagnostic/rnaseqdb"

# GTEx class indices (alphabetical body_site_detail, same order as the GTEx comparison page)
GTEX_TISSUES = {
    "Lung": 36, "Liver": 35, "Testis": 49, "Whole Blood": 53,
    "Brain - Cerebellum": 11, "Brain - Putamen": 17, "Brain - Substantia nigra": 19,
    "Brain - Caudate": 9, "Fallopian Tube": 31, "Bladder": 6,
}


def gs_bytes(uri, start=None, end=None):
    cmd = ["gsutil", "-q", "cat"]
    if start is not None:
        cmd += ["-r", f"{start}-{end}"]
    return subprocess.run(cmd + [uri], check=True, capture_output=True).stdout


def npy_header(uri):
    head = gs_bytes(uri, 0, 1023)
    assert head[:6] == b"\x93NUMPY", uri
    major = head[6]
    if major == 1:
        hlen = int.from_bytes(head[8:10], "little"); off = 10
    else:
        hlen = int.from_bytes(head[8:12], "little"); off = 12
    meta = ast.literal_eval(head[off:off + hlen].decode("latin1"))
    assert not meta["fortran_order"], uri
    dtype = np.dtype(meta["descr"])
    shape = meta["shape"]
    row_bytes = int(np.prod(shape[1:])) * dtype.itemsize
    return off + hlen, dtype, shape, row_bytes


def gs_rows(uri, idx):
    """Read rows ``idx`` of a remote .npy, merging adjacent rows into one range."""
    data_off, dtype, shape, row_bytes = npy_header(uri)
    idx = sorted(int(i) for i in idx)
    out = {}
    runs, run = [], [idx[0]]
    for i in idx[1:]:
        if i == run[-1] + 1:
            run.append(i)
        else:
            runs.append(run); run = [i]
    runs.append(run)
    for r in runs:
        start = data_off + r[0] * row_bytes
        buf = gs_bytes(uri, start, start + len(r) * row_bytes - 1)
        arr = np.frombuffer(buf, dtype=dtype).reshape((len(r),) + tuple(shape[1:]))
        for k, i in enumerate(r):
            out[i] = arr[k]
    return np.stack([out[i] for i in sorted(out)]), np.array(sorted(out))


def gs_npy(uri):
    return np.load(io.BytesIO(gs_bytes(uri)), allow_pickle=False)


def pick(labels, classes, n, rng):
    sel = []
    for c in classes:
        pool = np.flatnonzero(labels == c)
        sel += list(rng.choice(pool, size=min(n, len(pool)), replace=False))
    return np.array(sel)


def fetch_gtex(cache, n, rng):
    classes = list(GTEX_TISSUES.values())
    real_y = np.argmax(np.load("output/preprocessing/y_primary_disease_or_tissue.npy"), axis=1)
    idx = pick(real_y, classes, n, rng)
    X, idx = gs_rows(f"{BUCKET}/preprocessing/resized_expressions.npy", idx)
    np.savez(os.path.join(cache, "gtex_real.npz"), X=X, y=real_y[idx], idx=idx)
    print("gtex real", X.shape)
    for w in ("1.0", "3.0"):
        y = np.argmax(gs_npy(f"{GTEX_SYN}/diffusion_synthetic_labels_w{w}.npy"), axis=1)
        idx = pick(y, classes, n, rng)
        X, idx = gs_rows(f"{GTEX_SYN}/diffusion_synthetic_expressions_w{w}.npy", idx)
        np.savez(os.path.join(cache, f"gtex_syn_w{w}.npz"), X=X, y=y[idx], idx=idx)
        print("gtex syn", w, X.shape)


def fetch_rnaseqdb(cache, n, rng):
    """Replica rows for a few tissues + kirc covariate-grid rows by sex (chrY panel)."""
    base = f"{RNA_SYN}/synthetic_A8_w1"
    y_t = gs_npy(f"{base}/y_tissue.npy")
    y_t = np.argmax(y_t, axis=1) if y_t.ndim == 2 else y_t
    classes = list(range(0, int(y_t.max()) + 1, 3))[:5]
    idx_rep = pick(y_t, classes, n, rng)
    X, idx_rep = gs_rows(f"{base}/resized_expressions.npy", idx_rep)
    np.savez(os.path.join(cache, "rnaseqdb_syn_A8_w1.npz"), X=X, y=y_t[idx_rep], idx=idx_rep)
    print("rnaseqdb replica", X.shape)
    for w in ("w1", "w2"):
        g = f"{RNA_SYN}/covariate_grid_{w}"
        y_s = gs_npy(f"{g}/y_sex.npy")
        y_s = np.argmax(y_s, axis=1) if y_s.ndim == 2 else y_s
        idx = pick(y_s, np.unique(y_s), 2 * n, rng)
        X, idx = gs_rows(f"{g}/resized_expressions.npy", idx)
        np.savez(os.path.join(cache, f"kirc_grid_{w}.npz"), X=X, sex=y_s[idx], idx=idx)
        print("kirc grid", w, X.shape)
    fetch_rnaseqdb_real(cache, n, rng, tissues=[int(c) for c in np.unique(y_t[idx_rep])])


def fetch_rnaseqdb_real(cache, n, rng, tissues):
    """Real RNAseqDB rows from the VM-built array in GCS.

    The local RNAseqDB artifacts were built by a separate t-SNE run whose gene
    layout differs from the VM's (chrY sits at (38,70) locally, (36,69) on the
    VM). Every synthetic array was generated in the VM layout, so real panels must
    come from the VM array too, never the local one.
    """
    import csv
    labels = os.path.join(cache, "rnaseqdb_labels.csv")
    with open(labels, "wb") as f:
        f.write(gs_bytes(f"{BUCKET}/preprocessing/rnaseqdb/labels.csv"))
    rows = list(csv.DictReader(open(labels)))
    vocab = ["bladder", "breast", "cervix", "colon", "esophagus_gas", "esophagus_muc",
             "esophagus_mus", "kidney", "liver", "lung", "prostate", "salivary",
             "stomach", "thyroid", "uterus"]
    tissue = np.array([vocab.index(r["tissue"]) for r in rows])
    idx = list(pick(tissue, tissues, n, rng))
    kirc = {s: [i for i, r in enumerate(rows) if r["tissue"] == "kidney"
                and r["subtype"] == "kirc" and r["sex"] == s] for s in ("female", "male")}
    sex = np.full(len(rows), -1)
    for k, s in enumerate(("female", "male")):
        chosen = rng.choice(kirc[s], size=2 * n, replace=False)
        sex[chosen] = k
        idx += list(chosen)
    X, idx = gs_rows(f"{BUCKET}/preprocessing/rnaseqdb/resized_expressions.npy", np.unique(idx))
    np.savez(os.path.join(cache, "rnaseqdb_real.npz"), X=X, y=tissue[idx], sex=sex[idx], idx=idx)
    print("rnaseqdb real", X.shape)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache-dir", default="output/talk_figures/cache")
    p.add_argument("--n", type=int, default=8, help="samples per class")
    p.add_argument("--only", choices=("gtex", "rnaseqdb", "rnaseqdb-real"), default=None)
    a = p.parse_args()
    os.makedirs(a.cache_dir, exist_ok=True)
    rng = np.random.default_rng(0)
    if a.only in (None, "gtex"):
        fetch_gtex(a.cache_dir, a.n, rng)
    if a.only in (None, "rnaseqdb"):
        fetch_rnaseqdb(a.cache_dir, a.n, rng)
    if a.only == "rnaseqdb-real":
        y = np.load(os.path.join(a.cache_dir, "rnaseqdb_syn_A8_w1.npz"))["y"]
        fetch_rnaseqdb_real(a.cache_dir, a.n, rng, tissues=[int(c) for c in np.unique(y)])


if __name__ == "__main__":
    main()
