"""Datasets the explorer serves: the real corpus, synthetic replicas, generated sets.

Every dataset is a labels frame plus two views of the same rows — encoded
(128x128x16 images, memory-mapped) and decoded (18,154-gene vectors, resident).

TWO PIXEL LAYOUTS, NOT ONE
    The gene -> (pixel, channel) map comes out of a t-SNE run, and the laptop's
    RNAseqDB artifacts came from a different run than the VM's (chrY sits at
    (38,70) locally, (36,69) on the VM). The model learned the VM layout, so
    synthetic images must be decoded with it. Real images must be read with
    whatever layout built them. On the VM the two are the same directory and
    share one Layout; locally they are not, which is why a dataset carries its
    own layout rather than the store having one.

REAL GENE VECTORS COME FROM data.npy
    data.npy is the gene matrix the images were encoded from, so the real side
    needs no decoding. Synthetic vectors are decoded, and the collision-averaged
    overflow genes are only approximate there — the t-SNE feature builder keeps
    to exact genes so the two sides are compared on equal terms.
"""

from __future__ import annotations

import json
import os
import re
import threading
from collections import defaultdict

import numpy as np
import pandas as pd

from preprocessing.gene_vector_reconstruction import (compute_exact_mask,
                                                      load_reconstruction_artifacts,
                                                      reconstruct_gene_vectors)

NULL = "<null>"
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
DECODE_CHUNK = 256


def crop_box(mask, pad=2):
    """Bounding box of the occupied region, as (r0, r1, c0, c1)."""
    mask = mask.any(-1) if mask.ndim == 3 else mask
    rows, cols = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    return (int(max(rows[0] - pad, 0)), int(rows[-1] + pad + 1),
            int(max(cols[0] - pad, 0)), int(cols[-1] + pad + 1))


class Layout:
    """One gene -> (pixel, channel) map and everything derived from it."""

    def __init__(self, directory):
        self.dir = os.path.abspath(directory)
        self.gpc, self.scales = load_reconstruction_artifacts(directory)
        self.mask = np.load(os.path.join(directory, "pixel_occupancy_mask.npy"))
        self.n_channels = self.mask.shape[-1]
        self.exact = compute_exact_mask(self.gpc, self.n_channels)
        self.box = crop_box(self.mask)
        slots = defaultdict(list)
        for g, (r, c, ch) in enumerate(self.gpc):
            slots[(int(r), int(c), int(ch))].append(g)
        self.slots = dict(slots)

    def decode(self, images):
        return reconstruct_gene_vectors(np.asarray(images, dtype=np.float32),
                                        self.gpc, self.scales).astype(np.float32)

    def decode_all(self, images, progress=None):
        out = np.empty((len(images), len(self.gpc)), dtype=np.float32)
        for i in range(0, len(images), DECODE_CHUNK):
            sl = slice(i, min(i + DECODE_CHUNK, len(images)))
            out[sl] = self.decode(images[sl])
            if progress:
                progress(sl.stop / len(images))
        return out


class Dataset:
    """A labels frame with row-aligned images and gene vectors."""

    def __init__(self, ds_id, kind, labels, images, genes, layout, meta=None, path=None,
                 images_path=None, genes_path=None, labels_path=None):
        self.id = ds_id
        self.kind = kind              # "real" | "replica" | "generated"
        self.labels = labels.reset_index(drop=True)
        self.images = images          # [N, H, W, C] memmap, or None
        self.genes = genes            # [N, G] float32
        self.layout = layout
        self.meta = meta or {}
        self.path = path
        self.images_path = images_path
        self.genes_path = genes_path
        self.labels_path = labels_path

    @property
    def n(self):
        return len(self.labels)

    @property
    def synthetic(self):
        return self.kind != "real"

    def summary(self):
        return {"id": self.id, "kind": self.kind, "n": self.n, "loaded": True,
                "path": self.path, "meta": self.meta,
                "has_images": self.images is not None}


def _read_json(path):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def dir_size(path):
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


class Store:
    """Owns every loaded dataset and the real-data statistics derived from them."""

    def __init__(self, pcfg, attribute_names, real_layout, model_layout,
                 explorer_dir, replica_root, cache_dir, split_record=None):
        self.pcfg = pcfg
        self.attributes = list(attribute_names)
        self.real_layout = real_layout
        self.model_layout = model_layout
        self.explorer_dir = explorer_dir
        self.replica_root = replica_root
        self.cache_dir = cache_dir
        self.split_record = split_record
        self.gene_symbols = [str(s) for s in np.load(pcfg.gene_symbols_path)]
        self.datasets: dict[str, Dataset] = {}
        self.replica_ids: list[str] = []
        self._lock = threading.RLock()
        self._loading: dict[str, threading.Lock] = defaultdict(threading.Lock)
        self._cell_stats: dict[tuple, tuple] = {}
        self._real_index = None

    # ---- real corpus ---------------------------------------------------------
    def load_real(self):
        labels = pd.read_csv(self.pcfg.labels_path)
        genes = np.load(self.pcfg.data_path).astype(np.float32, copy=False)
        if genes.shape[0] != len(labels):
            raise ValueError(f"{self.pcfg.data_path} has {genes.shape[0]} rows but "
                             f"labels.csv has {len(labels)}")
        if genes.shape[1] != len(self.gene_symbols):
            raise ValueError("data.npy gene axis does not match gene_symbols.npy")
        labels["split"] = "unsplit"
        split_mode = None
        if self.split_record and os.path.exists(self.split_record):
            rec = np.load(self.split_record, allow_pickle=True)
            labels.loc[rec["train_idx"], "split"] = "train"
            labels.loc[rec["test_idx"], "split"] = "test"
            split_mode = str(rec["mode"])
        images = None
        if os.path.exists(self.pcfg.resized_expressions_path):
            images = np.load(self.pcfg.resized_expressions_path, mmap_mode="r")
        meta = {"split": split_mode, "layout": self.real_layout.dir}
        with self._lock:
            self.datasets["real"] = Dataset(
                "real", "real", labels, images, genes, self.real_layout, meta,
                self.pcfg.dataset_dir,
                images_path=self.pcfg.resized_expressions_path if images is not None else None,
                genes_path=self.pcfg.data_path, labels_path=self.pcfg.labels_path)
            self._real_index = {s: i for i, s in enumerate(labels["sample_id"])}
        return self.datasets["real"]

    @property
    def real(self) -> Dataset:
        return self.datasets["real"]

    def real_row_of(self, sample_id):
        return None if self._real_index is None else self._real_index.get(sample_id)

    # ---- synthetic sets ------------------------------------------------------
    def _decoded_cache_path(self, ds_id, path):
        """Cached decode for a directory we must not write into.

        Keyed on the array's size and mtime, so a regenerated replica at the same
        path is never served a stale decode.
        """
        st = os.stat(os.path.join(path, "resized_expressions.npy"))
        return os.path.join(self.cache_dir,
                            f"{ds_id}_{st.st_size}_{int(st.st_mtime)}_decoded.npy")

    def load_synthetic(self, ds_id, path, kind, progress=None):
        images = np.load(os.path.join(path, "resized_expressions.npy"), mmap_mode="r")
        labels = pd.read_csv(os.path.join(path, "labels.csv"), keep_default_na=False)
        if len(labels) != len(images):
            raise ValueError(f"{path}: labels.csv has {len(labels)} rows, "
                             f"images {len(images)}")
        genes_path = os.path.join(path, "decoded_genes.npy")
        if os.path.exists(genes_path):
            genes = np.load(genes_path)
        else:
            genes_path = self._decoded_cache_path(ds_id, path)
            if os.path.exists(genes_path):
                genes = np.load(genes_path)
            else:
                genes = self.model_layout.decode_all(images, progress)
                os.makedirs(self.cache_dir, exist_ok=True)
                np.save(genes_path + ".tmp.npy", genes)
                os.replace(genes_path + ".tmp.npy", genes_path)
        meta = (_read_json(os.path.join(path, "manifest.json"))
                or _read_json(os.path.join(path, "progress.json"))
                or _read_json(os.path.join(path, "grid_manifest.json")) or {})
        ds = Dataset(ds_id, kind, labels, images, genes, self.model_layout, meta, path,
                     images_path=os.path.join(path, "resized_expressions.npy"),
                     genes_path=genes_path, labels_path=os.path.join(path, "labels.csv"))
        with self._lock:
            self.datasets[ds_id] = ds
        return ds

    def candidate_dirs(self):
        """Every synthetic directory the explorer knows about: id -> (path, kind)."""
        out = {}
        for name in self.replica_ids:
            out[name] = (os.path.join(self.replica_root, name), "replica")
        if os.path.isdir(self.explorer_dir):
            for name in sorted(os.listdir(self.explorer_dir)):
                path = os.path.join(self.explorer_dir, name)
                if name.startswith("_") or not os.path.isdir(path) or name in out:
                    continue
                # replica_* is what control.py names replica jobs; before the first
                # chunk lands there is no progress.json to tell them apart.
                kind = "replica" if (name.startswith("replica_") or os.path.exists(
                    os.path.join(path, "progress.json"))) else "generated"
                out[name] = (path, kind)
        return out

    def labels_of(self, ds_id):
        """A dataset's labels without loading it: counting tissues for the t-SNE form
        must not decode a whole replica (~100 s) just to read its labels.csv."""
        if ds_id in self.datasets:
            return self.datasets[ds_id].labels
        dirs = self.candidate_dirs()
        if ds_id not in dirs:
            raise KeyError(ds_id)
        path = dirs[ds_id][0]
        if self.disk_status(path)["state"] != "complete":
            raise RuntimeError(f"{ds_id} is not complete")
        return pd.read_csv(os.path.join(path, "labels.csv"), keep_default_na=False)

    def get(self, ds_id) -> Dataset:
        """A loaded dataset, loading a complete on-disk set on first use."""
        if ds_id in self.datasets:
            return self.datasets[ds_id]
        dirs = self.candidate_dirs()
        if ds_id not in dirs:
            raise KeyError(ds_id)
        path, kind = dirs[ds_id]
        status = self.disk_status(path)
        if status["state"] != "complete":
            raise RuntimeError(f"{ds_id} is not complete ({status['state']})")
        with self._loading[ds_id]:
            if ds_id in self.datasets:
                return self.datasets[ds_id]
            return self.load_synthetic(ds_id, path, kind)

    @staticmethod
    def disk_status(path):
        """complete | running (with done/n) | incomplete | failed."""
        manifest = _read_json(os.path.join(path, "manifest.json"))
        progress = _read_json(os.path.join(path, "progress.json"))
        has = lambda f: os.path.exists(os.path.join(path, f))  # noqa: E731
        if manifest is not None:
            state = manifest.get("status", "complete")
            if state == "complete" and not (has("labels.csv") and
                                            has("resized_expressions.npy")):
                state = "incomplete"
            return {"state": state, "done": manifest.get("done"), "n": manifest.get("n")}
        if progress is not None:
            done, n = int(progress.get("done", 0)), int(progress.get("n", 0))
            # generate_synthetic_replica writes labels.csv only after the last chunk.
            state = "complete" if done >= n and has("labels.csv") else "running"
            return {"state": state, "done": done, "n": n}
        if has("labels.csv") and has("resized_expressions.npy"):
            return {"state": "complete", "done": None, "n": None}
        if has("resized_expressions.npy"):
            # generate_synthetic_replica writes progress.json only after its first
            # chunk (256 rows), so a just-launched job has the array and nothing else.
            return {"state": "starting", "done": 0, "n": None}
        return {"state": "incomplete", "done": None, "n": None}

    def listing(self):
        rows = [self.real.summary()] if "real" in self.datasets else []
        for ds_id, (path, kind) in self.candidate_dirs().items():
            if ds_id in self.datasets:
                rows.append({**self.datasets[ds_id].summary(),
                             "status": {"state": "complete"}})
                continue
            status = self.disk_status(path)
            meta = (_read_json(os.path.join(path, "manifest.json"))
                    or _read_json(os.path.join(path, "progress.json")) or {})
            rows.append({"id": ds_id, "kind": kind, "n": status.get("n"),
                         "loaded": False, "path": path, "meta": meta,
                         "status": status, "has_images": True})
        return rows

    def forget(self, ds_id):
        with self._lock:
            self.datasets.pop(ds_id, None)

    # ---- real-data reference statistics -----------------------------------------
    def cell_stats(self, tissue, condition):
        """Mean and sd of the real tissue x condition cell (whole corpus if unspecified)."""
        key = (tissue if tissue not in (None, NULL) else None,
               condition if condition not in (None, NULL) else None)
        with self._lock:
            if key in self._cell_stats:
                return self._cell_stats[key]
        real = self.real
        mask = np.ones(real.n, dtype=bool)
        if key[0] is not None:
            mask &= real.labels["tissue"].to_numpy() == key[0]
        if key[1] is not None:
            mask &= real.labels["condition"].to_numpy() == key[1]
        if mask.sum() < 2:              # an extrapolated cell: fall back to the tissue
            return self.cell_stats(key[0], None) if key[1] else self.cell_stats(None, None)
        sub = real.genes[mask]
        stats = (sub.mean(axis=0), sub.std(axis=0), int(mask.sum()),
                 {"tissue": key[0] or "all", "condition": key[1] or "all"})
        with self._lock:
            self._cell_stats[key] = stats
        return stats


def apply_filter(labels, filters):
    """Boolean mask for {column: value or [values]}; unknown columns raise KeyError."""
    mask = np.ones(len(labels), dtype=bool)
    for col, want in (filters or {}).items():
        if want in (None, "", []):
            continue
        values = labels[col].astype(str).to_numpy()
        mask &= np.isin(values, want if isinstance(want, list) else [want])
    return mask


def parse_filter(text):
    """'tissue=kidney,condition=tumor|normal' -> {'tissue': ['kidney'], ...}"""
    out = {}
    for piece in (p for p in (text or "").split(",") if p.strip()):
        name, sep, value = piece.partition("=")
        if not sep:
            raise ValueError(f"filter expects name=value pairs, got {piece!r}")
        out[name.strip()] = [v.strip() for v in value.split("|") if v.strip()]
    return out
