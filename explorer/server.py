#!/usr/bin/env python
"""
Explorer API: the real RNAseqDB corpus, the synthetic replica and the A=8 model,
loaded once and served over HTTP.

Runs where the model runs — on the VM, inside the ip3g container, reached from
the laptop through an SSH tunnel that explorer/control.py manages. It binds to
127.0.0.1 by default; the container run passes --host 0.0.0.0 and docker
publishes the port on the VM's loopback only, so nothing is exposed publicly.

LOADING
    Everything loads in a background thread so /api/health can report progress:
    real corpus (data.npy, ~0.7 GB resident) -> replica (decoded once to
    [6860, 18154], ~0.5 GB, cached under explorer/_cache) -> model. Browsing works
    as soon as the corpus is in; generation waits for the model.

GUIDANCE
    w is a sampling-time choice, not part of the checkpoint. The default is 1.0,
    the value the canonical synthetic_A8_w1 replica was drawn at.

USAGE
    # on the VM (what control.py launches):
    python -u -P explorer/server.py --host 0.0.0.0

    # local dev on the Mac, against a downloaded checkpoint and the VM layout:
    RUN_DATASET=rnaseqdb python -m explorer.server \
        --checkpoint <dir>/diffusion_model_ema.weights.h5 \
        --layout-dir <dir-with-VM-gene_pixel_channel/mask/scales> --replica none

REQUIREMENTS (everything a machine needs before this server will start)
    Paths are relative to the repo root (/app in the container). Every input below
    is backed up at gs://mark-ip3g-data/<same path>; explorer/ (generated sets) is
    not, unless synced. On the VM, run_remote bind-mounts
    $VM_OUTPUT_BASE/preprocessing (read-only) and $VM_OUTPUT_BASE/diffusion/diagnostic
    (writable) into /app/output. VM_OUTPUT_BASE is set in gcloud_helpers
    (/home/mschramm/output), so a new VM needs both trees under it:

        B=/home/mschramm/output     # = VM_OUTPUT_BASE
        sudo mkdir -p $B/preprocessing $B/diffusion/diagnostic/rnaseqdb
        sudo gsutil -m cp -r gs://mark-ip3g-data/output/preprocessing/rnaseqdb \\
            $B/preprocessing/
        sudo gsutil -m cp -r gs://mark-ip3g-data/output/diffusion/diagnostic/rnaseqdb/checkpoints \\
            gs://mark-ip3g-data/output/diffusion/diagnostic/rnaseqdb/synthetic_A8_w1 \\
            $B/diffusion/diagnostic/rnaseqdb/

    Software
        the repo's diffusion/, preprocessing/, evaluation/ and explorer/ packages,
        the dataexplr conda env (TensorFlow 2.16, numpy, pandas, scikit-learn,
        matplotlib), and explorer/requirements.txt (fastapi, uvicorn). The ip3g
        Docker image has all of it. RUN_DATASET=rnaseqdb, defaulted below. A GPU is
        optional; CPU and Metal work, slowly. Measured on the T4: ~4.2 GB GPU memory,
        0.84 s/sample at batch 32, w=1.

    Model: output/diffusion/diagnostic/rnaseqdb/checkpoints/  (--checkpoint)
        diffusion_model_ema.weights.h5   75 MB   the A=8 EMA weights
        norm_constants.json              read beside the checkpoint; without it
                                         samples stay in [0, 1], not data units
        split_indices.npz                optional: the vinas train/test split column

    Real corpus and layout: output/preprocessing/rnaseqdb/
        attribute_vocab.json             attribute levels; fixes the embedding tables
        labels.csv                       the 9,147 real label rows
        y_<attr>.npy                     one-hot labels: tissue, condition, subtype,
                                         source, sex, age, stage, grade
        data.npy                664 MB   real gene vectors [9147, 18154], held in RAM
        gene_symbols.npy
        gene_pixel_channel.npy           gene -> (row, col, channel)
        channel_scales.npy               per-channel normalisation, for decoding
        pixel_occupancy_mask.npy         which pixels carry genes
        sigma_data.json                  EDM sigma_data the model was trained with
        resized_expressions.npy  9.6 GB  optional: real images, memory-mapped; without
                                         it real samples have no image page

        RESTORE THESE FROM GCS; NEVER REBUILD THEM. The gene -> pixel layout comes
        from a t-SNE run that does not reproduce: the chrY genes sit at (36,69) in
        the layout this checkpoint was trained on and at (38,70) in a rebuilt one.
        A checkpoint decoded through the wrong layout returns wrong genes and raises
        nothing. Check gene_pixel_channel.npy has md5 bEEdEdwwghDo9oD9faJ5hQ==
        (`gsutil hash -m <gs path>`, `openssl md5 -binary <file> | base64`).

    Replica (optional; --replica none skips it):
    output/diffusion/diagnostic/rnaseqdb/synthetic_A8_w1/
        resized_expressions.npy  7.2 GB  memory-mapped
        labels.csv
        progress.json                    w, and the checkpoint [size, mtime] it came from

    Writable: output/diffusion/diagnostic/rnaseqdb/explorer/
        generated sets, replica jobs, and _cache/: the replica decoded to gene
        vectors (~0.5 GB, held in RAM). Rebuilt in about 2 minutes if missing.
"""

from __future__ import annotations

import os

# Read once at import by preprocessing/artifact_paths.py, so it has to be in place
# before anything from the project is imported.
os.environ.setdefault("RUN_DATASET", "rnaseqdb")

import argparse  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

import numpy as np  # noqa: E402
from fastapi import Body, FastAPI, HTTPException, Query  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import FileResponse, Response, StreamingResponse  # noqa: E402

from preprocessing.artifact_paths import DEFAULT_CONFIG  # noqa: E402
from preprocessing.label_frame import load_attribute_codes, load_vocab  # noqa: E402
from explorer import embed, generate, render  # noqa: E402
from explorer.jobs import JobManager  # noqa: E402
from explorer.store import NULL, Layout, Store, apply_filter, parse_filter  # noqa: E402

DIAG_ROOT = "output/diffusion/diagnostic/rnaseqdb"
DEFAULT_CHECKPOINT = f"{DIAG_ROOT}/checkpoints/diffusion_model_ema.weights.h5"
SENTINELS = ("unknown", "not_applicable")
# Bump when static/app.js starts relying on a new endpoint, together with API_VERSION
# there. The page serves from the laptop's checkout while this server runs whatever
# image the VM last pulled, so the two drift apart; a mismatch shows a redeploy banner.
# 2: /api/facets and /api/datasets/<id>/facets (cascading filters).
# 3: /api/compare/meta and /api/compare (covariate comparison t-SNE).
API_VERSION = 3


class Context:
    """Everything the endpoints share. Filled in by the loader thread."""

    def __init__(self, args):
        self.args = args
        self.checkpoint = args.checkpoint
        self.explorer_dir = os.path.join(args.replica_root, "explorer")
        self.pcfg = DEFAULT_CONFIG
        self.stages = []
        self.warnings = []
        self.error = None
        self.ready = False
        self.config = None
        self.attribute_sizes = None
        self.vocab = None
        self.store: Store | None = None
        self.real_codes = None
        self.model = None
        self.tf_mask = None
        self.model_layout = None
        self.devices = []
        self.rate = None
        self.jobs = JobManager()

    # -- loader bookkeeping ------------------------------------------------------
    def stage(self, name):
        entry = {"name": name, "status": "running", "started": time.time(),
                 "seconds": None, "progress": None, "detail": ""}
        self.stages.append(entry)
        return entry

    @staticmethod
    def finish(entry, detail=""):
        entry.update(status="done", seconds=round(time.time() - entry["started"], 1),
                     detail=detail, progress=1.0)

    def observe_rate(self, sec_per_sample, batch, steps):
        self.rate = {"seconds_per_sample": round(sec_per_sample, 3), "batch_size": batch,
                     "steps": steps, "measured": time.time()}

    # -- the loader --------------------------------------------------------------
    def load(self):
        try:
            self._load()
            self.ready = True
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            for s in self.stages:
                if s["status"] == "running":
                    s["status"] = "error"
            traceback.print_exc()

    def _load(self):
        from diffusion.diffusion_config import get_config

        args = self.args
        st = self.stage("configuration and layouts")
        if self.pcfg.dataset != "rnaseqdb":
            raise RuntimeError(f"RUN_DATASET={self.pcfg.dataset}; the explorer serves the "
                               "factorized rnaseqdb model only")
        ckpt_dir = os.path.dirname(os.path.abspath(self.checkpoint))
        # load_model reads norm_constants.json beside the checkpoint; pointing
        # checkpoint_dir there too keeps every per-run file from the same run.
        self.config = dict(get_config(args.mode), checkpoint_dir=ckpt_dir)
        self.attribute_sizes = self.config["attributes"]
        self.vocab = load_vocab(self.pcfg.attribute_vocab_path)
        real_layout = Layout(self.pcfg.artifact_dir)
        layout_dir = args.layout_dir or self.pcfg.artifact_dir
        self.model_layout = (real_layout if os.path.abspath(layout_dir) == real_layout.dir
                             else Layout(layout_dir))
        sigma_path = os.path.join(layout_dir, "sigma_data.json")
        if os.path.exists(sigma_path):
            with open(sigma_path) as fh:
                self.config["sigma_data"] = float(json.load(fh)["occupied"])
        if self.model_layout is not real_layout:
            moved = int((self.model_layout.gpc != real_layout.gpc).any(axis=1).sum())
            self.warnings.append(
                f"model layout ({layout_dir}) differs from the real-image layout "
                f"({self.pcfg.artifact_dir}) for {moved:,} genes: synthetic images are "
                "decoded with the model layout, real images displayed with their own")
        self.finish(st, f"sigma_data={self.config['sigma_data']:.5f}")

        st = self.stage("real corpus")
        self.store = Store(self.pcfg, [a for a, _ in self.attribute_sizes], real_layout,
                           self.model_layout, self.explorer_dir, args.replica_root,
                           os.path.join(self.explorer_dir, "_cache"),
                           split_record=os.path.join(ckpt_dir, "split_indices.npz"))
        real = self.store.load_real()
        self.real_codes = load_attribute_codes(self.pcfg, self.attribute_sizes)
        self.finish(st, f"{real.n:,} samples x {real.genes.shape[1]:,} genes")

        from diffusion.generate_synthetic_replica import _checkpoint_stat
        want = _checkpoint_stat(self.checkpoint)
        for name in [r for r in args.replica.split(",") if r and r != "none"]:
            path = os.path.join(args.replica_root, name)
            if not os.path.isdir(path):
                self.warnings.append(f"replica {name} not found at {path}")
                continue
            st = self.stage(f"replica {name}")
            self.store.replica_ids.append(name)
            try:
                ds = self.store.load_synthetic(
                    name, path, "replica",
                    progress=lambda f, st=st: st.update(progress=round(f, 3)))
            except Exception as exc:
                # A broken replica must not cost the model: report it and carry on.
                st.update(status="error", detail=f"{type(exc).__name__}: {exc}")
                self.warnings.append(f"replica {name} failed to load: {exc}")
                traceback.print_exc()
                continue
            got = ds.meta.get("checkpoint_stat")
            if got and want and list(got) != list(want):
                self.warnings.append(
                    f"replica {name} was generated from a checkpoint with [size, mtime] "
                    f"{got}; the loaded checkpoint is {want}. If the sizes match this is "
                    "likely just a copied file; if not, the replica is from another model.")
            self.finish(st, f"{ds.n:,} samples, w={ds.meta.get('guidance_scale')}")

        st = self.stage("model")
        model = self._load_model()
        self.finish(st, f"{', '.join(self.devices) or 'CPU'}")

        st = self.stage("sampler warm-up")
        shapes = self._warm_up(model, st)
        self.finish(st, f"batch sizes {', '.join(map(str, shapes))}, w=1 and w!=1")
        # Published only now: /api/generate gates on ctx.model, and a job must never
        # sample concurrently with the warm-up.
        self.model = model

    def _load_model(self):
        import tensorflow as tf

        from diffusion.diffusion_edm_sample import load_model

        # Share the GPU with a replica job running in a second container: without
        # memory growth, whichever process starts first takes all 15 GB.
        for gpu in tf.config.list_physical_devices("GPU"):
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except RuntimeError:
                pass
            self.devices.append(gpu.name)
        model = load_model(self.config, self.checkpoint)
        self.tf_mask = tf.constant(self.model_layout.mask.astype(np.float32))
        return model

    def _warm_up(self, model, st):
        """Two-step runs at every padded batch size generation can use.

        The sampler compiles separate graphs for w=1 (conditional pass only) and w!=1
        (CFG pair), and each is specialized per batch shape on first use. Without
        this, a request whose size had not been seen yet paid that cost itself.
        """
        from diffusion.diffusion_edm_sample import generate_conditioned_batch
        from explorer.generate import warm_shapes

        shapes = warm_shapes()
        null = np.array([[size for _, size in self.attribute_sizes]], dtype=np.int32)
        runs = [(w, b) for w in (1.0, 2.0) for b in shapes]
        for k, (w, b) in enumerate(runs):
            generate_conditioned_batch(model, self.config, np.repeat(null, b, axis=0),
                                       guidance_scale=w, num_steps=2, batch_size=b,
                                       occupancy_mask=self.tf_mask, verbose=False)
            st["progress"] = (k + 1) / len(runs)
            st["detail"] = f"w={w:g}, batch {b}"
        return shapes


def _jsonable(x):
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    return x


def create_app(ctx: Context) -> FastAPI:
    app = FastAPI(title="IP3G explorer")
    app.add_middleware(CORSMiddleware, allow_origins=ctx.args.cors.split(","),
                       allow_methods=["*"], allow_headers=["*"],
                       expose_headers=["Content-Disposition", "Content-Length"])

    def store() -> Store:
        if ctx.store is None or "real" not in ctx.store.datasets:
            raise HTTPException(503, "still loading the real corpus")
        return ctx.store

    def dataset(ds_id):
        try:
            return store().get(ds_id)
        except KeyError:
            raise HTTPException(404, f"no dataset {ds_id!r}") from None
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from None

    def row(ds, i):
        if not 0 <= i < ds.n:
            raise HTTPException(404, f"{ds.id} has {ds.n} rows")
        return i

    # ---- status ------------------------------------------------------------------
    @app.get("/api/health")
    def health():
        return _jsonable({
            "ready": ctx.ready, "error": ctx.error, "stages": ctx.stages,
            "warnings": ctx.warnings, "devices": ctx.devices, "rate": ctx.rate,
            "model_loaded": ctx.model is not None, "checkpoint": ctx.checkpoint,
            "explorer_dir": ctx.explorer_dir, "default_guidance": 1.0,
            "api_version": API_VERSION,
        })

    @app.get("/api/vocab")
    def vocab():
        if ctx.vocab is None:
            raise HTTPException(503, "still loading")
        return {"attributes": [{"name": n, "size": s, "levels": ctx.vocab[n]}
                               for n, s in ctx.attribute_sizes],
                "sentinels": list(SENTINELS), "null": NULL}

    facet_cache = {}

    @app.get("/api/facets")
    def facets():
        """Every real sample's attribute codes (vocab indices), one column per attribute.

        The Generate form counts co-occurrence from these in the browser, so each
        dropdown offers only levels that occur with the other selections (kidney ->
        kich/kirc/kirp/none) without a round trip per click. Built from the same
        labels frame match-real filters on, so a count shown is a count that matches.
        """
        if "real" not in facet_cache:
            labels = store().real.labels
            names = [n for n, _ in ctx.attribute_sizes]
            cols = []
            for n in names:
                index = {level: i for i, level in enumerate(ctx.vocab[n])}
                cols.append([index[v] for v in labels[n].astype(str)])
            facet_cache["real"] = {"attributes": names, "n": len(labels), "codes": cols}
        return facet_cache["real"]

    @app.get("/api/datasets/{ds_id}/facets")
    def dataset_facets(ds_id: str):
        """One dataset's own label columns as codes into the levels it actually holds.

        Unlike /api/facets (vocab-wide, for the Generate form), levels here are only
        those present, in vocab order, with anything outside the vocab after them —
        `<null>` in a grid set, and the `split` column on the real corpus. The
        Datasets filters and the t-SNE tissue counts are built from it.
        """
        try:
            labels = store().labels_of(ds_id)
        except KeyError:
            raise HTTPException(404, f"no dataset {ds_id!r}") from None
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from None
        key = (ds_id, len(labels))
        if key not in facet_cache:
            names = [n for n, _ in ctx.attribute_sizes if n in labels]
            names += [c for c in ("split",) if c in labels]
            levels, cols = [], []
            for n in names:
                values = labels[n].astype(str).to_numpy()
                present = set(values)
                order = [v for v in ctx.vocab.get(n, []) if v in present]
                order += sorted(present - set(order))
                index = {v: i for i, v in enumerate(order)}
                levels.append(order)
                cols.append([index[v] for v in values])
            facet_cache[key] = {"attributes": names, "levels": levels, "n": len(labels),
                                "codes": cols}
        return facet_cache[key]

    # ---- datasets --------------------------------------------------------------------
    @app.get("/api/datasets")
    def datasets():
        return _jsonable(store().listing())

    @app.delete("/api/datasets/{ds_id}")
    def delete_dataset(ds_id: str):
        dirs = store().candidate_dirs()
        if ds_id not in dirs or dirs[ds_id][1] != "generated":
            raise HTTPException(400, "only sets generated by the explorer can be deleted")
        path = dirs[ds_id][0]
        if os.path.dirname(os.path.abspath(path)) != os.path.abspath(ctx.explorer_dir):
            raise HTTPException(400, "refusing to delete outside the explorer directory")
        ctx.store.forget(ds_id)
        for key in [k for k in facet_cache if isinstance(k, tuple) and k[0] == ds_id]:
            del facet_cache[key]        # the name is free again; a new set may reuse it
        shutil.rmtree(path)
        return {"deleted": ds_id}

    @app.get("/api/datasets/{ds_id}/rows")
    def rows(ds_id: str, filter: str = "", offset: int = 0, limit: int = Query(200, le=2000)):
        ds = dataset(ds_id)
        try:
            mask = apply_filter(ds.labels, parse_filter(filter))
        except (KeyError, ValueError) as exc:
            raise HTTPException(400, f"bad filter: {exc}") from None
        idx = np.flatnonzero(mask)
        page = idx[offset:offset + limit]
        frame = ds.labels.iloc[page]
        return {"total": int(len(idx)), "offset": offset, "columns": list(frame.columns),
                "index": page.tolist(),
                "rows": frame.astype(str).to_numpy().tolist()}

    @app.get("/api/datasets/{ds_id}/downloads")
    def download_sizes(ds_id: str):
        ds = dataset(ds_id)
        size = lambda p: os.path.getsize(p) if p and os.path.exists(p) else None  # noqa: E731
        return {"labels": size(ds.labels_path), "images": size(ds.images_path),
                "genes_npy": size(ds.genes_path),
                # CSV is ~10 bytes per value; an estimate, it is generated on the fly.
                "genes_csv": int(ds.n * ds.genes.shape[1] * 10)}

    @app.get("/api/datasets/{ds_id}/download")
    def download(ds_id: str, what: str):
        ds = dataset(ds_id)
        paths = {"labels": ds.labels_path, "images": ds.images_path,
                 "genes_npy": ds.genes_path}
        if what in paths:
            p = paths[what]
            if not p or not os.path.exists(p):
                raise HTTPException(404, f"{ds_id} has no {what} file")
            suffix = {"labels": "labels.csv", "images": "images.npy",
                      "genes_npy": "genes.npy"}[what]
            return FileResponse(p, filename=f"{ds_id}_{suffix}")
        if what == "genes_csv":
            symbols = store().gene_symbols
            attrs = [c for c in ds.labels.columns]

            def lines():
                yield ",".join(attrs + symbols) + "\n"
                labels = ds.labels.astype(str).to_numpy()
                for i in range(ds.n):
                    vals = ",".join(f"{v:.4f}" for v in ds.genes[i])
                    yield ",".join(labels[i]) + "," + vals + "\n"
            return StreamingResponse(
                lines(), media_type="text/csv",
                headers={"Content-Disposition": f'attachment; filename="{ds_id}_genes.csv"'})
        raise HTTPException(400, "what must be labels|images|genes_npy|genes_csv")

    # ---- samples ---------------------------------------------------------------------
    @app.get("/api/datasets/{ds_id}/samples/{i}")
    def sample(ds_id: str, i: int):
        ds = dataset(ds_id)
        row(ds, i)
        labels = {k: str(v) for k, v in ds.labels.iloc[i].items()}
        paired = None
        if ds.synthetic:
            sid = labels.get("real_sample_id") or (
                labels.get("sample_id") if ds.kind == "replica" else None)
            paired = store().real_row_of(sid) if sid else None
        return {"dataset": ds_id, "kind": ds.kind, "index": i, "n": ds.n,
                "labels": labels, "paired_real_index": paired,
                "has_image": ds.images is not None,
                "layout": "model" if ds.layout is ctx.model_layout else "real",
                "meta": _jsonable({k: ds.meta.get(k) for k in
                                   ("guidance_scale", "num_steps", "seed", "checkpoint")})}

    @app.get("/api/datasets/{ds_id}/samples/{i}/image.png")
    def image_png(ds_id: str, i: int, channel: str = "max", vmax: float = 1.0,
                  theme: str = "light"):
        ds = dataset(ds_id)
        row(ds, i)
        if ds.images is None:
            raise HTTPException(404, "no images for this dataset")
        if channel != "max" and not (channel.isdigit() and int(channel) < ds.layout.n_channels):
            raise HTTPException(400, "channel must be 'max' or a channel index")
        png = render.channel_png(ds.images[i], ds.layout.mask, ds.layout.box, channel, vmax,
                                 "dark" if theme == "dark" else "light")
        return Response(png, media_type="image/png",
                        headers={"Cache-Control": "max-age=3600"})

    @app.get("/api/datasets/{ds_id}/samples/{i}/channel/{channel}")
    def channel_json(ds_id: str, i: int, channel: str):
        ds = dataset(ds_id)
        row(ds, i)
        if ds.images is None:
            raise HTTPException(404, "no images for this dataset")
        lay = ds.layout
        arr = render.channel_array(ds.images[i], lay.mask, lay.box, channel)
        r0, r1, c0, c1 = lay.box
        symbols = store().gene_symbols
        names = [["" for _ in range(c1 - c0)] for _ in range(r1 - r0)]
        chans = range(lay.n_channels) if channel == "max" else [int(channel)]
        for (r, c, ch), genes in lay.slots.items():
            if ch in chans and r0 <= r < r1 and c0 <= c < c1:
                label = ", ".join(symbols[g] for g in genes[:6])
                if len(genes) > 6:
                    label += f" +{len(genes) - 6}"
                if channel == "max":
                    label = f"ch{ch}: {label}"
                cell = names[r - r0][c - c0]
                names[r - r0][c - c0] = f"{cell}<br>{label}" if cell else label
        z = [[None if np.isnan(v) else round(float(v), 4) for v in line] for line in arr]
        return {"z": z, "genes": names, "box": list(lay.box), "channel": channel}

    @app.get("/api/layout/{which}/genes")
    def layout_genes(which: str):
        s = store()
        lay = {"real": s.real_layout, "model": s.model_layout}.get(which)
        if lay is None:
            raise HTTPException(404, "layout must be real|model")
        return {"symbols": s.gene_symbols, "row": lay.gpc[:, 0].tolist(),
                "col": lay.gpc[:, 1].tolist(), "channel": lay.gpc[:, 2].tolist(),
                "exact": lay.exact.tolist()}

    def gene_payload(ds, i):
        s = store()
        labels = ds.labels.iloc[i]
        mean, sd, n_cell, cell = s.cell_stats(labels.get("tissue"), labels.get("condition"))
        return ds.genes[i], mean, sd, {**cell, "n": n_cell}

    @app.get("/api/datasets/{ds_id}/samples/{i}/genes")
    def genes(ds_id: str, i: int):
        ds = dataset(ds_id)
        row(ds, i)
        values, mean, sd, cell = gene_payload(ds, i)
        r = lambda a: np.round(a.astype(np.float64), 4).tolist()  # noqa: E731
        return {"values": r(values), "cell_mean": r(mean), "cell_sd": r(sd), "cell": cell,
                "layout": "model" if ds.layout is ctx.model_layout else "real",
                "source": "decoded from the image" if ds.synthetic else "data.npy"}

    @app.get("/api/datasets/{ds_id}/samples/{i}/genes.csv")
    def genes_csv(ds_id: str, i: int):
        ds = dataset(ds_id)
        row(ds, i)
        values, mean, sd, _ = gene_payload(ds, i)
        lay, symbols = ds.layout, store().gene_symbols
        buf = io.StringIO()
        buf.write("gene,value,pixel_row,pixel_col,channel,exact,cell_mean,cell_sd,z\n")
        z = np.where(sd > 0, (values - mean) / np.where(sd > 0, sd, 1), 0.0)
        for g, sym in enumerate(symbols):
            rr, cc, ch = lay.gpc[g]
            buf.write(f"{sym},{values[g]:.4f},{rr},{cc},{ch},{bool(lay.exact[g])},"
                      f"{mean[g]:.4f},{sd[g]:.4f},{z[g]:.3f}\n")
        sid = ds.labels.iloc[i]["sample_id"]
        return Response(buf.getvalue(), media_type="text/csv", headers={
            "Content-Disposition": f'attachment; filename="{ds_id}_{sid}_genes.csv"'})

    # ---- generation --------------------------------------------------------------------
    def prepared(req):
        s = store()
        try:
            codes, frame = generate.build_request(req, ctx.attribute_sizes, ctx.vocab,
                                                  s.real.labels, ctx.real_codes)
        except generate.RequestError as exc:
            raise HTTPException(400, str(exc)) from None
        return codes, frame

    @app.post("/api/generate/preview")
    def generate_preview(req: dict = Body(...)):
        codes, frame = prepared(req)
        eta = None
        if ctx.rate:
            steps = int(req.get("steps", 40))
            eta = round(len(codes) * ctx.rate["seconds_per_sample"]
                        * steps / ctx.rate["steps"], 1)
        extra = [c for c in ("real_support", "extrapolated") if c in frame]
        combos = (frame.drop(columns=["sample_id"]).drop_duplicates().head(50)
                  if extra else frame.drop(columns=["sample_id", "real_sample_id"],
                                           errors="ignore").value_counts().head(50)
                  .reset_index(name="count"))
        return {"n": len(codes), "eta_seconds": eta,
                "dropped_combos": frame.attrs.get("dropped_combos", 0),
                "columns": list(combos.columns),
                "combos": combos.astype(str).to_numpy().tolist()}

    @app.post("/api/generate")
    def generate_start(req: dict = Body(...)):
        if ctx.model is None:
            raise HTTPException(503, "the model is not loaded yet")
        try:
            generate.validate_name(req.get("name"), ctx.explorer_dir)
        except generate.RequestError as exc:
            raise HTTPException(400, str(exc)) from None
        if any(j.kind == "generate" and j.params.get("name") == req["name"]
               and j.status in ("queued", "running") for j in ctx.jobs.jobs.values()):
            raise HTTPException(400, f"{req['name']!r} is already queued")
        codes, frame = prepared(req)
        job = ctx.jobs.submit("generate", {**req, "n_total": len(codes)},
                              lambda job: generate.run_generation(job, ctx, req, codes, frame))
        return job.to_dict()

    # ---- jobs ---------------------------------------------------------------------------
    @app.get("/api/jobs")
    def jobs():
        return _jsonable(ctx.jobs.listing())

    @app.get("/api/jobs/{job_id}")
    def job(job_id: str):
        try:
            return _jsonable(ctx.jobs.get(job_id).to_dict())
        except KeyError:
            raise HTTPException(404, "no such job") from None

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel(job_id: str):
        try:
            j = ctx.jobs.get(job_id)
        except KeyError:
            raise HTTPException(404, "no such job") from None
        j.cancel()
        return j.to_dict(with_result=False)

    # ---- t-SNE ----------------------------------------------------------------------------
    def canonical_replica():
        """The replica named first on the command line (synthetic_A8_w1), if it loaded.
        Covariate comparisons are real vs this replica only."""
        for name in (r for r in ctx.args.replica.split(",") if r and r != "none"):
            if name in store().datasets:
                return name
        raise HTTPException(409, "no replica is loaded; start the server with --replica")

    @app.get("/api/compare/meta")
    def compare_meta():
        """Everything the comparison form counts from, fetched once per page visit:
        every real and replica row's cell and covariate labels (as facet codes, cached
        server-side), so the counts panel can show how many points each group will
        have, per side, before anything runs."""
        rid = canonical_replica()
        return {"replica": rid, "cell": list(embed.COMPARE_CELL),
                "covariates": list(embed.COMPARE_COVARIATES),
                "real": dataset_facets("real"), "synthetic": dataset_facets(rid)}

    @app.post("/api/compare")
    def compare(req: dict = Body(...)):
        rid = canonical_replica()
        try:                    # reject a malformed request now, not inside the job
            embed.compare_selection(store().real, req)
        except (ValueError, KeyError) as exc:
            raise HTTPException(400, str(exc)) from None
        job = ctx.jobs.submit("compare", req,
                              lambda job: embed.run_compare(job, ctx.store, rid, req), lane="cpu")
        return job.to_dict()

    @app.post("/api/tsne")
    def tsne(req: dict = Body(...)):
        store()
        if len(req.get("sources") or []) > embed.MAX_SOURCES:
            raise HTTPException(400, f"pick at most {embed.MAX_SOURCES} sources")
        job = ctx.jobs.submit("tsne", req, lambda job: embed.run_tsne(job, ctx.store, req),
                              lane="cpu")
        return job.to_dict()

    return app


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    p.add_argument("--mode", default="diagnostic", choices=("local", "diagnostic"),
                   help="diffusion config the checkpoint was trained under")
    p.add_argument("--replica", default="synthetic_A8_w1",
                   help="comma-separated replica dirs under --replica-root to preload; "
                        "'none' to skip")
    p.add_argument("--replica-root", default=DIAG_ROOT,
                   help="where replicas live; generated sets go in <root>/explorer/")
    p.add_argument("--layout-dir", default=None,
                   help="gene_pixel_channel/channel_scales/mask the MODEL was trained "
                        "with (default: this machine's preprocessing artifacts)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--cors", default="http://localhost:8700,http://127.0.0.1:8700")
    args = p.parse_args()

    import uvicorn

    ctx = Context(args)
    threading.Thread(target=ctx.load, name="explorer-loader", daemon=True).start()
    uvicorn.run(create_app(ctx), host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
