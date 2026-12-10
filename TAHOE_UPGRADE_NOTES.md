# macOS Sonoma 14.5 → Tahoe 26.2 — Library Compatibility Notes

Written 2026-09-04, before upgrading, to have a checklist ready for the first post-upgrade
local run. Scope: only the libraries in `requirements.txt` / `environment.yml` that are tied to
the OS/GPU driver stack — everything pure-Python (numpy, pandas, scikit-learn, opencv, Keras 3
itself, etc.) is OS-version-agnostic and isn't covered here.

## Bottom line

**There is no "Tahoe-certified" `tensorflow-metal` release to point to.** The plugin's last
release is `1.2.0` (2025-01-31) — over a year old as of this upgrade, with no release in between
that mentions macOS 26 at all. Apple has historically lagged new TF versions and new macOS
majors by weeks to months before shipping a fixed wheel, and there's no evidence yet that Tahoe
has been explicitly validated. This isn't a known-broken combination — it's an **untested** one.
Treat the current pin (`tensorflow==2.16.2` + `tensorflow-metal==1.2.0`) as the thing to verify,
not something either "known good" or "known bad" on Tahoe.

## What's pinned today

| Package | Pinned version | Source |
|---|---|---|
| `tensorflow` | 2.16.2 | `requirements.txt`, `environment.yml` |
| `tensorflow-metal` | 1.2.0 | `environment.yml` (commented out of the pip-only `requirements.txt` as "Mac-specific") |
| `keras` | 3.10.0 | both |

`tensorflow-metal` release history (from PyPI/libraries.io) — no 2026 releases:

| Version | Released |
|---|---|
| 1.2.0 | 2025-01-31 |
| 1.1.0 | 2023-09-29 |
| 1.0.1 | 2023-06-13 |
| 1.0.0 | 2023-06-07 |

## Known failure pattern (why this matters here)

The Apple Developer Forums have a recurring pattern worth expecting again: a `tensorflow`
version bump breaks `tensorflow-metal`'s binary compatibility until Apple ships a matching
wheel. Example actually reported (`developer.apple.com/forums/thread/772147`): upgrading to
`tensorflow==2.18` against an older `tensorflow-metal` produced

```
Symbol not found: __ZN3tsl8internal10LogMessageC1EPKcii
Referenced from: /tensorflow-plugins/libmetal_plugin.dylib
```

on `import tensorflow`, with GPU unusable until `pip install --upgrade tensorflow-metal`. We are
not planning a `tensorflow` bump for the OS upgrade, but the same class of break can go the other
direction: **if Tahoe forces a `tensorflow-metal` update (e.g. because 1.2.0 doesn't load at
all), the new plugin wheel may require a newer `tensorflow` than 2.16.2** — which would then
cascade into re-validating everything CLAUDE.md documents as Metal-sensitive (mixed precision,
`jit_compile=False`).

Separately, multiple post-Tahoe reports (Apple Developer Forums, unrelated to TF specifically)
describe a **regression in the Scaled-Dot-Product-Attention (SDPA) / MPS kernel path since macOS
26**, producing incorrect (not just slower) results on some Apple Silicon GPUs, reportedly M1
specifically, with M2+ unaffected. This is directly relevant to `diffusion/diffusion_model.py`'s
attention layers — a silent numerical-correctness regression there would be far worse than a
crash, since training would run and produce a checkpoint, just a bad one.

## What to test after upgrading (in order)

1. **Import + device visibility** — cheapest possible check:
   ```bash
   ~/miniconda3/envs/dataexplr/bin/python -c "import tensorflow as tf; print(tf.__version__); print(tf.config.list_physical_devices('GPU'))"
   ```
   If this throws a symbol-not-found error like the one above, `tensorflow-metal` needs an
   upgrade — check PyPI for anything newer than 1.2.0 first.

2. **Bounded diffusion probe** — the pattern already documented in CLAUDE.md under "Local memory
   feasibility": tiny `--max-samples`/`--steps`, scratch checkpoint/sample dirs, run under
   `/usr/bin/time -l`. This exercises the exact Metal-sensitive code paths (mixed precision,
   the plain `SelfAttention` layers, occupancy-mask conditioning) in minutes, before trusting a
   real run.
   ```bash
   RUN_DATASET=rnaseqdb python -m diffusion.diffusion_train --mode local \
       --max-samples 64 --steps 4 --scratch-dir /tmp/probe
   ```

3. **Numerical sanity, not just "did it crash"** — given the SDPA/MPS regression reports above,
   a probe that merely completes isn't sufficient evidence. Compare a few post-upgrade loss
   values / sample outputs against a checkpoint or log from before the upgrade if one is handy,
   rather than trusting "no exception raised."

4. **GAN path** — `gan/model.py` disables mixed precision locally already, so it's lower risk,
   but still worth one short `--train --refresh --epochs 5` run to confirm no regression, since
   it shares the same `tensorflow`/`tensorflow-metal` base.

5. **If `tensorflow-metal` needs a bump**: check whether a newer wheel exists and what
   `tensorflow` version it declares support for (Apple's release notes on
   `developer.apple.com/forums/tags/tensorflow-metal` or the PyPI history page are the sources of
   truth, not this doc — this doc is a snapshot from 2026-09-04). If it forces a `tensorflow`
   bump past 2.16.2, re-check the Keras 3 / `keras.ops.*` conditioning code and the
   `jit_compile=False` mode-collapse note in CLAUDE.md — both were pinned against specific
   version behavior.

## What's *not* expected to be affected

- `numpy`, `pandas`, `scikit-learn`, `opencv-python-headless`, `matplotlib`, `h5py`, `pyarrow` —
  pure computation/IO libraries with no macOS-version coupling.
- `keras==3.10.0` itself — Keras 3's TF backend delegates the GPU dispatch to `tensorflow`/
  `tensorflow-metal`; Keras doesn't talk to Metal directly.
- conda/miniconda and Python 3.11 — unaffected by macOS major version bumps at this vintage.

## Sources consulted (2026-09-04)

- [tensorflow-metal — Apple Developer Forums tag](https://developer.apple.com/forums/tags/tensorflow-metal)
- [Broken compatibility in tensorflow-metal with tensorflow 2.18](https://developer.apple.com/forums/thread/772147)
- [tensorflow-metal 1.2.0 — libraries.io release history](https://libraries.io/pypi/tensorflow-metal)
- [tensorflow-metal — PyPI](https://pypi.org/project/tensorflow-metal)
- Apple Developer Forums threads describing a post-macOS-26 Core ML/MPS SDPA regression on M1
  (found via search; thread IDs not individually confirmed loadable — re-search
  `developer.apple.com/forums` for "SDPA regression macOS 26" if this needs to be tracked down
  further)
