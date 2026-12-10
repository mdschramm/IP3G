# IP3G advisor talk (Slidev)

The advisor talk, following the IP3G Talk Guide's slide numbering (S1–S37, A1–A5).

```bash
npm install
npm run dev          # http://localhost:3030 · presenter view at /presenter (speaker notes)
npm run export       # PDF; needs playwright-chromium (installed as a dev dependency)
```

## Layout

| Path | What lives there |
|---|---|
| `slides.md` | Headmatter, title slide, and `src:` imports of each section |
| `pages/NN-*.md` | One file per talk-guide section. The full "say" bullets and "Expect" Q&A are in each slide's `<!-- -->` notes |
| `data/talk.json` | **Every number on screen**, keyed by talk-guide slide id. Edit numbers here, never in the slides |
| `components/` | Data-driven SVG charts (`LineChart`, `BarCompare`, `HBars`, `SortedColumns`, `KneeScatter`, `Heatmap`, `GapArrows`) plus `StatRow`, `DTable`, `Callout`, `Ladder`, `ThemedFig`, `N` |
| `styles/index.css` | Palette tokens (light + dark), table, chart and heatmap styling |
| `public/figures/rendered/` | Real-vs-synthetic panels made by `evaluation/diagnostics/render_talk_figures.py` |
| `public/figures/existing/`, `extracted/` | PNGs copied from `output/` and from the GTEx/TCGA comparison pages |
| `TODO.md` | Items to resolve before presenting |

## Regenerating the image panels

```bash
python -m evaluation.diagnostics.fetch_talk_samples    # ~10 min; byte-range reads of ~200 rows from GCS
python -m evaluation.diagnostics.render_talk_figures   # writes public/figures/rendered/ (+ *_dark variants)
```

RNAseqDB real panels are read from the **VM-built** arrays in GCS, not the local ones. The two
t-SNE runs put genes in different places (chrY is at (36,69) on the VM and at (38,70) locally),
and every synthetic array uses the VM layout.
