# Virtual Concrete UTM — $H^1$ Meso-PINN Release

[![Freeze](https://img.shields.io/badge/freeze-c99ecdc-blue)](./FINAL_FREEZE_MANIFEST.md)
[![Weights MD5](https://img.shields.io/badge/weights%20MD5-0170b8c0-informational)](./virtual_utm/src/sim/surrogateWeights.json)
[![Thermo residual](https://img.shields.io/badge/thermo%20residual-0.00%25-success)](./FINAL_FREEZE_MANIFEST.md)

Publication-ready release of a **Virtual Universal Testing Machine** for concrete
with an **$H^1$ Sobolev Meso-PINN** constitutive engine, **machine-coupled
Sim-to-Real** calibration against open lab datasets, and two verifiable
applications (snap-back stability; few-shot Virtual Monte Carlo $f_{ck}$).

> **Numeric source of truth:** every figure/table number in `tex/` is taken
> verbatim from the frozen commit `c99ecdc` package
> (`virtual_utm/research/PHASE4_PAPER_PACKAGE.md` / `FINAL_FREEZE_MANIFEST.md`).
> **Zero fabricated data.**

## Repository layout

```
.
├── README.md
├── .gitignore
├── FINAL_FREEZE_MANIFEST.md
├── demo/                 # Standalone Chinese HTML dynamic showcase (open index.html)
├── virtual_utm/          # Simulator + Python research stack
├── tex/                  # Elsevier elsarticle manuscript + figures/tables
└── datasets/             # Vu 2020, Marcos-Meson 2021, UCI Yeh, synthetic Meso-GT
```

| Component | Contents |
| --- | --- |
| `demo/` | Self-contained **虚拟混凝土试验机** HTML showcase ([`demo/index.html`](./demo/index.html)) |
| `virtual_utm/` | React/Three.js UTM, frozen `surrogateWeights.json`, Phase 2–5 Python |
| `tex/` | `main.tex`, `references.bib`, 12 tables, 8 figure folders (PNG/PDF/SVG) |
| `datasets/` | Real lab curves + synthetic benchmarks + `DATA_MANIFEST.md` |

### Dynamic HTML showcase

Open locally (no build step):

```bash
# from repo root — use a static server if fetch of yehMixPredictor.json is blocked by file://
python3 -m http.server 8765 --directory demo
# then visit http://localhost:8765/
```

Or open `demo/index.html` directly in a browser. The mix→f_c path uses the UCI Yeh
predictor with **held-out metrics disclosed in the UI**; it maps mix + age to scalar
`f_c` only and does **not** claim the virtual machine reproduces a real UTM across
arbitrary mixes.

## Architecture (one glance)

```
Meso-physics (LDPM-lite) ──► H¹ Sobolev Meso-PINN ──► Virtual UTM (TS/Three.js)
                                      │
                          Machine-coupled Sim-to-Real
                          (Vu compression · Marcos CMOD)
                                      │
                    ┌─────────────────┴─────────────────┐
                    ▼                                   ▼
         App 5.1 Snap-back K_m,crit            App 5.2 Virtual MC f_ck
```

## Quickstart

### 1. Browser simulator

```bash
cd virtual_utm
npm install
npm test      # expect 35/35
npm run build
npm run dev
```

### 2. Python reproduction (selected)

```bash
cd virtual_utm
python3 research/eval/benchmark_phase2.py
python3 research/phase4/run_ablations.py
python3 research/phase4/run_snapback_verification.py
python3 research/phase4/run_virtual_augmentation_fck.py
```

See `virtual_utm/README.md` for full script inventory and data paths.

### 3. LaTeX manuscript

```bash
cd tex
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

Requires TeX Live with `elsarticle`. Figures are under `fig*/` (PNG preferred);
tables are `\input` from `tables/table_*.tex`.

## Reproducibility anchors

| Anchor | Value |
| --- | --- |
| Freeze commit | `c99ecdc` |
| Weights MD5 | `0170b8c0510199986d791d80a17f209c` |
| Training seed | 42 |
| Thermo residual | 0.00% (held-out + 56 sweeps + MC) |
| Phase-2 $H^1$ Comp / Tens RMSE | 1.129 / 0.090 MPa ($R^2$ 0.987 / 0.949) |
| Vu machine-coupled RMSE | 10.789 MPa (in-size) / 3.933 MPa (cross-size) |
| Marcos SFRC CMOD RMSE | 0.755 → 0.647 MPa (zero-shot → few-shot+bridge) |
| Snap-back $K_{m,\mathrm{crit}}$ | MAE 63.6 kN/mm; MAPE 7.89%; $R^2$ 0.909; Acc. 0.95 |
| Virtual MC wall-clock | 0.46±0.05 s per 1000 UTM runs |

Full audited tables: `FINAL_FREEZE_MANIFEST.md` and `tex/tables/`.

## Citation

If you use this release, please cite the manuscript in `tex/main.tex` and the
open datasets:

- Vu et al., *Data in Brief* (2020), DOI `10.1016/j.dib.2020.106477`
- Marcos-Meson et al., *Materials* (2021), DOI `10.3390/ma14102642`

## License note

Code and synthetic artifacts follow this repository’s research license.
Third-party lab data retain their original Creative Commons terms (see
`datasets/DATA_MANIFEST.md`).
