# Engineering Structures manuscript revision log

**Target repo:** https://github.com/Cosmoto-jian/virtual-concrete-utm  
**Branch:** `cursor/es-manuscript-revision-62c7`  
**Base commit:** `7e13340`  
**Numeric source of truth:** `virtual_utm/research/PHASE4_PAPER_PACKAGE.md` (freeze `c99ecdc`)  
**Constraint:** zero fabricated data; frozen weights/datasets/figures/table **numbers** unchanged.

## Word count (this expansion)

| Quantity | Count |
| --- | ---: |
| Main text words (excl. abstract, input tables, bibliography) | **5,982** |
| `tex/main.tex` line count | 937 |
| Prior honesty draft (`a8d9cb4`) | ≈ 2,500 words / 442 lines |

Counting method: strip LaTeX comments; delete `\includegraphics`, `\input{tables/...}`, `\cite`, `\label`, `\ref`, and environments; count alphabetic tokens in the body after `\end{frontmatter}` and before `\bibliographystyle`. Tables live in separate files and are excluded by deleting `\input`.

## Item 1 expansion (this commit)

| Request | Action |
| --- | --- |
| Full journal paper ~6–8k words | Expanded Intro, new Related Work (4 subsections + gap), Methods (architecture, losses/weights, splits, smoother, adapters, metrics), Datasets/protocol, Results (every table/figure interpreted), Discussion (incl. threats to validity), Limitations, Conclusions, Reproducibility |
| Related work with verified refs only | Added OpenAlex-verified entries (see below); omitted unverifiable candidates |
| Methods reproducible from text | Sourced meso solver, ensemble dims, loss lambdas, adapter equations, MC protocol from repo files listed below |
| Keep honesty items 2–8 | Preserved; not undone |

## Checklist mapping (items 2–8 retained)

| # | Defect | Status |
| --- | --- | --- |
| 2 | Meso-GT = reduced solver; E3 consistency-only | Retained in abstract, §3.2, §5.5, captions, limitations |
| 3 | ABAQUS hours = literature estimates | Retained |
| 4 | In-size Vu not highly accurate; peak-error honesty | Retained + expanded interpretation |
| 5 | Table C non-monotonic; 4 draws | Retained + expanded |
| 6 | $f_{ck}$ MAE/coverage/envelope honesty | Retained in abstract/results/conclusions |
| 7 | Wide 95% UQ band | Retained + E2 FP/TN reading |
| 8 | Thermo architectural; smoother; tension $C^0$; weak size effect; ~79× vs PINN map; Xiong verified; Salazar removed | Retained |

## References added (metadata verified)

| Key | DOI | Verification source |
| --- | --- | --- |
| `BazantOh1983` | `10.1007/BF02486267` | OpenAlex |
| `Hillerborg1976` | `10.1016/0008-8846(76)90007-7` | OpenAlex |
| `Cusatis2003a` | `10.1061/(ASCE)0733-9399(2003)129:12(1439)` | OpenAlex |
| `Cusatis2003b` | `10.1061/(ASCE)0733-9399(2003)129:12(1449)` | OpenAlex |
| `Karniadakis2021` | `10.1038/s42254-021-00314-5` | OpenAlex |
| `Czarnecki2017` | `10.48550/arXiv.1706.04859` (NeurIPS 2017) | OpenAlex |
| `Xiong2026Mendeley` | `10.17632/92sspx9p93` | DataCite + Mendeley (prior commit) |

**Removed / not added:** Salazar completeness-only cite (not evidence for this study). Other DOI candidates that failed verification or were off-topic were omitted.

## Methodology details sourced from the repository

| Item | Source |
| --- | --- |
| Ensemble 5 × hidden 96, IN_DIM 6, N_GRID 64, RATE_SCALE 6 | `train_surrogate.py` |
| Loss weights $\lambda_{H^1}=0.8$, $H^2=0.25$, TV=0.25, $K_s=14$, Lap=6, $C^0$ anchor=280; $C^0$ internal weights | `h1_metrics.json` / `train_surrogate.py` |
| Tension frozen $C^0$; postpeak_smooth_passes=2 | `h1_metrics.json`, `train_meta.json` |
| Adapter $\varepsilon_{\mathrm{app}}$ + bedding; 55/45 gap split | `machine_coupled.py` |
| Material adapter gains, Gaussian damage bumps, bridge | `calibrate_sim2real.py` |
| Meso-GT = lattice fiber-bundle, 3-phase, continuum damage; LHS DB | `meso_solver.py`, `generate_database.py` |
| Evaluation seed 42; Virtual MC protocol | `FINAL_FREEZE_MANIFEST.md`, `run_virtual_augmentation_fck.py` |
| Weights MD5 `0170b8c0510199986d791d80a17f209c` | freeze manifest |

## Remaining scientific limitations

1. No laboratory-controlled $K_m$ snap-back campaign.
2. No measured ABAQUS wall-clock on the same hardware / meshes.
3. In-size Vu $R^2=0.398$ residual Sim-to-Real gap.
4. Ablation C needs more draws / nested CV.
5. Virtual envelope under-covers (~0.51–0.61).
6. Smoother vs Sobolev not separated in a released ablation.
7. Tension $H^1$ not performed; compression size-effect weak.
8. No experimental cross-validation of Vu cylinders vs GB/T 150 mm cube snap-back case.

## What was intentionally not changed

- Frozen `surrogateWeights.json` and MD5.
- Datasets and figure image binaries.
- Numeric cells inside all 12 tables (captions only clarified in the prior honesty commit).
