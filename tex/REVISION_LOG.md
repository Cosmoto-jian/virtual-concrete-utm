# Engineering Structures manuscript revision log

**Target repo:** https://github.com/Cosmoto-jian/virtual-concrete-utm  
**Base commit:** `7e13340`  
**Numeric source of truth:** `virtual_utm/research/PHASE4_PAPER_PACKAGE.md` (freeze `c99ecdc`)  
**Constraint:** zero fabricated data; frozen weights/datasets/figures/table **numbers** unchanged.

## Checklist mapping

| # | Defect | Change made | Files |
| --- | --- | --- | --- |
| 1 | Expand condensed MS; move Fig.0a/0b to methods; real author | Expanded `main.tex` into Introduction, Methodology (apparatus + meso + $H^1$ + adapter), Results/ablations with table discussion, Applicability, Applications, Discussion, Limitations, Conclusions. Figs 0a/0b now in §2.1 before results. Author set to **Jian Wang**, College of Civil Engineering and Architecture, Zhejiang University, Hangzhou, China. No invented co-authors. | `tex/main.tex` |
| 2 | Snap-back GT is reduced Meso-GT, not experiment / 3D FEM; Vu no $K_m$; E3 consistency-only | Abstract, §2.2, §5.1, Fig.5 caption, Limitations, and Conclusions redefine Meso-GT as this project's confinement-aware lattice fiber-bundle / 3-phase reduced solver. Explicit: not 3D meso-FEM, not lab $K_m$. Table E3 scoped as consistency-only; cube vs Vu cylinders not experimentally cross-validated. Softened table captions E0/E1/E3 accordingly (numbers untouched). | `tex/main.tex`, `tex/tables/table_e0.tex`, `table_e1.tex`, `table_e3.tex` |
| 3 | ABAQUS ~3 h / ~3000 h are literature estimates | Abstract, Introduction, §5.2, Table E5 caption, and Conclusions label ABAQUS timings as literature-typical estimates, not measured here. (E4 footnote already said so.) | `tex/main.tex`, `tex/tables/table_e5.tex` |
| 4 | In-size Vu not highly accurate; peak error honesty | Abstract + Ablation A prose: RMSE 10.789 MPa, $R^2=0.398$; peak error 3.79% worse than material-only 3.05%; cross-size RMSE 3.933 / $R^2=0.846$. Explicit “not highly accurate”. | `tex/main.tex` |
| 5 | Table C non-monotonic; 4 draws | New subsection discusses machine RMSE 9.513 ($K=3$) vs 10.574 ($K=20$) and warns against monotone few-shot claims. | `tex/main.tex` |
| 6 | $f_{ck}$ honesty (MAE, per-mix, coverage, envelope) | Abstract, §5.2, Discussion, Limitations, Conclusions report: K=3 Virtual MAE 4.39 vs Gaussian 4.68; K=5 Gaussian 4.22 beats Virtual 4.76; Virtual wins MAE only on F@$K=3$ and M@$K=5$; coverage 0.611/0.633 vs EN1990 0.856/0.811; full-curve coverage 0.510/0.613 (not nominal 90%). Unique point = full-curve envelope with coverage disclosed. | `tex/main.tex` |
| 7 | Wide 95% UQ band | §5.1 cites Table E1 $f_c=50$: mean 1254.5 vs 95% UB 3818.8 kN/mm; Table E2 95% UQ Acc 0.45 vs mean Acc 0.95 / FSR 0.00. Explains conservative coverage via band width. | `tex/main.tex` |
| 8a | Thermo 0.00% architectural | Stated in abstract, methodology, Ablation B, Limitations, Reproducibility. | `tex/main.tex` |
| 8b | 2-pass smoother; no smoother-vs-Sobolev ablation | §2.3 documents fixed 2-pass 3-point post-peak smoother at inference; states no released no-smoother ablation for $K_{m,\mathrm{crit}}$ attribution. | `tex/main.tex` |
| 8c | Tension frozen at $C^0$ | Stated in §2.3 and Limitations. | `tex/main.tex` |
| 8d | Vu cylinders vs 150 mm cube not experimentally cross-validated | Stated in §5.1 and Limitations. | `tex/main.tex` |
| 8e | Weak compression size effect 0.956–1.000 | Stated in §4 and Limitations. | `tex/main.tex` |
| 8f | “~79× serial slowdown” wording | Clarified: PINN phase map ≈0.52 s; serial Meso-GT equivalent ≈79× slower than that PINN phase map (not ABAQUS). | `tex/main.tex` |
| 8g | Xiong / Salazar references | Xiong bib updated from DataCite/Mendeley: **Feng Xiong**, verified title/DOI `10.17632/92sspx9p93`, cite key `Xiong2026Mendeley`. **Salazar** completeness-only citation removed from manuscript and bibliography (dataset exists but is not evidence used in this study). All remaining `\cite` keys resolve. | `tex/references.bib`, `tex/main.tex` |

## Methodology details sourced from code/reports (not invented)

| Item | Source |
| --- | --- |
| Ensemble 5 × hidden 96, IN_DIM 6, N_GRID 64 | `train_surrogate.py` |
| Loss weights $\lambda_{H^1}=0.8$, $H^2=0.25$, TV=0.25, $K_s=14$, Lap=6, $C^0$ anchor=280 | `h1_metrics.json` / `train_surrogate.py` |
| Tension frozen $C^0$; postpeak_smooth_passes=2 | `h1_metrics.json`, `train_meta.json` |
| Adapter $\varepsilon_{\mathrm{app}}=\varepsilon_s+\varepsilon_{\mathrm{bedding}}+\sigma A/(K_m 1000 L)$ | `machine_coupled.py` |
| Meso-GT = lattice fiber-bundle, 3-phase, continuum damage | `meso_solver.py` docstring |
| Evaluation seed 42 | `FINAL_FREEZE_MANIFEST.md`, Phase-4 scripts |
| Weights MD5 `0170b8c0510199986d791d80a17f209c` | freeze manifest |

## Remaining scientific limitations (honest; need new experiments for closure)

1. No laboratory-controlled $K_m$ snap-back campaign (Vu does not publish $K_m$).
2. No measured ABAQUS wall-clock on the same hardware / meshes.
3. In-size Vu $R^2=0.398$ indicates residual Sim-to-Real gap.
4. Ablation C needs more draws / nested CV before claiming sample-efficiency optima.
5. Virtual full-curve envelope under-covers (~0.51–0.61); calibration of residual noise / UQ is open.
6. Smoother vs Sobolev contribution to $K_{m,\mathrm{crit}}$ not separated in a released ablation.
7. Tension $H^1$ fine-tune not performed; compression size-effect weak on current grid.
8. Experimental cross-validation between Vu cylinder geometry and GB/T 150 mm cube snap-back case not available.

## What was intentionally not changed

- Frozen `surrogateWeights.json` and MD5.
- Datasets and figure image binaries.
- Numeric cells inside all 12 tables (only selected captions clarified).
