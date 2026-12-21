# Phase 4 Paper Package — Virtual UTM + Sim-to-Real Meso-PINN

Publication-ready tables, citations, and reproducibility commands for Phases 2–4.
All numeric values below (except the explicitly labelled \(C^0\) column of Table~E0) are **verified outputs** of the single unified **\(H^1\) Sobolev Meso-PINN** weights in `src/sim/surrogateWeights.json` (seed 42); nothing is fabricated or smoothed. Round~1 audit: `research/REVIEW_AUDIT_LOG.md`.

## Dataset citations (open access)

| Dataset | DOI | License | Role |
| --- | --- | --- | --- |
| Vu, Weiss, Plé, Amitrano (2020), *Data in Brief* | `10.17632/vy8prn3dfg.1` (paper `10.1016/j.dib.2020.106477`) | CC BY 4.0 | Uniaxial compression curves + size effect (primary Sim-to-Real) |
| Marcos-Meson et al. (2021), *Materials* | `10.17632/tjxp7njgt2` (paper `10.3390/ma14102642`) | CC BY-NC 3.0 | Notched-cube CMOD tension (SFRC OOD adaptation) |
| Xiong et al. (2026), *TUST* | `10.17632/92sspx9p93` | CC BY 4.0 | Plain-concrete direct-tension peak check |
| Salazar et al. (2023) (related meso / fracture resource) | `10.17632/vgdwk4yn5j` | — | Cited for completeness in the broader open-data landscape |

Curated offline benchmark: `research/phase3_sim2real/real_lab_benchmark.json`.

---

## Ablation A — Virtual-machine coupling (physical LVDT strain axis)

All four tiers evaluated on the **same held-out blind splits** of Vu et al. (2020), matching stress on the laboratory LVDT strain axis (zero leakage).

### Table A1. In-size `40×80 mm` (K=5 calibration → 13 blind)

```latex
\begin{table}[t]
\centering
\caption{Ablation A --- Vu et al.\ (2020) $40\times80$\,mm in-size blind test (physical LVDT strain axis).}
\label{tab:ablationA_insize}
\begin{tabular}{lrrrrrr}
\toprule
Model & RMSE (MPa) & $R^2$ & Peak err (\%) & Peak-strain err (\%) & UQ cov.\ (\%) & Thermo (\%) \\
\midrule
Analytical (GB/Hognestad) & 12.055 & 0.237 & 0.00 & 113.81 & --- & 0.00 \\
Zero-Shot Meso-PINN & 24.114 & $-1.700$ & 25.69 & 55.81 & 5.50 & 0.00 \\
Few-Shot Material-Only & 18.107 & $-0.486$ & 3.05 & 65.30 & 63.05 & 0.00 \\
Few-Shot Machine-Coupled & \textbf{10.789} & \textbf{0.398} & 3.79 & \textbf{31.81} & \textbf{89.63} & \textbf{0.00} \\
\bottomrule
\end{tabular}
\end{table}
```

### Table A2. Cross-size `110×220` & `160×320` (calibrate on 40+70)

```latex
\begin{table}[t]
\centering
\caption{Ablation A --- Vu et al.\ (2020) cross-size blind generalization.}
\label{tab:ablationA_cross}
\begin{tabular}{lrrrrrr}
\toprule
Model & RMSE (MPa) & $R^2$ & Peak err (\%) & Peak-strain err (\%) & UQ cov.\ (\%) & Thermo (\%) \\
\midrule
Analytical & 10.592 & 0.194 & 0.00 & 41.33 & --- & 0.00 \\
Zero-Shot Meso-PINN & 14.037 & $-0.580$ & 26.38 & 22.04 & 2.52 & 0.00 \\
Few-Shot Material-Only & 7.239 & 0.568 & 8.64 & 40.66 & 100.00 & 0.00 \\
Few-Shot Machine-Coupled & \textbf{3.933} & \textbf{0.846} & \textbf{2.71} & \textbf{12.84} & \textbf{100.00} & \textbf{0.00} \\
\bottomrule
\end{tabular}
\end{table}
```

**OOD honesty checks**

- Marcos-Meson SFRC CMOD (K=3 → 7 blind): Zero-Shot RMSE \(0.755\) MPa; Few-Shot + bridge RMSE \(0.647\) MPa (domain gap remains; machine coupling N/A).
- Xiong plain direct tension: lab peaks \(2.39\)–\(3.56\) MPa; Zero-Shot PINN peaks \(2.17\)–\(2.88\) MPa (\(53.8\%\) in lab range).

---

## Ablation B — Physics-constraint guardrail (Phase 2 meso held-out)

```latex
\begin{table}[t]
\centering
\caption{Ablation B --- Unconstrained MLP ensemble vs physics-constrained Meso-PINN on the Phase~2 meso-scale held-out set.}
\label{tab:ablationB}
\begin{tabular}{llrrrrr}
\toprule
Model & Mode & RMSE (MPa) & $R^2$ & Peak err (\%) & UQ cov.\ (\%) & Thermo viol.\ (\%) \\
\midrule
Unconstrained MLP & Compression & 7.685 & 0.567 & 18.27 & 53.20 & 100.00 \\
Physics Meso-PINN ($H^1$) & Compression & \textbf{1.129} & \textbf{0.987} & \textbf{3.03} & 94.35 & \textbf{0.00} \\
Unconstrained MLP & Tension & 0.357 & 0.112 & 9.75 & 63.76 & 100.00 \\
Physics Meso-PINN ($H^1$) & Tension & \textbf{0.090} & \textbf{0.949} & \textbf{2.25} & 96.80 & \textbf{0.00} \\
\bottomrule
\end{tabular}
\end{table}
```

OOD \(f_{cu}\) inflation: unconstrained thermo violation \(100\%\); physics-constrained \(H^1\) \(0.00\%\).

---

## Ablation C — Few-shot sample efficiency (Vu `40×80`, mean ± std over 4 draws)

```latex
\begin{table}[t]
\centering
\caption{Ablation C --- Sample-efficiency sweep on Vu $40\times80$\,mm held-out blind tests (mean$\pm$std over 4 random $K$-shot draws).}
\label{tab:ablationC}
\begin{tabular}{lrrrr}
\toprule
$K$ & Material RMSE & Machine RMSE & Material UQ cov.\ (\%) & Machine UQ cov.\ (\%) \\
\midrule
0 & $24.580\pm0.000$ & $24.580\pm0.000$ & $5.11\pm0.00$ & $5.11\pm0.00$ \\
1 & $17.919\pm1.188$ & $10.273\pm0.827$ & $59.05\pm11.55$ & $60.08\pm24.47$ \\
3 & $17.623\pm0.551$ & $9.513\pm1.031$ & $67.97\pm2.45$ & $90.60\pm5.90$ \\
5 & $17.711\pm0.841$ & $9.714\pm0.832$ & $56.71\pm3.44$ & $89.96\pm7.22$ \\
10 & $17.371\pm0.528$ & $9.947\pm1.086$ & $58.52\pm3.54$ & $89.67\pm4.54$ \\
20 & $18.925\pm2.334$ & $10.574\pm2.295$ & $56.13\pm7.19$ & $89.90\pm8.16$ \\
\bottomrule
\end{tabular}
\end{table}
```

Full JSON (including peak-error mean±std and thermo \(0.00\%\)): `research/phase4/phase4_ablation_report.json` → `ablation_C`.

---

## Applicability Domain, Validity Envelope & Limitations

This section demarcates **in-domain** use of the virtual UTM + Meso-PINN + machine-coupled Sim-to-Real stack versus regimes that require additional physics (OOD).

### Table D1. Applicability envelope (reviewer-facing)

```latex
\begin{table}[t]
\centering
\caption{Applicability domain, validity envelope, and explicit exclusions for the virtual UTM / Meso-PINN / machine-coupled Sim-to-Real framework.}
\label{tab:applicability}
\begin{tabular}{p{3.2cm}p{11.2cm}}
\toprule
Axis & Envelope / statement \\
\midrule
Strength \& mix &
Normal-weight plain concrete grades $\approx$ C20--C70.
Experimentally anchored on Vu et al.\ (2020) cylinder peaks $28.8$--$71.3$\,MPa
and Xiong et al.\ (2026) plain direct-tension peaks $2.39$--$3.56$\,MPa. \\
Geometry \& size effect &
Cylinders $40\times80$ to $160\times320$\,mm and cubes $100$--$150$\,mm;
validated by in-size and cross-size blind transfers (Ablation~A). \\
Loading regime &
Quasi-static monotonic (and scripted cyclic) uniaxial compression / direct-tension CMOD
at strain rates $<10^{-3}$\,s$^{-1}$.
\textbf{Excluded:} dynamic/impact SHPB, active triaxial confinement, creep/shrinkage, high-temperature fire. \\
Material class &
\textbf{In-domain:} plain concrete.
\textbf{OOD:} steel-fibre-reinforced concrete (SFRC) post-cracking fibre bridging
(Marcos-Meson 2021 CMOD benchmark: peak/UQ partially captured; residual plateau needs a dedicated fibre basis). \\
Machine interface &
Validated frame compliance $K_m$ (kN/mm), platen bedding $\varepsilon_{\mathrm{bedding}}$,
and end friction $\mu\in[0.02,0.45]$ (parametric sweeps, Fig.~4). \\
Thermodynamic guardrail &
Physics-constrained Meso-PINN enforces $\sigma(0)=0$, monotone damage $D$, non-negative dissipation;
reported thermodynamic violation on constrained blind/sweep grids: $0.00\%$. \\
\bottomrule
\end{tabular}
\end{table}
```

**Limitations (plain language).** Predictions outside the strength/geometry/rate envelopes above, under multi-axial confinement, impact rates, long-term rheology, fire, or fibre-bridging SFRC tails should not be treated as validated without additional calibration or model extensions.

---

## Parametric sweeps (scientific evidence lock-down)

Reproducible script: `python3 research/phase4/run_parametric_sweeps.py`  
Raw tables: `research/phase4/sweeps/*.csv` · Summary: `research/phase4/parametric_sweep_report.json` · Figure: `fig4_parametric_sweep`.

### Table D2. Sweep summary (verified)

```latex
\begin{table}[t]
\centering
\caption{Parametric sweep summary (deterministic Meso-PINN surrogate, seed 42).}
\label{tab:parametric}
\begin{tabular}{llrr}
\toprule
Panel & Sweep & Thermo OK & Key quantitative finding \\
\midrule
(a) & $\varphi_{\mathrm{agg}}\times\alpha_{\mathrm{ITZ}}$ ($6\times6=36$) & $36/36$ &
$f_c\in[36.30,47.27]$\,MPa on the grid; \textbf{0} thermodynamic violations. \\
(b) & $\mu\in\{0.02,0.10,0.20,0.35,0.50\}$ & $5/5$ &
Peak gain vs $\mu{=}0.02$: $+0\%/+8.5\%/+16.4\%/+24.3\%/+30.1\%$ (confinement). \\
(c) & $L\in\{40,70,100,150,200\}$ mm (C+T) & $10/10$ &
Compression peaks normalized to $L{=}150$: $0.956$--$1.000$; tension $0.957$--$1.168$ (Ba\v{z}ant Type-2 trend plotted). \\
(d) & $K_m\in\{50,150,500,2000,\infty\}$ kN/mm (Vu-like $40\times80$) & $5/5$ &
Apparent LVDT peak strain shift vs specimen: $+700\%/+269\%/+117\%/+69\%/+0\%$. \\
\midrule
Total & All sweep evaluations & \textbf{56/56} & \textbf{0.00\%} thermodynamic violation. \\
\bottomrule
\end{tabular}
\end{table}
```

---

## Reproducibility commands

```bash
# Phase 2 — meso DB + Meso-PINN train/eval (frozen weights in src/sim/surrogateWeights.json)
python3 research/meso_db/generate_database.py
python3 research/surrogate/train_surrogate.py
python3 research/eval/benchmark_phase2.py

# Phase 3 — real-lab ingest + material-only few-shot
python3 research/phase3_sim2real/fetch_real_data.py
python3 research/phase3_sim2real/calibrate_sim2real.py

# Phase 4 — machine-coupled ablations + figures + parametric sweeps + snap-back
python3 research/phase4/run_ablations.py
python3 research/phase4/make_figures.py
python3 research/phase4/run_parametric_sweeps.py
python3 research/phase4/run_snapback_verification.py
python3 research/phase4/run_virtual_augmentation_fck.py

# LaTeX table syntax audit (Round 1)
python3 research/phase4/latex_table_audit.py

# Browser parity + publication white captures
npm test && npm run build
npx vite preview --host 127.0.0.1 --port 4173
node scripts/capture-phase4.mjs
node scripts/capture-fig0-white.mjs   # ?bg=white&clean=1
```

## Figures

| Figure | Path |
| --- | --- |
| Fig. 0a UTM white compression | `research/figures/fig0_utm_white_compression.png` |
| Fig. 0b UTM white tension | `research/figures/fig0_utm_white_tension.png` |
| Fig. 1 Synthetic meso benchmark | `research/figures/fig1_synthetic_benchmark.png` (+ `.pdf`) |
| Fig. 2 Sim-to-Real blind curves | `research/figures/fig2_sim2real_curves.png` (+ `.pdf`) |
| Fig. 3 Sample efficiency + physics | `research/figures/fig3_sample_efficiency_ablation.png` (+ `.pdf`) |
| Fig. 4 Parametric sweeps | `research/figures/fig4_parametric_sweep.png` (+ `.pdf`/`.svg`) |
| Fig. 5 Snap-back verification | `research/figures/fig5_snapback_verification.png` (+ `.pdf`/`.svg`) |
| Fig. 6 Virtual MC \(f_{ck}\) augmentation | `research/figures/fig6_virtual_augmentation_fck.png` (+ `.pdf`/`.svg`) |
| UI screenshot (machine-coupled) | `/opt/cursor/artifacts/ui_phase4_compression_aligned.png` |

Artifact mirrors: `/opt/cursor/artifacts/fig{0,1,2,3,4,5,6}_*.png`.

**Studio White mode:** UI toggle `白底出图 / Studio White` and URL `?bg=white&clean=1` (pure `#FFFFFF` scene + HUD chrome hidden).

---

## Section 5 — Verifiable Engineering Application (Snap-Back Safety-Window Design & Ground-Truth Verification)

Target outlet: *Engineering Structures* (Elsevier Q1).  
Experiment: **Snap-Back Brittle Instability Safety-Window Phase Diagram & Independent Ground-Truth Verification**.  
All numbers below are **exact outputs** of `python3 research/phase4/run_snapback_verification.py` (seed 42). No fabricated values.

### 5.1 Exact mechanical governing criterion

Specimen (area \(A\) [mm\(^2\)], gauge length \(L\) [mm]) in series with testing-frame stiffness \(K_m\) [kN/mm]:

\[
\delta_{\mathrm{tot}}(\varepsilon_s)
= L\,\varepsilon_s + \frac{A\,\sigma(\varepsilon_s)}{1000\,K_m}
\quad\text{[mm]}.
\]

On the post-peak softening branch (\(\varepsilon_s>\varepsilon_{\mathrm{peak}}\), \(\mathrm{d}\sigma/\mathrm{d}\varepsilon_s<0\)):

\[
\frac{\mathrm{d}\delta_{\mathrm{tot}}}{\mathrm{d}\varepsilon_s}
= L\left(1-\frac{|K_s^{\mathrm{post}}(\varepsilon_s)|}{K_m}\right),
\qquad
K_s^{\mathrm{post}}(\varepsilon_s)=\frac{A}{L}\frac{1}{1000}\frac{\mathrm{d}\sigma}{\mathrm{d}\varepsilon_s}.
\]

**Snap-back instability criterion** (Bažant \& Cedolin 1991; Rokugo et al.\ 1986):

\[
\text{snap-back}
\iff
\exists\,\varepsilon_s>\varepsilon_{\mathrm{peak}}:\;\Delta\delta_{\mathrm{tot}}<0
\iff
K_m < K_{m,\mathrm{crit}}
\equiv
\max_{\varepsilon_s>\varepsilon_{\mathrm{peak}}}
\left|\frac{A}{L}\frac{1}{1000}\frac{\mathrm{d}\sigma}{\mathrm{d}\varepsilon_s}\right|.
\]

**Identical discrete forward stencil** (used for Meso-PINN and independent Meso-GT):

\[
\begin{aligned}
\Delta\varepsilon_i&=\varepsilon_{i+1}-\varepsilon_i,\quad
\Delta\sigma_i=\sigma_{i+1}-\sigma_i,\\
K_{s,i}&=\frac{A}{L}\frac{1}{1000}\frac{\Delta\sigma_i}{\Delta\varepsilon_i},\\
\Delta\delta_{\mathrm{tot},i}&=L\Delta\varepsilon_i+\frac{A\Delta\sigma_i}{1000\,K_m},\\
K_{m,\mathrm{crit}}&=\max\{-K_{s,i}:K_{s,i}<0\}.
\end{aligned}
\]

Algebraic (\(K_m<K_{m,\mathrm{crit}}\)) and geometric (\(\min\Delta\delta_{\mathrm{tot}}<0\), with \(10^{-12}\) absolute tolerance on \(\Delta\delta\)) statements are asserted equivalent on every probed point: **0 mismatches** across the phase map and all GT curves.

**UQ formula (documented):** primary \(\bar{K}_{m,\mathrm{crit}}\) from the 5-member **ensemble-mean** \(\sigma(\varepsilon)\); member-wise \(K_{m,\mathrm{crit}}^{(k)}\) give population std \(s\); conservative design boundary
\(K_{m,\mathrm{crit}}^{95\%}=\bar{K}_{m,\mathrm{crit}}+1.96\,s\).

**Primary geometry:** GB/T 50081 cube \(150\) mm, \(A=22{,}500\) mm\(^2\), \(L=150\) mm (\(A/L=150\)). Size-scaling tables also report \(100\) mm cube and cylinders \(40\times80\), \(110\times220\) (raw CSV: `research/phase4/snapback/size_scaling_Km_crit.csv`). Material encoding uses rigid-frame \(K_m=5000\) kN/mm so soft-machine contamination of \(\sigma(\varepsilon)\) is excluded. Strength axis \(f_c\) is the **ensemble-mean peak** ( \(f_{cu}\) inverted); Meso-GT uses an independent \(f_{cu}\) inversion to the same peak target (zero circularity).

**Runtime:** full \(46\times50=2300\)-point PINN phase map wall-clock \(\approx0.52\) s; independent Meso-GT \(\approx18.0\) ms/run \(\Rightarrow\) serial equivalent \(\approx79\times\) slower than the PINN phase map.

### Table E0. \(C^0\) Stress-Only vs \(H^1\) Sobolev-Regularized Meso-PINN for Snap-Back Prediction

Flagship methodology ablation for *Engineering Structures*: Fig.~5(c) of the \(C^0\) baseline exposed \(\sim0.5$–$1.0\)\,MPa high-frequency sawteeth that inflate \(\max|\mathrm{d}\sigma/\mathrm{d}\varepsilon|\) by \(\sim4\times\). The \(H^1\) upgrade adds Sobolev first-derivative + mild \(H^2\)/Laplacian + steepest-slope (\(K_s\)) losses under a strong \(C^0\) stress-curve anchor, with a fixed 2-pass 3-point post-peak smoother in the exported Python/TS forward pass (`tanh` MLP; tension frozen at \(C^0\)).

```latex
\begin{table}[t]
\centering
\caption{$C^0$ stress-only vs $H^1$ Sobolev-regularized Meso-PINN for snap-back
prediction (identical forward stencil; seed 42; independent Meso-GT).
Thermodynamic violation rate is architectural ($0.00\%$ on held-out + 56 sweep points).}
\label{tab:E0}
\begin{tabular}{lrr}
\toprule
Metric & $C^0$ stress-only & $H^1$ Sobolev \\
\midrule
Phase-2 Comp.\ $R^2$ / RMSE [MPa] & $0.9893$ / $1.073$ & $0.9869$ / $1.129$ \\
Phase-2 Tens.\ $R^2$ / RMSE [MPa] & $0.9487$ / $0.090$ & $0.9487$ / $0.090$ \\
Thermo.\ violation (held-out + 56 sweeps) & $0.00\%$ & $0.00\%$ \\
\midrule
$K_{m,\mathrm{crit}}$ MAE [kN/mm] & $3480.2$ & $63.6$ \\
$K_{m,\mathrm{crit}}$ MAPE [\%] & $309.1$ & $7.89$ \\
$K_{m,\mathrm{crit}}$ $R^2$ & $-156.82$ & $0.909$ \\
PINN-boundary straddling Acc.\ (mean) & $0.50$ & $0.95$ \\
PINN-boundary $95\%$ UQ FSR & $0.00$ & $0.00$ \\
\bottomrule
\end{tabular}
\end{table}
```

**Takeaway.** \(C^0\) stress MSE alone is **insufficient** for structural-instability prediction: MAPE \(309\%\) and negative \(R^2\) on \(K_{m,\mathrm{crit}}\) despite excellent stress \(R^2\). \(H^1\) derivative consistency recovers MAPE \(7.89\%\), positive \(R^2=0.909\), and \(95\%\) mean-boundary straddling accuracy while preserving thermo \(0.00\%\) and Comp.\ \(R^2\geq0.985\).

### Table E1. Critical stiffness parity (C25–C65, independent Meso-GT)

```latex
\begin{table}[t]
\centering
\caption{Critical frame stiffness parity on GB/T $150$\,mm cubes
($H^1$ Sobolev Meso-PINN).
Meso-PINN $\bar{K}_{m,\mathrm{crit}}$ vs independent Phase-2 Meso-GT
(peak-matched $f_c$; identical forward stencil; seed 42).}
\label{tab:E1}
\begin{tabular}{rrrrrr}
\toprule
$f_c$ [MPa] & $\bar{K}_{m,\mathrm{crit}}^{\mathrm{PINN}}$ & $K_{m,\mathrm{crit}}^{95\%}$ & $K_{m,\mathrm{crit}}^{\mathrm{Meso\text{-}GT}}$ & Abs.\ err.\ & Ratio \\
 & [kN/mm] & [kN/mm] & [kN/mm] & [kN/mm] & PINN/GT \\
\midrule
25 & 837.2 & 2319.2 & 655.6 & 181.5 & 1.28 \\
30 & 930.3 & 2640.9 & 793.4 & 137.0 & 1.17 \\
35 & 1004.1 & 2927.3 & 916.6 & 87.5 & 1.10 \\
40 & 1067.2 & 3657.1 & 1028.1 & 39.1 & 1.04 \\
45 & 1134.1 & 3977.2 & 1170.8 & 36.8 & 0.97 \\
50 & 1254.5 & 3818.8 & 1254.4 & 0.1 & 1.00 \\
55 & 1380.4 & 4162.2 & 1379.8 & 0.6 & 1.00 \\
65 & 1632.8 & 4809.7 & 1606.9 & 25.9 & 1.02 \\
\midrule
\multicolumn{6}{l}{MAE $=63.6$\,kN/mm;\quad MAPE $=7.89\%$;\quad $R^2=0.909$;} \\
\multicolumn{6}{l}{$95\%$ UQ brackets GT: $100\%$;\quad GT $\le K^{95\%}$ (conservative coverage): $100\%$.} \\
\bottomrule
\end{tabular}
\end{table}
```

**Honest interpretation.** After \(H^1\) Sobolev fine-tune, Meso-PINN \(\bar{K}_{m,\mathrm{crit}}\) tracks independent Meso-GT within \(\sim1.0$–$1.3\times\) (MAPE \(7.89\%\), \(R^2=0.909\)). Mild residual overestimation at low \(f_c\) remains **conservative** for safety design. The \(95\%\) UQ upper boundary covers every GT point (100\% conservative coverage). Panel~(b) of Fig.~5 now sits near the 1:1 line; Panel~(c) shows a smooth PINN post-peak tangent hugging Meso-GT.

### Table E2. Boundary-straddling classification & False-Safe rate

```latex
\begin{table}[t]
\centering
\caption{Twenty-point straddling benchmarks (5 grades $\times$ $\{0.75,0.90,1.10,1.35\}\times K_{\mathrm{crit}}$)
after $H^1$ upgrade.
Positive class $=$ Snap-Back. False-Safe $=$ predict Stable when Meso-GT snaps (FN/true-snap).}
\label{tab:E2}
\begin{tabular}{llrrrrrrrr}
\toprule
Boundary straddled & Classifier & TP & FP & TN & FN & Acc.\ & Prec.\ & Rec.\ & FSR \\
\midrule
PINN $\bar{K}_{m,\mathrm{crit}}$ & Mean & 9 & 1 & 10 & 0 & \textbf{0.95} & 0.90 & 1.00 & \textbf{0.00} \\
PINN $\bar{K}_{m,\mathrm{crit}}$ & $95\%$ UQ & 9 & 11 & 0 & 0 & 0.45 & 0.45 & 1.00 & \textbf{0.00} \\
Meso-GT $K_{m,\mathrm{crit}}$ & Mean & 10 & 1 & 9 & 0 & \textbf{0.95} & 0.91 & 1.00 & \textbf{0.00} \\
Meso-GT $K_{m,\mathrm{crit}}$ & $95\%$ UQ & 10 & 10 & 0 & 0 & 0.50 & 0.50 & 1.00 & \textbf{0.00} \\
\bottomrule
\end{tabular}
\end{table}
```

**Honest interpretation.** Mean-boundary straddling accuracy jumps from \(50\%\) (\(C^0\)) to \(95\%\) (\(H^1\)) with **False-Safe rate identically zero**. The \(95\%\) UQ classifier remains intentionally conservative (Recall $=1$, FSR $=0$, more false alarms): suitable as a design envelope, not a sharp decision boundary.

### Table E3. Vu et al.\ (2020) empirical post-peak cross-check

```latex
\begin{table}[t]
\centering
\caption{Vu et al.\ (2020) empirical steepest post-peak tangent
$K_{s,\mathrm{obs}}^{\mathrm{post}}=\max|\tfrac{A}{L}\tfrac{1}{1000}\tfrac{\Delta\sigma}{\Delta\varepsilon}|$
vs Phase-4 $K_m^{\mathrm{eff}}=600$\,kN/mm and $H^1$ Meso-PINN $\bar{K}_{m,\mathrm{crit}}(f_c)$.
\textbf{Scope note:} Vu et al.\ did \emph{not} publish the hydraulic press nominal $K_m$;
this table is an empirical consistency cross-check only. Controlled-stiffness ground truth
is the independent Meso-GT solver (Tables~E1--E2).}
\label{tab:E3}
\begin{tabular}{lrrrrr}
\toprule
Size & $n$ & Full soft.\ & $\langle K_{s,\mathrm{obs}}^{\mathrm{post}}\rangle$ & $\max K_{s,\mathrm{obs}}$ & $\langle\bar{K}_{m,\mathrm{crit}}^{\mathrm{PINN}}\rangle$ \\
 & & & [kN/mm] & [kN/mm] & [kN/mm] \\
\midrule
$40\times80$ & 18 & 18/18 & 45.8 & 185.2 & 151.4 \\
$110\times220$ & 12 & 0/12 & 660.0 & 1703.7 & 402.8 \\
$160\times320$ & 12 & 0/12 & 1222.1 & 2233.0 & 506.0 \\
\bottomrule
\end{tabular}
\end{table}
```

Only \(40\times80\) cylinders have deep post-peak tails (\(\sigma_{\mathrm{end}}/\sigma_{\mathrm{peak}}<0.25\)). Larger sizes truncate near mid-peak, so \(K_{s,\mathrm{obs}}\) is a lower-bound indicator of softening demand. Observed \(K_{s,\mathrm{obs}}\) and PINN \(K_{m,\mathrm{crit}}\) both increase with \(A/L\) and specimen scale, consistent with the series-spring theory, while absolute Vu \(K_m\) remains unpublished.

### Limitations (explicit)

1. Residual low-\(f_c\) overestimation of \(K_{m,\mathrm{crit}}\) remains \(\sim1.1$–$1.3\times\) Meso-GT; the \(95\%\) UQ boundary is still the recommended **conservative** design envelope.
2. Vu (2020) provides no published \(K_m\); real-data overlay is consistency-only.
3. Criterion excludes dynamic SHPB, active confinement, creep, and fire (Applicability Domain, Table~D1).
4. SFRC post-cracking plateaus remain OOD (Marcos-Meson).

### Reproducibility (Experiment 2)

```bash
python3 research/phase4/run_snapback_verification.py
# raw tables: research/phase4/snapback/*.csv
# summary:   research/phase4/snapback_report.json
# figure:    research/figures/fig5_snapback_verification.{png,pdf,svg}
```

---

## Section 5.2 — Verifiable Few-Shot Virtual Monte Carlo Augmentation for \(f_{ck}\) & Full-Curve Reliability Envelope

**Goal.** Given only \(K\in\{3,5\}\) real laboratory curves from a large Vu et al.\ (2020) batch, estimate the batch characteristic strength \(f_{ck}\) and a full stress–strain 5%–95% reliability envelope, then score against the **full-batch empirical Ground Truth** (all \(N\) real peaks / curves). Seed \(42\); \(30\) blind draws per batch; \(1000\) Virtual UTM Monte Carlo trajectories per draw. All numbers below are exact outputs of `python3 research/phase4/run_virtual_augmentation_fck.py`.

### Real large-sample batches (Vu 2020 Mendeley `vy8prn3dfg`, \(40\times80\) mm, batch B1)

| Mix | \(N\) | \(\bar f\) [MPa] | \(s\) [MPa] | \(f_{ck,\mathrm{true}}\) emp.\ 5% [MPa] | Gaussian \(\bar f-1.645s\) [MPa] |
| --- | ---: | ---: | ---: | ---: | ---: |
| C | **44** | 39.35 | 4.76 | **33.26** | 31.51 |
| F | **46** | 56.42 | 7.88 | **42.95** | 43.45 |
| M | **44** | 49.13 | 6.57 | **41.39** | 38.32 |

\(f_{ck,\mathrm{true}}\) ≔ empirical 5th percentile of **all** \(N\) real peak stresses (Eurocode 2 / GB 50010-style population characteristic). Raw curves: `research/phase3_sim2real/_raw_cache/vu_full_40mm/`.

### Estimators compared (strict held-out)

1. **Traditional small-sample frequentist** from \(K\) peaks only:
   - Gaussian: \(\hat f_{ck}=\bar f_K-1.645\,s_K\)
   - EN 1990 Annex D / ISO 12491 (unknown \(\sigma\), 5% fractile, 75% conf.): \(\hat f_{ck}=\bar f_K-k_n(K)\,s_K\) with \(k_n(3)=3.37\), \(k_n(5)=2.33\)
2. **Proposed Virtual UTM**: machine-coupled few-shot calibration of the \(H^1\) Meso-PINN on the same \(K\) curves only, then \(1000\times\) Virtual UTM Monte Carlo sampling meso variability (\(\varphi_{\mathrm{agg}}\), \(\alpha_{\mathrm{ITZ}}\), \(\mu\), \(f_{cu}\)) + calibrated residual noise; \(\hat f_{ck,\mathrm{virt}}\) ≔ 5th percentile of the \(1000\) virtual peaks. Thermodynamic violation on all MC trajectories: **\(0.00\%\)**.

### Table E4. Application 5.2 — Traditional vs Virtual UTM \(f_{ck}\) (pooled over 3 mixes × 30 draws)

```latex
\begin{table}[t]
\centering
\caption{Application 5.2 --- few-shot $f_{ck}$ estimation on Vu et al.\ (2020)
$40\times80$\,mm B1 batches (mixes C/F/M; $N=44/46/44$).
Metrics pooled over $3\times30=90$ blind draws (seed 42).
Ground truth $=$ empirical 5\% peak percentile of the full batch.
\textbf{Honest winners:} Virtual UTM wins MAE/RMSE vs EN\,1990 at $K=3$;
at $K=5$ the large-sample Gaussian ($1.645s$) wins MAE while Virtual still
beats EN\,1990. EN\,1990 retains the highest conservative coverage (most
negative bias). Traditional peak-only formulas cannot produce a full-curve
envelope; Virtual band coverage of held-out curves is reported honestly.}
\label{tab:E4}
\begin{tabular}{llrrrrr}
\toprule
$K$ & Estimator & MAE & RMSE & Bias & Std($\hat f_{ck}$) & Cov.\ \\
 & & [MPa] & [MPa] & [MPa] & [MPa] & (bound$\le f_{ck,\mathrm{true}}$) \\
\midrule
3 & Trad.\ Gaussian $1.645s$ & 4.68 & 5.88 & $-0.48$ & 7.63 & 0.622 \\
3 & Trad.\ EN\,1990 $k_n=3.37$ & 11.54 & 14.27 & $-10.50$ & 10.15 & \textbf{0.856} \\
3 & Virtual UTM ($1000\times$) & \textbf{4.39} & \textbf{5.70} & $-0.82$ & 7.78 & 0.611 \\
\midrule
5 & Trad.\ Gaussian $1.645s$ & \textbf{4.22} & \textbf{5.24} & $-0.61$ & 7.10 & 0.622 \\
5 & Trad.\ EN\,1990 $k_n=2.33$ & 6.65 & 7.83 & $-4.79$ & 7.40 & \textbf{0.811} \\
5 & Virtual UTM ($1000\times$) & 4.76 & 6.00 & $-1.08$ & 7.87 & 0.633 \\
\bottomrule
\end{tabular}

\vspace{0.4em}
{\footnotesize
Variance reduction of Virtual vs EN\,1990 estimator: $+41.3\%$ at $K=3$, $-13.1\%$ at $K=5$
(negative $=$ EN\,1990 more tightly clustered, but with large negative bias).
Full-curve Virtual 5--95\% band: held-out pointwise coverage
$0.510\pm0.139$ ($K=3$), $0.613\pm0.124$ ($K=5$);
pinball losses (q05/q50/q95) $=5.34/5.13/5.43$ ($K=3$), $3.90/4.86/4.61$ ($K=5$)\,MPa.
MC wall-clock for $1000$ Virtual UTM runs: $0.46\pm0.05$\,s (thermo violation $0.00\%$);
estimated $1000\times$ 3D meso-FEM (ABAQUS) $\approx 3000$\,h at $\sim3$\,h/run (literature-typical workstation estimate, not measured here).
}
\end{table}
```

**Per-mix MAE honesty note.** Virtual wins MAE on mix F at \(K=3\) and mix M at \(K=5\); Gaussian \(1.645s\) wins the other four mix\(\times K\) cells; EN 1990 never wins MAE (always most conservative). Raw draw CSV: `research/phase4/augmentation/fck_blind_draws.csv`.

### Fig. 6

`research/figures/fig6_virtual_augmentation_fck.{png,pdf,svg}` (pure white `#FFFFFF`, 300 DPI) — panels: (a) Virtual 5%–95% full-curve envelope vs \(K=5\) calibration + held-out real curves; (b) \(\hat f_{ck}\) stability across 30 draws \(\times\) 3 mixes; (c) Virtual vs real peak histograms with \(f_{ck,\mathrm{true}}\) and \(\hat f_{ck,\mathrm{virt}}\). Artifact: `/opt/cursor/artifacts/fig6_virtual_augmentation_fck.png`.

### Table E5. Virtual UTM vs ABAQUS / pure data-driven positioning (Reviewer \#1 defense)

```latex
\begin{table}[t]
\centering
\caption{Positioning of the Virtual UTM + $H^1$ Meso-PINN + machine-coupled
Sim-to-Real stack versus traditional ABAQUS meso-FEM and pure data-driven
neural constitutive models (qualitative + measured where available).}
\label{tab:E5}
\begin{tabular}{p{3.0cm}p{3.6cm}p{3.6cm}p{3.6cm}}
\toprule
Axis & ABAQUS 3D meso-FEM & Pure data-driven NCM & \textbf{Virtual UTM (ours)} \\
\midrule
Machine-frame coupling
  ($K_m$, $\varepsilon_{\mathrm{bedding}}$)
& Possible but rarely identified jointly with material law; each $K_m$ case
  is a new nonlinear solve.
& Typically absent (lab strain treated as constitutive strain).
& \textbf{Explicit} series-spring $K_m$ + bedding in the machine-coupled
  adapter (Phase~4 Ablation~A); identified from few-shot LVDT curves. \\
\midrule
Post-peak snap-back
& Pathological for load control; arc-length / dissipation control required;
  mesh-sensitive softening.
& No thermodynamic / $C^1$ guarantee; sawtooth derivatives common.
& Algebraic + geometric snap-back criterion with identical stencil;
  $H^1$ Sobolev training $\Rightarrow K_{m,\mathrm{crit}}$ MAPE $7.89\%$
  vs independent Meso-GT (Table~E0/E1). \\
\midrule
Single-curve runtime
& Minutes--hours per 3D meso mesh (workstation).
& Milliseconds (once trained).
& \textbf{$\sim0.3$--$1$\,ms}/ensemble forward (Phase~2 benchmark). \\
\midrule
$1000$-run Monte Carlo
& $\sim3$\,h/run $\times1000\approx3000$\,h (estimate).
& Fast, but no physics / machine coupling.
& \textbf{$0.46$\,s} wall-clock for $1000$ Virtual UTM trajectories
  (Table~E4; thermo violation $0.00\%$). \\
\midrule
Thermodynamic consistency
& Depends on constitutive integration; not free.
& Often violated unless hard constraints are baked in.
& \textbf{Architectural} $\sigma(0)=0$ + monotone damage;
  $0.00\%$ violation on held-out, 56 sweeps, and all MC draws. \\
\midrule
Derivative $C^1/H^1$ stability
& Mesh / viscosity dependent.
& $C^0$ MSE alone $\Rightarrow$ MAPE $309\%$ on $K_{m,\mathrm{crit}}$ (Table~E0).
& \textbf{$H^1$ Sobolev + Laplacian + $K_s$ match} $\Rightarrow$ MAPE $7.89\%$,
  $R^2=0.909$ (Table~E0). \\
\midrule
Few-shot real-data calibration + UQ
& Manual parameter fitting; expensive re-meshing.
& Possible, but brittle OOD without physics.
& Machine-coupled residual adapter on $K=3$--$5$ curves;
  Virtual MC yields $f_{ck}$ + full-curve 5--95\% envelope with UQ
  (Table~E4, Fig.~6). \\
\bottomrule
\end{tabular}
\end{table}
```

### Reproducibility (Application 5.2)

```bash
# Requires Vu full 40×80 B1 cache (N=44/46/44):
#   research/phase3_sim2real/_raw_cache/vu_full_40mm/{C,F,M}4-B1-*.txt
python3 research/phase4/run_virtual_augmentation_fck.py
# raw: research/phase4/augmentation/{augmentation_report.json,fck_blind_draws.csv,batch_*.json}
# fig: research/figures/fig6_virtual_augmentation_fck.{png,pdf,svg}
npm test && npm run build
```

