# Theory closure note

Status: closed against released code and frozen tables (branch `cursor/es-manuscript-revision-62c7`).  
Sources: `meso_solver.py`, `train_surrogate.py`, `machine_coupled.py`, `run_snapback_verification.py`, `run_ablations.py`, `fck_blind_draws.csv`, `parity_Km_crit.csv`.  
Rule: no invented derivations, no invented experiments. Equations below match the implementation.

---

## 1. Assumptions (stated, not proved)

| Assumption | Where it enters |
|---|---|
| Quasi-static uniaxial loading | Virtual UTM / meso teacher; no inertia, no wave effects |
| Reduced three-phase lattice / fibre-bundle teacher | `meso_solver.py`: 96 fibres, phases aggregate / ITZ / mortar |
| Architectural damage constraints | `train_surrogate.py`: \(D(0)=0\), \(0\le D<1\), \(\mathrm{d}D/\mathrm{d}s\ge 0\), \(\sigma(0)=0\) by construction |
| Series machine + specimen kinematics | `machine_coupled.py`, snap-back stencil |
| Compression residual plateau in the teacher | `residual = 0.12 + 0.35\,\mu_{\mathrm{platen}}` in meso softening envelope |

These are modelling assumptions of the released stack. They are not laboratory proofs.

---

## 2. Notation (non-colliding)

| Symbol | Meaning | First-use rule |
|---|---|---|
| \(K\) | Few-shot calibration count (integer; Ablation C / Virtual MC) | Never use for stiffness |
| \(K_m\) | Frame (machine) axial stiffness [kN/mm], effective fitted parameter on LVDT axis | Distinct from \(K\) |
| \(K_s\) | Specimen axial tangent stiffness [kN/mm], \(K_{s,i}=(A/L)(\Delta\sigma_i/\Delta\varepsilon_i)/1000\) | Post-peak segments |
| \(K_{m,\mathrm{crit}}\) | \(\max\{-K_{s,i}:K_{s,i}<0\}\) [kN/mm] | Snap-back threshold |
| \(f_{cu}\) | Cubical / solver target strength input to the teacher and PINN [MPa] | Training parameter |
| \(f_c\) | Nominal compressive grade used in snap-back tables [MPa] | Table E1 abscissa |
| \(f_{ck}\) | Characteristic compressive strength (empirical 5th-percentile peak of a batch) [MPa] | Virtual MC target |

**Meso-GT (defined once):** an independent fresh run of this project's reduced meso solver (`meso_solver.py`), not laboratory data and not 3D continuum meso-FEM.

---

## 3. Specimen constitutive map (implemented)

Unit grid \(s\in[0,1]\), \(N_{\mathrm{grid}}=64\). Network: two hidden layers of width 96 (tanh MLP), six static inputs, mode-specific five-member ensembles.

Damage (architectural):
\[
D(s)=1-\exp\Bigl(-\int_0^s \mathrm{softplus}(r(\tau))\,\mathrm{RATE\_SCALE}\,\mathrm{d}\tau\Bigr),\quad D(0)=0.
\]

Stress reconstruction (`predict_curve`):
\[
E_{\mathrm{eff}}=E_0\bigl(0.25+\mathrm{softplus}(y_E)\bigr),
\]
\[
\sigma(s)=\max\bigl(0,\,(1-D)\,E_{\mathrm{eff}}\,\varepsilon(s)+\underbrace{f_{\mathrm{ref}}\tanh(r_{\mathrm{res}})\,0.22\,s\,D}_{\text{bounded residual}}\bigr),\quad \sigma(0)=0.
\]

Inference extras that affect reported curves:
- Compression: fixed 2-pass 3-point post-peak smoother (Python and TypeScript).
- Tension: optional `polish_tension_tail` multiplies deep post-peak \(\sigma\) by an exponential decay in \(s\) (preserves peak; used when `polish_tail=True`).

**Classification:** architectural identity for \(\sigma(0)=0\) and monotone \(D\); the residual amplitude \(0.22\) and \(E_{\mathrm{eff}}\) floor \(0.25\) are implementation choices, not derived optimality conditions.

---

## 4. Series coupling to frame and bedding (implemented)

With specimen strain \(\varepsilon_s\), stress \(\sigma\), area \(A\) [mm\(^2\)], gauge \(L\) [mm], \(K_m\) [kN/mm]:
\[
\varepsilon_{\mathrm{app}}
=
\varepsilon_s
+
\varepsilon_{\mathrm{bedding}}(\sigma)
+
\frac{\sigma A}{K_m\,1000\,L}.
\]
Bedding:
\[
\varepsilon_{\mathrm{bedding}}(\sigma)
=
\varepsilon_{b0}\,s_L\Bigl(1-\mathrm{e}^{-k_b\,\sigma/\sigma_{\mathrm{peak}}}\Bigr),
\quad
s_L=\mathrm{clip}\bigl((L_{\mathrm{ref}}/L)^{0.9},\,0.25,\,1.6\bigr).
\]

**Limiting case (analytical identity of the kinematic map):** as \(K_m\to\infty\), the compliance term vanishes and \(\varepsilon_{\mathrm{app}}\to\varepsilon_s+\varepsilon_{\mathrm{bedding}}\). With bedding also removed, \(\varepsilon_{\mathrm{app}}=\varepsilon_s\) (specimen axis). Parametric sweeps include a labelled \(K_m=\infty\) curve; this is a numerical illustration of the identity, not a new laboratory verification.

**Identification note:** \(K_m\) is an *effective fitting parameter*. In Virtual MC blind draws, identified \(K_m\) hits the upper clip \(6000\)\,kN/mm in **27 of 180** draws; median \(\approx 732\)\,kN/mm. The \(55\%/45\%\) bedding/frame split of the initial peak-strain gap is a heuristic initialisation in `fit_machine_coupled`, then refined by coordinate descent. It is not a measured machine property.

---

## 5. Snap-back criterion and discrete stencil (implemented)

Forward-difference stencil on consecutive strain-grid pairs (identical for PINN and Meso-GT), units as coded:

For \(i=i_{\mathrm{peak}},\ldots,N-2\):
\[
\Delta\varepsilon_i=\varepsilon_{i+1}-\varepsilon_i,\quad
\Delta\sigma_i=\sigma_{i+1}-\sigma_i,
\]
\[
K_{s,i}=\frac{A}{L}\frac{\Delta\sigma_i}{\Delta\varepsilon_i}\frac{1}{1000}\quad[\mathrm{kN/mm}],
\]
\[
\Delta\delta_{\mathrm{tot},i}=L\,\Delta\varepsilon_i+\frac{A\,\Delta\sigma_i}{1000\,K_m}\quad[\mathrm{mm}].
\]
\[
K_{m,\mathrm{crit}}=\max\{-K_{s,i}:K_{s,i}<0\}.
\]

**Analytical identity (under this stencil, strict inequality):**
\[
\text{algebraic snap-back}\iff K_m<K_{m,\mathrm{crit}}
\iff
\text{geometric snap-back }(\min_i\Delta\delta_{\mathrm{tot},i}<0).
\]
Equivalence is checked in `assert_equivalence` on the released curves; it is an identity of the discrete series-spring stencil, not an experimental finding.

**Sign condition:** snap-back requires a negative post-peak specimen tangent (\(K_s<0\)) whose magnitude exceeds \(K_m\). If all post-peak \(K_{s,i}\ge 0\), then \(K_{m,\mathrm{crit}}=0\) and the algebraic criterion never fires.

**Ensemble aggregation (as coded, not schematic):**
- Reported mean \(K_{m,\mathrm{crit}}\) is taken from the **ensemble-mean stress–strain curve**.
- Scatter \(s\) is the **population standard deviation** (\(\mathrm{ddof}=0\)) of the five member-wise \(K_{m,\mathrm{crit}}\) values.
- One-sided conservative screen: \(K_{m,\mathrm{crit}}^{95\%}=\bar K_{m,\mathrm{crit}}+1.96\,s\).
- The two-sided interval \(\bar K\pm 1.96\,s\) is **not** physically bounded below: at several grades \(s\) exceeds \(\bar K\) (e.g. \(f_c=50\): mean \(1254.5\), std \(1308.3\)), so mean\(-1.96s\) is negative. Do not advertise two-sided \(95\%\) bracketing as a physical bound.

**Evidence boundary for Table E1:** Meso-GT is a fresh teacher run. PINN peaks match the nominal target; Meso-GT peaks lie below the nominal target (e.g. target 25 → GT peak \(\approx 23.43\); 50 → \(\approx 46.17\); 65 → \(\approx 62.21\)). Part of the critical-stiffness difference may come from that peak mismatch. Remove any claim of “peak-matched \(f_c\)” or “zero circularity” beyond “fresh teacher run.”

---

## 6. Teacher residual plateau (affects post-peak interpretation)

In `meso_solver.py` compression softening:
\[
\mathrm{residual}=0.12+0.35\,\mu_{\mathrm{platen}}.
\]
Machine-coupled Sim-to-Real curves can therefore retain a residual stress plateau after improving peak location / peak strain. Do **not** claim that the coupled model tracks laboratory post-peak decay to near-zero more closely when the plotted lab curve falls toward 0 while the coupled prediction plateaus (Fig. 2a behaviour).

---

## 7. Training losses (implemented, not schematic)

From `loss_and_grads` in `train_surrogate.py` (compression \(H^1\) fine-tune; all tension Sobolev \(\lambda=0\)):

**\(C^0\) block (physics-normalised):** weighted stress/damage MSE with peak/post-peak masks, peak error, area (\(G_f\) proxy) error, soft peak-strain alignment, heteroscedastic NLL; during fine-tune a \(C^0\) anchor \(\lambda_{C^0}=280\) against the frozen baseline curve.

**Derivative block (normalised and clipped):**
- \(H^1\): forward-difference \(\mathrm{d}\sigma/\mathrm{d}\varepsilon\) error divided by \(\max(|\mathrm{d}\sigma^\star/\mathrm{d}\varepsilon|,\,0.35\,\mathrm{slope\_scale})\), clipped to \([-8,8]\); post-peak and negative-slope segments up-weighted; \(\lambda_{H^1}=0.8\).
- \(H^2\): second-difference curvature, analogous normalisation/clip; \(\lambda_{H^2}=0.25\).
- Damage-rate TV: \(\lambda_{\mathrm{TV}}=0.25\).
- Steepest post-peak slope match \(K_s\): relative error clipped; \(\lambda_{K_s}=14\).
- Post-peak Laplacian smoothness of \(\sigma/f_{\mathrm{ref}}\); \(\lambda_{\mathrm{Lap}}=6\).

Thermodynamic violation rate \(0.00\%\) is architectural under the constrained forward map.

---

## 8. Laboratory-axis UQ (implemented)

On the LVDT axis (`predict_on_lab_axis`):
\[
\mathrm{std}_2 = u\,e_p + f\,\sigma_{\mathrm{res}},
\]
where \(e_p\) is the ensemble half-width interpolated to the lab strain axis, \(u=\) `uq_scale`, \(f=\) `resid_floor`, and \(\sigma_{\mathrm{res}}=\) `resid_std`. The residual floor is tuned on **calibration** coverage only.  
**Incorrect formula to remove from the manuscript:** any expression that replaces \(e_p\) by \(|\varepsilon|\).

---

## 9. Seeds and splits (as coded; not a global seed-42 claim)

| Protocol | Seed / construction |
|---|---|
| Surrogate training | `SEED=11` (tension `SEED+3`) |
| Ablation A in-size blind split | `split_blind(..., seed=16)` |
| Ablation A cross-size | `cal_cross = vu40[:4] + vu70[:2]`, `test_cross = vu_large` (fixed construction; 70 mm enters calibration to mix sizes; **not** a seed-42 random split) |
| Ablation C | `seed = 100 + 17*K + draw`, four draws in the released report |
| Snap-back verification | `SEED=42` |
| Virtual MC | global `SEED=42` with mix/draw/MC branches as in `run_virtual_augmentation_fck.py` |

Held-out surrogate scores are held-out trajectories from the **same reduced generator**, not external laboratory generalisation.

---

## 10. What is identity / observation / interpretation

| Statement | Class |
|---|---|
| Algebraic \(\iff\) geometric snap-back under the discrete stencil | Analytical identity |
| \(K_m\to\infty\) recovers specimen (+bedding) axis in \(\varepsilon_{\mathrm{app}}\) | Analytical identity of the kinematic map |
| \(H^1\) MAPE \(7.89\%\) vs Meso-GT on Table E1 | Numerical observation on the released frozen weights |
| Virtual \(K=3\) MAE \(4.39\) vs Gaussian \(4.68\) | Numerical observation; paired mean abs-error difference \(-0.292\)\,MPa, SE \(0.367\); Virtual better in 50/90 draws — **within noise**, not a demonstrated advantage |
| Machine coupling “improves peak location but retains residual plateau” | Interpretation of Fig. 2a + teacher residual law |
| Identified \(K_m\) as effective fitting parameter | Interpretation supported by clip hits (27/180 at 6000) |

---

## 11. Evidence boundary (must remain in the paper)

1. Meso-GT = fresh run of the training solver.
2. Table E1 is **not** peak-matched; Meso-GT peaks are below the nominal target.
3. Two-sided \(95\%\) \(K_{m,\mathrm{crit}}\) intervals are not physically bounded below; report the \(+1.96s\) value only as a one-sided conservative screen.
4. Identified \(K_m\) is an effective fitted parameter, not a measured frame stiffness.
5. No laboratory-controlled \(K_m\) snap-back campaign; Vu does not publish \(K_m\).
6. Larger Vu sizes truncate near mid-peak: observed tangents are lower bounds and cannot confirm PINN critical values.
7. ABAQUS hour-scale contrasts are literature estimates, not measured here.
8. Do not declare the paper accepted or Zone-1 ready.
9. New computational trials (2026-12-21) under `experiments/new_trials_20261221/` do **not** overwrite frozen weights or frozen tables; they are additional observations.

---

## 12. New computational trials (observations only)

Recorded under `experiments/new_trials_20261221/results/` (weights MD5 unchanged).

| Trial | Observation |
|---|---|
| 1 No-smoother | \(H^1\) smooth MAPE \(7.89\%\) vs raw \(249\%\) vs \(C^0\) raw \(314\%\) on frozen Table E1 Meso-GT; \(H^1\) advantage survives without smoother, but raw \(\Kmcrit\) is not usable |
| 2 Peak-aligned | Seed-consistent peak match: MAPE \(7.07\%\), \(R^2=0.932\) (frozen E1: \(7.89\%\), \(0.909\)); mean peak ratio \(1.000\) vs frozen \(1.053\) |
| 3 Ablation C \(n=20\) | Machine RMSE not monotone in \(K\) (min at \(K=5\): \(9.68\pm0.77\) MPa); does not replace frozen 4-draw table |
| 4 \(\Km\) recovery | Synthetic series ID: overall MAPE \(35.7\%\); best near \(600\) kN/mm (MAPE \(8.33\%\)); not measured press stiffness |
| 5 Non-neg UQ | \(n=5\) members too few for percentile CI; two-sided lo negative on \(8/8\) grades; min–max covers GT on \(25\%\); one-sided \(+1.96s\) covers \(100\%\) |
| 6 Envelope widen | Cal-only widen \(1.4\): held coverage \(0.894\) at width \(50.1\) MPa; still below nominal \(90\%\) |
| 7 Timing | Meso \(16.7\pm0.2\) ms; surrogate \(0.297\pm0.044\) ms; ratio \(\approx56\); not ABAQUS |

**Fatal-three follow-up** (`experiments/fatal3_20261221/`): isotonic post-peak does not replace the smoother (MAPE 147%); bedding-zero does not remove \(K_m\) recovery bias; residual \(\alpha=0\) leaves held-out plateau. All three remain open or only partially reduced.

**Still laboratory-only:** controlled-\(K_m\) campaign; measured 3D meso-FEM timings; experimental cylinder-versus-cube snap-back cross-validation.

---

## 13. Closure checklist for manuscript insertion

- [x] Assumptions listed  
- [x] Coupling + snap-back stencil with units  
- [x] Identity vs observation vs interpretation  
- [x] Limiting cases stated without unverified claims  
- [x] Notation non-collision  
- [x] Evidence boundary  
- [x] New trials separated from frozen tables; no Zone-1 claim  

Manuscript theory sections must be rewritten from this note before prose polishing against the JMPS writing guide.
