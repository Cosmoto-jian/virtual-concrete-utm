# Three most serious scientific problems

Branch `cursor/es-manuscript-revision-62c7`. Frozen weights MD5 `0170b8c0510199986d791d80a17f209c` unchanged.  
Protocols: `PROTOCOL.md`, `PROTOCOL_FOLLOWUP.md`. Outputs in `results/`.

**CAS Zone 1 is not claimed.**

---

## Problem 1 — Usable \(K_{m,\mathrm{crit}}\) and post-peak derivatives

### Diagnosis
Consecutive finite-difference (FD) \(\max|\mathrm{d}\sigma/\mathrm{d}\varepsilon|\) on the **raw** ensemble mean is ruined by grid-scale post-peak sawteeth. Released Table E1 (MAPE 7.89%, MAE 63.6) uses the fixed two-pass three-point inference smoother then FD. That figure is a property of the **released evaluation path**, not of \(H^1\) training alone.

### Archive note
Table E1 Meso-GT **trajectories are not archived** (no \(\varepsilon\)–\(\sigma\) files). Only scalar `Km_crit` is in `parity_Km_crit.csv`. Curves were **regenerated** with `f_cu_MesoGT` and `seed=42+int(f_c)` from that CSV; recomputed FD `Km_crit` matches the archive with max abs error \(0\).

### What was tried (W=5 pre-specified; no W tuning)

| Comparison | MAE | MAPE | \(R^2\) |
|------------|-----|------|---------|
| Raw FD surr. vs FD Meso-GT (archived) | 2685 | 249% | −85.8 |
| Isotonic vs FD Meso-GT | 1609 | 147% | −31.3 |
| OLS W=5 surr. vs FD Meso-GT (**cross-stencil**) | 65.9 | 6.06% | 0.940 |
| OLS W=5 surr. vs OLS W=5 Meso-GT (**matched**, regenerated) | 62.4 | 5.78% | 0.945 |
| Smoother+FD surr. vs FD Meso-GT (released) | 63.6 | 7.89% | 0.909 |

Files: `problem1_ols_stencil_matched.csv`, `problem1_ols_stencil_matched_summary.json`.

### Status: **still open (not closed)**
The earlier 6.06% figure was cross-stencil and must not be treated as closing Problem 1. Stencil-matched OLS-vs-OLS on regenerated curves gives MAPE 5.78% / MAE 62.4, an additional estimator study beside the released path. Consecutive FD on raw curves remains unusable. Released 7.89% still requires the smoother under FD evaluation.

---

## Problem 2 — Identified \(K_m\) bias

### Diagnosis
Archived recovery: overall MAPE 35.7%; overestimate at low true \(K_m\) (70.8% at 150); underestimate at high (49.7% at 2500). Adapter init splits LVDT gap 55% bedding / 45% frame.

### What was tried
| Protocol | Overall MAPE | @150 | @600 | @2500 |
|----------|--------------|------|------|-------|
| baseline 55/45 | 35.7% | 70.8% | 8.33% | 49.7% |
| bedding_zero | 42.1% | 9.20% | 43.3% | 74.9% |
| early-compliance separator (pre-specified) | 62.5% | 30.2% | 64.6% | 88.8% |

### Status: **still open**
Neither bedding-zero nor the early-loading compliance separator removes the bias. Identified \(K_m\) remains an **effective fitting parameter**, not measured press stiffness. Not laboratory validation.

---

## Problem 3 — Laboratory post-peak shape (corrected)

### Correction to the previous plateau claim
Paired held-out comparison (`problem3_paired_plateau_correction.csv`):

| Quantity | Value |
|----------|-------|
| \(n\) held-out | 13 |
| Mean lab late-tail ratio (last 15% mean / peak) | 0.721 |
| Mean prediction late-tail ratio | 0.344 |
| Mean (pred − lab) late-tail ratio | **−0.378** |
| Pred late-tail ratio > lab | **1 / 13** |
| Lab late-tail ratio in [0.68, 0.85] | 12 / 13 |
| Lab final/peak < 0.05 (reaches near-zero) | **12 / 13** |
| Mean post-peak RMSE (\(\alpha=0\) path) | 20.83 MPa |

**Do not use** “92% of predictions have plateau ratio > 0.25” as evidence that predictions remain high while laboratory curves fall. On 12/13 curves the prediction late-tail ratio is **below** the laboratory ratio. Twelve of thirteen laboratory records reach near-zero final stress; the high lab late-window mean reflects back-loaded softening, not absence of a drop.

**Separate observation (unchanged):** Fig.~2(a) shows one illustrated in-size curve that falls toward zero while the coupled prediction stays near a residual plateau. That single display is not contradicted by the held-out paired means, but it is not the held-out average behaviour under the late-tail ratio metric.

### \(\alpha=1\) peak error 33.4% vs frozen 3.79%
The \(\alpha=1\) path in `run_fatal3.py` **does not** reproduce released inference:
1. `apply_adapter` then `material_then_machine` (adapter applied twice);
2. `gamma_f` retuned on calibration post-peak RMSE;
3. specimen rebuilt as \((1-D)E\varepsilon+\alpha\cdot\mathrm{residual}\) rather than `pinn_curve`.

Therefore **do not** treat \(\alpha=0\) peak error 5.14% versus \(\alpha=1\) 33.4% as an improvement over the published machine-coupled model (peak err 3.79%).

### Model change
Gate (mean \(\Delta\) late-tail > 0) **not** met → **no model change**.

### Status: **still open**
Lower mean prediction late-tail ratio does **not** imply accurate post-peak shape: mean post-peak RMSE is 20.83 MPa and frozen in-size \(R^2=0.398\). Fig.~2(a) plateau-vs-lab drop remains a documented illustration. The previous “held-out prediction plateau / 92%” claim stays withdrawn.

---

## Laboratory blockers (unchanged)
- Controlled-\(K_m\) campaign  
- Measured 3D meso-FEM / ABAQUS timings  
- Experimental cylinder-versus-cube snap-back cross-validation  
