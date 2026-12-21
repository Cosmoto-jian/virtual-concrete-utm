# Three most serious scientific problems

Branch `cursor/es-manuscript-revision-62c7`. Frozen weights MD5 `0170b8c0510199986d791d80a17f209c` unchanged.  
Protocols: `PROTOCOL.md`, `PROTOCOL_FOLLOWUP.md`. Outputs in `results/`.

**CAS Zone 1 is not claimed.**

---

## Problem 1 — Usable \(K_{m,\mathrm{crit}}\) and post-peak derivatives

### Diagnosis
Consecutive finite-difference \(\max|\mathrm{d}\sigma/\mathrm{d}\varepsilon|\) on the **raw** ensemble mean is ruined by grid-scale post-peak sawteeth. Released Table E1 (MAPE 7.89%) uses the fixed two-pass three-point inference smoother.

### What was tried

| Variant | MAE | MAPE | \(R^2\) | Notes |
|---------|-----|------|---------|-------|
| Raw FD | 2685 | 249% | −85.8 | no post-processing |
| Isotonic post-peak | 1609 | 147% | −31.3 | pre-specified; failed |
| Released 2-pass 3-pt smoother | 63.6 | 7.89% | 0.909 | frozen Table E1 path |
| **OLS window W=5 slopes on raw** | **65.9** | **6.06%** | **0.940** | pre-specified in `PROTOCOL_FOLLOWUP.md`; no released smoother |

Files: `problem1_smoother_variants.csv`, `problem1_ls_slope_W5.csv`, summaries.

### Status: **reduced (not closed)**
A pre-specified derivative-estimation change (OLS slopes over five post-peak points on the **raw** curve) recovers usable \(\Kmcrit\) against the same Meso-GT reference without applying the released smoother to \(\sigma\). Consecutive FD on raw curves remains unusable. The released 7.89% figure still attributes jointly to \(H^1\) training **and** the inference smoother; \(H^1\) alone does not establish that number under FD evaluation.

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
In-size fit remains weak (\(R^2=0.398\), RMSE 10.789 MPa). Fig.~2(a) plateau-vs-lab drop remains a documented illustration. The previous “held-out prediction plateau” claim is withdrawn.

---

## Laboratory blockers (unchanged)
- Controlled-\(K_m\) campaign  
- Measured 3D meso-FEM / ABAQUS timings  
- Experimental cylinder-versus-cube snap-back cross-validation  
