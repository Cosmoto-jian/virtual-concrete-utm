# Three most serious scientific problems

Branch `cursor/es-manuscript-revision-62c7`. Frozen weights MD5 `0170b8c0510199986d791d80a17f209c` unchanged. Protocol locked in `PROTOCOL.md` before scoring. Outputs in `results/`.

**CAS Zone 1 is not claimed.**

---

## Problem 1 — Usable \(K_{m,\mathrm{crit}}\) depends on the inference smoother

### Diagnosis
Grid-scale post-peak sawteeth in the raw ensemble inflate \(\max|\mathrm{d}\sigma/\mathrm{d}\varepsilon|\). The released 7.89% MAPE on Table E1 uses the fixed two-pass three-point inference smoother. Without it, \(H^1\) MAPE is 249% and \(R^2=-85.8\).

### What was tried
Against the same frozen Meso-GT reference (`parity_Km_crit.csv`):

| Variant | Definition | MAE | MAPE | \(R^2\) |
|---------|------------|-----|------|---------|
| `raw` | no post-processing | 2685 | 249% | −85.8 |
| `smooth_2pass3` | current 2-pass 3-point (Table E1 protocol) | 63.6 | 7.89% | 0.909 |
| `isotonic_postpeak` | pre-specified running-minimum after peak (surrogate-only; not tuned on E1) | 1609 | 147% | −31.3 |

Files: `results/problem1_smoother_variants.csv`, `results/problem1_summary.json`.

### Status: **still open** (honestly bounded)
The pre-specified isotonic alternative does **not** recover usable critical stiffness. The method as reported **includes** the inference smoother. \(H^1\) training alone does **not** establish the 7.89% result. Ranking over \(C^0\) remains under raw evaluation, but that ranking is not a usable \(\Kmcrit\) claim.

---

## Problem 2 — Identified \(K_m\) is not a reliable machine stiffness

### Diagnosis (archived recovery CSV + adapter)
From `experiments/new_trials_20261221/results/trial4_km_recovery.csv` and `fit_machine_coupled` init (`gap×0.55` → bedding, `gap×0.45` → frame):

| True \(K_m\) | Mean \(\hat K_m\) | Bias | MAPE |
|-------------|-------------------|------|------|
| 150 | 256 | +106 (high) | 70.8% |
| 300 | 396 | +96 (high) | 32.1% |
| 600 | 550 | −50 (low) | 8.33% |
| 1200 | 986 | −214 (low) | 17.8% |
| 2500 | 1257 | −1243 (low) | 49.7% |

Overall MAPE 35.7%. Bedding absorbs part of the LVDT gap, so identified \(K_m\) is pulled away from the extremes.

### What was tried
Pre-specified alternative `bedding_zero`: force `eps_bedding=0` and re-optimise (surrogate-only synthetic series curves; specified in `PROTOCOL.md` before new scores).

| Protocol | Overall MAPE | MAPE@150 | MAPE@600 | MAPE@2500 |
|----------|--------------|----------|----------|-----------|
| `baseline_55_45` | 35.7% | 70.8% | 8.33% | 49.7% |
| `bedding_zero` | 42.1% | 9.20% | 43.3% | 74.9% |

Files: `results/problem2_km_recovery_diagnosis.csv`, `problem2_km_recovery_protocols.csv`, `problem2_summary.json`.

### Status: **still open** (conclusion unchanged)
Zeroing bedding fixes the low-\(K_m\) overestimate but worsens overall and high-\(K_m\) error. Identified \(K_m\) remains an **effective fitting parameter**, not a measured press stiffness. Not a laboratory validation.

---

## Problem 3 — Laboratory post-peak shape / in-size fit

### Diagnosis
Frozen in-size machine-coupled blind: RMSE 10.789 MPa, \(R^2=0.398\). Coupled post-peak can remain near a residual plateau while laboratory curves fall. Teacher residual contribution in the surrogate is \(f_{\mathrm{ref}}\tanh(r)\,0.22\,s\,D\) (meso residual law \(0.12+0.35\mu\)).

### What was tried
Vu 40×80, seed-16, \(K=5\) cal / held split. Residual scale \(\alpha\in\{0,0.25,0.5,1\}\) chosen on **calibration post-peak RMSE only**; held-out scored once.

| \(\alpha\) (cal) | cal post-peak RMSE | cal plateau ratio |
|------------------|--------------------|-------------------|
| 0.0 (selected) | 19.44 | 0.465 |
| 0.25 | 19.80 | 0.470 |
| 0.5 | 20.20 | 0.480 |
| 1.0 | 20.58 | 0.468 |

Held-out (\(\alpha^\star=0\) vs \(\alpha=1\)):

| | full RMSE | post-peak RMSE | peak err % | plateau ratio | fraction plateau>0.25 |
|--|-----------|----------------|------------|---------------|------------------------|
| \(\alpha=0\) | 13.68 | 20.83 | 5.14 | 0.344 | 0.923 |
| \(\alpha=1\) | 14.50 | 21.79 | 33.4 | 0.373 | 1.000 |

Files: `results/problem3_*.csv`, `problem3_summary.json`.

### Status: **reduced, still open**
Zeroing the residual term (cal-selected) slightly improves held-out post-peak RMSE and strongly improves peak error, but a late-tail plateau remains on >90% of held-out curves. Unresolved model limitation (softening law / localisation / machine axis), not closed by residual scaling alone.

---

## Laboratory blockers (unchanged)
- Controlled-\(K_m\) laboratory campaign
- Measured 3D meso-FEM / ABAQUS timings
- Experimental cylinder-versus-cube snap-back cross-validation
