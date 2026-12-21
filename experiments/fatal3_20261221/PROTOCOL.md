# Pre-specified protocol (written before scoring)

Frozen weights MD5 must remain `0170b8c0510199986d791d80a17f209c`. Frozen tables unchanged.

## Problem 1 — critical stiffness vs inference post-processing

**Reference:** frozen `parity_Km_crit.csv` Meso-GT `Km_crit` column (Table E1).

**Surrogate curve:** ensemble-mean compression curve at the same calibrated `f_cu` as Table E1 protocol.

**Variants (all use only surrogate output; no Meso-GT in the filter):**

| Tag | Definition (fixed a priori) |
|-----|------------------------------|
| `raw` | `predict_curve(..., smooth=False)` |
| `smooth_2pass3` | Current fixed 2-pass 3-point post-peak smoother |
| `isotonic_postpeak` | After peak index, replace σ with running minimum (non-increasing); pre-peak unchanged; σ[0]=0 |

**No tuning** of filter parameters on Table E1 errors. Report MAE, MAPE, R² of `Km_crit` vs Meso-GT for each.

## Problem 2 — computational K_m recovery bias

**Diagnosis source:** archived `experiments/new_trials_20261221/results/trial4_km_recovery.csv` and `fit_machine_coupled` init (gap×0.55 bedding, gap×0.45 frame).

**Pre-specified alternative identifier (before looking at new recovery errors):**

| Tag | Definition |
|-----|------------|
| `baseline_55_45` | Existing `fit_machine_coupled` (55/45 init + joint optim) |
| `bedding_zero` | Same optimiser, but force `eps_bedding=0` throughout (all LVDT gap attributed to frame `K_m`); still uses only synthetic series-coupled curves |

Report recovery MAE/MAPE by true `K_m` and overall. Computational only.

## Problem 3 — laboratory post-peak plateau

**Hypothesis:** teacher residual `residual = f_ref * tanh(res) * 0.22 * s * D` (and meso law `0.12+0.35*mu`) sustains an elevated post-peak plateau on the LVDT axis.

**Protocol:** Vu 40×80 compression; seed-16 split with K=5 calibration (same as Ablation A in-size). Choose residual scale `α ∈ {0.0, 0.25, 0.5, 1.0}` on **calibration only** by minimising post-peak RMSE (points after laboratory peak). Score held-out once. Inference: `σ_α = (1-D) E ε + α * residual`, then machine-coupled adapter refit on cal for each α. Do not tune α on held-out.

Report post-peak RMSE, full RMSE, peak error %, and whether a residual plateau remains (mean late-tail stress / peak > 0.25 on held-out machine predictions).
