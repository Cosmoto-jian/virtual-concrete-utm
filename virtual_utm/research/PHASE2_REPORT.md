# Phase 2 SCI Benchmark Report

Held-out evaluation of **Analytical (GB 50010 / Hordijk)** vs **Meso-Physics GT** vs **Physics-Constrained Meso-PINN 5× Ensemble (v2, mode-specific)**.

## Dataset
- Offline meso trajectories: **240**
- Held-out test trajectories: **42**
- Architecture: dual mode-specific ensembles, fixed-grid softplus damage integration (dt-invariant)
- Thermodynamic audit (offline DB): see `research/meso_db/audit_report.json`

## Held-out Metrics

| Metric | Compression | Tension |
| --- | ---: | ---: |
| n | 21 | 21 |
| Analytical RMSE vs Meso-GT (MPa) | 16.821 | 1.287 |
| Meso-PINN RMSE vs Meso-GT (MPa) | 1.129 | 0.090 |
| Meso-PINN R² | 0.987 | 0.949 |
| Peak stress error (%) | 3.03 | 2.25 |
| Peak strain error (%) | 0.23 | 13.40 |
| Fracture-energy proxy error (%) | 1.95 | 3.03 |
| 95% UQ empirical coverage (%) | 94.3 | 96.8 |
| Thermodynamic violation rate (%) | 0.00 | 0.00 |

## Acceptance
- Passed: **YES**
- Failures: none

## Runtime
- Meso solver: **14.44 ms / trajectory**
- Meso-PINN ensemble: **0.287 ms / trajectory**
- Speedup: **50×**

## Hard constraints (by construction)
- D(0)=0, 0≤D<1, dD/ds ≥ 0 via softplus-integrated damage on fixed s∈[0,1] grid
- σ(0)=0 via effective-stress law + gated residual
- Browser inference is **timestep-invariant** (identical to Python grid evaluation)
- Reported thermodynamic violation rate on held-out set: **0.00%**
