# Phase 3 Sim-to-Real Blind Validation Report

Real open-access lab curves (Mendeley) vs Analytical / Zero-Shot Meso-PINN / Few-Shot Sim-to-Real adapter.

## Sources
- Vu et al. 2020 — `10.17632/vy8prn3dfg.1` (CC BY 4.0) — curated 54 compression curves
- Marcos-Meson et al. 2021 — `10.17632/tjxp7njgt2.1` (CC BY-NC 3.0) — 10 SFRC CMOD curves (OOD)
- Xiong et al. 2026 — `10.17632/92sspx9p93.1` (CC BY 4.0) — 13 plain direct-tension curves

## Test 1 — Vu in-size blind (`40×80 mm`)

| Model | RMSE (MPa) | R² | Peak err (%) | 95% UQ width (MPa) | Coverage (%) | Thermo viol (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Analytical | 12.055 | 0.237 | 0.00 | — | — | — |
| Zero-Shot Meso-PINN | 25.828 | -2.235 | 24.88 | 5.27 | 4.6 | 0.00 |
| Few-Shot K=3 | 9.724 | 0.522 | 2.68 | 31.38 | 90.3 | 0.00 |
| Few-Shot K=5 | 9.970 | 0.448 | 3.07 | 34.57 | 94.5 | 0.00 |
| Few-Shot K=10 | 9.388 | 0.541 | 2.02 | 36.14 | 96.9 | 0.00 |

## Test 2 — Vu cross-size blind (`110×220` & `160×320`)

| Model | RMSE | R² | Peak err (%) | UQ width | Coverage | Thermo |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Analytical | 10.592 | 0.194 | 0.00 | — | — | — |
| Zero-Shot | 14.761 | -0.582 | 26.39 | 4.68 | 21.2 | 0.00 |
| Few-Shot (cal 40+70) | 10.743 | 0.169 | 8.48 | 44.57 | 99.3 | 0.00 |

## Test 3 — Marcos-Meson SFRC CMOD domain adaptation (K=3 → 7 blind)

| Model | RMSE | R² | Peak err (%) | UQ width | Coverage | Thermo |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Analytical | 1.933 | -18.356 | 5.37 | — | — | — |
| Zero-Shot plain PINN | 0.755 | -2.362 | 6.68 | 0.45 | 26.1 | 0.00 |
| Few-Shot + bridge K=3 | 0.647 | -2.709 | 7.02 | 1.76 | 80.4 | 0.00 |

## Test 4 — Xiong plain direct-tension peak check
- Lab peak range: **2.39–3.56 MPa**
- Zero-shot PINN peak range: **2.17–2.88 MPa**
- Fraction of PINN peaks inside lab range: **54%**

## Hard constraints
- Adapter preserves σ(0)=0, monotone D, non-negative damage residual rates
- Reported thermodynamic violation on blind sets: see tables (target **0.00%**)
