# Phase 4 Ablation Report

## Ablation A — Virtual-Machine Coupling (Vu et al. 2020)

### In-size `40×80 mm` (K=5 cal → held-out blind)

| Model | RMSE | R² | Peak err % | Peak-strain err % | UQ cov % | Thermo % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Analytical | 12.055 | 0.237 | 0.00 | 113.81 | — | 0.00 |
| Zero-Shot Meso-PINN | 24.114 | -1.700 | 25.69 | 55.81 | 5.5 | 0.00 |
| Few-Shot Material-Only | 18.107 | -0.486 | 3.05 | 65.30 | 63.1 | 0.00 |
| Few-Shot Machine-Coupled | 10.789 | 0.398 | 3.79 | 31.81 | 89.6 | 0.00 |

### Cross-size `110×220` & `160×320`

| Model | RMSE | R² | Peak err % | Peak-strain err % | UQ cov % | Thermo % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Analytical | 10.592 | 0.194 | 0.00 | 41.33 | — | 0.00 |
| Zero-Shot Meso-PINN | 14.037 | -0.580 | 26.38 | 22.04 | 2.5 | 0.00 |
| Few-Shot Material-Only | 7.239 | 0.568 | 8.64 | 40.66 | 100.0 | 0.00 |
| Few-Shot Machine-Coupled | 3.933 | 0.846 | 2.71 | 12.84 | 100.0 | 0.00 |

### OOD / peak checks
- Marcos-Meson SFRC CMOD: Zero-Shot RMSE=0.755, Few-Shot=0.647
- Xiong plain tension peaks in-range: 54%

## Ablation B — Physics Constraint

| Model | Mode | RMSE | R² | Peak err % | UQ cov % | Thermo viol % |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Unconstrained MLP | compression | 7.685 | 0.567 | 18.27 | 53.2 | 100.00 |
| Physics Meso-PINN | compression | 1.129 | 0.987 | 3.03 | 94.3 | 0.00 |
| Unconstrained MLP | tension | 0.357 | 0.112 | 9.75 | 63.8 | 100.00 |
| Physics Meso-PINN | tension | 0.090 | 0.949 | 2.25 | 96.8 | 0.00 |

## Ablation C — Sample efficiency (Vu 40×80, mean±std over draws)

| K | Material RMSE | Machine RMSE | Material cov % | Machine cov % |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 24.580±0.000 | 24.580±0.000 | 5.1±0.0 | 5.1±0.0 |
| 1 | 17.919±1.188 | 10.273±0.827 | 59.0±11.5 | 60.1±24.5 |
| 3 | 17.623±0.551 | 9.513±1.031 | 68.0±2.4 | 90.6±5.9 |
| 5 | 17.711±0.841 | 9.714±0.832 | 56.7±3.4 | 90.0±7.2 |
| 10 | 17.371±0.528 | 9.947±1.086 | 58.5±3.5 | 89.7±4.5 |
| 20 | 18.925±2.334 | 10.574±2.295 | 56.1±7.2 | 89.9±8.2 |
