# Final Freeze Manifest (定稿) — *Engineering Structures* Phase 4

**Status:** FROZEN after Round 2 Final Polish  
**Branch:** `cursor/concrete-cube-tester-62c7`  
**Date:** 2026-12-21  

---

## 1. Single-source-of-truth frozen model

| Item | Value |
| --- | --- |
| Weights path | `src/sim/surrogateWeights.json` |
| Architecture | \(H^1\) Sobolev Meso-PINN (`tanh`, post-peak 2-pass smooth, tension frozen at \(C^0\)) |
| MD5 | `0170b8c0510199986d791d80a17f209c` |
| Pure \(H^1\) checkpoint (identical MD5) | `research/surrogate/surrogateWeights_H1_pure.json` |
| \(C^0\) baseline (Table E0 only) | `research/surrogate/surrogateWeights_C0_baseline.json` |
| Seed | `42` |

---

## 2. Frozen camera-ready figures (pure `#FFFFFF`, 300 DPI PNG + vector)

| ID | Files | Notes |
| --- | --- | --- |
| Fig. 0a | `research/figures/fig0_utm_white_compression.png` (+ artifacts) | Studio white compression UTM |
| Fig. 0b | `research/figures/fig0_utm_white_tension.png` (+ artifacts) | Studio white tension UTM (pulled-back camera) |
| Fig. 1 | `research/figures/fig1_synthetic_benchmark.{png,pdf}` | Phase-2 synthetic meso benchmark |
| Fig. 2 | `research/figures/fig2_sim2real_curves.{png,pdf}` | Sim-to-Real blind curves; legend = “Real lab curve” |
| Fig. 3 | `research/figures/fig3_sample_efficiency_ablation.{png,pdf}` | Ablations B/C |
| Fig. 4 | `research/figures/fig4_parametric_sweep.{png,pdf,svg}` | Parametric sweeps on \(H^1\) |
| Fig. 5 | `research/figures/fig5_snapback_verification.{png,pdf,svg}` | Snap-back phase map; Round-2 legend/ylim polish |
| Fig. 6 | `research/figures/fig6_virtual_augmentation_fck.{png,pdf,svg}` | Virtual \(f_{ck}\) MC; Round-2 legend/curve/ylim polish |

Artifact mirrors for visual QA:

- `/opt/cursor/artifacts/fig0_utm_white_compression.png`
- `/opt/cursor/artifacts/fig0_utm_white_tension.png`
- `/opt/cursor/artifacts/fig1_synthetic_benchmark.png`
- `/opt/cursor/artifacts/fig2_sim2real_curves.png`
- `/opt/cursor/artifacts/fig3_sample_efficiency_ablation.png`
- `/opt/cursor/artifacts/fig4_parametric_sweep.png`
- `/opt/cursor/artifacts/fig5_snapback_verification.png`
- `/opt/cursor/artifacts/fig6_virtual_augmentation_fck.png`

---

## 3. Frozen LaTeX-audited tables (12/12)

Source of truth: `research/PHASE4_PAPER_PACKAGE.md`

| Label | Table |
| --- | --- |
| `tab:ablationA_insize` | A1 — Vu in-size machine coupling |
| `tab:ablationA_cross` | A2 — Vu cross-size |
| `tab:ablationB` | B — Physics vs unconstrained MLP |
| `tab:ablationC` | C — Sample-efficiency sweep |
| `tab:applicability` | D1 — Applicability envelope |
| `tab:parametric` | D2 — Parametric sweep summary |
| `tab:E0` | E0 — \(C^0\) vs \(H^1\) ablation (**only** place \(C^0\) metrics remain) |
| `tab:E1` | E1 — \(K_{m,\mathrm{crit}}\) parity |
| `tab:E2` | E2 — Boundary straddling / FSR |
| `tab:E3` | E3 — Vu empirical post-peak cross-check |
| `tab:E4` | E4 — Virtual \(f_{ck}\) augmentation |
| `tab:E5` | E5 — Virtual UTM vs ABAQUS / NCM positioning |

Auditor: `python3 research/phase4/latex_table_audit.py` → **12/12 PASS**.

---

## 4. Reproducibility commands

```bash
# Unified H¹ weights already frozen in src/sim/surrogateWeights.json
python3 research/eval/benchmark_phase2.py
python3 research/phase3_sim2real/calibrate_sim2real.py
python3 research/phase4/run_ablations.py
python3 research/phase4/make_figures.py
python3 research/phase4/run_parametric_sweeps.py
python3 research/phase4/run_snapback_verification.py
python3 research/phase4/run_virtual_augmentation_fck.py   # or redraw_fig6_only.py for Fig.6 only

python3 research/phase4/latex_table_audit.py
npm test && npm run build
npx vite preview --host 127.0.0.1 --port 4173
node scripts/capture-fig0-white.mjs
```

---

## 5. Final verification sign-off

| Check | Result |
| --- | --- |
| `npm test` | **35/35 PASS** |
| `npm run build` | **PASS** |
| `latex_table_audit.py` | **12/12 PASS** |
| Thermodynamic violation (held-out / 56 sweeps / 2300 phase-map / Virtual MC) | **0.00%** |
| Python↔TS parity fixtures | **`< 1e-3` MPa** (covered by `npm test`) |
| Round 1 audit items | **CLOSED** (`research/REVIEW_AUDIT_LOG.md`) |
| Round 2 micro-defects (4/4) | **CLOSED** |

**Freeze declaration.** This package is the camera-ready, numerically frozen deliverable for Cosmoto Phase 4 / *Engineering Structures*. Further edits require an explicit thaw + new audit round.
