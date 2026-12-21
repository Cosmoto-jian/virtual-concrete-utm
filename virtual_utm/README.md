# Virtual UTM + $H^1$ Meso-PINN

Browser Virtual Universal Testing Machine (Three.js / React) with a frozen
**$H^1$ Sobolev Meso-PINN** constitutive engine and machine-coupled Sim-to-Real.

**Frozen weights:** `src/sim/surrogateWeights.json`  
**MD5:** `0170b8c0510199986d791d80a17f209c`  
**Seed:** 42  

## Quickstart (TypeScript simulator)

```bash
npm install
npm test      # 43/43
npm run build
npm run dev   # Vite app
```

**Refinements (this branch):** mix-proportion → `f_c` input (UCI Yeh, held-out metrics in UI),
Vu cylinder geometry presets, explicit LVDT vs frame-compliance displacement split, and live
`Π = K_m/K_{m,crit}` snap-back indicator. Frozen weights MD5 unchanged.

Standalone Chinese HTML showcase: [`../demo/index.html`](../demo/index.html).

Studio-white publication captures: `?bg=white&clean=1`  
Scripts: `node scripts/capture-fig0-white.mjs` (requires `vite preview`).  
Mix predictor export: `python3 scripts/mix_strength/fit_yeh_mix_predictor.py`.

## Python reproduction (research/)

```bash
# Phase 2 eval (uses frozen weights)
python3 research/eval/benchmark_phase2.py

# Phase 3/4 (lab data live under ../datasets or research caches)
python3 research/phase3_sim2real/calibrate_sim2real.py
python3 research/phase4/run_ablations.py
python3 research/phase4/make_figures.py
python3 research/phase4/run_parametric_sweeps.py
python3 research/phase4/run_snapback_verification.py
python3 research/phase4/run_virtual_augmentation_fck.py
python3 research/phase4/latex_table_audit.py
```

Raw Vu 40×80 B1 TXT curves for Application 5.2 ship in
`../datasets/vu2020_compression/vu_full_40mm_B1/` — symlink or copy into
`research/phase3_sim2real/_raw_cache/vu_full_40mm/` before running the
augmentation script.

## Layout

| Path | Role |
| --- | --- |
| `src/` | React/Three.js UTM + TS surrogate + physics |
| `research/meso_db/` | Meso solver + synthetic DB generators |
| `research/surrogate/` | $H^1$ training + weight checkpoints |
| `research/phase3_sim2real/` | Lab ingest + calibration |
| `research/phase4/` | Ablations, sweeps, snap-back, Virtual MC |
| `research/PHASE4_PAPER_PACKAGE.md` | Verbatim numeric source of truth |

Publication figures live under `../tex/fig*/` (not duplicated here).
