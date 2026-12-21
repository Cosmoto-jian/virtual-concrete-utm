# Seeds and protocol (new trials 2026-12-21)

Frozen weights MD5 (must not change): `0170b8c0510199986d791d80a17f209c`

| Trial | Seed / formula | Notes |
|-------|----------------|-------|
| 1 | Meso-GT from frozen `parity_Km_crit.csv` (Table E1); surrogate eval uses calibrated `f_cu` | smoother on/off |
| 2 | Seed-consistent peak alignment: binary-search `f_cu` with `seed=42+int(f_c)` aiming at surrogate peak; evaluate with same seed | nominal GT = frozen Table E1; distinct from frozen invert (search seed 42, eval 42+fc) |
| 3 | Ablation C draws: `seed = 100 + 17*K + draw`, `n_draws=20` | does not replace frozen 4-draw table |
| 4 | Synthetic Km recovery: `np.random.default_rng(42)` | computational ID only |
| 5 | Same frozen ensemble members + frozen Meso-GT | n=5 members |
| 6 | Mix F, K=5; cal index stream `rng=default_rng(42+17*ord('F'))` after 30× size-3 advances; MC `42*100000+ord(mix)*1000+5*100+0` | widen tuned on cal only |
| 7 | Timing: meso `seed=42+i`, n_rep=30 | this machine only |

Script: `scripts/run_all_trials.py`  
Outputs: `results/`
