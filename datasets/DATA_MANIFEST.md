# Data Manifest

All datasets shipped with this release are those used to produce the frozen
metrics in `FINAL_FREEZE_MANIFEST.md` (commit `c99ecdc`).

## Provenance & licenses

| Dataset | Path | DOI / source | License | Role |
| --- | --- | --- | --- | --- |
| Vu et al. (2020) compression | `vu2020_compression/` | `10.17632/vy8prn3dfg.1` (paper `10.1016/j.dib.2020.106477`) | CC BY 4.0 | Primary Sim-to-Real + Application 5.2 batches |
| Marcos-Meson et al. (2021) CMOD | `marcos_meson2021_tension/tension_cmod_sfrc.json` | `10.17632/tjxp7njgt2` (paper `10.3390/ma14102642`) | CC BY-NC 3.0 | OOD SFRC tension adaptation |
| Xiong et al. plain tension | `marcos_meson2021_tension/xiong_plain_direct_tension.json` | `10.17632/92sspx9p93` | CC BY 4.0 | Plain-tension peak honesty check |
| Synthetic Meso-GT | `synthetic_meso_benchmarks/` | Generated in-repo | Research / code license of this repo | Phase 2/4 training & verification |

## Inventory

### `vu2020_compression/`
- `vu_full_40mm_B1/` — full Vu 40×80 mm B1 TXT curves (mixes C/F/M; $N=44/46/44$).
- `real_lab_compression.json` — curated compression subset used by Phase 3/4.
- `real_lab_benchmark_full.json` — full offline lab benchmark blob.

### `marcos_meson2021_tension/`
- `tension_cmod_sfrc.json` — 10 SFRC CMOD curves.
- `xiong_plain_direct_tension.json` — 13 plain direct-tension curves.

### `synthetic_meso_benchmarks/`
- `dataset_v1.json` — Phase-2 meso database (generation: `virtual_utm/research/meso_db/generate_database.py`).
- `benchmark_report.json`, `parity_fixtures.json` — Phase-2 eval / Python↔TS parity.
- `phase4_ablation_report.json`, `parametric_sweep_report.json`, `snapback_report.json`.
- `augmentation_report.json`, `fck_blind_draws.csv` — Application 5.2 raw metrics.
- `sweeps/*.csv`, `snapback/*.csv` — raw sweep / snap-back tables.

## Schema notes
- Lab curves: arrays `strain` (or `cmod_mm`) + `stress_MPa`, with geometry metadata.
- Vu TXT: whitespace-separated `Strain Stress` columns with header line.
- Synthetic trajectories: see `dataset_v1.json` `trajectories[].params` + `eps`/`sigma`.
