#!/usr/bin/env python3
"""Re-run Trial 2 with seed-consistent Meso-GT peak alignment.

The frozen Table E1 invert searches with seed=42 but evaluates with seed=42+int(f_c),
so targeting the surrogate peak (=f_c) recovers the same f_cu and the same peak mismatch.
This script inverts with the *evaluation* seed so achieved Meso-GT peak matches the
surrogate peak. Frozen Table E1 is not modified.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3] / "virtual_utm" / "research"
REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1] / "results"

sys.path[:0] = [
    str(ROOT / "surrogate"),
    str(ROOT / "phase3_sim2real"),
    str(ROOT / "phase4"),
    str(ROOT / "meso_db"),
]

from calibrate_sim2real import load_ensemble  # noqa: E402
from run_snapback_verification import (  # noqa: E402
    GEOM_150,
    KM_RIGID,
    PARITY_FC,
    SEED,
    calibrate_fcu_for_peak,
    meso_gt_curve,
    packed,
)
from run_all_trials import ensemble_curve, load_frozen_parity, md5  # noqa: E402

WEIGHTS = REPO / "virtual_utm" / "src" / "sim" / "surrogateWeights.json"


def calibrate_fcu_meso_seed_consistent(f_peak_target: float, geom: dict, seed: int) -> float:
    lo, hi = 18.0, 95.0
    for _ in range(26):
        mid = 0.5 * (lo + hi)
        gt = meso_gt_curve(mid, geom, seed=seed)
        if gt["f_peak_MPa"] < f_peak_target:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


def main() -> None:
    assert md5(WEIGHTS) == "0170b8c0510199986d791d80a17f209c"
    payload = json.loads(WEIGHTS.read_text())
    h1_m, h1_T = load_ensemble(payload, "compression")
    geom = GEOM_150
    frozen = load_frozen_parity()
    rows = []
    t0 = time.perf_counter()
    for fc in PARITY_FC:
        fr = frozen[float(fc)]
        f_cu_h1 = calibrate_fcu_for_peak(h1_m, h1_T, float(fc), geom)
        pk = packed(f_cu_h1, geom["L_mm"], KM_RIGID)
        sm = ensemble_curve(h1_m, pk, smooth=True)
        peak_surr = sm["f_peak_MPa"]
        eval_seed = SEED + int(fc)
        f_cu_aligned = calibrate_fcu_meso_seed_consistent(peak_surr, geom, eval_seed)
        gt_al = meso_gt_curve(f_cu_aligned, geom, seed=eval_seed)
        gt_nom_km = float(fr["Km_crit_MesoGT"])
        gt_nom_peak = float(fr["f_peak_MesoGT"])
        rows.append(
            {
                "f_c_target_MPa": float(fc),
                "f_peak_surrogate_MPa": peak_surr,
                "f_peak_MesoGT_nominal_MPa": gt_nom_peak,
                "f_peak_MesoGT_aligned_MPa": gt_al["f_peak_MPa"],
                "peak_ratio_surr_over_nominal_GT": peak_surr / max(gt_nom_peak, 1e-9),
                "peak_ratio_surr_over_aligned_GT": peak_surr / max(gt_al["f_peak_MPa"], 1e-9),
                "Km_crit_surrogate": sm["Km_crit"],
                "Km_crit_MesoGT_nominal": gt_nom_km,
                "Km_crit_MesoGT_peak_aligned": gt_al["Km_crit"],
                "Km_ratio_surr_over_nominal_GT": sm["Km_crit"] / max(gt_nom_km, 1e-9),
                "Km_ratio_surr_over_aligned_GT": sm["Km_crit"] / max(gt_al["Km_crit"], 1e-9),
                "abs_err_vs_nominal": abs(sm["Km_crit"] - gt_nom_km),
                "pct_err_vs_nominal": abs(sm["Km_crit"] - gt_nom_km) / max(gt_nom_km, 1e-9) * 100,
                "abs_err_vs_aligned": abs(sm["Km_crit"] - gt_al["Km_crit"]),
                "pct_err_vs_aligned": abs(sm["Km_crit"] - gt_al["Km_crit"]) / max(gt_al["Km_crit"], 1e-9) * 100,
                "f_cu_surrogate": f_cu_h1,
                "f_cu_MesoGT_aligned": f_cu_aligned,
                "eval_seed": eval_seed,
                "alignment_definition": (
                    "Meso-GT f_cu binary-searched with the same seed used for the final "
                    "trajectory (SEED+int(f_c)) so that the achieved peak matches the "
                    "surrogate ensemble-mean peak; distinct from frozen Table E1 invert "
                    "which searches at seed=42 and evaluates at SEED+int(f_c)."
                ),
            }
        )

    def r2(pred, gt):
        ss_res = float(np.sum((pred - gt) ** 2))
        ss_tot = float(np.sum((gt - np.mean(gt)) ** 2))
        return 1.0 - ss_res / max(ss_tot, 1e-12)

    km_s = np.array([r["Km_crit_surrogate"] for r in rows])
    km_n = np.array([r["Km_crit_MesoGT_nominal"] for r in rows])
    km_a = np.array([r["Km_crit_MesoGT_peak_aligned"] for r in rows])
    summary = {
        "elapsed_s": time.perf_counter() - t0,
        "nominal_GT_frozen_Table_E1": {
            "MAE": float(np.mean([r["abs_err_vs_nominal"] for r in rows])),
            "MAPE": float(np.mean([r["pct_err_vs_nominal"] for r in rows])),
            "R2": r2(km_s, km_n),
            "mean_peak_ratio_surr_over_GT": float(np.mean([r["peak_ratio_surr_over_nominal_GT"] for r in rows])),
            "mean_Km_ratio_surr_over_GT": float(np.mean([r["Km_ratio_surr_over_nominal_GT"] for r in rows])),
        },
        "peak_aligned_GT_seed_consistent": {
            "MAE": float(np.mean([r["abs_err_vs_aligned"] for r in rows])),
            "MAPE": float(np.mean([r["pct_err_vs_aligned"] for r in rows])),
            "R2": r2(km_s, km_a),
            "mean_peak_ratio_surr_over_GT": float(np.mean([r["peak_ratio_surr_over_aligned_GT"] for r in rows])),
            "mean_Km_ratio_surr_over_GT": float(np.mean([r["Km_ratio_surr_over_aligned_GT"] for r in rows])),
            "mean_aligned_peak_abs_err_MPa": float(
                np.mean([abs(r["f_peak_surrogate_MPa"] - r["f_peak_MesoGT_aligned_MPa"]) for r in rows])
            ),
        },
        "alignment": "seed-consistent calibrate_fcu_meso aiming at surrogate peak",
    }
    fields = list(rows[0].keys())
    with (OUT / "trial2_peak_aligned_Km_crit.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    (OUT / "trial2_peak_aligned_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    assert md5(WEIGHTS) == "0170b8c0510199986d791d80a17f209c"


if __name__ == "__main__":
    main()
