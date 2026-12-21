#!/usr/bin/env python3
"""Stencil-matched OLS W=5: surrogate vs Meso-GT under the same slope estimator.

Archived Table E1 artifacts store only scalar Km_crit (parity_Km_crit.csv), not
eps/sigma trajectories. Meso-GT curves are therefore regenerated under the frozen
parity protocol (f_cu_MesoGT from CSV; seed=42+int(f_c)) and checked to reproduce
the archived FD Km_crit before OLS is applied.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
ROOT = REPO / "virtual_utm" / "research"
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
    forward_postpeak_Ks,
    meso_gt_curve,
    packed,
)
from train_surrogate import encode_static, grid_s, predict_curve, smooth_compression_postpeak  # noqa: E402

WEIGHTS = REPO / "virtual_utm" / "src" / "sim" / "surrogateWeights.json"
PARITY = ROOT / "phase4" / "snapback" / "parity_Km_crit.csv"


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def km_from_ls_slopes(eps: np.ndarray, sigma: np.ndarray, L: float, A: float, W: int = 5) -> float:
    peak = int(np.argmax(sigma))
    slopes = []
    for i in range(peak, len(sigma) - W + 1):
        x = eps[i : i + W]
        y = sigma[i : i + W]
        x_m = float(np.mean(x))
        y_m = float(np.mean(y))
        den = float(np.sum((x - x_m) ** 2))
        if den < 1e-18:
            continue
        slope = float(np.sum((x - x_m) * (y - y_m)) / den)
        Ks = (A / (1000.0 * L)) * slope
        if Ks < 0:
            slopes.append(-Ks)
    if not slopes:
        km, _, _ = forward_postpeak_Ks(eps, sigma, L, A)
        return float(km)
    return float(max(slopes))


def metrics(pred, gt):
    pred = np.asarray(pred, float)
    gt = np.asarray(gt, float)
    abs_e = np.abs(pred - gt)
    pct = abs_e / np.maximum(gt, 1e-9) * 100
    ss_res = float(np.sum((pred - gt) ** 2))
    ss_tot = float(np.sum((gt - np.mean(gt)) ** 2))
    return {
        "MAE": float(np.mean(abs_e)),
        "MAPE": float(np.mean(pct)),
        "R2": float(1.0 - ss_res / max(ss_tot, 1e-12)),
    }


def main() -> None:
    assert md5(WEIGHTS) == "0170b8c0510199986d791d80a17f209c"
    payload = json.loads(WEIGHTS.read_text())
    h1_m, h1_T = load_ensemble(payload, "compression")
    geom = GEOM_150
    L, A = geom["L_mm"], geom["A_mm2"]

    frozen = {}
    with PARITY.open() as f:
        for row in csv.DictReader(f):
            frozen[float(row["f_c_MPa"])] = row

    rows = []
    for fc in PARITY_FC:
        fr = frozen[float(fc)]
        f_cu_gt = float(fr["f_cu_MesoGT"])
        km_gt_fd_archived = float(fr["Km_crit_MesoGT"])
        eval_seed = SEED + int(fc)
        gt = meso_gt_curve(f_cu_gt, geom, seed=eval_seed)
        km_gt_fd_recomputed, _, _ = forward_postpeak_Ks(gt["eps"], gt["sigma"], L, A)
        km_gt_ols = km_from_ls_slopes(gt["eps"], gt["sigma"], L, A, W=5)

        f_cu_h1 = calibrate_fcu_for_peak(h1_m, h1_T, float(fc), geom)
        pk = packed(f_cu_h1, L, KM_RIGID)
        sigs = []
        for model in h1_m:
            y, _ = model.forward(encode_static(pk["params"]))
            pred = predict_curve(y, pk["scales"], smooth=False)
            sigs.append(pred["sigma"])
        raw = np.mean(np.stack(sigs, 0), 0)
        eps = grid_s() * float(pk["scales"]["eps_max"])
        sm = smooth_compression_postpeak(raw, passes=2)
        km_surr_fd_raw, _, _ = forward_postpeak_Ks(eps, raw, L, A)
        km_surr_fd_smooth, _, _ = forward_postpeak_Ks(eps, sm, L, A)
        km_surr_ols = km_from_ls_slopes(eps, raw, L, A, W=5)

        rows.append(
            {
                "f_c_MPa": float(fc),
                "f_cu_MesoGT": f_cu_gt,
                "eval_seed": eval_seed,
                "Km_MesoGT_FD_archived": km_gt_fd_archived,
                "Km_MesoGT_FD_recomputed": float(km_gt_fd_recomputed),
                "Km_MesoGT_OLS_W5": float(km_gt_ols),
                "Km_surr_FD_raw": float(km_surr_fd_raw),
                "Km_surr_FD_smooth": float(km_surr_fd_smooth),
                "Km_surr_OLS_W5": float(km_surr_ols),
                "FD_recompute_abs_err_vs_archived": abs(float(km_gt_fd_recomputed) - km_gt_fd_archived),
            }
        )

    # verify regeneration fidelity
    max_regen_err = max(r["FD_recompute_abs_err_vs_archived"] for r in rows)

    summary = {
        "meso_gt_trajectory_files_archived": False,
        "archive_contents": "parity_Km_crit.csv stores scalar Km_crit only; no eps/sigma arrays",
        "regeneration_protocol": "meso_gt_curve(f_cu_MesoGT from CSV, seed=42+int(f_c))",
        "max_abs_err_FD_recompute_vs_archived_Km": max_regen_err,
        "regeneration_matches_archived_FD": bool(max_regen_err < 1e-6),
        "surr_OLS_vs_MesoGT_OLS_W5": metrics(
            [r["Km_surr_OLS_W5"] for r in rows],
            [r["Km_MesoGT_OLS_W5"] for r in rows],
        ),
        "surr_OLS_vs_MesoGT_FD_archived": metrics(
            [r["Km_surr_OLS_W5"] for r in rows],
            [r["Km_MesoGT_FD_archived"] for r in rows],
        ),
        "surr_smooth_FD_vs_MesoGT_FD_archived": metrics(
            [r["Km_surr_FD_smooth"] for r in rows],
            [r["Km_MesoGT_FD_archived"] for r in rows],
        ),
        "surr_raw_FD_vs_MesoGT_FD_archived": metrics(
            [r["Km_surr_FD_raw"] for r in rows],
            [r["Km_MesoGT_FD_archived"] for r in rows],
        ),
        "pre_specified_W": 5,
        "sensitivity_note": "No other W tuned; W=5 only as pre-specified",
        "problem1_status": (
            "not closed: 6.06% was cross-stencil (OLS surrogate vs FD Meso-GT). "
            "Like-for-like is surr_OLS vs MesoGT_OLS on regenerated curves."
        ),
    }

    fields = list(rows[0].keys())
    with (OUT / "problem1_ols_stencil_matched.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    (OUT / "problem1_ols_stencil_matched_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    assert md5(WEIGHTS) == "0170b8c0510199986d791d80a17f209c"


if __name__ == "__main__":
    main()
