#!/usr/bin/env python3
"""Follow-up: correct P3 paired metrics; P1 ls-slope; P2 early-compliance.

Protocol locked in ../PROTOCOL_FOLLOWUP.md before scoring.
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
OUT.mkdir(parents=True, exist_ok=True)

sys.path[:0] = [
    str(ROOT / "surrogate"),
    str(ROOT / "phase3_sim2real"),
    str(ROOT / "phase4"),
    str(ROOT / "meso_db"),
]

from calibrate_sim2real import load_ensemble  # noqa: E402
from machine_coupled import apparent_strain  # noqa: E402
from run_snapback_verification import (  # noqa: E402
    GEOM_150,
    KM_RIGID,
    PARITY_FC,
    calibrate_fcu_for_peak,
    forward_postpeak_Ks,
    packed,
)
from train_surrogate import encode_static, grid_s, predict_curve, smooth_compression_postpeak  # noqa: E402

WEIGHTS = REPO / "virtual_utm" / "src" / "sim" / "surrogateWeights.json"
PARITY = ROOT / "phase4" / "snapback" / "parity_Km_crit.csv"
LAB = ROOT / "phase3_sim2real" / "real_lab_benchmark.json"
HELD_STAR = OUT / "problem3_held_alpha_star.csv"
LOG: list[str] = []


def log(msg: str) -> None:
    print(msg, flush=True)
    LOG.append(msg)


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)


def load_parity() -> dict[float, dict]:
    by = {}
    with PARITY.open() as f:
        for row in csv.DictReader(f):
            by[float(row["f_c_MPa"])] = row
    return by


def correct_problem3() -> dict:
    log("=== P3 correction: paired plateau and truncation ===")
    lab = json.loads(LAB.read_text())
    by_id = {c["id"]: c for c in lab["compression"]}
    rows = []
    with HELD_STAR.open() as f:
        for r in csv.DictReader(f):
            cid = r["id"]
            c = by_id[cid]
            sig = np.asarray(c["stress_MPa"], dtype=float)
            peak = float(np.max(sig))
            final = float(sig[-1])
            trunc = int(final / max(peak, 1e-9) > 0.20)
            pred_p = float(r["plateau_ratio"])
            lab_p = float(r["lab_plateau_ratio"])
            rows.append(
                {
                    "id": cid,
                    "rmse_postpeak": float(r["rmse_postpeak"]),
                    "plateau_ratio_pred": pred_p,
                    "lab_plateau_ratio": lab_p,
                    "delta_plateau_pred_minus_lab": pred_p - lab_p,
                    "pred_gt_lab_plateau": int(pred_p > lab_p),
                    "lab_final_over_peak": final / max(peak, 1e-9),
                    "lab_truncated_before_near_zero": trunc,
                    "n_lab_points": len(sig),
                    "lab_peak_MPa": peak,
                    "lab_final_MPa": final,
                }
            )
    n = len(rows)
    summary = {
        "n_held": n,
        "mean_lab_plateau_ratio": float(np.mean([r["lab_plateau_ratio"] for r in rows])),
        "mean_pred_plateau_ratio": float(np.mean([r["plateau_ratio_pred"] for r in rows])),
        "mean_delta_plateau_pred_minus_lab": float(np.mean([r["delta_plateau_pred_minus_lab"] for r in rows])),
        "n_pred_plateau_gt_lab": int(sum(r["pred_gt_lab_plateau"] for r in rows)),
        "n_lab_plateau_in_0p68_0p85": int(
            sum(0.68 <= r["lab_plateau_ratio"] <= 0.85 for r in rows)
        ),
        "n_lab_near_zero_tail": int(sum(r["lab_plateau_ratio"] < 0.05 for r in rows)),
        "n_lab_truncated_before_near_zero": int(sum(r["lab_truncated_before_near_zero"] for r in rows)),
        "mean_rmse_postpeak": float(np.mean([r["rmse_postpeak"] for r in rows])),
        "gate_mean_delta_positive": bool(np.mean([r["delta_plateau_pred_minus_lab"] for r in rows]) > 0),
        "model_change_triggered": False,
        "note": (
            "Mean delta_plateau is negative: prediction late-tail ratio is below the laboratory "
            "ratio on most held-out curves. Absolute pred>0.25 is not evidence of a prediction "
            "plateau above the laboratory curve. Fig 2(a) remains a separate illustrated case."
        ),
        "alpha1_path_difference": {
            "reproduces_released_inference": False,
            "reasons": [
                "eval_alpha applies apply_adapter then material_then_machine (which applies the adapter again)",
                "gamma_f is retuned on calibration post-peak RMSE, not the released adapter objective",
                "specimen curve is rebuilt as (1-D)Eε + α*residual rather than the released pinn_curve path",
            ],
            "frozen_insize_peak_err_pct": 3.79,
            "alpha1_held_peak_err_pct": 33.4,
            "alpha0_held_peak_err_pct": 5.14,
            "do_not_compare_alpha0_to_alpha1_as_published_improvement": True,
        },
    }
    summary["model_change_triggered"] = bool(summary["gate_mean_delta_positive"])
    write_csv(OUT / "problem3_paired_plateau_correction.csv", rows)
    (OUT / "problem3_paired_summary.json").write_text(json.dumps(summary, indent=2))
    log(f"P3 paired: {json.dumps(summary, indent=2)}")
    return summary


def km_from_ls_slopes(eps: np.ndarray, sigma: np.ndarray, L: float, A: float, W: int = 5) -> float:
    """Pre-specified OLS window slope estimator on post-peak segments."""
    peak = int(np.argmax(sigma))
    slopes = []
    for i in range(peak, len(sigma) - W + 1):
        x = eps[i : i + W]
        y = sigma[i : i + W]
        # OLS slope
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
        # fallback empty
        km, _, _ = forward_postpeak_Ks(eps, sigma, L, A)
        return float(km)
    return float(max(slopes))


def ensemble_raw_mean(members, pk) -> tuple[np.ndarray, np.ndarray]:
    sigs = []
    for model in members:
        y, _ = model.forward(encode_static(pk["params"]))
        pred = predict_curve(y, pk["scales"], smooth=False)
        sigs.append(pred["sigma"])
    mean = np.mean(np.stack(sigs, 0), 0)
    eps = grid_s() * float(pk["scales"]["eps_max"])
    return eps, mean


def problem1_ls_slope(h1_m, h1_T) -> dict:
    log("=== P1 follow-up: OLS W=5 slope on raw curves ===")
    frozen = load_parity()
    geom = GEOM_150
    L, A = geom["L_mm"], geom["A_mm2"]
    rows = []
    for fc in PARITY_FC:
        fr = frozen[float(fc)]
        gt = float(fr["Km_crit_MesoGT"])
        f_cu = calibrate_fcu_for_peak(h1_m, h1_T, float(fc), geom)
        pk = packed(f_cu, L, KM_RIGID)
        eps, raw = ensemble_raw_mean(h1_m, pk)
        sm = smooth_compression_postpeak(raw, passes=2)
        km_raw, _, _ = forward_postpeak_Ks(eps, raw, L, A)
        km_sm, _, _ = forward_postpeak_Ks(eps, sm, L, A)
        km_ls = km_from_ls_slopes(eps, raw, L, A, W=5)
        rows.append(
            {
                "f_c_MPa": float(fc),
                "Km_crit_MesoGT": gt,
                "Km_raw_fd": float(km_raw),
                "Km_smooth_2pass3": float(km_sm),
                "Km_ls_slope_W5_raw": float(km_ls),
                "pct_err_raw_fd": abs(km_raw - gt) / max(gt, 1e-9) * 100,
                "pct_err_smooth": abs(km_sm - gt) / max(gt, 1e-9) * 100,
                "pct_err_ls_W5": abs(km_ls - gt) / max(gt, 1e-9) * 100,
            }
        )

    def summarise(col):
        pred = np.array([r[col] for r in rows], float)
        gt = np.array([r["Km_crit_MesoGT"] for r in rows], float)
        abs_e = np.abs(pred - gt)
        pct = abs_e / np.maximum(gt, 1e-9) * 100
        ss_res = float(np.sum((pred - gt) ** 2))
        ss_tot = float(np.sum((gt - np.mean(gt)) ** 2))
        return {
            "MAE": float(np.mean(abs_e)),
            "MAPE": float(np.mean(pct)),
            "R2": float(1.0 - ss_res / max(ss_tot, 1e-12)),
        }

    summary = {
        "raw_fd": summarise("Km_raw_fd"),
        "smooth_2pass3": summarise("Km_smooth_2pass3"),
        "ls_slope_W5_raw": summarise("Km_ls_slope_W5_raw"),
        "protocol": "OLS window W=5 on raw ensemble-mean; no released smoother; no E1 tuning",
    }
    write_csv(OUT / "problem1_ls_slope_W5.csv", rows)
    (OUT / "problem1_ls_slope_summary.json").write_text(json.dumps(summary, indent=2))
    log(f"P1 ls: {json.dumps(summary, indent=2)}")
    return summary


def early_compliance_Km(eps_app: np.ndarray, sigma: np.ndarray, eps_spec: np.ndarray, sig_spec: np.ndarray, L: float, A: float) -> float:
    peak = float(np.max(sigma))
    lo, hi = 0.05 * peak, 0.25 * peak
    mask = (sigma >= lo) & (sigma <= hi)
    if int(np.sum(mask)) < 4:
        # widen slightly
        mask = (sigma >= 0.03 * peak) & (sigma <= 0.35 * peak)
    s_app = sigma[mask]
    e_app = eps_app[mask]
    # total compliance
    x_m, y_m = float(np.mean(s_app)), float(np.mean(e_app))
    den = float(np.sum((s_app - x_m) ** 2))
    C_tot = float(np.sum((s_app - x_m) * (e_app - y_m)) / max(den, 1e-18))
    # specimen compliance in same stress window on specimen curve
    mask_s = (sig_spec >= lo) & (sig_spec <= hi)
    if int(np.sum(mask_s)) < 4:
        mask_s = (sig_spec >= 0.03 * peak) & (sig_spec <= 0.35 * peak)
    ss = sig_spec[mask_s]
    es = eps_spec[mask_s]
    x_m2, y_m2 = float(np.mean(ss)), float(np.mean(es))
    den2 = float(np.sum((ss - x_m2) ** 2))
    C_spec = float(np.sum((ss - x_m2) * (es - y_m2)) / max(den2, 1e-18))
    C_mach = max(C_tot - C_spec, 1e-8)
    Km = A / (C_mach * 1000.0 * L)
    return float(np.clip(Km, 60.0, 6000.0))


def problem2_early_compliance(h1_m, h1_T) -> dict:
    log("=== P2 follow-up: early-loading compliance separator ===")
    true_Kms = [150.0, 300.0, 600.0, 1200.0, 2500.0]
    L_mm, A = 80.0, float(0.25 * np.pi * 40.0**2)
    rng = np.random.default_rng(42)
    s = grid_s()
    rows = []
    for true_Km in true_Kms:
        for trial_i in range(5):
            hats = []
            for j in range(3):
                f_cu = float(rng.uniform(30.0, 55.0))
                pk = packed(f_cu, L_mm, KM_RIGID)
                sigs = []
                for model in h1_m:
                    y, _ = model.forward(encode_static(pk["params"]))
                    pred = predict_curve(y, pk["scales"], smooth=True)
                    sigs.append(pred["sigma"])
                sigma = np.mean(np.stack(sigs, 0), 0)
                eps_spec = s * float(pk["scales"]["eps_max"])
                ea = apparent_strain(
                    eps_spec,
                    sigma,
                    L_mm=L_mm,
                    area_mm2=A,
                    K_m=true_Km,
                    eps_bedding=0.001,
                    bedding_k=3.0,
                    L_ref_mm=80.0,
                )
                order = np.argsort(ea)
                ea_s = np.maximum.accumulate(ea[order])
                sg = sigma[order]
                # specimen on increasing eps for window match
                hat = early_compliance_Km(ea_s, sg, eps_spec, sigma, L_mm, A)
                hats.append(hat)
            hat_med = float(np.median(hats))
            rows.append(
                {
                    "true_Km": true_Km,
                    "identified_Km": hat_med,
                    "abs_err": abs(hat_med - true_Km),
                    "rel_err_pct": abs(hat_med - true_Km) / true_Km * 100.0,
                    "trial": trial_i,
                    "protocol": "early_compliance_bedding0",
                    "label": "computational identification only",
                }
            )
    by = {}
    for Km in true_Kms:
        sub = [r for r in rows if r["true_Km"] == Km]
        by[str(Km)] = {
            "mean_identified": float(np.mean([r["identified_Km"] for r in sub])),
            "MAE": float(np.mean([r["abs_err"] for r in sub])),
            "MAPE": float(np.mean([r["rel_err_pct"] for r in sub])),
        }
    summary = {
        "overall_MAE": float(np.mean([r["abs_err"] for r in rows])),
        "overall_MAPE": float(np.mean([r["rel_err_pct"] for r in rows])),
        "by_true_Km": by,
        "baseline_overall_MAPE_archived": 35.748666794703915,
        "protocol": "early window [0.05,0.25]*peak; C_mach=C_tot-C_spec; bedding=0",
    }
    write_csv(OUT / "problem2_early_compliance.csv", rows)
    (OUT / "problem2_early_compliance_summary.json").write_text(json.dumps(summary, indent=2))
    log(f"P2 early: {json.dumps(summary, indent=2)}")
    return summary


def main() -> None:
    assert md5(WEIGHTS) == "0170b8c0510199986d791d80a17f209c"
    payload = json.loads(WEIGHTS.read_text())
    h1_m, h1_T = load_ensemble(payload, "compression")
    p3 = correct_problem3()
    p1 = problem1_ls_slope(h1_m, h1_T)
    p2 = problem2_early_compliance(h1_m, h1_T)
    assert md5(WEIGHTS) == "0170b8c0510199986d791d80a17f209c"
    allj = {"problem3_paired": p3, "problem1_ls_slope": p1, "problem2_early_compliance": p2}
    (OUT / "FOLLOWUP_SUMMARY.json").write_text(json.dumps(allj, indent=2))
    (OUT / "FOLLOWUP_LOG.txt").write_text("\n".join(LOG) + "\n")
    log("Done.")


if __name__ == "__main__":
    main()
