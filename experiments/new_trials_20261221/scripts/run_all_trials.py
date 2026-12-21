#!/usr/bin/env python3
"""New computational trials (2026-12-21). Does not modify frozen weights/tables.

Outputs under experiments/new_trials_20261221/results/.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3] / "virtual_utm" / "research"
REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1] / "results"
OUT.mkdir(parents=True, exist_ok=True)

sys.path[:0] = [
    str(ROOT / "surrogate"),
    str(ROOT / "phase3_sim2real"),
    str(ROOT / "phase4"),
    str(ROOT / "meso_db"),
]

from calibrate_sim2real import load_ensemble, fit_adapter  # noqa: E402
from machine_coupled import (  # noqa: E402
    apparent_strain,
    fit_machine_coupled,
    interpolate_on_lab_strain,
    material_then_machine,
    metrics_on_lab_axis,
    specimen_geometry,
)
from run_ablations import ablation_c  # noqa: E402
from run_snapback_verification import (  # noqa: E402
    GEOM_150,
    KM_RIGID,
    MU,
    PARITY_FC,
    PHI_AGG,
    ALPHA_ITZ,
    SEED,
    calibrate_fcu_for_peak,
    calibrate_fcu_meso_for_peak,
    forward_postpeak_Ks,
    meso_gt_curve,
    packed,
)
from run_virtual_augmentation_fck import (  # noqa: E402
    load_batch,
    virtual_population,
    curve_fidelity,
)
from train_surrogate import (  # noqa: E402
    encode_static,
    ensemble_predict,
    grid_s,
    predict_curve,
)

WEIGHTS = REPO / "virtual_utm" / "src" / "sim" / "surrogateWeights.json"
C0_WEIGHTS = REPO / "virtual_utm" / "research" / "surrogate" / "surrogateWeights_C0_baseline.json"
LAB = ROOT / "phase3_sim2real" / "real_lab_benchmark.json"
LOG: list[str] = []


def log(msg: str) -> None:
    print(msg, flush=True)
    LOG.append(msg)


def md5(path: Path) -> str:
    h = hashlib.md5()
    h.update(path.read_bytes())
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    if not rows:
        return
    fields = fields or list(rows[0].keys())
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fields})


def ensemble_curve(members, packed_dict, *, smooth: bool) -> dict:
    """Ensemble-mean curve with explicit smoother control."""
    sigs = []
    member_km = []
    geom_L = float(packed_dict["params"]["L_mm"])
    # A from GEOM_150 convention when L=150 cube
    A = geom_L * geom_L
    for model in members:
        y, _ = model.forward(encode_static(packed_dict["params"]))
        pred = predict_curve(y, packed_dict["scales"], smooth=smooth)
        eps = np.asarray(pred["eps"], dtype=float)
        sig = np.asarray(pred["sigma"], dtype=float)
        sigs.append(sig)
        km, _, _ = forward_postpeak_Ks(eps, sig, geom_L, A)
        member_km.append(km)
    S = np.stack(sigs, axis=0)
    mean = S.mean(axis=0)
    eps = np.asarray(predict_curve(members[0].forward(encode_static(packed_dict["params"]))[0], packed_dict["scales"], smooth=smooth)["eps"])
    # rebuild eps from scales
    s = grid_s()
    eps = s * float(packed_dict["scales"]["eps_max"])
    km_mean, peak_idx, _ = forward_postpeak_Ks(eps, mean, geom_L, A)
    return {
        "eps": eps,
        "sigma": mean,
        "Km_crit": float(km_mean),
        "Km_crit_members": [float(x) for x in member_km],
        "Km_crit_std_pop": float(np.std(member_km)),  # ddof=0
        "f_peak_MPa": float(np.max(mean)),
        "peak_idx": int(peak_idx),
        "member_peaks": [float(np.max(s)) for s in sigs],
    }


def load_frozen_parity() -> dict[float, dict]:
    """Frozen Table E1 / parity_Km_crit.csv — do not recompute Meso-GT reference."""
    path = ROOT / "phase4" / "snapback" / "parity_Km_crit.csv"
    by_fc: dict[float, dict] = {}
    with path.open() as f:
        for row in csv.DictReader(f):
            by_fc[float(row["f_c_MPa"])] = row
    return by_fc


def trial1_no_smoother(h1_members, h1_T, c0_members, c0_T) -> dict:
    log("=== Trial 1: no-smoother ablation for K_m,crit ===")
    geom = GEOM_150
    frozen = load_frozen_parity()
    rows = []
    for fc in PARITY_FC:
        fr = frozen[float(fc)]
        gt_km = float(fr["Km_crit_MesoGT"])
        gt_peak = float(fr["f_peak_MesoGT"])
        f_cu_gt = float(fr["f_cu_MesoGT"])

        f_cu_h1 = calibrate_fcu_for_peak(h1_members, h1_T, float(fc), geom)
        pk = packed(f_cu_h1, geom["L_mm"], KM_RIGID)
        sm = ensemble_curve(h1_members, pk, smooth=True)
        raw = ensemble_curve(h1_members, pk, smooth=False)

        f_cu_c0 = calibrate_fcu_for_peak(c0_members, c0_T, float(fc), geom)
        pk0 = packed(f_cu_c0, geom["L_mm"], KM_RIGID)
        c0_sm = ensemble_curve(c0_members, pk0, smooth=True)
        c0_raw = ensemble_curve(c0_members, pk0, smooth=False)

        rows.append(
            {
                "f_c_MPa": float(fc),
                "f_cu_H1": float(f_cu_h1),
                "f_cu_MesoGT": f_cu_gt,
                "f_peak_H1_smooth": sm["f_peak_MPa"],
                "f_peak_H1_raw": raw["f_peak_MPa"],
                "f_peak_MesoGT": gt_peak,
                "Km_crit_H1_smooth": sm["Km_crit"],
                "Km_crit_H1_raw": raw["Km_crit"],
                "Km_crit_C0_smooth": c0_sm["Km_crit"],
                "Km_crit_C0_raw": c0_raw["Km_crit"],
                "Km_crit_MesoGT": gt_km,
                "frozen_Km_crit_PINN_mean": float(fr["Km_crit_PINN_mean"]),
                "abs_err_H1_smooth": abs(sm["Km_crit"] - gt_km),
                "abs_err_H1_raw": abs(raw["Km_crit"] - gt_km),
                "pct_err_H1_smooth": abs(sm["Km_crit"] - gt_km) / max(gt_km, 1e-9) * 100,
                "pct_err_H1_raw": abs(raw["Km_crit"] - gt_km) / max(gt_km, 1e-9) * 100,
                "abs_err_C0_smooth": abs(c0_sm["Km_crit"] - gt_km),
                "abs_err_C0_raw": abs(c0_raw["Km_crit"] - gt_km),
                "pct_err_C0_smooth": abs(c0_sm["Km_crit"] - gt_km) / max(gt_km, 1e-9) * 100,
                "pct_err_C0_raw": abs(c0_raw["Km_crit"] - gt_km) / max(gt_km, 1e-9) * 100,
                "Km_members_H1_raw": json.dumps(raw["Km_crit_members"]),
                "Km_std_H1_raw": raw["Km_crit_std_pop"],
            }
        )

    def summarise(prefix_abs, prefix_pct, km_col):
        abs_errs = [r[prefix_abs] for r in rows]
        pct_errs = [r[prefix_pct] for r in rows]
        km = np.array([r[km_col] for r in rows], dtype=float)
        gt = np.array([r["Km_crit_MesoGT"] for r in rows], dtype=float)
        ss_res = float(np.sum((km - gt) ** 2))
        ss_tot = float(np.sum((gt - np.mean(gt)) ** 2))
        r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
        return {
            "MAE_kN_per_mm": float(np.mean(abs_errs)),
            "MAPE_pct": float(np.mean(pct_errs)),
            "R2": float(r2),
        }

    h1s = summarise("abs_err_H1_smooth", "pct_err_H1_smooth", "Km_crit_H1_smooth")
    h1r = summarise("abs_err_H1_raw", "pct_err_H1_raw", "Km_crit_H1_raw")
    c0s = summarise("abs_err_C0_smooth", "pct_err_C0_smooth", "Km_crit_C0_smooth")
    c0r = summarise("abs_err_C0_raw", "pct_err_C0_raw", "Km_crit_C0_raw")
    summary = {
        "H1_smooth": h1s,
        "H1_raw_no_smoother": h1r,
        "C0_smooth": c0s,
        "C0_raw_no_smoother": c0r,
        "H1_advantage_smooth_vs_C0_MAPE": float(c0s["MAPE_pct"] - h1s["MAPE_pct"]),
        "H1_advantage_raw_vs_C0_MAPE": float(c0r["MAPE_pct"] - h1r["MAPE_pct"]),
        "H1_advantage_survives_without_smoother": bool(h1r["MAPE_pct"] < c0r["MAPE_pct"] and h1r["MAE_kN_per_mm"] < c0r["MAE_kN_per_mm"]),
        "note": "Meso-GT K_m,crit taken from frozen parity_Km_crit.csv (Table E1). smoother=False disables fixed 2-pass 3-point post-peak filter.",
    }
    write_csv(OUT / "trial1_no_smoother_Km_crit.csv", rows)
    (OUT / "trial1_no_smoother_summary.json").write_text(json.dumps(summary, indent=2))
    log(f"Trial1 summary: {json.dumps(summary)}")
    return summary


def calibrate_fcu_meso_seed_consistent(f_peak_target: float, geom: dict, seed: int) -> float:
    """Binary-search f_cu with the *same* seed used for the final Meso-GT run."""
    lo, hi = 18.0, 95.0
    for _ in range(26):
        mid = 0.5 * (lo + hi)
        gt = meso_gt_curve(mid, geom, seed=seed)
        if gt["f_peak_MPa"] < f_peak_target:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


def trial2_peak_aligned(h1_members, h1_T) -> dict:
    log("=== Trial 2: peak-aligned Meso-GT comparison ===")
    geom = GEOM_150
    frozen = load_frozen_parity()
    rows = []
    for fc in PARITY_FC:
        fr = frozen[float(fc)]
        f_cu_h1 = calibrate_fcu_for_peak(h1_members, h1_T, float(fc), geom)
        pk = packed(f_cu_h1, geom["L_mm"], KM_RIGID)
        sm = ensemble_curve(h1_members, pk, smooth=True)
        peak_surr = sm["f_peak_MPa"]
        # Nominal = frozen Table E1 Meso-GT (not peak-matched to surrogate).
        gt_nominal_km = float(fr["Km_crit_MesoGT"])
        gt_nominal_peak = float(fr["f_peak_MesoGT"])
        # Alignment: invert with evaluation seed so achieved peak matches surrogate peak.
        eval_seed = SEED + int(fc)
        f_cu_gt_aligned = calibrate_fcu_meso_seed_consistent(peak_surr, geom, eval_seed)
        gt_aligned = meso_gt_curve(f_cu_gt_aligned, geom, seed=eval_seed)
        rows.append(
            {
                "f_c_target_MPa": float(fc),
                "f_peak_surrogate_MPa": peak_surr,
                "f_peak_MesoGT_nominal_MPa": gt_nominal_peak,
                "f_peak_MesoGT_aligned_MPa": gt_aligned["f_peak_MPa"],
                "peak_ratio_surr_over_nominal_GT": peak_surr / max(gt_nominal_peak, 1e-9),
                "peak_ratio_surr_over_aligned_GT": peak_surr / max(gt_aligned["f_peak_MPa"], 1e-9),
                "Km_crit_surrogate": sm["Km_crit"],
                "Km_crit_MesoGT_nominal": gt_nominal_km,
                "Km_crit_MesoGT_peak_aligned": gt_aligned["Km_crit"],
                "Km_ratio_surr_over_nominal_GT": sm["Km_crit"] / max(gt_nominal_km, 1e-9),
                "Km_ratio_surr_over_aligned_GT": sm["Km_crit"] / max(gt_aligned["Km_crit"], 1e-9),
                "abs_err_vs_nominal": abs(sm["Km_crit"] - gt_nominal_km),
                "pct_err_vs_nominal": abs(sm["Km_crit"] - gt_nominal_km) / max(gt_nominal_km, 1e-9) * 100,
                "abs_err_vs_aligned": abs(sm["Km_crit"] - gt_aligned["Km_crit"]),
                "pct_err_vs_aligned": abs(sm["Km_crit"] - gt_aligned["Km_crit"]) / max(gt_aligned["Km_crit"], 1e-9) * 100,
                "f_cu_surrogate": f_cu_h1,
                "f_cu_MesoGT_aligned": f_cu_gt_aligned,
                "eval_seed": eval_seed,
                "alignment_definition": (
                    "Meso-GT f_cu binary-searched with the same seed as the final trajectory "
                    "(SEED+int(f_c)) so achieved peak matches surrogate ensemble-mean peak; "
                    "distinct from frozen Table E1 invert (search seed=42, eval SEED+int(f_c))."
                ),
            }
        )
    abs_n = [r["abs_err_vs_nominal"] for r in rows]
    pct_n = [r["pct_err_vs_nominal"] for r in rows]
    abs_a = [r["abs_err_vs_aligned"] for r in rows]
    pct_a = [r["pct_err_vs_aligned"] for r in rows]
    km_s = np.array([r["Km_crit_surrogate"] for r in rows])
    km_n = np.array([r["Km_crit_MesoGT_nominal"] for r in rows])
    km_a = np.array([r["Km_crit_MesoGT_peak_aligned"] for r in rows])

    def r2(pred, gt):
        ss_res = float(np.sum((pred - gt) ** 2))
        ss_tot = float(np.sum((gt - np.mean(gt)) ** 2))
        return 1.0 - ss_res / max(ss_tot, 1e-12)

    summary = {
        "nominal_GT_frozen_Table_E1": {
            "MAE": float(np.mean(abs_n)),
            "MAPE": float(np.mean(pct_n)),
            "R2": r2(km_s, km_n),
            "mean_peak_ratio_surr_over_GT": float(np.mean([r["peak_ratio_surr_over_nominal_GT"] for r in rows])),
            "mean_Km_ratio_surr_over_GT": float(np.mean([r["Km_ratio_surr_over_nominal_GT"] for r in rows])),
        },
        "peak_aligned_GT_seed_consistent": {
            "MAE": float(np.mean(abs_a)),
            "MAPE": float(np.mean(pct_a)),
            "R2": r2(km_s, km_a),
            "mean_peak_ratio_surr_over_GT": float(np.mean([r["peak_ratio_surr_over_aligned_GT"] for r in rows])),
            "mean_Km_ratio_surr_over_GT": float(np.mean([r["Km_ratio_surr_over_aligned_GT"] for r in rows])),
        },
        "alignment": "seed-consistent calibrate_fcu_meso aiming at surrogate peak",
    }
    write_csv(OUT / "trial2_peak_aligned_Km_crit.csv", rows)
    (OUT / "trial2_peak_aligned_summary.json").write_text(json.dumps(summary, indent=2))
    log(f"Trial2 summary: {json.dumps(summary)}")
    return summary


def trial3_ablation_c(h1_members, h1_T, n_draws: int = 20) -> dict:
    log(f"=== Trial 3: Ablation C with n_draws={n_draws} ===")
    lab = json.loads(LAB.read_text())
    t0 = time.perf_counter()
    report = ablation_c(h1_members, h1_T, lab, n_draws=n_draws)
    elapsed = time.perf_counter() - t0
    rows = []
    for kind in ("material", "machine_coupled"):
        for Kkey, block in report[kind].items():
            rows.append(
                {
                    "adapter": kind,
                    "K": int(Kkey[1:]),
                    "n_draws": block["n_draws"],
                    "rmse_mean": block["rmse"]["mean"],
                    "rmse_std": block["rmse"]["std"],
                    "r2_mean": block["r2"]["mean"],
                    "r2_std": block["r2"]["std"],
                    "uq_cov_mean": block["uq_coverage_pct"]["mean"],
                    "uq_cov_std": block["uq_coverage_pct"]["std"],
                    "seed_formula": "100+17*K+draw",
                }
            )
    # monotonicity check on machine RMSE means
    mach = sorted([r for r in rows if r["adapter"] == "machine_coupled" and r["K"] > 0], key=lambda r: r["K"])
    rmses = [r["rmse_mean"] for r in mach]
    nonmono = any(rmses[i] < rmses[i - 1] and rmses[i + 1] < rmses[i] for i in range(1, len(rmses) - 1)) if len(rmses) >= 3 else False
    # also: not strictly decreasing
    not_monotone_decreasing = any(rmses[i] > rmses[i - 1] for i in range(1, len(rmses)))
    summary = {
        "n_draws": n_draws,
        "elapsed_s": elapsed,
        "machine_rmse_by_K": {str(r["K"]): {"mean": r["rmse_mean"], "std": r["rmse_std"]} for r in mach},
        "not_monotone_decreasing": bool(not_monotone_decreasing),
        "local_nonmonotonicity_detected": bool(nonmono),
        "seed_formula": "100 + 17*K + draw",
    }
    write_csv(OUT / "trial3_ablation_c_more_draws.csv", rows)
    (OUT / "trial3_ablation_c_summary.json").write_text(json.dumps({"summary": summary, "raw": report}, indent=2))
    log(f"Trial3 summary: {json.dumps(summary)}")
    return summary


def trial4_km_recovery(h1_members, h1_T) -> dict:
    log("=== Trial 4: computational machine-stiffness recovery ===")
    # Synthetic lab curves: PINN specimen + known Km/bedding via series map
    true_Kms = [150.0, 300.0, 600.0, 1200.0, 2500.0]
    L_mm, A = 80.0, float(0.25 * np.pi * 40.0**2)
    rows = []
    rng = np.random.default_rng(42)
    for true_Km in true_Kms:
        for trial_i in range(5):
            f_cu = float(rng.uniform(30.0, 55.0))
            pk = packed(f_cu, L_mm, KM_RIGID)
            pred = ensemble_predict(h1_members, pk, temperature=h1_T)
            s = grid_s()
            eps_spec = s * float(pk["scales"]["eps_max"])
            sigma = np.asarray(pred["sigma"], dtype=float)
            eps_app = apparent_strain(
                eps_spec,
                sigma,
                L_mm=L_mm,
                area_mm2=A,
                K_m=true_Km,
                eps_bedding=0.001,
                bedding_k=3.0,
                L_ref_mm=80.0,
            )
            # synthetic lab curve on increasing eps_app axis
            order = np.argsort(eps_app)
            ea = np.maximum.accumulate(eps_app[order])
            sg = sigma[order]
            curve = {
                "strain": ea.tolist(),
                "stress_MPa": sg.tolist(),
                "f_peak_MPa": float(np.max(sg)),
                "diameter_mm": 40.0,
                "height_mm": 80.0,
                "id": f"synth_Km{true_Km}_{trial_i}",
            }
            # Few-shot identify from K=3 nearby synthetics at same Km
            cals = [curve]
            for j in range(2):
                f2 = float(rng.uniform(30.0, 55.0))
                pk2 = packed(f2, L_mm, KM_RIGID)
                pred2 = ensemble_predict(h1_members, pk2, temperature=h1_T)
                eps2 = s * float(pk2["scales"]["eps_max"])
                sig2 = np.asarray(pred2["sigma"], dtype=float)
                ea2 = apparent_strain(eps2, sig2, L_mm=L_mm, area_mm2=A, K_m=true_Km, eps_bedding=0.001, bedding_k=3.0, L_ref_mm=80.0)
                o2 = np.argsort(ea2)
                ea2s = np.maximum.accumulate(ea2[o2])
                cals.append(
                    {
                        "strain": ea2s.tolist(),
                        "stress_MPa": sig2[o2].tolist(),
                        "f_peak_MPa": float(np.max(sig2)),
                        "diameter_mm": 40.0,
                        "height_mm": 80.0,
                        "id": f"cal_{true_Km}_{trial_i}_{j}",
                    }
                )
            ad = fit_machine_coupled(h1_members, h1_T, cals, "compression")
            hat = float(ad.get("K_m", np.nan))
            rows.append(
                {
                    "true_Km": true_Km,
                    "identified_Km": hat,
                    "abs_err": abs(hat - true_Km),
                    "rel_err_pct": abs(hat - true_Km) / true_Km * 100.0,
                    "hit_clip_6000": int(abs(hat - 6000.0) < 1e-6),
                    "eps_bedding_id": float(ad.get("eps_bedding", np.nan)),
                    "trial": trial_i,
                    "label": "computational identification check only",
                }
            )
    by_km = {}
    for Km in true_Kms:
        sub = [r for r in rows if r["true_Km"] == Km]
        by_km[str(Km)] = {
            "mean_identified": float(np.mean([r["identified_Km"] for r in sub])),
            "MAE": float(np.mean([r["abs_err"] for r in sub])),
            "MAPE": float(np.mean([r["rel_err_pct"] for r in sub])),
            "n": len(sub),
        }
    summary = {
        "overall_MAE": float(np.mean([r["abs_err"] for r in rows])),
        "overall_MAPE": float(np.mean([r["rel_err_pct"] for r in rows])),
        "by_true_Km": by_km,
        "n_clip_6000": int(sum(r["hit_clip_6000"] for r in rows)),
        "scope": "computational identification on synthetic series-coupled curves; not measured press stiffness",
    }
    write_csv(OUT / "trial4_km_recovery.csv", rows)
    (OUT / "trial4_km_recovery_summary.json").write_text(json.dumps(summary, indent=2))
    log(f"Trial4 summary: {json.dumps(summary)}")
    return summary


def trial5_nonneg_uq(h1_members, h1_T) -> dict:
    log("=== Trial 5: non-negative K_m,crit uncertainty ===")
    geom = GEOM_150
    rows = []
    for fc in PARITY_FC:
        f_cu = calibrate_fcu_for_peak(h1_members, h1_T, float(fc), geom)
        pk = packed(f_cu, geom["L_mm"], KM_RIGID)
        rec = ensemble_curve(h1_members, pk, smooth=True)
        members = np.asarray(rec["Km_crit_members"], dtype=float)
        mean = float(rec["Km_crit"])
        s = float(rec["Km_crit_std_pop"])
        two_sided_lo = mean - 1.96 * s
        one_sided = mean + 1.96 * s
        # Member-minmax interval (always non-negative if members are)
        mmin, mmax = float(np.min(members)), float(np.max(members))
        # With n=5, empirical percentiles are coarse
        p10, p50, p90 = [float(np.percentile(members, q)) for q in (10, 50, 90)]
        frozen = load_frozen_parity()
        gt_km = float(frozen[float(fc)]["Km_crit_MesoGT"])
        rows.append(
            {
                "f_c_MPa": float(fc),
                "Km_crit_mean_curve": mean,
                "Km_crit_member_min": mmin,
                "Km_crit_member_max": mmax,
                "Km_crit_member_p10": p10,
                "Km_crit_member_p50": p50,
                "Km_crit_member_p90": p90,
                "two_sided_lo_1p96s": two_sided_lo,
                "one_sided_95": one_sided,
                "two_sided_lo_negative": int(two_sided_lo < 0),
                "Km_crit_MesoGT": gt_km,
                "gt_in_member_minmax": int(mmin - 1e-9 <= gt_km <= mmax + 1e-9),
                "gt_le_one_sided_95": int(gt_km <= one_sided + 1e-9),
                "gt_le_member_max": int(gt_km <= mmax + 1e-9),
                "width_minmax": mmax - mmin,
                "width_one_sided_from_mean": one_sided - mean,
                "n_members": 5,
            }
        )
    summary = {
        "n_grades": len(rows),
        "fraction_two_sided_lo_negative": float(np.mean([r["two_sided_lo_negative"] for r in rows])),
        "coverage_gt_in_member_minmax": float(np.mean([r["gt_in_member_minmax"] for r in rows])),
        "coverage_gt_le_one_sided_95": float(np.mean([r["gt_le_one_sided_95"] for r in rows])),
        "coverage_gt_le_member_max": float(np.mean([r["gt_le_member_max"] for r in rows])),
        "mean_width_minmax": float(np.mean([r["width_minmax"] for r in rows])),
        "note": "Five members are too few for a stable percentile confidence interval; member min–max and one-sided +1.96s are reported as computational alternatives that stay non-negative when members are non-negative.",
    }
    write_csv(OUT / "trial5_nonneg_uq.csv", rows)
    (OUT / "trial5_nonneg_uq_summary.json").write_text(json.dumps(summary, indent=2))
    log(f"Trial5 summary: {json.dumps(summary)}")
    return summary


def trial6_envelope(h1_members, h1_T) -> dict:
    log("=== Trial 6: envelope coverage diagnostic (calibrate on cal only) ===")
    # Use mix F, K=5, draw 0 seed stream as in fig6
    mix = "F"
    curves = load_batch(mix)
    rng = np.random.default_rng(42 + 17 * ord(mix))
    # advance through K=3 draws as redraw script
    for _ in range(30):
        rng.choice(len(curves), size=3, replace=False)
    idx = rng.choice(len(curves), size=5, replace=False)
    cal = [curves[int(i)] for i in idx]
    held = [curves[i] for i in range(len(curves)) if i not in set(int(x) for x in idx)]
    adapter = fit_machine_coupled(h1_members, h1_T, cal, "compression")
    rng_mc = np.random.default_rng(42 * 100000 + ord(mix) * 1000 + 5 * 100 + 0)
    virt = virtual_population(h1_members, h1_T, cal, adapter, rng_mc, n_mc=1000)
    fid_held = curve_fidelity(held, virt)
    fid_cal = curve_fidelity(cal, virt)

    # Calibrate a multiplicative widen factor on calibration coverage only
    eps = np.asarray(virt["eps_grid"])
    q05 = np.asarray(virt["q05"])
    q50 = np.asarray(virt["q50"])
    q95 = np.asarray(virt["q95"])

    def coverage_with_widen(curves_list, w: float) -> tuple[float, float]:
        # widen about median: q05' = q50 - w*(q50-q05), q95' = q50 + w*(q95-q50)
        lo = q50 - w * (q50 - q05)
        hi = q50 + w * (q95 - q50)
        covers = []
        widths = []
        for c in curves_list:
            sig = np.interp(eps, np.asarray(c["strain"]), np.asarray(c["stress_MPa"]), left=0.0, right=float(c["stress_MPa"][-1]))
            covers.append(float(np.mean((sig >= lo - 1e-9) & (sig <= hi + 1e-9))))
            widths.append(float(np.mean(hi - lo)))
        return float(np.mean(covers)), float(np.mean(widths))

    # search w on calibration only for coverage ~0.90
    best_w, best_cov = 1.0, fid_cal["band_coverage_pointwise"]
    for w in np.linspace(1.0, 4.0, 31):
        cov, width = coverage_with_widen(cal, float(w))
        if abs(cov - 0.90) < abs(best_cov - 0.90):
            best_w, best_cov = float(w), cov
        if cov >= 0.90:
            best_w, best_cov = float(w), cov
            break
    held_cov_w, held_width_w = coverage_with_widen(held, best_w)
    cal_cov_w, cal_width_w = coverage_with_widen(cal, best_w)
    base_held_cov, base_held_width = coverage_with_widen(held, 1.0)
    base_cal_cov, base_cal_width = coverage_with_widen(cal, 1.0)
    summary = {
        "mix": mix,
        "K": 5,
        "n_cal": len(cal),
        "n_held": len(held),
        "base_cal_coverage": base_cal_cov,
        "base_held_coverage": base_held_cov,
        "base_held_mean_width_MPa": base_held_width,
        "widen_factor_tuned_on_cal": best_w,
        "cal_coverage_after_widen": cal_cov_w,
        "held_coverage_after_widen": held_cov_w,
        "held_mean_width_after_widen_MPa": held_width_w,
        "fid_held_pointwise": fid_held["band_coverage_pointwise"],
        "misses_nominal_90_after_widen": bool(held_cov_w < 0.90),
        "note": "Widen factor tuned on calibration curves only; held-out scored once.",
    }
    (OUT / "trial6_envelope_summary.json").write_text(json.dumps(summary, indent=2))
    log(f"Trial6 summary: {json.dumps(summary)}")
    return summary


def trial7_timings(h1_members, h1_T, n_rep: int = 30) -> dict:
    log("=== Trial 7: wall-clock timings on this machine ===")
    geom = GEOM_150
    # meso solver
    meso_times = []
    for i in range(n_rep):
        t0 = time.perf_counter()
        meso_gt_curve(40.0 + (i % 5), geom, seed=SEED + i)
        meso_times.append(time.perf_counter() - t0)
    # surrogate ensemble forward
    surr_times = []
    for i in range(n_rep):
        f_cu = 40.0 + (i % 5)
        pk = packed(f_cu, geom["L_mm"], KM_RIGID)
        t0 = time.perf_counter()
        _ = ensemble_predict(h1_members, pk, temperature=h1_T)
        surr_times.append(time.perf_counter() - t0)
    summary = {
        "n_rep": n_rep,
        "meso_solver_s": {
            "mean": float(np.mean(meso_times)),
            "std": float(np.std(meso_times)),
            "min": float(np.min(meso_times)),
            "max": float(np.max(meso_times)),
        },
        "surrogate_ensemble_forward_s": {
            "mean": float(np.mean(surr_times)),
            "std": float(np.std(surr_times)),
            "min": float(np.min(surr_times)),
            "max": float(np.max(surr_times)),
        },
        "ratio_meso_over_surrogate": float(np.mean(meso_times) / max(np.mean(surr_times), 1e-12)),
        "scope": "reduced meso solver vs frozen surrogate on this machine only; not ABAQUS/3D meso-FEM",
    }
    write_csv(
        OUT / "trial7_timings.csv",
        [{"kind": "meso", "i": i, "seconds": t} for i, t in enumerate(meso_times)]
        + [{"kind": "surrogate", "i": i, "seconds": t} for i, t in enumerate(surr_times)],
    )
    (OUT / "trial7_timings_summary.json").write_text(json.dumps(summary, indent=2))
    log(f"Trial7 summary: {json.dumps(summary)}")
    return summary


def main() -> None:
    w_md5 = md5(WEIGHTS)
    log(f"Frozen weights MD5: {w_md5}")
    assert w_md5 == "0170b8c0510199986d791d80a17f209c", "weights MD5 mismatch — abort"
    payload = json.loads(WEIGHTS.read_text())
    h1_m, h1_T = load_ensemble(payload, "compression")
    c0_payload = json.loads(C0_WEIGHTS.read_text())
    # C0 file may be mode-split or flat
    try:
        c0_m, c0_T = load_ensemble(c0_payload, "compression")
    except Exception:
        c0_m, c0_T = load_ensemble({"compression": c0_payload} if "members" in c0_payload else c0_payload, "compression")

    s1 = trial1_no_smoother(h1_m, h1_T, c0_m, c0_T)
    s2 = trial2_peak_aligned(h1_m, h1_T)
    s3 = trial3_ablation_c(h1_m, h1_T, n_draws=20)
    s4 = trial4_km_recovery(h1_m, h1_T)
    s5 = trial5_nonneg_uq(h1_m, h1_T)
    s6 = trial6_envelope(h1_m, h1_T)
    s7 = trial7_timings(h1_m, h1_T, n_rep=30)

    # verify weights unchanged
    assert md5(WEIGHTS) == "0170b8c0510199986d791d80a17f209c"
    summary = {
        "weights_md5": w_md5,
        "trial1": s1,
        "trial2": s2,
        "trial3": s3,
        "trial4": s4,
        "trial5": s5,
        "trial6": s6,
        "trial7": s7,
    }
    (OUT / "ALL_TRIALS_SUMMARY.json").write_text(json.dumps(summary, indent=2))
    (OUT / "RUN_LOG.txt").write_text("\n".join(LOG) + "\n")
    log("Done. Weights MD5 unchanged.")


if __name__ == "__main__":
    main()
