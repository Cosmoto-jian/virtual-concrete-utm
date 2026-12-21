#!/usr/bin/env python3
"""Fatal-three computational checks. Protocol fixed in ../PROTOCOL.md before scoring.

Does not modify frozen weights or frozen tables.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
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

from calibrate_sim2real import (  # noqa: E402
    apply_adapter,
    lab_to_params,
    load_ensemble,
    pinn_curve,
    split_blind,
)
from machine_coupled import (  # noqa: E402
    apparent_strain,
    fit_machine_coupled,
    interpolate_on_lab_strain,
    material_then_machine,
    specimen_geometry,
)
from run_snapback_verification import (  # noqa: E402
    GEOM_150,
    KM_RIGID,
    PARITY_FC,
    calibrate_fcu_for_peak,
    forward_postpeak_Ks,
    packed,
)
from train_surrogate import (  # noqa: E402
    encode_static,
    grid_s,
    predict_curve,
    smooth_compression_postpeak,
)

WEIGHTS = REPO / "virtual_utm" / "src" / "sim" / "surrogateWeights.json"
PARITY = ROOT / "phase4" / "snapback" / "parity_Km_crit.csv"
LAB = ROOT / "phase3_sim2real" / "real_lab_benchmark.json"
TRIAL4 = REPO / "experiments" / "new_trials_20261221" / "results" / "trial4_km_recovery.csv"
LOG: list[str] = []


def log(msg: str) -> None:
    print(msg, flush=True)
    LOG.append(msg)


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = list(rows[0].keys())
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def load_frozen_parity() -> dict[float, dict]:
    by: dict[float, dict] = {}
    with PARITY.open() as f:
        for row in csv.DictReader(f):
            by[float(row["f_c_MPa"])] = row
    return by


def isotonic_postpeak(sigma: np.ndarray) -> np.ndarray:
    """Pre-specified alternative: non-increasing post-peak via running minimum."""
    out = np.asarray(sigma, dtype=float).copy()
    peak = int(np.argmax(out))
    # running min from peak to end
    run = out[peak]
    for i in range(peak, len(out)):
        run = min(run, out[i])
        out[i] = run
    out[0] = 0.0
    return out


def ensemble_mean_curve(members, pk, *, mode: str) -> dict:
    """mode in {raw, smooth_2pass3, isotonic_postpeak}.

    `smooth_2pass3` matches the frozen Table E1 / trial1 protocol: per-member
    inference smoother, then ensemble mean (no second smooth on the mean).
    """
    geom_L = float(pk["params"]["L_mm"])
    A = geom_L * geom_L
    sigs = []
    for model in members:
        y, _ = model.forward(encode_static(pk["params"]))
        pred = predict_curve(y, pk["scales"], smooth=False)
        sig = np.asarray(pred["sigma"], dtype=float)
        if mode == "smooth_2pass3":
            sig = smooth_compression_postpeak(sig, passes=2)
        elif mode == "isotonic_postpeak":
            sig = isotonic_postpeak(sig)
        elif mode != "raw":
            raise ValueError(mode)
        sigs.append(sig)
    mean = np.mean(np.stack(sigs, axis=0), axis=0)
    s = grid_s()
    eps = s * float(pk["scales"]["eps_max"])
    # Isotonic is a projection: re-apply on the mean so the reported curve is monotone post-peak.
    if mode == "isotonic_postpeak":
        mean = isotonic_postpeak(mean)
    km, peak_idx, _ = forward_postpeak_Ks(eps, mean, geom_L, A)
    return {
        "eps": eps,
        "sigma": mean,
        "Km_crit": float(km),
        "f_peak_MPa": float(np.max(mean)),
        "peak_idx": int(peak_idx),
        "mode": mode,
    }


def metrics_vs_gt(pred_kms: list[float], gt_kms: list[float]) -> dict:
    pred = np.asarray(pred_kms, dtype=float)
    gt = np.asarray(gt_kms, dtype=float)
    abs_err = np.abs(pred - gt)
    pct = abs_err / np.maximum(gt, 1e-9) * 100.0
    ss_res = float(np.sum((pred - gt) ** 2))
    ss_tot = float(np.sum((gt - np.mean(gt)) ** 2))
    return {
        "MAE_kN_per_mm": float(np.mean(abs_err)),
        "MAPE_pct": float(np.mean(pct)),
        "R2": float(1.0 - ss_res / max(ss_tot, 1e-12)),
    }


def problem1(h1_m, h1_T) -> dict:
    log("=== Problem 1: smoother separation + isotonic alternative ===")
    frozen = load_frozen_parity()
    geom = GEOM_150
    modes = ("raw", "smooth_2pass3", "isotonic_postpeak")
    rows = []
    by_mode: dict[str, list[float]] = {m: [] for m in modes}
    gt_list = []
    for fc in PARITY_FC:
        fr = frozen[float(fc)]
        gt_km = float(fr["Km_crit_MesoGT"])
        gt_list.append(gt_km)
        f_cu = calibrate_fcu_for_peak(h1_m, h1_T, float(fc), geom)
        pk = packed(f_cu, geom["L_mm"], KM_RIGID)
        row = {
            "f_c_MPa": float(fc),
            "f_cu": float(f_cu),
            "Km_crit_MesoGT": gt_km,
            "f_peak_MesoGT": float(fr["f_peak_MesoGT"]),
        }
        for mode in modes:
            rec = ensemble_mean_curve(h1_m, pk, mode=mode)
            by_mode[mode].append(rec["Km_crit"])
            row[f"Km_crit_{mode}"] = rec["Km_crit"]
            row[f"f_peak_{mode}"] = rec["f_peak_MPa"]
            row[f"abs_err_{mode}"] = abs(rec["Km_crit"] - gt_km)
            row[f"pct_err_{mode}"] = abs(rec["Km_crit"] - gt_km) / max(gt_km, 1e-9) * 100
            # archive mean curve sample (every 8th point) for audit
            row[f"sigma_tail5_{mode}"] = json.dumps([float(x) for x in rec["sigma"][-5:]])
        rows.append(row)
    summary = {m: metrics_vs_gt(by_mode[m], gt_list) for m in modes}
    summary["protocol"] = "isotonic_postpeak = running-min after peak; no GT tuning"
    summary["verdict_notes"] = (
        "If raw and isotonic both fail relative to smooth_2pass3, "
        "usable K_m,crit includes the inference smoother; H1 alone does not establish 7.89%."
    )
    write_csv(OUT / "problem1_smoother_variants.csv", rows)
    (OUT / "problem1_summary.json").write_text(json.dumps(summary, indent=2))
    log(f"Problem1: {json.dumps(summary)}")
    return summary


def fit_machine_bedding_zero(members, T, curves: list[dict], mode: str = "compression") -> dict:
    """Pre-specified alternative: force eps_bedding=0; optimise remaining params including K_m."""
    # Start from baseline fit then zero bedding and re-optimise with bedding locked.
    ad = fit_machine_coupled(members, T, curves, mode)
    ad = dict(ad)
    ad["eps_bedding"] = 0.0
    ad["protocol"] = "bedding_zero"

    packs = []
    for c in curves:
        params = lab_to_params(c, mode)
        pred, scales = pinn_curve(members, T, params)
        s = grid_s()
        eps_spec = s * float(scales["eps_max"])
        eps_lab = np.asarray(c["strain"], dtype=float)
        sig_lab = np.asarray(c["stress_MPa"], dtype=float)
        geom = specimen_geometry(c)
        packs.append((pred, s, eps_spec, eps_lab, sig_lab, float(c["f_peak_MPa"]), geom, scales))

    def loss_of(adict):
        total = 0.0
        for pred, s, eps_spec, eps_lab, sig_lab, peak, geom, scales in packs:
            trial = dict(adict)
            trial["eps_bedding"] = 0.0
            out = material_then_machine(pred["sigma"], pred["damage"], s, eps_spec, trial, geom)
            i_p = int(np.argmax(out["sigma"]))
            i_lab = int(np.argmax(sig_lab))
            total += 4.0 * ((float(out["eps_app"][i_p]) - float(eps_lab[i_lab])) / max(float(eps_lab[i_lab]), 1e-6)) ** 2
            sig_hat = interpolate_on_lab_strain(out["eps_app"], out["sigma"], eps_lab)
            err = (sig_hat - sig_lab) / max(peak, 1e-3)
            w = np.ones_like(err)
            w[max(0, i_lab - 10) : i_lab + 15] = 6.0
            w[: max(4, len(w) // 10)] = 3.5
            total += float(np.mean(w * err**2))
            total += 1.2 * ((float(np.max(sig_hat)) - peak) / max(peak, 1e-3)) ** 2
        return total / max(len(packs), 1)

    best = loss_of(ad)
    for _ in range(180):
        improved = False
        for k, lo, hi, step in (
            ("gamma_E", 0.6, 1.7, 0.03),
            ("gamma_f", 0.6, 1.7, 0.025),
            ("gamma_eps", 0.8, 1.2, 0.015),
            ("K_m", 60.0, 6000.0, 60.0),
            ("bedding_k", 0.8, 7.0, 0.2),
        ):
            for delta in (step, -step, step / 2, -step / 2):
                trial = dict(ad)
                trial["eps_bedding"] = 0.0
                trial[k] = float(np.clip(ad[k] + delta, lo, hi))
                lv = loss_of(trial)
                if lv < best - 1e-7:
                    best, ad, improved = lv, trial, True
        coeffs = list(ad["delta_d_coeffs"])
        for i in range(4):
            for delta in (0.15, -0.15):
                trial = dict(ad)
                trial["eps_bedding"] = 0.0
                c2 = coeffs[:]
                c2[i] = float(np.clip(c2[i] + delta, -3.5, 2.5))
                trial["delta_d_coeffs"] = c2
                lv = loss_of(trial)
                if lv < best - 1e-7:
                    best, ad, improved = lv, trial, True
                    coeffs = c2
        if not improved:
            break
    ad["eps_bedding"] = 0.0
    ad["fit_loss"] = float(best)
    return ad


def make_synth_curves(h1_m, h1_T, true_Km: float, rng: np.random.Generator, n_cal: int = 3) -> list[dict]:
    L_mm, A = 80.0, float(0.25 * np.pi * 40.0**2)
    s = grid_s()
    curves = []
    for j in range(n_cal):
        f_cu = float(rng.uniform(30.0, 55.0))
        pk = packed(f_cu, L_mm, KM_RIGID)
        # ensemble mean raw then smooth as default inference
        sigs = []
        for model in h1_m:
            y, _ = model.forward(encode_static(pk["params"]))
            pred = predict_curve(y, pk["scales"], smooth=True)
            sigs.append(pred["sigma"])
        sigma = np.mean(np.stack(sigs, axis=0), axis=0)
        eps_spec = s * float(pk["scales"]["eps_max"])
        ea = apparent_strain(
            eps_spec, sigma, L_mm=L_mm, area_mm2=A, K_m=true_Km, eps_bedding=0.001, bedding_k=3.0, L_ref_mm=80.0
        )
        order = np.argsort(ea)
        ea_s = np.maximum.accumulate(ea[order])
        curves.append(
            {
                "strain": ea_s.tolist(),
                "stress_MPa": sigma[order].tolist(),
                "f_peak_MPa": float(np.max(sigma)),
                "diameter_mm": 40.0,
                "height_mm": 80.0,
                "id": f"synth_Km{true_Km}_{j}",
            }
        )
    return curves


def problem2(h1_m, h1_T) -> dict:
    log("=== Problem 2: K_m recovery bias diagnosis + bedding_zero ===")
    # Diagnosis from archived CSV
    arch = list(csv.DictReader(TRIAL4.open()))
    diag_rows = []
    for r in arch:
        true_km = float(r["true_Km"])
        hat = float(r["identified_Km"])
        diag_rows.append(
            {
                "true_Km": true_km,
                "identified_Km": hat,
                "bias": hat - true_km,
                "rel_err_pct": float(r["rel_err_pct"]),
                "eps_bedding_id": float(r["eps_bedding_id"]),
                "source": "archived_trial4",
            }
        )
    by_true = {}
    for Km in sorted({r["true_Km"] for r in diag_rows}):
        sub = [r for r in diag_rows if r["true_Km"] == Km]
        mean_bias = float(np.mean([r["bias"] for r in sub]))
        by_true[str(Km)] = {
            "mean_identified": float(np.mean([r["identified_Km"] for r in sub])),
            "mean_bias": mean_bias,
            "MAPE": float(np.mean([r["rel_err_pct"] for r in sub])),
            "bias_sign": "high" if mean_bias > 0 else "low",
        }
    diagnosis = {
        "init_split": "gap*0.55 -> eps_bedding, gap*0.45 -> frame compliance",
        "archived_by_true_Km": by_true,
        "pattern": "overestimate at low true Km; underestimate at high true Km",
        "note": "bedding absorbs part of LVDT gap, pulling identified Km away from extremes",
    }

    # Pre-specified alternative: bedding_zero vs baseline on same synth draws
    true_Kms = [150.0, 300.0, 600.0, 1200.0, 2500.0]
    rng = np.random.default_rng(42)
    rows = []
    for true_Km in true_Kms:
        for trial_i in range(5):
            # independent draw stream per trial (consume rng in order)
            cals = make_synth_curves(h1_m, h1_T, true_Km, rng, n_cal=3)
            ad0 = fit_machine_coupled(h1_m, h1_T, cals, "compression")
            ad1 = fit_machine_bedding_zero(h1_m, h1_T, cals, "compression")
            for tag, ad in (("baseline_55_45", ad0), ("bedding_zero", ad1)):
                hat = float(ad["K_m"])
                rows.append(
                    {
                        "true_Km": true_Km,
                        "protocol": tag,
                        "identified_Km": hat,
                        "abs_err": abs(hat - true_Km),
                        "rel_err_pct": abs(hat - true_Km) / true_Km * 100.0,
                        "eps_bedding": float(ad.get("eps_bedding", np.nan)),
                        "trial": trial_i,
                        "label": "computational identification only",
                    }
                )
    summary = {"diagnosis": diagnosis, "protocols": {}}
    for tag in ("baseline_55_45", "bedding_zero"):
        sub = [r for r in rows if r["protocol"] == tag]
        summary["protocols"][tag] = {
            "overall_MAE": float(np.mean([r["abs_err"] for r in sub])),
            "overall_MAPE": float(np.mean([r["rel_err_pct"] for r in sub])),
            "by_true_Km": {
                str(Km): {
                    "mean_identified": float(np.mean([r["identified_Km"] for r in sub if r["true_Km"] == Km])),
                    "MAE": float(np.mean([r["abs_err"] for r in sub if r["true_Km"] == Km])),
                    "MAPE": float(np.mean([r["rel_err_pct"] for r in sub if r["true_Km"] == Km])),
                }
                for Km in true_Kms
            },
        }
    write_csv(OUT / "problem2_km_recovery_diagnosis.csv", diag_rows)
    write_csv(OUT / "problem2_km_recovery_protocols.csv", rows)
    (OUT / "problem2_summary.json").write_text(json.dumps(summary, indent=2))
    log(f"Problem2: {json.dumps({k: summary[k] for k in ('protocols',)}, indent=2)}")
    return summary


def problem3(h1_m, h1_T) -> dict:
    log("=== Problem 3: residual-scale post-peak plateau test ===")
    lab = json.loads(LAB.read_text())
    vu40 = [c for c in lab["compression"] if c["diameter_mm"] == 40]
    cal, held = split_blind(vu40, 5, seed=16)
    alphas = [0.0, 0.25, 0.5, 1.0]

    def postpeak_rmse(sig_hat: np.ndarray, sig_lab: np.ndarray) -> float:
        i = int(np.argmax(sig_lab))
        if i >= len(sig_lab) - 2:
            return float(np.sqrt(np.mean((sig_hat - sig_lab) ** 2)))
        return float(np.sqrt(np.mean((sig_hat[i:] - sig_lab[i:]) ** 2)))

    def plateau_ratio(sig_hat: np.ndarray) -> float:
        peak = float(np.max(sig_hat))
        if peak < 1e-9:
            return 0.0
        tail = sig_hat[int(0.85 * (len(sig_hat) - 1)) :]
        return float(np.mean(tail) / peak)

    def eval_alpha(alpha: float, curves: list[dict], adapter: dict | None) -> list[dict]:
        rows = []
        for c in curves:
            params = lab_to_params(c, "compression")
            # Build residual-scaled specimen prediction
            pk = packed(params["f_cu"], params["L_mm"], params.get("K_m", 600.0))
            for k in ("mu_platen", "phi_agg", "alpha_ITZ"):
                pk["params"][k] = params[k]
            sigs, Ds = [], []
            for model in h1_m:
                y, _ = model.forward(encode_static(pk["params"]))
                raw = predict_curve(y, pk["scales"], smooth=False)
                sig = np.maximum(0.0, (1.0 - raw["damage"]) * raw["E_eff"] * raw["eps"] + alpha * raw["residual"])
                sig[0] = 0.0
                sig = smooth_compression_postpeak(sig, passes=2)
                sigs.append(sig)
                Ds.append(raw["damage"])
            sigma = np.mean(np.stack(sigs, 0), 0)
            damage = np.mean(np.stack(Ds, 0), 0)
            s = grid_s()
            eps_spec = s * float(pk["scales"]["eps_max"])
            eps_lab = np.asarray(c["strain"], dtype=float)
            sig_lab = np.asarray(c["stress_MPa"], dtype=float)
            geom = specimen_geometry(c)
            if adapter is None:
                sig_hat = np.interp(eps_lab, eps_spec, sigma, left=0.0, right=float(sigma[-1]))
            else:
                # apply material then machine using scaled sigma/damage
                pred = {"sigma": sigma, "damage": damage}
                # material adapter fields
                mat = apply_adapter(sigma, damage, s, adapter)
                out = material_then_machine(mat["sigma"], mat["damage"], s, eps_spec, adapter, geom)
                sig_hat = interpolate_on_lab_strain(out["eps_app"], out["sigma"], eps_lab)
            peak_err = abs(float(np.max(sig_hat)) - float(c["f_peak_MPa"])) / max(float(c["f_peak_MPa"]), 1e-3) * 100
            rows.append(
                {
                    "id": c["id"],
                    "alpha": alpha,
                    "rmse_full": float(np.sqrt(np.mean((sig_hat - sig_lab) ** 2))),
                    "rmse_postpeak": postpeak_rmse(sig_hat, sig_lab),
                    "peak_err_pct": peak_err,
                    "plateau_ratio": plateau_ratio(sig_hat),
                    "lab_plateau_ratio": plateau_ratio(sig_lab),
                }
            )
        return rows

    # Choose alpha on calibration: need adapter per alpha.
    # Fit machine-coupled using residual-scaled predictions by temporarily monkeypatching is heavy;
    # instead fit adapter on standard pinn then evaluate with scaled residual specimen + same adapter
    # — but that mixes alpha. Better: for each alpha, rebuild synthetic-like fit using custom loss.
    # Practical approach matching protocol: for each alpha, fit_machine_coupled on cal using
    # a wrapper that replaces pinn_curve — we approximate by fitting on standard curves then
    # scoring with scaled residual + refit material/machine gammas via fit_adapter on scaled preds.
    #
    # Cleaner: fit_machine_coupled uses pinn_curve internally. We score residual scale on the
    # specimen axis before machine coupling by fitting adapter with scaled specimen stress:
    cal_scores = []
    adapters = {}
    for alpha in alphas:
        # Build pseudo-curves for adapter fit: use lab strain axis but we still call fit_machine_coupled
        # on real lab curves; residual scale is applied at evaluation time with adapter from
        # standard fit for alpha=1, and for other alphas we re-fit gamma_f only on cal.
        ad = fit_machine_coupled(h1_m, h1_T, cal, "compression")
        # Light recalibration of gamma_f on cal with scaled residual predictions
        best_gf, best_loss = float(ad["gamma_f"]), 1e99
        for gf in np.linspace(0.6, 1.7, 23):
            trial = dict(ad)
            trial["gamma_f"] = float(gf)
            rows = eval_alpha(alpha, cal, trial)
            loss = float(np.mean([r["rmse_postpeak"] for r in rows]))
            if loss < best_loss:
                best_loss, best_gf = loss, float(gf)
        ad = dict(ad)
        ad["gamma_f"] = best_gf
        ad["residual_alpha"] = alpha
        adapters[alpha] = ad
        rows = eval_alpha(alpha, cal, ad)
        cal_scores.append(
            {
                "alpha": alpha,
                "cal_rmse_postpeak_mean": float(np.mean([r["rmse_postpeak"] for r in rows])),
                "cal_rmse_full_mean": float(np.mean([r["rmse_full"] for r in rows])),
                "cal_peak_err_pct_mean": float(np.mean([r["peak_err_pct"] for r in rows])),
                "cal_plateau_ratio_mean": float(np.mean([r["plateau_ratio"] for r in rows])),
            }
        )
    # choose alpha on cal post-peak RMSE only
    best = min(cal_scores, key=lambda r: r["cal_rmse_postpeak_mean"])
    alpha_star = float(best["alpha"])
    held_rows = eval_alpha(alpha_star, held, adapters[alpha_star])
    held_base = eval_alpha(1.0, held, adapters[1.0])
    summary = {
        "n_cal": len(cal),
        "n_held": len(held),
        "seed_split": 16,
        "alphas": alphas,
        "cal_scores": cal_scores,
        "alpha_star_cal_only": alpha_star,
        "held_alpha_star": {
            "rmse_full_mean": float(np.mean([r["rmse_full"] for r in held_rows])),
            "rmse_postpeak_mean": float(np.mean([r["rmse_postpeak"] for r in held_rows])),
            "peak_err_pct_mean": float(np.mean([r["peak_err_pct"] for r in held_rows])),
            "plateau_ratio_mean": float(np.mean([r["plateau_ratio"] for r in held_rows])),
            "fraction_plateau_gt_0p25": float(np.mean([r["plateau_ratio"] > 0.25 for r in held_rows])),
        },
        "held_alpha_1": {
            "rmse_full_mean": float(np.mean([r["rmse_full"] for r in held_base])),
            "rmse_postpeak_mean": float(np.mean([r["rmse_postpeak"] for r in held_base])),
            "peak_err_pct_mean": float(np.mean([r["peak_err_pct"] for r in held_base])),
            "plateau_ratio_mean": float(np.mean([r["plateau_ratio"] for r in held_base])),
            "fraction_plateau_gt_0p25": float(np.mean([r["plateau_ratio"] > 0.25 for r in held_base])),
        },
        "lab_held_plateau_ratio_mean": float(np.mean([r["lab_plateau_ratio"] for r in held_base])),
    }
    write_csv(OUT / "problem3_cal_scores.csv", cal_scores)
    write_csv(OUT / "problem3_held_alpha_star.csv", held_rows)
    write_csv(OUT / "problem3_held_alpha_1.csv", held_base)
    (OUT / "problem3_summary.json").write_text(json.dumps(summary, indent=2))
    log(f"Problem3: {json.dumps(summary, indent=2)}")
    return summary


def main() -> None:
    w = md5(WEIGHTS)
    log(f"Frozen weights MD5: {w}")
    assert w == "0170b8c0510199986d791d80a17f209c"
    payload = json.loads(WEIGHTS.read_text())
    h1_m, h1_T = load_ensemble(payload, "compression")
    s1 = problem1(h1_m, h1_T)
    s2 = problem2(h1_m, h1_T)
    s3 = problem3(h1_m, h1_T)
    assert md5(WEIGHTS) == "0170b8c0510199986d791d80a17f209c"
    all_sum = {"weights_md5": w, "problem1": s1, "problem2": s2, "problem3": s3}
    (OUT / "ALL_FATAL3_SUMMARY.json").write_text(json.dumps(all_sum, indent=2))
    (OUT / "RUN_LOG.txt").write_text("\n".join(LOG) + "\n")
    log("Done. Weights unchanged.")


if __name__ == "__main__":
    main()
