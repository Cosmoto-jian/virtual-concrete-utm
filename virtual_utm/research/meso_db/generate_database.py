#!/usr/bin/env python3
"""LHS meso-scale database generator + thermodynamic/physical audit."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats.qmc import LatinHypercube, scale

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from meso_solver import MesoParams, analytical_baseline, simulate_trajectory  # noqa: E402

OUT_DATASET = ROOT / "dataset_v1.json"
OUT_AUDIT = ROOT / "audit_report.json"
N_LHS = 60  # macro points
SEEDS_PER = 2  # stochastic replicates → 60*2*2modes ≈ 240 trajectories
L_CHOICES = np.array([100.0, 150.0, 200.0])


def sample_lhs(n: int, seed: int = 42) -> list[MesoParams]:
    # Columns: f_cu, mu, phi_agg, alpha_ITZ, Km, L_index, mode_flag
    sampler = LatinHypercube(d=6, seed=seed)
    u = sampler.random(n)
    lows = np.array([20.0, 0.02, 0.25, 0.45, 180.0, 0.0])
    highs = np.array([80.0, 0.45, 0.50, 0.85, 900.0, 2.999])
    x = scale(u, lows, highs)
    params: list[MesoParams] = []
    for i, row in enumerate(x):
        L = float(L_CHOICES[int(row[5])])
        base = dict(
            f_cu=float(row[0]),
            L_mm=L,
            mu_platen=float(row[1]),
            phi_agg=float(row[2]),
            alpha_ITZ=float(row[3]),
            K_m=float(row[4]),
        )
        for mode in ("compression", "tension"):
            for s in range(SEEDS_PER):
                params.append(
                    MesoParams(
                        mode=mode,
                        seed=10_000 * i + 17 * s + (1 if mode == "tension" else 0),
                        **base,
                    )
                )
    return params


def audit_trajectory(tr: dict) -> dict:
    eps = np.asarray(tr["eps"], dtype=float)
    sigma = np.asarray(tr["sigma"], dtype=float)
    damage = np.asarray(tr["damage"], dtype=float)
    diss = np.asarray(tr["dissipation"], dtype=float)
    ok_sigma0 = abs(float(sigma[0])) < 1e-9
    e1 = float(eps[min(3, len(eps) - 1)])
    E0_obs = float(sigma[min(3, len(sigma) - 1)] / max(e1, 1e-12))
    ok_E0 = E0_obs > 0
    dD = np.diff(damage, prepend=damage[0])
    ok_D = bool(np.all(damage >= -1e-9) and np.all(damage <= 1.0 + 1e-9) and np.all(dD >= -1e-9))
    dDiss = np.diff(diss, prepend=0.0)
    ok_diss = bool(np.all(dDiss >= -1e-6))
    ok_Gf = float(tr.get("Gf_measured", tr.get("Gf", 0))) > 0
    return {
        "sigma0": ok_sigma0,
        "E0_positive": ok_E0,
        "E0_obs": E0_obs,
        "damage_mono": ok_D,
        "dissipation_nonneg": ok_diss,
        "Gf_positive": ok_Gf,
        "pass": bool(ok_sigma0 and ok_E0 and ok_D and ok_diss and ok_Gf),
    }


def physical_trends(trajectories: list[dict]) -> dict:
    """Verify size-effect & friction confinement trends vs GB/T 50081 / Bažant."""
    comps = [t for t in trajectories if t["params"]["mode"] == "compression"]
    tens = [t for t in trajectories if t["params"]["mode"] == "tension"]

    def mean_peak(items, pred):
        vals = [t["f_peak"] for t in items if pred(t)]
        return float(np.mean(vals)) if vals else float("nan")

    high_mu = mean_peak(comps, lambda t: t["params"]["mu_platen"] >= 0.30)
    low_mu = mean_peak(comps, lambda t: t["params"]["mu_platen"] <= 0.10)
    small = mean_peak(comps, lambda t: t["params"]["L_mm"] <= 110)
    large = mean_peak(comps, lambda t: t["params"]["L_mm"] >= 190)
    t_small = mean_peak(tens, lambda t: t["params"]["L_mm"] <= 110)
    t_large = mean_peak(tens, lambda t: t["params"]["L_mm"] >= 190)

    conf_ok = (not math.isnan(high_mu)) and (not math.isnan(low_mu)) and high_mu > low_mu
    size_c_ok = (not math.isnan(small)) and (not math.isnan(large)) and small >= large * 0.98
    size_t_ok = (not math.isnan(t_small)) and (not math.isnan(t_large)) and t_small > t_large

    return {
        "compression_peak_high_mu": high_mu,
        "compression_peak_low_mu": low_mu,
        "confinement_trend_ok": conf_ok,
        "compression_peak_L100": small,
        "compression_peak_L200": large,
        "compression_size_trend_ok": size_c_ok,
        "tension_peak_L100": t_small,
        "tension_peak_L200": t_large,
        "tension_size_effect_ok": size_t_ok,
        "pass": bool(conf_ok and size_t_ok),
    }


def main() -> None:
    params = sample_lhs(N_LHS, seed=42)
    trajectories = []
    audits = []
    for i, p in enumerate(params):
        tr = simulate_trajectory(p)
        tr["id"] = i
        tr["analytical"] = {
            k: analytical_baseline(p)[k]
            for k in ("f_peak", "eps_peak", "sigma", "eps", "damage", "E0", "Gf")
        }
        a = audit_trajectory(tr)
        a["id"] = i
        trajectories.append(tr)
        audits.append(a)
        if (i + 1) % 40 == 0:
            print(f"  simulated {i + 1}/{len(params)}")

    trend = physical_trends(trajectories)
    n_pass = sum(1 for a in audits if a["pass"])
    report = {
        "n_trajectories": len(trajectories),
        "n_audit_pass": n_pass,
        "audit_pass_rate": n_pass / max(len(audits), 1),
        "thermodynamic_violation_rate": 1.0 - n_pass / max(len(audits), 1),
        "physical_trends": trend,
        "per_trajectory": audits,
        "summary_pass": bool(n_pass == len(audits) and trend["pass"]),
    }

    # Compact export: downsample curves to 80 pts for JSON size
    compact = []
    for tr in trajectories:
        idx = np.linspace(0, len(tr["eps"]) - 1, 80).astype(int)
        compact.append(
            {
                "id": tr["id"],
                "params": tr["params"],
                "E0": tr["E0"],
                "f_peak": tr["f_peak"],
                "eps_peak": tr["eps_peak"],
                "Gf": tr["Gf"],
                "Gf_measured": tr["Gf_measured"],
                "eps": [tr["eps"][j] for j in idx],
                "sigma": [tr["sigma"][j] for j in idx],
                "damage": [tr["damage"][j] for j in idx],
                "eps_t": [tr["eps_t"][j] for j in idx],
                "eps_v": [tr["eps_v"][j] for j in idx],
                "ae_energy": [tr["ae_energy"][j] for j in idx],
                "cmod_mm": [tr["cmod_mm"][j] for j in idx],
                "dissipation": [tr["dissipation"][j] for j in idx],
                "analytical_f_peak": tr["analytical"]["f_peak"],
                "analytical_sigma": [tr["analytical"]["sigma"][min(j, len(tr["analytical"]["sigma"]) - 1)] for j in idx],
            }
        )

    OUT_DATASET.write_text(json.dumps({"version": 1, "trajectories": compact}, indent=2))
    OUT_AUDIT.write_text(json.dumps(report, indent=2))
    print(f"Wrote {OUT_DATASET} ({len(compact)} trajectories)")
    print(f"Wrote {OUT_AUDIT} pass={report['summary_pass']} audit_rate={report['audit_pass_rate']:.3f}")


if __name__ == "__main__":
    main()
