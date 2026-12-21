#!/usr/bin/env python3
"""Held-out SCI benchmark: Analytical vs Meso-GT vs Meso-PINN Ensemble (v2)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "meso_db"))
sys.path.insert(0, str(ROOT / "surrogate"))

from meso_solver import MesoParams, simulate_trajectory  # noqa: E402
from train_surrogate import (  # noqa: E402
    MLP,
    encode_static,
    ensemble_predict,
    physics_scales,
    predict_curve,
    resample_traj,
)

DATA = ROOT / "meso_db" / "dataset_v1.json"
WEIGHTS = ROOT.parent / "src" / "sim" / "surrogateWeights.json"
META = ROOT / "surrogate" / "train_meta.json"
OUT_JSON = Path(__file__).resolve().parent / "benchmark_report.json"
OUT_MD = ROOT / "PHASE2_REPORT.md"

ACCEPT = {
    "compression": {"r2": 0.94, "peak_err": 5.0, "uq_lo": 85.0, "uq_hi": 98.0},
    "tension": {"r2": 0.92, "peak_err": 6.0, "gf_err": 10.0, "uq_lo": 85.0, "uq_hi": 98.0},
}


def load_mode_ensemble(payload: dict, mode: str) -> tuple[list[MLP], float]:
    block = payload[mode]
    members = []
    for m in block["members"]:
        model = MLP(np.random.default_rng(0))
        model.W1 = np.asarray(m["W1"], dtype=float)
        model.b1 = np.asarray(m["b1"], dtype=float)
        model.W2 = np.asarray(m["W2"], dtype=float)
        model.b2 = np.asarray(m["b2"], dtype=float)
        model.W3 = np.asarray(m["W3"], dtype=float)
        model.b3 = np.asarray(m["b3"], dtype=float)
        members.append(model)
    return members, float(block["uq_temperature"])


def rmse(a, b) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    n = min(len(a), len(b))
    return float(np.sqrt(np.mean((a[:n] - b[:n]) ** 2)))


def r2(a, b) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    ss_res = np.sum((a - b) ** 2)
    ss_tot = np.sum((a - np.mean(a)) ** 2)
    return float(1.0 - ss_res / max(ss_tot, 1e-12))


def thermo_violations(pred: dict) -> dict:
    D = np.asarray(pred["damage"], dtype=float)
    sig = np.asarray(pred["sigma"], dtype=float)
    dD = np.diff(D, prepend=0.0)
    v_D = float(np.mean(dD < -1e-9))
    v_s0 = 0.0 if abs(float(sig[0])) < 1e-9 else 1.0
    return {"dD_neg_rate": v_D, "sigma0_fail": v_s0, "any": float(max(v_D, v_s0) > 0)}


def mode_metrics(packed_list: list[dict], members: list[MLP], temperature: float, mode: str) -> dict:
    items = [t for t in packed_list if t["params"]["mode"] == mode]
    if not items:
        return {}
    rmses, r2s, peak_err, eps_err, gf_err = [], [], [], [], []
    cover = []
    viol = []
    base_rmses = []
    trap = getattr(np, "trapezoid", None) or np.trapz
    for t in items:
        gt = np.asarray(t["sigma"], dtype=float)
        eps = t["scales"]["eps_max"] * np.linspace(0, 1, len(gt))
        pred = ensemble_predict(members, t, temperature=temperature)
        rmses.append(rmse(gt, pred["sigma"]))
        r2s.append(r2(gt, pred["sigma"]))
        peak_err.append(abs(float(np.max(pred["sigma"])) - float(t["f_peak"])) / max(float(t["f_peak"]), 1e-6) * 100)
        pi = int(np.argmax(gt))
        pj = int(np.argmax(pred["sigma"]))
        eps_err.append(abs(float(eps[pj]) - float(eps[pi])) / max(float(eps[pi]), 1e-9) * 100)
        gf_gt = float(trap(gt, eps))
        gf_pr = float(trap(pred["sigma"], eps))
        gf_err.append(abs(gf_pr - gf_gt) / max(abs(gf_gt), 1e-9) * 100)
        cover.append(float(np.mean((gt >= pred["sigma_low"] - 1e-9) & (gt <= pred["sigma_high"] + 1e-9))))
        viol.append(thermo_violations(pred)["any"])
        base = np.asarray(t.get("analytical_sigma", gt), dtype=float)
        if len(base) != len(gt):
            base = np.interp(np.linspace(0, 1, len(gt)), np.linspace(0, 1, len(base)), base)
        base_rmses.append(rmse(gt, base))
    return {
        "n": len(items),
        "pinn_rmse": float(np.mean(rmses)),
        "pinn_r2": float(np.mean(r2s)),
        "analytical_rmse": float(np.mean(base_rmses)),
        "peak_stress_err_pct": float(np.mean(peak_err)),
        "peak_strain_err_pct": float(np.mean(eps_err)),
        "Gf_err_pct": float(np.mean(gf_err)),
        "uq_coverage_95": float(np.mean(cover) * 100),
        "thermo_violation_rate_pct": float(np.mean(viol) * 100),
    }


def speedup_probe(members: list[MLP], temperature: float) -> dict:
    p = MesoParams(
        mode="compression",
        f_cu=40.0,
        L_mm=150.0,
        mu_platen=0.2,
        phi_agg=0.35,
        alpha_ITZ=0.65,
        K_m=500.0,
        seed=1,
    )
    t0 = time.perf_counter()
    for _ in range(8):
        simulate_trajectory(p)
    meso_ms = (time.perf_counter() - t0) / 8 * 1000
    tr = simulate_trajectory(p)
    packed = resample_traj(tr)
    t1 = time.perf_counter()
    for _ in range(200):
        ensemble_predict(members, packed, temperature=temperature)
    pinn_ms = (time.perf_counter() - t1) / 200 * 1000
    return {
        "meso_solver_ms_per_traj": meso_ms,
        "pinn_ensemble_ms_per_traj": pinn_ms,
        "speedup": meso_ms / max(pinn_ms, 1e-9),
    }


def check_accept(mode: str, metrics: dict) -> list[str]:
    a = ACCEPT[mode]
    fails = []
    if metrics.get("pinn_r2", -1) < a["r2"]:
        fails.append(f"{mode} R2 {metrics.get('pinn_r2'):.3f} < {a['r2']}")
    if metrics.get("peak_stress_err_pct", 99) > a["peak_err"]:
        fails.append(f"{mode} peak err {metrics.get('peak_stress_err_pct'):.2f}% > {a['peak_err']}%")
    if metrics.get("thermo_violation_rate_pct", 1) > 0.0:
        fails.append(f"{mode} thermo violation {metrics.get('thermo_violation_rate_pct')}% != 0")
    uq = metrics.get("uq_coverage_95", 0)
    if not (a["uq_lo"] <= uq <= a["uq_hi"]):
        fails.append(f"{mode} UQ coverage {uq:.1f}% not in [{a['uq_lo']}, {a['uq_hi']}]")
    if mode == "tension" and metrics.get("Gf_err_pct", 99) > a["gf_err"]:
        fails.append(f"tension Gf err {metrics.get('Gf_err_pct'):.2f}% > {a['gf_err']}%")
    if metrics.get("pinn_rmse", 99) >= metrics.get("analytical_rmse", 0):
        fails.append(f"{mode} PINN RMSE not better than analytical")
    return fails


def main() -> None:
    data = json.loads(DATA.read_text())
    meta = json.loads(META.read_text())
    payload = json.loads(WEIGHTS.read_text())
    assert int(payload.get("version", 0)) >= 2, "expected surrogateWeights.json version >= 2"

    packed_all = [resample_traj(t) for t in data["trajectories"]]
    test_ids = set(meta["test_ids"])
    test = [t for t in packed_all if t["id"] in test_ids]

    comp_m, comp_T = load_mode_ensemble(payload, "compression")
    tens_m, tens_T = load_mode_ensemble(payload, "tension")
    print(f"Benchmarking {len(test)} held-out trajectories")

    comp = mode_metrics(test, comp_m, comp_T, "compression")
    tens = mode_metrics(test, tens_m, tens_T, "tension")
    speed = speedup_probe(comp_m, comp_T)

    fails = check_accept("compression", comp) + check_accept("tension", tens)

    report = {
        "n_test": len(test),
        "compression": comp,
        "tension": tens,
        "speed": speed,
        "overall_thermo_violation_pct": float(
            np.mean([comp.get("thermo_violation_rate_pct", 0), tens.get("thermo_violation_rate_pct", 0)])
        ),
        "acceptance_failures": fails,
        "passed": len(fails) == 0,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2))

    md = f"""# Phase 2 SCI Benchmark Report

Held-out evaluation of **Analytical (GB 50010 / Hordijk)** vs **Meso-Physics GT** vs **Physics-Constrained Meso-PINN 5× Ensemble (v2, mode-specific)**.

## Dataset
- Offline meso trajectories: **{len(data['trajectories'])}**
- Held-out test trajectories: **{len(test)}**
- Architecture: dual mode-specific ensembles, fixed-grid softplus damage integration (dt-invariant)
- Thermodynamic audit (offline DB): see `research/meso_db/audit_report.json`

## Held-out Metrics

| Metric | Compression | Tension |
| --- | ---: | ---: |
| n | {comp.get('n',0)} | {tens.get('n',0)} |
| Analytical RMSE vs Meso-GT (MPa) | {comp.get('analytical_rmse',0):.3f} | {tens.get('analytical_rmse',0):.3f} |
| Meso-PINN RMSE vs Meso-GT (MPa) | {comp.get('pinn_rmse',0):.3f} | {tens.get('pinn_rmse',0):.3f} |
| Meso-PINN R² | {comp.get('pinn_r2',0):.3f} | {tens.get('pinn_r2',0):.3f} |
| Peak stress error (%) | {comp.get('peak_stress_err_pct',0):.2f} | {tens.get('peak_stress_err_pct',0):.2f} |
| Peak strain error (%) | {comp.get('peak_strain_err_pct',0):.2f} | {tens.get('peak_strain_err_pct',0):.2f} |
| Fracture-energy proxy error (%) | {comp.get('Gf_err_pct',0):.2f} | {tens.get('Gf_err_pct',0):.2f} |
| 95% UQ empirical coverage (%) | {comp.get('uq_coverage_95',0):.1f} | {tens.get('uq_coverage_95',0):.1f} |
| Thermodynamic violation rate (%) | {comp.get('thermo_violation_rate_pct',0):.2f} | {tens.get('thermo_violation_rate_pct',0):.2f} |

## Acceptance
- Passed: **{'YES' if report['passed'] else 'NO'}**
- Failures: {fails if fails else 'none'}

## Runtime
- Meso solver: **{speed['meso_solver_ms_per_traj']:.2f} ms / trajectory**
- Meso-PINN ensemble: **{speed['pinn_ensemble_ms_per_traj']:.3f} ms / trajectory**
- Speedup: **{speed['speedup']:.0f}×**

## Hard constraints (by construction)
- D(0)=0, 0≤D<1, dD/ds ≥ 0 via softplus-integrated damage on fixed s∈[0,1] grid
- σ(0)=0 via effective-stress law + gated residual
- Browser inference is **timestep-invariant** (identical to Python grid evaluation)
- Reported thermodynamic violation rate on held-out set: **{report['overall_thermo_violation_pct']:.2f}%**
"""
    OUT_MD.write_text(md)
    print(json.dumps(report, indent=2))
    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_MD}")
    if fails:
        print("ACCEPTANCE FAILURES:")
        for f in fails:
            print(" -", f)
        sys.exit(1)


if __name__ == "__main__":
    main()
