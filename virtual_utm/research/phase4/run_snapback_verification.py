#!/usr/bin/env python3
"""Section 5 — Snap-Back Brittle Instability Safety-Window Verification.

Independent Meso-GT vs Meso-PINN; zero circularity.
Deterministic seed; raw tables under research/phase4/snapback/; Fig. 5 white.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "surrogate"))
sys.path.insert(0, str(ROOT / "phase3_sim2real"))
sys.path.insert(0, str(ROOT / "phase4"))
sys.path.insert(0, str(ROOT / "meso_db"))

from calibrate_sim2real import load_ensemble  # noqa: E402
from meso_solver import MesoParams, simulate_trajectory  # noqa: E402
from train_surrogate import (  # noqa: E402
    encode_static,
    ensemble_predict,
    grid_s,
    physics_scales,
    predict_curve,
)

WEIGHTS = ROOT.parent / "src" / "sim" / "surrogateWeights.json"
LAB = ROOT / "phase3_sim2real" / "real_lab_benchmark.json"
OUT = Path(__file__).resolve().parent / "snapback"
FIG = ROOT / "figures"
ART = Path("/opt/cursor/artifacts")
REPO_ART = ROOT.parent / "artifacts"
REPORT = Path(__file__).resolve().parent / "snapback_report.json"

SEED = 42
PHI_AGG = 0.36
ALPHA_ITZ = 0.65
MU = 0.20
# Rigid-frame encoding so material σ(ε) is not soft-machine contaminated.
KM_RIGID = 5000.0
Z95 = 1.96

# Primary geometry: GB/T 50081 150 mm cube
GEOM_150 = {"name": "cube_150", "L_mm": 150.0, "A_mm2": 150.0 * 150.0}
GEOM_100 = {"name": "cube_100", "L_mm": 100.0, "A_mm2": 100.0 * 100.0}
GEOM_40x80 = {"name": "cyl_40x80", "L_mm": 80.0, "A_mm2": float(0.25 * np.pi * 40.0**2)}
GEOM_110x220 = {"name": "cyl_110x220", "L_mm": 220.0, "A_mm2": float(0.25 * np.pi * 110.0**2)}

FC_GRID = np.linspace(25.0, 70.0, 46)
KM_GRID = np.logspace(np.log10(30.0), np.log10(2000.0), 50)
PARITY_FC = [25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 55.0, 65.0]
STRADDLE_FC = [30.0, 40.0, 45.0, 50.0, 55.0]
STRADDLE_MULT = [0.75, 0.90, 1.10, 1.35]


def style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.labelsize": 10,
            "axes.titlesize": 10,
            "legend.fontsize": 7.2,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
        }
    )


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


# ---------------------------------------------------------------------------
# Step 1 — Exact discrete stencil (identical for PINN and Meso-GT)
# ---------------------------------------------------------------------------

STENCIL_DOC = """
Forward-difference stencil on consecutive strain-grid pairs (identical for
Meso-PINN and Meso-GT curves):

  For i = i_peak … N-2:
    Δε_i = ε_{i+1} − ε_i
    Δσ_i = σ_{i+1} − σ_i
    K_{s,i} = (A/L) · (Δσ_i / Δε_i) / 1000     [kN/mm]
    Δδ_tot,i = L · Δε_i + A · Δσ_i / (1000 · K_m)   [mm]

  K_m,crit = max { −K_{s,i} : K_{s,i} < 0 }
  Algebraic snap-back  ⇔  K_m < K_m,crit
  Geometric snap-back  ⇔  min_i Δδ_tot,i < 0
  These are algebraically equivalent under this stencil (strict inequality).
"""


def delta_tot_mm(eps: np.ndarray, sigma: np.ndarray, L_mm: float, A_mm2: float, Km: float) -> np.ndarray:
    Km = max(float(Km), 1e-12)
    return L_mm * eps + (A_mm2 * np.maximum(sigma, 0.0)) / (1000.0 * Km)


def forward_postpeak_Ks(
    eps: np.ndarray, sigma: np.ndarray, L_mm: float, A_mm2: float
) -> tuple[float, int, np.ndarray]:
    """Return (K_m,crit [kN/mm], peak_idx, Ks_segments)."""
    eps = np.asarray(eps, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    n = min(len(eps), len(sigma))
    peak_idx = int(np.argmax(sigma[:n]))
    L = max(float(L_mm), 1e-9)
    A = float(A_mm2)
    Ks = np.full(max(n - 1, 0), np.nan)
    Km_crit = 0.0
    for i in range(peak_idx, n - 1):
        de = eps[i + 1] - eps[i]
        if de <= 0:
            continue
        dsig = sigma[i + 1] - sigma[i]
        ks = (A / L) * (dsig / de) / 1000.0
        Ks[i] = ks
        if ks < 0:
            Km_crit = max(Km_crit, -ks)
    return float(Km_crit), peak_idx, Ks


def algebraic_snapback(Km: float, Km_crit: float) -> bool:
    return float(Km) < float(Km_crit)


def geometric_snapback(eps, sigma, L_mm, A_mm2, Km, peak_idx, atol: float = 1e-12) -> bool:
    """Geometric reversal with absolute tolerance to absorb float roundoff at K_m = K_m,crit."""
    d = delta_tot_mm(eps, sigma, L_mm, A_mm2, Km)
    dd = np.diff(d[peak_idx:])
    return bool(np.any(dd < -atol))


def geometric_snapback_from_Ks(Ks: np.ndarray, Km: float, peak_idx: int) -> bool:
    """Exact stencil twin of algebraic criterion (same forward K_s segments)."""
    for i in range(peak_idx, len(Ks)):
        ks = Ks[i]
        if np.isfinite(ks) and ks < 0.0 and float(Km) < -float(ks):
            return True
    return False


def assert_equivalence(eps, sigma, L_mm, A_mm2, n_probe: int = 41) -> dict:
    Km_crit, peak_idx, Ks = forward_postpeak_Ks(eps, sigma, L_mm, A_mm2)
    mismatches = 0
    probes = []
    if Km_crit <= 0:
        probe_Kms = (50.0, 200.0, 800.0, 2000.0, 1e6)
    else:
        probe_Kms = [Km_crit * (0.25 + 2.25 * (k / (n_probe - 1))) for k in range(n_probe)]
        # Include exact threshold: algebraic False; Ks-based geometric False.
        probe_Kms.append(Km_crit)
    for Km in probe_Kms:
        alg = algebraic_snapback(Km, Km_crit)
        geo_ks = geometric_snapback_from_Ks(Ks, Km, peak_idx)
        geo_d = geometric_snapback(eps, sigma, L_mm, A_mm2, Km, peak_idx)
        probes.append({"Km": float(Km), "alg": alg, "geo_ks": geo_ks, "geo_delta": geo_d})
        # Algebraic ↔ Ks-segment geometric must match exactly (same stencil).
        if alg != geo_ks:
            mismatches += 1
        # Δδ form must agree with Ks form (float-tolerant).
        if geo_ks != geo_d:
            mismatches += 1
    return {
        "Km_crit": Km_crit,
        "peak_idx": peak_idx,
        "mismatches": mismatches,
        "ok": mismatches == 0,
        "n_probes": len(probes),
    }


# ---------------------------------------------------------------------------
# Curve providers
# ---------------------------------------------------------------------------

def packed(f_cu: float, L_mm: float, Km: float = KM_RIGID) -> dict:
    p = {
        "mode": "compression",
        "f_cu": float(f_cu),
        "L_mm": float(L_mm),
        "mu_platen": MU,
        "phi_agg": PHI_AGG,
        "alpha_ITZ": ALPHA_ITZ,
        "K_m": float(Km),
    }
    scales = physics_scales(p)
    return {
        "params": p,
        "scales": scales,
        "sigma": np.zeros(len(grid_s())),
        "damage": np.zeros(len(grid_s())),
        "id": f"sb_{f_cu}",
    }


def pinn_member_curves(members, packed_dict) -> list[tuple[np.ndarray, np.ndarray]]:
    out = []
    for model in members:
        y, _ = model.forward(encode_static(packed_dict["params"]))
        pred = predict_curve(y, packed_dict["scales"])
        out.append((np.asarray(pred["eps"], dtype=float), np.asarray(pred["sigma"], dtype=float)))
    return out


def _pinn_at_fcu(members, T, f_cu: float, geom: dict) -> dict:
    pk = packed(f_cu, geom["L_mm"], KM_RIGID)
    member_curves = pinn_member_curves(members, pk)
    Km_list = []
    for eps, sig in member_curves:
        Km_c, _, _ = forward_postpeak_Ks(eps, sig, geom["L_mm"], geom["A_mm2"])
        Km_list.append(Km_c)
    Km_arr = np.asarray(Km_list, dtype=float)
    s = float(Km_arr.std())  # population std over 5 members
    pred = ensemble_predict(members, pk, temperature=T)
    eps = np.asarray(pred["eps"], dtype=float)
    sig = np.asarray(pred["sigma"], dtype=float)
    sig_lo = np.asarray(pred["sigma_low"], dtype=float)
    sig_hi = np.asarray(pred["sigma_high"], dtype=float)
    # Primary critical stiffness from the ensemble-mean curve (smoother than member-mean of K_m,crit).
    Km_bar, peak_idx, _ = forward_postpeak_Ks(eps, sig, geom["L_mm"], geom["A_mm2"])
    # Conservative 95% design boundary: mean-curve + 1.96 × member scatter.
    Km95 = float(Km_bar + Z95 * s)
    eq = assert_equivalence(eps, sig, geom["L_mm"], geom["A_mm2"])
    return {
        "f_cu": float(f_cu),
        "geom": geom["name"],
        "L_mm": geom["L_mm"],
        "A_mm2": geom["A_mm2"],
        "A_over_L": geom["A_mm2"] / geom["L_mm"],
        "Km_crit_members": Km_list,
        "Km_crit_member_mean": float(Km_arr.mean()),
        "Km_crit_mean": float(Km_bar),
        "Km_crit_std": s,
        "Km_crit_95": Km95,
        "eps": eps,
        "sigma": sig,
        "sigma_low": sig_lo,
        "sigma_high": sig_hi,
        "peak_idx": peak_idx,
        "f_peak_MPa": float(np.max(sig)),
        "equivalence": eq,
    }


def calibrate_fcu_for_peak(members, T, f_peak_target: float, geom: dict) -> float:
    """Invert f_cu so ensemble-mean peak ≈ target f_c (phase-diagram strength axis)."""
    lo, hi = 18.0, 95.0
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        pk = packed(mid, geom["L_mm"], KM_RIGID)
        pred = ensemble_predict(members, pk, temperature=T)
        peak = float(np.max(pred["sigma"]))
        if peak < f_peak_target:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


def calibrate_fcu_meso_for_peak(f_peak_target: float, geom: dict) -> float:
    lo, hi = 18.0, 95.0
    for _ in range(26):
        mid = 0.5 * (lo + hi)
        gt = meso_gt_curve(mid, geom, seed=SEED)
        if gt["f_peak_MPa"] < f_peak_target:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


def pinn_ensemble_Km_crit(members, T, f_c: float, geom: dict) -> dict:
    """K_m,crit at concrete strength f_c := ensemble-mean peak (f_cu calibrated)."""
    f_cu = calibrate_fcu_for_peak(members, T, float(f_c), geom)
    rec = _pinn_at_fcu(members, T, f_cu, geom)
    rec["f_c_target"] = float(f_c)
    return rec


def meso_gt_curve(f_cu: float, geom: dict, seed: int = SEED) -> dict:
    """Independent Phase-2 meso-physics solver at rigid-frame K_m (no soft contamination)."""
    params = MesoParams(
        mode="compression",
        f_cu=float(f_cu),
        L_mm=float(geom["L_mm"]),
        mu_platen=MU,
        phi_agg=PHI_AGG,
        alpha_ITZ=ALPHA_ITZ,
        K_m=KM_RIGID,
        seed=int(seed),
    )
    t0 = time.perf_counter()
    tr = simulate_trajectory(params, n_steps=160)
    dt = time.perf_counter() - t0
    eps = np.asarray(tr["eps"], dtype=float)
    sig = np.asarray(tr["sigma"], dtype=float)
    Km_c, peak_idx, _ = forward_postpeak_Ks(eps, sig, geom["L_mm"], geom["A_mm2"])
    eq = assert_equivalence(eps, sig, geom["L_mm"], geom["A_mm2"])
    return {
        "f_cu": float(f_cu),
        "geom": geom["name"],
        "eps": eps,
        "sigma": sig,
        "Km_crit": Km_c,
        "peak_idx": peak_idx,
        "f_peak_MPa": float(tr["f_peak"]),
        "runtime_s": dt,
        "equivalence": eq,
        "params": {
            "phi_agg": PHI_AGG,
            "alpha_ITZ": ALPHA_ITZ,
            "mu_platen": MU,
            "K_m_encoding": KM_RIGID,
            "seed": seed,
        },
    }


# ---------------------------------------------------------------------------
# Step 2 — Phase diagram
# ---------------------------------------------------------------------------

def build_phase_diagram(members, T, geom: dict) -> dict:
    t0 = time.perf_counter()
    rows_fc = []
    curves = {}
    eq_mismatches = 0
    eq_checks = 0
    for fc in FC_GRID:
        rec = pinn_ensemble_Km_crit(members, T, float(fc), geom)
        eq_mismatches += int(rec["equivalence"]["mismatches"])
        eq_checks += int(rec["equivalence"]["n_probes"])
        if not rec["equivalence"]["ok"]:
            raise RuntimeError(f"PINN equivalence failed at f_c={fc}")
        rows_fc.append(
            {
                "f_c_MPa": rec["f_cu"],
                "Km_crit_mean": rec["Km_crit_mean"],
                "Km_crit_std": rec["Km_crit_std"],
                "Km_crit_95": rec["Km_crit_95"],
                "f_peak_MPa": rec["f_peak_MPa"],
                "A_over_L": rec["A_over_L"],
            }
        )
        curves[float(fc)] = rec
    # Dense classification grid
    grid_rows = []
    Z = np.zeros((len(FC_GRID), len(KM_GRID)), dtype=int)  # 1=snap-back, 0=stable
    for i, fc in enumerate(FC_GRID):
        rec = curves[float(fc)]
        Km_c = rec["Km_crit_mean"]
        for j, Km in enumerate(KM_GRID):
            alg = algebraic_snapback(Km, Km_c)
            geo = geometric_snapback(rec["eps"], rec["sigma"], geom["L_mm"], geom["A_mm2"], Km, rec["peak_idx"])
            if alg != geo:
                raise RuntimeError(f"Grid equivalence fail fc={fc} Km={Km}")
            Z[i, j] = 1 if alg else 0
            grid_rows.append(
                {
                    "f_c_MPa": float(fc),
                    "K_m": float(Km),
                    "snap_back": int(alg),
                    "Km_crit_mean": Km_c,
                    "Km_crit_95": rec["Km_crit_95"],
                }
            )
    wall = time.perf_counter() - t0
    return {
        "geom": geom,
        "fc_rows": rows_fc,
        "grid_rows": grid_rows,
        "Z": Z,
        "curves": curves,
        "wall_clock_s": wall,
        "n_grid": len(FC_GRID) * len(KM_GRID),
        "equivalence_mismatches_total": eq_mismatches,
        "equivalence_checks_total": eq_checks,
    }


def size_scaling_curves(members, T) -> list[dict]:
    rows = []
    for geom in (GEOM_150, GEOM_100, GEOM_40x80, GEOM_110x220):
        for fc in (30.0, 40.0, 50.0, 60.0):
            rec = pinn_ensemble_Km_crit(members, T, fc, geom)
            rows.append(
                {
                    "geom": geom["name"],
                    "L_mm": geom["L_mm"],
                    "A_mm2": geom["A_mm2"],
                    "A_over_L": geom["A_mm2"] / geom["L_mm"],
                    "f_c_MPa": fc,
                    "Km_crit_mean": rec["Km_crit_mean"],
                    "Km_crit_95": rec["Km_crit_95"],
                }
            )
    return rows


# ---------------------------------------------------------------------------
# Step 3 — Independent Meso-GT verification
# ---------------------------------------------------------------------------

def parity_benchmark(members, T, geom: dict) -> dict:
    rows = []
    gt_runtimes = []
    for fc in PARITY_FC:
        pinn = pinn_ensemble_Km_crit(members, T, fc, geom)
        # Independent Meso-GT at the same peak strength (f_cu inverted separately — zero circularity).
        f_cu_gt = calibrate_fcu_meso_for_peak(fc, geom)
        gt = meso_gt_curve(f_cu_gt, geom, seed=SEED + int(fc))
        gt_runtimes.append(gt["runtime_s"])
        if not gt["equivalence"]["ok"]:
            raise RuntimeError(f"Meso-GT equivalence failed at f_c={fc}")
        rows.append(
            {
                "f_c_MPa": fc,
                "f_cu_PINN": pinn["f_cu"],
                "f_cu_MesoGT": f_cu_gt,
                "Km_crit_PINN_mean": pinn["Km_crit_mean"],
                "Km_crit_PINN_95": pinn["Km_crit_95"],
                "Km_crit_PINN_std": pinn["Km_crit_std"],
                "Km_crit_MesoGT": gt["Km_crit"],
                "f_peak_PINN": pinn["f_peak_MPa"],
                "f_peak_MesoGT": gt["f_peak_MPa"],
                "abs_err": abs(pinn["Km_crit_mean"] - gt["Km_crit"]),
                "pct_err": abs(pinn["Km_crit_mean"] - gt["Km_crit"]) / max(gt["Km_crit"], 1e-9) * 100.0,
                "ratio_PINN_over_GT": pinn["Km_crit_mean"] / max(gt["Km_crit"], 1e-9),
                "gt_bracketed_by_95": int(
                    (gt["Km_crit"] <= pinn["Km_crit_95"] + 1e-9)
                    and (gt["Km_crit"] >= pinn["Km_crit_mean"] - Z95 * pinn["Km_crit_std"] - 1e-9)
                ),
                "gt_below_95_conservative": int(gt["Km_crit"] <= pinn["Km_crit_95"] + 1e-9),
                "meso_runtime_s": gt["runtime_s"],
            }
        )
    pred = np.array([r["Km_crit_PINN_mean"] for r in rows])
    truth = np.array([r["Km_crit_MesoGT"] for r in rows])
    mae = float(np.mean(np.abs(pred - truth)))
    mape = float(np.mean(np.abs(pred - truth) / np.maximum(truth, 1e-9)) * 100.0)
    ss_res = float(np.sum((pred - truth) ** 2))
    ss_tot = float(np.sum((truth - np.mean(truth)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    bracket = float(np.mean([r["gt_bracketed_by_95"] for r in rows]) * 100.0)
    cons_cov = float(np.mean([r["gt_below_95_conservative"] for r in rows]) * 100.0)
    return {
        "rows": rows,
        "MAE_kN_per_mm": mae,
        "MAPE_pct": mape,
        "R2": r2,
        "UQ95_bracket_pct": bracket,
        "UQ95_conservative_coverage_pct": cons_cov,
        "meso_runtime_mean_s": float(np.mean(gt_runtimes)),
        "meso_runtime_per_run_s": gt_runtimes,
    }


def straddling_benchmark(members, T, geom: dict) -> dict:
    """20 points: 5 grades × 4 multipliers of predicted mean K_m,crit."""
    cases = []
    for fc in STRADDLE_FC:
        pinn = pinn_ensemble_Km_crit(members, T, fc, geom)
        f_cu_gt = calibrate_fcu_meso_for_peak(fc, geom)
        gt = meso_gt_curve(f_cu_gt, geom, seed=SEED + 100 + int(fc))
        Km_bar = pinn["Km_crit_mean"]
        Km_95 = pinn["Km_crit_95"]
        Km_gt = gt["Km_crit"]
        for mult in STRADDLE_MULT:
            Km = mult * Km_bar
            # True label from independent Meso-GT critical stiffness
            true_snap = algebraic_snapback(Km, Km_gt)
            pred_mean_snap = algebraic_snapback(Km, Km_bar)
            pred_95_snap = algebraic_snapback(Km, Km_95)
            cases.append(
                {
                    "f_c_MPa": fc,
                    "mult": mult,
                    "K_m": Km,
                    "Km_crit_PINN_mean": Km_bar,
                    "Km_crit_PINN_95": Km_95,
                    "Km_crit_MesoGT": Km_gt,
                    "true_snap_back": int(true_snap),
                    "pred_mean_snap_back": int(pred_mean_snap),
                    "pred_95_snap_back": int(pred_95_snap),
                }
            )

    def confusion(pred_key: str) -> dict:
        # Positive class = Snap-Back (unsafe)
        tp = fp = tn = fn = 0
        for c in cases:
            true_s = bool(c["true_snap_back"])
            pred_s = bool(c[pred_key])
            if true_s and pred_s:
                tp += 1
            elif (not true_s) and pred_s:
                fp += 1
            elif (not true_s) and (not pred_s):
                tn += 1
            else:
                fn += 1  # true snap-back, predicted stable → FALSE-SAFE
        n = tp + fp + tn + fn
        acc = (tp + tn) / max(n, 1)
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-12)
        # False-Safe rate: among true snap-back cases, fraction predicted Stable
        n_true_snap = tp + fn
        false_safe_rate = fn / max(n_true_snap, 1)
        return {
            "TP": tp,
            "FP": fp,
            "TN": tn,
            "FN": fn,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "F1": f1,
            "false_safe_rate": false_safe_rate,
            "n_true_snap": n_true_snap,
            "n": n,
        }

    # Supplemental: 20 points straddling the *Meso-GT* boundary, classified by PINN
    # (stress-tests False-Safe near the physical boundary; PINN-straddle alone can
    # sit entirely in the GT-safe region when PINN is conservative).
    gt_cases = []
    for fc in STRADDLE_FC:
        pinn = pinn_ensemble_Km_crit(members, T, fc, geom)
        f_cu_gt = calibrate_fcu_meso_for_peak(fc, geom)
        gt = meso_gt_curve(f_cu_gt, geom, seed=SEED + 200 + int(fc))
        Km_gt = gt["Km_crit"]
        Km_bar = pinn["Km_crit_mean"]
        Km_95 = pinn["Km_crit_95"]
        for mult in STRADDLE_MULT:
            Km = mult * Km_gt
            true_snap = algebraic_snapback(Km, Km_gt)
            gt_cases.append(
                {
                    "f_c_MPa": fc,
                    "mult": mult,
                    "K_m": Km,
                    "Km_crit_PINN_mean": Km_bar,
                    "Km_crit_PINN_95": Km_95,
                    "Km_crit_MesoGT": Km_gt,
                    "true_snap_back": int(true_snap),
                    "pred_mean_snap_back": int(algebraic_snapback(Km, Km_bar)),
                    "pred_95_snap_back": int(algebraic_snapback(Km, Km_95)),
                }
            )

    def _conf_from(case_list, pred_key: str) -> dict:
        tp = fp = tn = fn = 0
        for c in case_list:
            true_s = bool(c["true_snap_back"])
            pred_s = bool(c[pred_key])
            if true_s and pred_s:
                tp += 1
            elif (not true_s) and pred_s:
                fp += 1
            elif (not true_s) and (not pred_s):
                tn += 1
            else:
                fn += 1
        n = tp + fp + tn + fn
        acc = (tp + tn) / max(n, 1)
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-12)
        n_true_snap = tp + fn
        return {
            "TP": tp,
            "FP": fp,
            "TN": tn,
            "FN": fn,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "F1": f1,
            "false_safe_rate": fn / max(n_true_snap, 1),
            "n_true_snap": n_true_snap,
            "n": n,
        }

    return {
        "cases": cases,
        "confusion_mean_boundary": confusion("pred_mean_snap_back"),
        "confusion_95_boundary": confusion("pred_95_snap_back"),
        "gt_straddle_cases": gt_cases,
        "gt_straddle_confusion_mean": _conf_from(gt_cases, "pred_mean_snap_back"),
        "gt_straddle_confusion_95": _conf_from(gt_cases, "pred_95_snap_back"),
    }


# ---------------------------------------------------------------------------
# Step 4 — Vu 2020 honest empirical cross-check
# ---------------------------------------------------------------------------

def vu_empirical_crosscheck(members, T) -> dict:
    lab = json.loads(LAB.read_text())
    curves = lab["compression"]
    rows = []
    note = (
        "Vu et al. (2020) did not publish the physical hydraulic press nominal "
        "stiffness K_m. This table is an empirical consistency cross-check of "
        "observed post-peak softening demand K_s,obs^post vs Meso-PINN "
        "K_m,crit(f_c) and Phase-4 effective K_m^eff≈600 kN/mm (adapter default); "
        "controlled-stiffness ground truth is the independent Meso-GT solver."
    )
    Km_eff = 600.0  # Phase-4 / lab_to_params default
    for c in curves:
        d = float(c["diameter_mm"])
        h = float(c["height_mm"])
        if d not in (40.0, 110.0, 160.0):
            continue
        eps = np.asarray(c["strain"], dtype=float)
        sig = np.asarray(c["stress_MPa"], dtype=float)
        A = 0.25 * np.pi * d * d
        L = h
        Km_obs, peak_idx, Ks_seg = forward_postpeak_Ks(eps, sig, L, A)
        # Abrupt-drop indicator: fraction of post-peak Δσ that is a large single step
        post = sig[peak_idx:]
        if len(post) >= 3:
            dsig = np.diff(post)
            neg = dsig[dsig < 0]
            abrupt = float(np.min(neg) / min(np.min(post) - post[0], -1e-9)) if len(neg) else 0.0
            density = len(post)
        else:
            abrupt = float("nan")
            density = len(post)
        f_peak = float(c["f_peak_MPa"])
        f_cu = float(np.clip(f_peak / 0.82, 20.0, 80.0))
        # PINN K_m,crit at cylinder geometry
        geom = {"name": f"cyl_{int(d)}x{int(h)}", "L_mm": L, "A_mm2": A}
        pinn = pinn_ensemble_Km_crit(members, T, f_cu, geom)
        rows.append(
            {
                "id": c["id"],
                "diameter_mm": d,
                "height_mm": h,
                "A_mm2": A,
                "A_over_L": A / L,
                "f_peak_MPa": f_peak,
                "f_cu_mapped": f_cu,
                "has_full_softening": int(bool(c.get("has_full_softening"))),
                "n_postpeak_pts": density,
                "Ks_obs_post_kN_per_mm": Km_obs,
                "Km_eff_phase4": Km_eff,
                "Km_crit_PINN_mean": pinn["Km_crit_mean"],
                "Km_crit_PINN_95": pinn["Km_crit_95"],
                "obs_exceeds_Km_eff": int(Km_obs > Km_eff),
                "abrupt_drop_indicator": abrupt,
            }
        )
    # Aggregate by size
    summary = []
    for d in (40.0, 110.0, 160.0):
        sub = [r for r in rows if r["diameter_mm"] == d]
        if not sub:
            continue
        summary.append(
            {
                "diameter_mm": d,
                "n": len(sub),
                "n_full_softening": sum(r["has_full_softening"] for r in sub),
                "Ks_obs_mean": float(np.mean([r["Ks_obs_post_kN_per_mm"] for r in sub])),
                "Ks_obs_max": float(np.max([r["Ks_obs_post_kN_per_mm"] for r in sub])),
                "Km_crit_PINN_mean_of_means": float(np.mean([r["Km_crit_PINN_mean"] for r in sub])),
                "frac_obs_exceeds_Km_eff": float(np.mean([r["obs_exceeds_Km_eff"] for r in sub])),
            }
        )
    return {"note": note, "Km_eff_kN_per_mm": Km_eff, "rows": rows, "summary": summary}


# ---------------------------------------------------------------------------
# Step 5 — Fig. 5
# ---------------------------------------------------------------------------

def save_fig(fig, name: str) -> None:
    for d in (FIG, ART, REPO_ART):
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(FIG / f"{name}.svg", bbox_inches="tight", facecolor="white")
    print(f"wrote {name}")


def make_fig5(phase, parity, straddle, members, T, geom: dict) -> None:
    style()
    # Tol colorblind-safe
    C = {
        "safe": "#44AA99",
        "snap": "#CC6677",
        "mean": "#332288",
        "band": "#88CCEE",
        "gt_stable": "#117733",
        "gt_snap": "#882255",
        "pinn": "#0077BB",
        "gt": "#EE7733",
    }
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.55))

    # --- (a) Phase diagram ---
    ax = axes[0]
    fc = FC_GRID
    Km = KM_GRID
    Z = phase["Z"]  # shape (n_fc, n_Km)
    # pcolormesh expects Z as (ny, nx) with y=fc, x=Km
    cmap = ListedColormap([C["safe"], C["snap"]])
    # Use log x
    Fc, KmM = np.meshgrid(fc, Km, indexing="ij")
    ax.pcolormesh(KmM, Fc, Z, cmap=cmap, shading="auto", vmin=0, vmax=1, alpha=0.85)
    mean_c = np.array([r["Km_crit_mean"] for r in phase["fc_rows"]])
    p95_c = np.array([r["Km_crit_95"] for r in phase["fc_rows"]])
    ax.plot(mean_c, fc, color=C["mean"], lw=2.0, label=r"PINN $\bar{K}_{m,\mathrm{crit}}$")
    ax.fill_betweenx(
        fc,
        mean_c,
        p95_c,
        color=C["band"],
        alpha=0.55,
        label=r"$K_{m,\mathrm{crit}}^{95\%}$ band",
    )
    # Overlay 20 Meso-GT–boundary straddling points (both True Stable & True Snap-Back).
    # PINN-boundary straddling alone sits entirely in the GT-safe region when PINN is conservative.
    for c in straddle["gt_straddle_cases"]:
        marker = "o" if c["true_snap_back"] else "s"
        color = C["gt_snap"] if c["true_snap_back"] else C["gt_stable"]
        ax.scatter(
            c["K_m"],
            c["f_c_MPa"],
            c=color,
            marker=marker,
            s=28,
            zorder=5,
            edgecolors="k",
            linewidths=0.4,
        )
    ax.set_xscale("log")
    # Grid covers [30, 2000]; extend axis so the PINN K_m,crit curve remains visible.
    ax.set_xlim(30, max(8000.0, float(np.max(p95_c)) * 1.05))
    ax.set_ylim(25, 70)
    ax.set_xlabel(r"Frame stiffness $K_m$ [kN/mm]")
    ax.set_ylabel(r"Cube strength $f_c$ [MPa]")
    ax.set_title("(a) Snap-back stability phase diagram (150 mm cube)")
    legend_elems = [
        Patch(facecolor=C["safe"], label="Safe (stable)"),
        Patch(facecolor=C["snap"], label="Snap-back zone"),
        plt.Line2D([0], [0], color=C["mean"], lw=2, label=r"PINN $\bar{K}_{m,\mathrm{crit}}$"),
        Patch(facecolor=C["band"], alpha=0.55, label=r"$95\%$ UQ margin"),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=C["gt_stable"], markeredgecolor="k", markersize=7, label="Meso-GT Stable"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=C["gt_snap"], markeredgecolor="k", markersize=7, label="Meso-GT Snap-back"),
    ]
    # Upper-left sits in the wide empty Snap-Back Zone — keeps all Meso-GT markers clear.
    ax.legend(handles=legend_elems, loc="upper left", frameon=True, framealpha=0.92)

    # --- (b) Parity ---
    ax = axes[1]
    gt = np.array([r["Km_crit_MesoGT"] for r in parity["rows"]])
    mu = np.array([r["Km_crit_PINN_mean"] for r in parity["rows"]])
    lo = mu - Z95 * np.array([r["Km_crit_PINN_std"] for r in parity["rows"]])
    hi = np.array([r["Km_crit_PINN_95"] for r in parity["rows"]])
    lo = np.maximum(lo, 0)
    ax.errorbar(
        gt,
        mu,
        yerr=[mu - lo, hi - mu],
        fmt="o",
        color=C["pinn"],
        ecolor=C["band"],
        elinewidth=1.2,
        capsize=3,
        markersize=6,
        label="PINN mean ± 95% UQ",
    )
    lim = (0, max(float(np.max(hi)), float(np.max(gt))) * 1.12)
    ax.plot(lim, lim, "--", color="0.35", lw=1.0, label="1:1")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel(r"Meso-GT $K_{m,\mathrm{crit}}$ [kN/mm]")
    ax.set_ylabel(r"Meso-PINN $\bar{K}_{m,\mathrm{crit}}$ [kN/mm]")
    ax.set_title("(b) Independent GT critical-stiffness parity")
    ax.text(
        0.05,
        0.95,
        f"MAE={parity['MAE_kN_per_mm']:.1f} kN/mm\nMAPE={parity['MAPE_pct']:.1f}%\n$R^2$={parity['R2']:.3f}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="0.7"),
    )
    ax.legend(loc="lower right")

    # --- (c) Boundary-straddling curves at C50 ---
    ax = axes[2]
    fc_demo = 50.0
    pinn = pinn_ensemble_Km_crit(members, T, fc_demo, geom)
    gt = meso_gt_curve(calibrate_fcu_meso_for_peak(fc_demo, geom), geom, seed=SEED + 50)
    Km_bar = pinn["Km_crit_mean"]
    Km_gt = gt["Km_crit"]
    # Stable for both solvers: above PINN mean. Snap-back for GT (and PINN): below GT crit.
    Km_stiff = 1.35 * Km_bar
    Km_soft = 0.75 * Km_gt
    # Plot σ vs δ_tot
    for tag, Km, ls in (
        ("Stable", Km_stiff, "-"),
        ("Snap-back", Km_soft, "--"),
    ):
        d_p = delta_tot_mm(pinn["eps"], pinn["sigma"], geom["L_mm"], geom["A_mm2"], Km)
        d_g = delta_tot_mm(gt["eps"], gt["sigma"], geom["L_mm"], geom["A_mm2"], Km)
        ax.plot(
            d_p,
            pinn["sigma"],
            ls=ls,
            color=C["pinn"],
            lw=1.8,
            label=rf"PINN {tag} ($K_m={Km:.0f}$)",
        )
        ax.fill_between(
            d_p,
            pinn["sigma_low"],
            pinn["sigma_high"],
            color=C["band"],
            alpha=0.22 if ls == "-" else 0.12,
        )
        ax.plot(
            d_g,
            gt["sigma"],
            ls=ls,
            color=C["gt"],
            lw=1.5,
            label=rf"Meso-GT {tag} ($K_m={Km:.0f}$)",
        )
    ax.set_xlabel(r"Total displacement $\delta_{\mathrm{tot}}$ [mm]")
    ax.set_ylabel(r"Stress $\sigma$ [MPa]")
    ax.set_title(r"(c) Boundary-straddling curves ($f_c=50$ MPa)")
    # Breathing room above ~50 MPa PINN peak + legend clear of the curve.
    ax.set_ylim(0.0, 72.0)
    ax.legend(loc="upper left", fontsize=6.5)
    ax.set_xlim(left=0)

    fig.tight_layout()
    save_fig(fig, "fig5_snapback_verification")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    np.random.seed(SEED)

    payload = json.loads(WEIGHTS.read_text())
    members, T = load_ensemble(payload, "compression")
    geom = GEOM_150

    print("Step 2: phase diagram...")
    phase = build_phase_diagram(members, T, geom)
    print(
        f"  grid={phase['n_grid']} wall={phase['wall_clock_s']:.3f}s "
        f"eq_mismatches={phase['equivalence_mismatches_total']}"
    )
    write_csv(
        OUT / "phase_Km_crit_vs_fc.csv",
        phase["fc_rows"],
        ["f_c_MPa", "Km_crit_mean", "Km_crit_std", "Km_crit_95", "f_peak_MPa", "A_over_L"],
    )
    write_csv(
        OUT / "phase_grid_classification.csv",
        phase["grid_rows"],
        ["f_c_MPa", "K_m", "snap_back", "Km_crit_mean", "Km_crit_95"],
    )

    print("Step 2b: size scaling...")
    scale_rows = size_scaling_curves(members, T)
    write_csv(
        OUT / "size_scaling_Km_crit.csv",
        scale_rows,
        ["geom", "L_mm", "A_mm2", "A_over_L", "f_c_MPa", "Km_crit_mean", "Km_crit_95"],
    )

    print("Step 3a: Meso-GT parity...")
    parity = parity_benchmark(members, T, geom)
    write_csv(
        OUT / "parity_Km_crit.csv",
        parity["rows"],
        [
            "f_c_MPa",
            "f_cu_PINN",
            "f_cu_MesoGT",
            "Km_crit_PINN_mean",
            "Km_crit_PINN_95",
            "Km_crit_PINN_std",
            "Km_crit_MesoGT",
            "f_peak_PINN",
            "f_peak_MesoGT",
            "abs_err",
            "pct_err",
            "ratio_PINN_over_GT",
            "gt_bracketed_by_95",
            "gt_below_95_conservative",
            "meso_runtime_s",
        ],
    )
    print(
        f"  MAE={parity['MAE_kN_per_mm']:.3f} MAPE={parity['MAPE_pct']:.2f}% "
        f"R2={parity['R2']:.4f} meso_dt={parity['meso_runtime_mean_s']*1e3:.2f} ms"
    )

    print("Step 3b: straddling classification...")
    straddle = straddling_benchmark(members, T, geom)
    write_csv(
        OUT / "straddle_20points.csv",
        straddle["cases"],
        [
            "f_c_MPa",
            "mult",
            "K_m",
            "Km_crit_PINN_mean",
            "Km_crit_PINN_95",
            "Km_crit_MesoGT",
            "true_snap_back",
            "pred_mean_snap_back",
            "pred_95_snap_back",
        ],
    )
    cm = straddle["confusion_mean_boundary"]
    c95 = straddle["confusion_95_boundary"]
    print(
        f"  mean: acc={cm['accuracy']:.3f} FSR={cm['false_safe_rate']:.3f} "
        f"| 95%: acc={c95['accuracy']:.3f} FSR={c95['false_safe_rate']:.3f}"
    )

    print("Step 4: Vu empirical cross-check...")
    vu = vu_empirical_crosscheck(members, T)
    write_csv(
        OUT / "vu2020_postpeak_Ks_obs.csv",
        vu["rows"],
        [
            "id",
            "diameter_mm",
            "height_mm",
            "A_mm2",
            "A_over_L",
            "f_peak_MPa",
            "f_cu_mapped",
            "has_full_softening",
            "n_postpeak_pts",
            "Ks_obs_post_kN_per_mm",
            "Km_eff_phase4",
            "Km_crit_PINN_mean",
            "Km_crit_PINN_95",
            "obs_exceeds_Km_eff",
            "abrupt_drop_indicator",
        ],
    )

    print("Step 5: Fig. 5...")
    make_fig5(phase, parity, straddle, members, T, geom)

    speedup = (
        parity["meso_runtime_mean_s"] * phase["n_grid"] / max(phase["wall_clock_s"], 1e-9)
    )
    report = {
        "seed": SEED,
        "stencil": STENCIL_DOC.strip(),
        "geometry_primary": GEOM_150,
        "UQ_formula": "Km_crit_95 = Km_crit_mean + 1.96 * std(member_Km_crit); population std over 5 ensemble members",
        "phase_diagram": {
            "n_fc": len(FC_GRID),
            "n_Km": len(KM_GRID),
            "n_grid": phase["n_grid"],
            "wall_clock_s": phase["wall_clock_s"],
            "equivalence_mismatches": phase["equivalence_mismatches_total"],
            "equivalence_checks": phase["equivalence_checks_total"],
            "fc_rows": phase["fc_rows"],
        },
        "size_scaling": scale_rows,
        "parity": {
            k: parity[k]
            for k in (
                "MAE_kN_per_mm",
                "MAPE_pct",
                "R2",
                "UQ95_bracket_pct",
                "UQ95_conservative_coverage_pct",
                "meso_runtime_mean_s",
                "meso_runtime_per_run_s",
                "rows",
            )
        },
        "straddle": {
            "confusion_mean_boundary": straddle["confusion_mean_boundary"],
            "confusion_95_boundary": straddle["confusion_95_boundary"],
            "cases": straddle["cases"],
            "gt_straddle_cases": straddle["gt_straddle_cases"],
            "gt_straddle_confusion_mean": straddle["gt_straddle_confusion_mean"],
            "gt_straddle_confusion_95": straddle["gt_straddle_confusion_95"],
        },
        "UQ_formula_detail": (
            "Primary K_m,crit from ensemble-mean σ(ε) forward stencil; "
            "s = population std of 5 member-wise K_m,crit; "
            "K_m,crit^95% = K_bar + 1.96 s (conservative upper design boundary)."
        ),
        "vu2020": {
            "note": vu["note"],
            "Km_eff_kN_per_mm": vu["Km_eff_kN_per_mm"],
            "summary": vu["summary"],
        },
        "speedup_phase_map_vs_meso_serial": speedup,
        "phi_agg": PHI_AGG,
        "alpha_ITZ": ALPHA_ITZ,
        "mu_platen": MU,
        "Km_rigid_encoding": KM_RIGID,
    }
    # JSON-safe (no numpy)
    def _clean(o):
        if isinstance(o, dict):
            return {k: _clean(v) for k, v in o.items()}
        if isinstance(o, list):
            return [_clean(v) for v in o]
        if isinstance(o, (np.floating, float)):
            return float(o)
        if isinstance(o, (np.integer, int)):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return o

    REPORT.write_text(json.dumps(_clean(report), indent=2))
    (OUT / "snapback_report.json").write_text(json.dumps(_clean(report), indent=2))
    print(f"report → {REPORT}")
    print(json.dumps({k: report[k] for k in ("parity", "straddle", "speedup_phase_map_vs_meso_serial") if k != "straddle"}, indent=2)[:2500])
    print("confusion_mean", report["straddle"]["confusion_mean_boundary"])
    print("confusion_95", report["straddle"]["confusion_95_boundary"])
    print("vu_summary", report["vu2020"]["summary"])


if __name__ == "__main__":
    main()
