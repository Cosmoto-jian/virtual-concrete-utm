#!/usr/bin/env python3
"""Phase 4 Machine-Coupled Sim-to-Real adapter (material + K_m + ε_bedding).

K_m is in kN/mm (same as the virtual UTM). Apparent LVDT strain:
  ε_app = ε_spec + ε_bedding(σ) + σ·A_mm² / (K_m·1000·L_mm)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "surrogate"))
sys.path.insert(0, str(ROOT / "phase3_sim2real"))

from calibrate_sim2real import (  # noqa: E402
    apply_adapter,
    fit_adapter,
    lab_to_params,
    pinn_curve,
)
from train_surrogate import N_GRID, grid_s  # noqa: E402


def specimen_geometry(curve: dict) -> tuple[float, float]:
    d = float(curve.get("diameter_mm") or 40.0)
    h = float(curve.get("height_mm") or (2.0 * d))
    return h, float(0.25 * np.pi * d * d)


def frame_compliance(L_mm: float, area_mm2: float, K_m_kN_per_mm: float) -> float:
    """Return ε/σ compliance [1/MPa] with K_m in kN/mm."""
    return float(area_mm2) / (max(float(K_m_kN_per_mm), 1.0) * 1000.0 * max(float(L_mm), 1.0))


def apparent_strain(
    eps_spec: np.ndarray,
    sigma: np.ndarray,
    *,
    L_mm: float,
    area_mm2: float,
    K_m: float,
    eps_bedding: float,
    bedding_k: float,
    L_ref_mm: float = 80.0,
) -> np.ndarray:
    compliance = frame_compliance(L_mm, area_mm2, K_m)
    peak = float(np.max(np.abs(sigma))) + 1e-9
    # Short specimens exaggerate LVDT seating; scale bedding by gauge length.
    size_scale = float(np.clip((float(L_ref_mm) / max(float(L_mm), 1.0)) ** 0.9, 0.25, 1.6))
    bed = (
        float(max(eps_bedding, 0.0))
        * size_scale
        * (1.0 - np.exp(-max(float(bedding_k), 1e-6) * np.maximum(sigma, 0.0) / peak))
    )
    return np.maximum(0.0, eps_spec + bed + compliance * np.maximum(sigma, 0.0))


def material_then_machine(
    pinn_sig: np.ndarray,
    pinn_dmg: np.ndarray,
    s: np.ndarray,
    eps_spec: np.ndarray,
    ad: dict,
    geom: tuple[float, float],
) -> dict:
    mat = apply_adapter(pinn_sig, pinn_dmg, s, ad)
    L_mm, area = geom
    eps_app = apparent_strain(
        eps_spec,
        mat["sigma"],
        L_mm=L_mm,
        area_mm2=area,
        K_m=float(ad.get("K_m", 800.0)),
        eps_bedding=float(ad.get("eps_bedding", 0.0)),
        bedding_k=float(ad.get("bedding_k", 3.0)),
        L_ref_mm=float(ad.get("L_ref_mm", L_mm)),
    )
    return {
        "sigma": mat["sigma"],
        "damage": mat["damage"],
        "eps_spec": eps_spec,
        "eps_app": eps_app,
        "uq_scale": mat.get("uq_scale", 1.0),
    }


def interpolate_on_lab_strain(eps_app: np.ndarray, sigma: np.ndarray, eps_lab: np.ndarray) -> np.ndarray:
    order = np.argsort(eps_app)
    ea = np.maximum.accumulate(eps_app[order])
    sg = sigma[order]
    out = np.interp(eps_lab, ea, sg, left=0.0, right=float(sg[-1]))
    out[0] = 0.0
    return out


def predict_on_lab_axis(members, T, curve, adapter=None, machine: bool = False) -> dict:
    """Predict σ on the lab's physical strain axis."""
    params = lab_to_params(curve, "compression")
    pred, scales = pinn_curve(members, T, params)
    s = grid_s()
    eps_spec = s * float(scales["eps_max"])
    eps_lab = np.asarray(curve["strain"], dtype=float)
    sig_lab = np.asarray(curve["stress_MPa"], dtype=float)
    geom = specimen_geometry(curve)

    if adapter is None:
        sig_hat = np.interp(eps_lab, eps_spec, pred["sigma"], left=0.0, right=float(pred["sigma"][-1]))
        dmg = pred["damage"]
        ep = (pred["sigma_high"] - pred["sigma_low"]) / (2 * 1.96 + 1e-9)
        ep_lab = np.interp(eps_lab, eps_spec, ep, left=float(ep[0]), right=float(ep[-1]))
        lo = np.maximum(0.0, sig_hat - 1.96 * ep_lab)
        hi = sig_hat + 1.96 * ep_lab
    else:
        if machine or adapter.get("machine_coupled"):
            out = material_then_machine(pred["sigma"], pred["damage"], s, eps_spec, adapter, geom)
            sig_hat = interpolate_on_lab_strain(out["eps_app"], out["sigma"], eps_lab)
            dmg = out["damage"]
            ep = (pred["sigma_high"] - pred["sigma_low"]) / (2 * 1.96 + 1e-9)
            ep_lab = np.interp(np.linspace(0, 1, len(eps_lab)), s, ep)
            floor = float(adapter.get("resid_floor", 0.4))
            std2 = float(adapter.get("uq_scale", 0.5)) * ep_lab + floor * float(adapter.get("resid_std", 0.0))
            lo = np.maximum(0.0, sig_hat - 1.96 * std2)
            hi = sig_hat + 1.96 * std2
        else:
            mat = apply_adapter(pred["sigma"], pred["damage"], s, adapter)
            # Material-only: map via specimen strain (no frame/bedding) → reveals peak-strain offset
            sig_hat = np.interp(eps_lab, eps_spec, mat["sigma"], left=0.0, right=float(mat["sigma"][-1]))
            dmg = mat["damage"]
            ep = (pred["sigma_high"] - pred["sigma_low"]) / (2 * 1.96 + 1e-9)
            ep_lab = np.interp(eps_lab, eps_spec, ep, left=float(ep[0]), right=float(ep[-1]))
            floor = float(adapter.get("resid_floor", 0.4))
            std2 = float(adapter.get("uq_scale", 0.55)) * ep_lab + floor * float(adapter.get("resid_std", 0.0))
            lo = np.maximum(0.0, sig_hat - 1.96 * std2)
            hi = sig_hat + 1.96 * std2

    lo[0] = hi[0] = sig_hat[0] = 0.0
    return {
        "sigma": sig_hat,
        "damage": dmg,
        "sigma_low": lo,
        "sigma_high": hi,
        "eps_lab": eps_lab,
        "sig_lab": sig_lab,
        "pred": pred,
        "eps_spec": eps_spec,
        "scales": scales,
    }


def metrics_on_lab_axis(members, T, curves, adapter=None, machine: bool = False) -> dict:
    rmses, r2s, peak_errs, peak_eps_errs, covers, widths, viols = [], [], [], [], [], [], []
    for c in curves:
        out = predict_on_lab_axis(members, T, c, adapter=adapter, machine=machine)
        sig_hat, sig_lab, eps_lab = out["sigma"], out["sig_lab"], out["eps_lab"]
        rmses.append(float(np.sqrt(np.mean((sig_hat - sig_lab) ** 2))))
        ss_res = float(np.sum((sig_hat - sig_lab) ** 2))
        ss_tot = float(np.sum((sig_lab - np.mean(sig_lab)) ** 2))
        r2s.append(1.0 - ss_res / max(ss_tot, 1e-12))
        peak_errs.append(abs(float(np.max(sig_hat)) - float(c["f_peak_MPa"])) / max(float(c["f_peak_MPa"]), 1e-6) * 100)
        i_hat = int(np.argmax(sig_hat))
        i_lab = int(np.argmax(sig_lab))
        peak_eps_errs.append(abs(float(eps_lab[i_hat]) - float(eps_lab[i_lab])) / max(float(eps_lab[i_lab]), 1e-9) * 100)
        covers.append(float(np.mean((sig_lab >= out["sigma_low"] - 1e-9) & (sig_lab <= out["sigma_high"] + 1e-9))))
        widths.append(float(np.mean(out["sigma_high"] - out["sigma_low"])))
        dD = np.diff(out["damage"], prepend=0.0)
        viols.append(float(np.any(dD < -1e-9) or abs(float(sig_hat[0])) > 1e-6))
    return {
        "n": len(curves),
        "rmse": float(np.mean(rmses)) if rmses else None,
        "r2": float(np.mean(r2s)) if r2s else None,
        "peak_err_pct": float(np.mean(peak_errs)) if peak_errs else None,
        "peak_strain_err_pct": float(np.mean(peak_eps_errs)) if peak_eps_errs else None,
        "uq_coverage_pct": float(np.mean(covers) * 100) if covers else None,
        "uq_width_MPa": float(np.mean(widths)) if widths else None,
        "thermo_violation_pct": float(np.mean(viols) * 100) if viols else None,
    }


def fit_machine_coupled(members, T, curves: list[dict], mode: str = "compression") -> dict:
    """Joint material + machine-interface identification on K lab curves."""
    base = fit_adapter(members, T, curves, mode, enable_bridge=False)
    ad = dict(base)
    ad["machine_coupled"] = True
    # Prefer milder gamma_eps — machine params own the LVDT peak-strain shift
    ad["gamma_eps"] = float(np.clip(ad["gamma_eps"], 0.85, 1.15))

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

    # Init bedding / K_m from peak-strain gaps
    gaps = []
    for pred, s, eps_spec, eps_lab, sig_lab, peak, geom, scales in packs:
        i_lab = int(np.argmax(sig_lab))
        # material-adapted peak specimen strain
        mat = apply_adapter(pred["sigma"], pred["damage"], s, ad)
        i_p = int(np.argmax(mat["sigma"]))
        gaps.append(max(0.0, float(eps_lab[i_lab]) - float(eps_spec[i_p])))
    gap = float(np.median(gaps))
    peak_mean = float(np.mean([p[5] for p in packs]))
    L0, A0 = packs[0][6]
    # Split gap ~55% bedding, ~45% frame compliance
    ad["eps_bedding"] = float(np.clip(gap * 0.55, 0.0002, 0.005))
    compliance = max(gap * 0.45 / max(peak_mean, 1e-6), 1e-8)
    # compliance = A/(K_m*1000*L) → K_m = A/(compliance*1000*L)
    ad["K_m"] = float(np.clip(A0 / (compliance * 1000.0 * L0), 80.0, 6000.0))
    ad["bedding_k"] = 2.8

    def loss_of(adict):
        total = 0.0
        for pred, s, eps_spec, eps_lab, sig_lab, peak, geom, scales in packs:
            out = material_then_machine(pred["sigma"], pred["damage"], s, eps_spec, adict, geom)
            # Soft constraint: eps_app peak near lab peak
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
    for it in range(180):
        improved = False
        for k, lo, hi, step in (
            ("gamma_E", 0.6, 1.7, 0.03),
            ("gamma_f", 0.6, 1.7, 0.025),
            ("gamma_eps", 0.8, 1.2, 0.015),
            ("K_m", 60.0, 6000.0, 60.0),
            ("eps_bedding", 0.0, 0.006, 0.00012),
            ("bedding_k", 0.8, 7.0, 0.2),
        ):
            for delta in (step, -step, step / 2, -step / 2):
                trial = dict(ad)
                trial[k] = float(np.clip(ad[k] + delta, lo, hi))
                lv = loss_of(trial)
                if lv < best - 1e-7:
                    best, ad, improved = lv, trial, True
        coeffs = list(ad["delta_d_coeffs"])
        for i in range(4):
            for delta in (0.15, -0.15):
                trial = dict(ad)
                c2 = coeffs[:]
                c2[i] = float(np.clip(c2[i] + delta, -3.5, 2.5))
                trial["delta_d_coeffs"] = c2
                lv = loss_of(trial)
                if lv < best - 1e-7:
                    best, ad, coeffs, improved = lv, trial, c2, True
        if not improved and it > 50:
            break

    spreads = []
    for pred, s, eps_spec, eps_lab, sig_lab, peak, geom, scales in packs:
        out = material_then_machine(pred["sigma"], pred["damage"], s, eps_spec, ad, geom)
        sig_hat = interpolate_on_lab_strain(out["eps_app"], out["sigma"], eps_lab)
        spreads.append(np.abs(sig_hat - sig_lab))
    ad["resid_std"] = float(np.mean(np.concatenate(spreads))) if spreads else 1.0
    ad["uq_scale"] = 0.50
    best_floor, best_err = 0.4, 1e9
    for floor in np.linspace(0.15, 1.8, 28):
        covers = []
        for pred, s, eps_spec, eps_lab, sig_lab, peak, geom, scales in packs:
            out = material_then_machine(pred["sigma"], pred["damage"], s, eps_spec, ad, geom)
            sig_hat = interpolate_on_lab_strain(out["eps_app"], out["sigma"], eps_lab)
            ep = (pred["sigma_high"] - pred["sigma_low"]) / (2 * 1.96 + 1e-9)
            ep_lab = np.interp(np.linspace(0, 1, len(eps_lab)), s, ep)
            std2 = ad["uq_scale"] * ep_lab + floor * ad["resid_std"]
            lo = np.maximum(0.0, sig_hat - 1.96 * std2)
            hi = sig_hat + 1.96 * std2
            covers.append(float(np.mean((sig_lab >= lo - 1e-9) & (sig_lab <= hi + 1e-9))))
        err = abs(float(np.mean(covers)) - 0.92)
        if err < best_err:
            best_err, best_floor = err, float(floor)
    ad["resid_floor"] = best_floor
    ad["fit_loss"] = float(best)
    ad["L_ref_mm"] = float(np.mean([p[6][0] for p in packs]))
    ad["area_ref_mm2"] = float(np.mean([p[6][1] for p in packs]))
    return ad


# Back-compat aliases used by run_ablations.py
def metrics_machine_coupled(members, T, curves, adapter):
    if adapter is None:
        return metrics_on_lab_axis(members, T, curves, None, machine=False)
    return metrics_on_lab_axis(members, T, curves, adapter, machine=bool(adapter.get("machine_coupled")))
