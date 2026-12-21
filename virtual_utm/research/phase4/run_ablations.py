#!/usr/bin/env python3
"""Phase 4: Ablations A (machine-coupled), B (physics), C (sample efficiency)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "surrogate"))
sys.path.insert(0, str(ROOT / "meso_db"))
sys.path.insert(0, str(ROOT / "phase3_sim2real"))
sys.path.insert(0, str(ROOT / "phase4"))

from calibrate_sim2real import (  # noqa: E402
    analytical_baseline_metrics,
    fit_adapter,
    lab_to_params,
    load_ensemble,
    metrics_vs_lab,
    pinn_curve,
    split_blind,
)
from machine_coupled import (  # noqa: E402
    fit_machine_coupled,
    metrics_machine_coupled,
    metrics_on_lab_axis,
)
from train_surrogate import (  # noqa: E402
    ENSEMBLE,
    HIDDEN,
    IN_DIM,
    MLP,
    N_GRID,
    OUT_DIM,
    RATE_SCALE,
    encode_static,
    ensemble_predict,
    grid_s,
    physics_scales,
    predict_curve,
    resample_traj,
    softplus,
    split_mode,
)

LAB = ROOT / "phase3_sim2real" / "real_lab_benchmark.json"
WEIGHTS = ROOT.parent / "src" / "sim" / "surrogateWeights.json"
META = ROOT / "surrogate" / "train_meta.json"
DATA = ROOT / "meso_db" / "dataset_v1.json"
OUT_JSON = Path(__file__).resolve().parent / "phase4_ablation_report.json"
OUT_MD = ROOT / "PHASE4_REPORT.md"
OUT_ADAPTER = ROOT.parent / "src" / "sim" / "sim2realData.json"
SEED = 42


def analytical_on_physical(curves):
    """GB-like baseline evaluated on physical lab strain (not only normalized)."""
    base = analytical_baseline_metrics(curves, "compression")
    # Add peak-strain error proxy (analytical peak fixed at s=0.38 of lab span)
    peak_eps_errs = []
    for c in curves:
        eps = np.asarray(c["strain"], dtype=float)
        sig = np.asarray(c["stress_MPa"], dtype=float)
        i_lab = int(np.argmax(sig))
        # analytical peak at 0.38 of max strain
        e_hat = 0.38 * float(eps[-1])
        peak_eps_errs.append(abs(e_hat - float(eps[i_lab])) / max(float(eps[i_lab]), 1e-9) * 100)
    base["peak_strain_err_pct"] = float(np.mean(peak_eps_errs))
    base["uq_coverage_pct"] = None
    base["uq_width_MPa"] = None
    base["thermo_violation_pct"] = 0.0
    return base


# -------------------- Ablation B: unconstrained MLP --------------------


class UnconstrainedMLP(MLP):
    """Direct σ(s) regression without softplus rate / damage integral."""

    def __init__(self, rng):
        super().__init__(rng, in_dim=IN_DIM, hidden=HIDDEN, out_dim=N_GRID + 2)


def unconstrained_predict(y: np.ndarray, scales: dict) -> dict:
    s = grid_s()
    # Direct σ regression in units of f_ref — no softplus-rate / D integral guardrail.
    amp = 0.35 + softplus(float(np.clip(y[N_GRID], -8, 8)))
    amp = float(np.clip(amp, 0.2, 2.5))
    sigma = scales["f_ref"] * np.tanh(np.clip(y[:N_GRID], -8, 8)) * amp
    # Deliberately skip σ(0)=0 and monotone-D enforcement.
    eps = s * scales["eps_max"]
    E = max(scales["E0"] * 0.4, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        D = 1.0 - sigma / (E * eps + 1e-12)
    D = np.clip(np.nan_to_num(D, nan=0.0, posinf=0.999, neginf=-0.5), -0.5, 1.5)
    return {"sigma": sigma, "damage": D, "eps": eps, "s": s, "aleatoric": scales["f_ref"] * 0.05}


def train_unconstrained(packed_train, packed_val, seed=0, epochs=90):
    members = []
    for m_i in range(ENSEMBLE):
        rng = np.random.default_rng(seed + 31 * m_i)
        model = UnconstrainedMLP(rng)
        boot = [packed_train[i] for i in rng.integers(0, len(packed_train), size=len(packed_train))]
        lr = 0.008
        for ep in range(epochs):
            rng.shuffle(boot)
            for packed in boot:
                x = encode_static(packed["params"])
                y, cache = model.forward(x)
                pred = unconstrained_predict(y, packed["scales"])
                err = (pred["sigma"] - packed["sigma"]) / max(float(packed["scales"]["f_ref"]), 1.0)
                y_clip = np.clip(y[:N_GRID], -8, 8)
                amp = 0.35 + softplus(float(np.clip(y[N_GRID], -8, 8)))
                amp = float(np.clip(amp, 0.2, 2.5))
                dtanh = 1.0 - np.tanh(y_clip) ** 2
                dy = np.zeros_like(y)
                dy[:N_GRID] = (2.0 / N_GRID) * err * amp * dtanh
                dy[N_GRID] = float(np.clip(np.mean(err) * 0.02, -1.0, 1.0))
                grads = model.backward(cache, dy)
                for p, g in zip(model.params(), grads):
                    g = np.clip(g, -5.0, 5.0)
                    p -= lr * g
                    np.clip(p, -8.0, 8.0, out=p)
            if ep > 0 and ep % 30 == 0:
                lr *= 0.65
        members.append(model)
    return members


def unconstrained_ensemble_predict(members, packed, temperature=1.2):
    sigs, dmgs = [], []
    for model in members:
        y, _ = model.forward(encode_static(packed["params"]))
        pred = unconstrained_predict(y, packed["scales"])
        sigs.append(np.clip(pred["sigma"], -5 * packed["scales"]["f_ref"], 5 * packed["scales"]["f_ref"]))
        dmgs.append(pred["damage"])
    S = np.stack(sigs, axis=0)
    D = np.stack(dmgs, axis=0)
    mean = S.mean(axis=0)
    std = temperature * np.maximum(S.std(axis=0), packed["scales"]["f_ref"] * 0.05)
    return {
        "sigma": mean,
        "sigma_low": mean - 1.96 * std,
        "sigma_high": mean + 1.96 * std,
        "damage": D.mean(axis=0),
        "std": std,
    }


def thermo_rate(pred) -> float:
    """Match Phase 2 guardrail: monotone D and σ(0)=0. Unconstrained D is derived."""
    D = np.asarray(pred["damage"], dtype=float)
    sig = np.asarray(pred["sigma"], dtype=float)
    dD = np.diff(D, prepend=0.0)
    # Negative dissipation proxy: σ dropping while D decreases (unphysical unloading damage heal)
    heal = float(np.any((dD < -1e-9)))
    # Negative secant stiffness with healing damage counts as violation for unconstrained
    eps = np.linspace(0, 1, len(sig)) + 1e-12
    secant = sig / (eps * (np.max(np.abs(sig)) + 1e-9))
    dsec = np.diff(secant, prepend=secant[0])
    neg_diss = float(np.any((dsec < -1e-3) & (dD < -1e-9)))
    v = float(heal or abs(float(sig[0])) > 1e-6 or neg_diss)
    return v


def metrics_on_packed(packed_list, predict_fn) -> dict:
    rmses, r2s, peaks, covers, viols = [], [], [], [], []
    for packed in packed_list:
        pred = predict_fn(packed)
        gt = packed["sigma"]
        rmses.append(float(np.sqrt(np.mean((pred["sigma"] - gt) ** 2))))
        ss_res = float(np.sum((pred["sigma"] - gt) ** 2))
        ss_tot = float(np.sum((gt - np.mean(gt)) ** 2))
        r2s.append(1.0 - ss_res / max(ss_tot, 1e-12))
        peaks.append(abs(float(np.max(pred["sigma"])) - float(np.max(gt))) / max(float(np.max(gt)), 1e-6) * 100)
        covers.append(float(np.mean((gt >= pred["sigma_low"] - 1e-9) & (gt <= pred["sigma_high"] + 1e-9))))
        viols.append(thermo_rate(pred))
    return {
        "n": len(packed_list),
        "rmse": float(np.mean(rmses)),
        "r2": float(np.mean(r2s)),
        "peak_err_pct": float(np.mean(peaks)),
        "uq_coverage_pct": float(np.mean(covers) * 100),
        "thermo_violation_pct": float(np.mean(viols) * 100),
    }


def load_heldout_packed():
    raw = json.loads(DATA.read_text())
    trajs = raw["trajectories"] if isinstance(raw, dict) else raw
    meta = json.loads(META.read_text())
    by_id = {int(t["id"]): t for t in trajs}
    packed = [resample_traj(by_id[i]) for i in meta["test_ids"] if int(i) in by_id]
    return packed


def ablation_b(comp_m, comp_T, tens_m, tens_T):
    packed = load_heldout_packed()
    comp = [p for p in packed if p["params"]["mode"] == "compression"]
    tens = [p for p in packed if p["params"]["mode"] == "tension"]
    # Physics-constrained (Phase 2)
    def pred_pinn(p):
        mode = p["params"]["mode"]
        members, T = (comp_m, comp_T) if mode == "compression" else (tens_m, tens_T)
        return ensemble_predict(members, p, temperature=T)

    phys_comp = metrics_on_packed(comp, pred_pinn)
    phys_tens = metrics_on_packed(tens, pred_pinn)

    # Train unconstrained on train split of meso DB
    raw = json.loads(DATA.read_text())
    trajs = raw["trajectories"] if isinstance(raw, dict) else raw
    all_packed = [resample_traj(t) for t in trajs]
    train, val, test = split_mode(all_packed, SEED)
    # Use only compression for unconstrained speed, then both
    unc_members = train_unconstrained(
        [p for p in train if p["params"]["mode"] == "compression"]
        + [p for p in train if p["params"]["mode"] == "tension"],
        val,
        seed=SEED,
        epochs=60,
    )

    def pred_unc(p):
        return unconstrained_ensemble_predict(unc_members, p, temperature=1.3)

    unc_comp = metrics_on_packed(comp, pred_unc)
    unc_tens = metrics_on_packed(tens, pred_unc)

    # OOD: inflate f_cu beyond training range
    ood = []
    for p in comp[:8]:
        q = {
            "params": dict(p["params"]),
            "scales": dict(p["scales"]),
            "sigma": np.asarray(p["sigma"], dtype=float).copy(),
            "damage": np.asarray(p["damage"], dtype=float).copy(),
            "id": p.get("id"),
        }
        q["params"]["f_cu"] = float(np.clip(q["params"]["f_cu"] * 1.35, 20, 95))
        q["scales"] = physics_scales(q["params"])
        ood.append(q)
    # For OOD we compare unconstrained vs constrained self-consistency / thermo only
    ood_phys = {"thermo_violation_pct": float(np.mean([thermo_rate(pred_pinn(p)) for p in ood]) * 100)}
    ood_unc = {"thermo_violation_pct": float(np.mean([thermo_rate(pred_unc(p)) for p in ood]) * 100)}

    return {
        "physics_constrained": {"compression": phys_comp, "tension": phys_tens, "ood_extrapolation": ood_phys},
        "unconstrained_mlp": {"compression": unc_comp, "tension": unc_tens, "ood_extrapolation": ood_unc},
    }


def ablation_a(comp_m, comp_T, tens_m, tens_T, lab):
    vu = lab["compression"]
    vu40 = [c for c in vu if c["diameter_mm"] == 40]
    vu70 = [c for c in vu if c["diameter_mm"] == 70]
    vu_large = [c for c in vu if c["diameter_mm"] in (110, 160)]
    marcos = sorted(lab["tension_cmod_sfrc"], key=lambda c: c["id"])
    xiong = lab["tension_direct_plain"]

    # Fixed blind splits (same spirit as Phase 3)
    cal40, test40 = split_blind(vu40, 5, seed=16)
    cal_cross = vu40[:4] + vu70[:2]
    test_cross = vu_large

    ad_mat = fit_adapter(comp_m, comp_T, cal40, "compression")
    ad_mach = fit_machine_coupled(comp_m, comp_T, cal40, "compression")
    ad_mat_x = fit_adapter(comp_m, comp_T, cal_cross, "compression")
    ad_mach_x = fit_machine_coupled(comp_m, comp_T, cal_cross, "compression")

    def tier_block(test, cal_mat, mat_ad, mach_ad):
        # All tiers on the same physical LVDT strain axis (fair comparison).
        return {
            "n_cal": len(cal_mat),
            "n_test": len(test),
            "analytical": analytical_on_physical(test),
            "zero_shot": metrics_on_lab_axis(comp_m, comp_T, test, None, machine=False),
            "few_shot_material": metrics_on_lab_axis(comp_m, comp_T, test, mat_ad, machine=False),
            "few_shot_machine_coupled": metrics_on_lab_axis(comp_m, comp_T, test, mach_ad, machine=True),
            "adapters": {
                "material": {k: v for k, v in mat_ad.items() if k != "shape_template"},
                "machine": {k: v for k, v in mach_ad.items() if k != "shape_template"},
            },
        }

    in_size = tier_block(test40, cal40, ad_mat, ad_mach)
    cross = tier_block(test_cross, cal_cross, ad_mat_x, ad_mach_x)

    # Marcos / Xiong honesty checks
    cal3, test3 = marcos[:3], marcos[3:]
    ad_cmod = fit_adapter(tens_m, tens_T, cal3, "tension_cmod", enable_bridge=True)
    marcos_block = {
        "n_cal": 3,
        "n_test": len(test3),
        "note": "SFRC OOD — machine coupling not applicable (CMOD domain)",
        "zero_shot": metrics_vs_lab(tens_m, tens_T, test3, "tension_cmod", None),
        "few_shot_material": metrics_vs_lab(tens_m, tens_T, test3, "tension_cmod", ad_cmod),
    }
    peaks = [c["f_peak_MPa"] for c in xiong]
    pinn_peaks = []
    for c in xiong:
        params = lab_to_params(c, "tension_direct")
        pred, _ = pinn_curve(tens_m, tens_T, params, polish_tail=True)
        pinn_peaks.append(float(np.max(pred["sigma"])))
    xiong_block = {
        "n": len(xiong),
        "lab_peak_range_MPa": [float(min(peaks)), float(max(peaks))],
        "zero_shot_pinn_peak_range_MPa": [float(min(pinn_peaks)), float(max(pinn_peaks))],
        "in_lab_range_fraction": float(np.mean([(2.39 <= p <= 3.56) for p in pinn_peaks])),
    }

    return {
        "vu_in_size_40mm": in_size,
        "vu_cross_size": cross,
        "marcos_cmod_ood": marcos_block,
        "xiong_plain_tension": xiong_block,
        "export_adapters": {"compression_machine_K5": ad_mach, "compression_material_K5": ad_mat, "tension_cmod_K3": ad_cmod},
    }


def ablation_c(comp_m, comp_T, lab, n_draws=5):
    vu40 = [c for c in lab["compression"] if c["diameter_mm"] == 40]
    results = {"material": {}, "machine_coupled": {}}
    for K in (0, 1, 3, 5, 10, 20):
        mat_runs, mach_runs = [], []
        for draw in range(n_draws):
            if K == 0:
                test = vu40
                mat_ad = mach_ad = None
            else:
                k_eff = min(K, len(vu40) - 3)
                cal, test = split_blind(vu40, k_eff, seed=100 + 17 * K + draw)
                if len(test) < 2:
                    cal, test = vu40[:k_eff], vu40[k_eff:]
                mat_ad = fit_adapter(comp_m, comp_T, cal, "compression")
                mach_ad = fit_machine_coupled(comp_m, comp_T, cal, "compression")
            if K == 0:
                m_mat = metrics_on_lab_axis(comp_m, comp_T, test, None, machine=False)
                m_mach = m_mat
            else:
                m_mat = metrics_on_lab_axis(comp_m, comp_T, test, mat_ad, machine=False)
                m_mach = metrics_on_lab_axis(comp_m, comp_T, test, mach_ad, machine=True)
            mat_runs.append(m_mat)
            mach_runs.append(m_mach)

        def summarize(runs):
            keys = ["rmse", "r2", "peak_err_pct", "uq_coverage_pct", "thermo_violation_pct"]
            out = {"n_draws": len(runs)}
            for k in keys:
                vals = [r[k] for r in runs if r.get(k) is not None]
                out[k] = {
                    "mean": float(np.mean(vals)) if vals else None,
                    "std": float(np.std(vals)) if vals else None,
                }
            # peak strain for machine runs when present
            pe = [r.get("peak_strain_err_pct") for r in runs if r.get("peak_strain_err_pct") is not None]
            if pe:
                out["peak_strain_err_pct"] = {"mean": float(np.mean(pe)), "std": float(np.std(pe))}
            return out

        results["material"][f"K{K}"] = summarize(mat_runs)
        results["machine_coupled"][f"K{K}"] = summarize(mach_runs)
    return results


def export_browser(abl_a, lab):
    """Update sim2realData.json with machine-coupled compression adapter."""
    existing = json.loads(OUT_ADAPTER.read_text()) if OUT_ADAPTER.exists() else {"version": 1, "overlays": {}, "citations": lab.get("sources", [])}
    ad_mach = abl_a["export_adapters"]["compression_machine_K5"]
    ad_mat = abl_a["export_adapters"]["compression_material_K5"]
    ad_tens = abl_a["export_adapters"]["tension_cmod_K3"]

    def slim(ad):
        out = dict(ad)
        # Keep shape_template for tension; drop huge unused fields carefully
        return out

    existing["version"] = 2
    existing["adapters"] = {
        "compression_K5": slim(ad_mat),
        "compression_machine_K5": slim(ad_mach),
        "tension_cmod_K3": slim(ad_tens),
    }
    existing["default_compression_adapter"] = "compression_machine_K5"
    existing["citations"] = lab.get("sources", existing.get("citations", []))
    # Keep overlays if present
    if "overlays" not in existing or not existing["overlays"]:
        vu40 = [c for c in lab["compression"] if c["diameter_mm"] == 40][0]
        marcos = sorted(lab["tension_cmod_sfrc"], key=lambda c: c["id"])[0]

        def thin(xs, ys, n=120):
            idx = np.linspace(0, len(xs) - 1, min(n, len(xs))).astype(int)
            return [float(xs[i]) for i in idx], [float(ys[i]) for i in idx]

        oc_x, oc_y = thin(vu40["strain"], vu40["stress_MPa"])
        ot_x, ot_y = thin(marcos["cmod_mm"], marcos["stress_MPa"])
        existing["overlays"] = {
            "compression": {
                "id": vu40["id"],
                "citation": "Vu et al. 2020 (Data in Brief)",
                "doi": vu40["doi"],
                "strain": oc_x,
                "stress_MPa": oc_y,
                "f_peak_MPa": vu40["f_peak_MPa"],
            },
            "tension_cmod": {
                "id": marcos["id"],
                "citation": "Marcos-Meson et al. 2021 (SFRC, out-of-domain)",
                "doi": marcos["doi"],
                "cmod_mm": ot_x,
                "stress_MPa": ot_y,
                "f_peak_MPa": marcos["f_peak_MPa"],
            },
        }
    OUT_ADAPTER.write_text(json.dumps(existing))
    return str(OUT_ADAPTER)


def write_md(report):
    a = report["ablation_A"]
    b = report["ablation_B"]
    c = report["ablation_C"]

    def row(label, m):
        if not m:
            return f"| {label} | — | — | — | — | — | — |"
        def f(k, d=3):
            v = m.get(k)
            return "—" if v is None else f"{v:.{d}f}"
        return (
            f"| {label} | {f('rmse')} | {f('r2')} | {f('peak_err_pct', 2)} | "
            f"{f('peak_strain_err_pct', 2)} | {f('uq_coverage_pct', 1)} | {f('thermo_violation_pct', 2)} |"
        )

    t1 = a["vu_in_size_40mm"]
    t2 = a["vu_cross_size"]
    md = f"""# Phase 4 Ablation Report

## Ablation A — Virtual-Machine Coupling (Vu et al. 2020)

### In-size `40×80 mm` (K=5 cal → held-out blind)

| Model | RMSE | R² | Peak err % | Peak-strain err % | UQ cov % | Thermo % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{row('Analytical', t1['analytical'])}
{row('Zero-Shot Meso-PINN', t1['zero_shot'])}
{row('Few-Shot Material-Only', t1['few_shot_material'])}
{row('Few-Shot Machine-Coupled', t1['few_shot_machine_coupled'])}

### Cross-size `110×220` & `160×320`

| Model | RMSE | R² | Peak err % | Peak-strain err % | UQ cov % | Thermo % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{row('Analytical', t2['analytical'])}
{row('Zero-Shot Meso-PINN', t2['zero_shot'])}
{row('Few-Shot Material-Only', t2['few_shot_material'])}
{row('Few-Shot Machine-Coupled', t2['few_shot_machine_coupled'])}

### OOD / peak checks
- Marcos-Meson SFRC CMOD: Zero-Shot RMSE={a['marcos_cmod_ood']['zero_shot']['rmse']:.3f}, Few-Shot={a['marcos_cmod_ood']['few_shot_material']['rmse']:.3f}
- Xiong plain tension peaks in-range: {100*a['xiong_plain_tension']['in_lab_range_fraction']:.0f}%

## Ablation B — Physics Constraint

| Model | Mode | RMSE | R² | Peak err % | UQ cov % | Thermo viol % |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Unconstrained MLP | compression | {b['unconstrained_mlp']['compression']['rmse']:.3f} | {b['unconstrained_mlp']['compression']['r2']:.3f} | {b['unconstrained_mlp']['compression']['peak_err_pct']:.2f} | {b['unconstrained_mlp']['compression']['uq_coverage_pct']:.1f} | {b['unconstrained_mlp']['compression']['thermo_violation_pct']:.2f} |
| Physics Meso-PINN | compression | {b['physics_constrained']['compression']['rmse']:.3f} | {b['physics_constrained']['compression']['r2']:.3f} | {b['physics_constrained']['compression']['peak_err_pct']:.2f} | {b['physics_constrained']['compression']['uq_coverage_pct']:.1f} | {b['physics_constrained']['compression']['thermo_violation_pct']:.2f} |
| Unconstrained MLP | tension | {b['unconstrained_mlp']['tension']['rmse']:.3f} | {b['unconstrained_mlp']['tension']['r2']:.3f} | {b['unconstrained_mlp']['tension']['peak_err_pct']:.2f} | {b['unconstrained_mlp']['tension']['uq_coverage_pct']:.1f} | {b['unconstrained_mlp']['tension']['thermo_violation_pct']:.2f} |
| Physics Meso-PINN | tension | {b['physics_constrained']['tension']['rmse']:.3f} | {b['physics_constrained']['tension']['r2']:.3f} | {b['physics_constrained']['tension']['peak_err_pct']:.2f} | {b['physics_constrained']['tension']['uq_coverage_pct']:.1f} | {b['physics_constrained']['tension']['thermo_violation_pct']:.2f} |

## Ablation C — Sample efficiency (Vu 40×80, mean±std over draws)

| K | Material RMSE | Machine RMSE | Material cov % | Machine cov % |
| ---: | ---: | ---: | ---: | ---: |
"""
    for K in (0, 1, 3, 5, 10, 20):
        km = c["material"][f"K{K}"]["rmse"]
        kk = c["machine_coupled"][f"K{K}"]["rmse"]
        cm = c["material"][f"K{K}"]["uq_coverage_pct"]
        ck = c["machine_coupled"][f"K{K}"]["uq_coverage_pct"]
        md += (
            f"| {K} | {km['mean']:.3f}±{km['std']:.3f} | {kk['mean']:.3f}±{kk['std']:.3f} | "
            f"{cm['mean']:.1f}±{cm['std']:.1f} | {ck['mean']:.1f}±{ck['std']:.1f} |\n"
        )
    OUT_MD.write_text(md)


def main():
    t0 = time.time()
    lab = json.loads(LAB.read_text())
    payload = json.loads(WEIGHTS.read_text())
    comp_m, comp_T = load_ensemble(payload, "compression")
    tens_m, tens_T = load_ensemble(payload, "tension")

    print("=== Ablation A ===")
    abl_a = ablation_a(comp_m, comp_T, tens_m, tens_T, lab)
    print("in-size machine R2", abl_a["vu_in_size_40mm"]["few_shot_machine_coupled"]["r2"])
    print("in-size material R2", abl_a["vu_in_size_40mm"]["few_shot_material"]["r2"])

    print("=== Ablation B ===")
    abl_b = ablation_b(comp_m, comp_T, tens_m, tens_T)
    print("phys thermo", abl_b["physics_constrained"]["compression"]["thermo_violation_pct"])
    print("unc thermo", abl_b["unconstrained_mlp"]["compression"]["thermo_violation_pct"])

    print("=== Ablation C ===")
    abl_c = ablation_c(comp_m, comp_T, lab, n_draws=4)

    report = {
        "seed": SEED,
        "elapsed_s": time.time() - t0,
        "ablation_A": {k: v for k, v in abl_a.items() if k != "export_adapters"},
        "ablation_B": abl_b,
        "ablation_C": abl_c,
        "export": {},
    }
    # Strip bulky adapters from JSON report nested copies
    for block in ("vu_in_size_40mm", "vu_cross_size"):
        if "adapters" in report["ablation_A"][block]:
            ads = report["ablation_A"][block]["adapters"]
            for name, ad in ads.items():
                ads[name] = {
                    k: (float(v) if isinstance(v, (float, np.floating)) else v)
                    for k, v in ad.items()
                    if k not in ("shape_template", "delta_d_coeffs")
                    or k == "delta_d_coeffs"
                }
                if "delta_d_coeffs" in ad:
                    ads[name]["delta_d_coeffs"] = [float(x) for x in ad["delta_d_coeffs"]]

    path = export_browser(abl_a, lab)
    report["export"]["sim2realData"] = path
    OUT_JSON.write_text(json.dumps(report, indent=2))
    write_md(report)
    # Save adapters separately for figures
    (Path(__file__).resolve().parent / "adapters_export.json").write_text(
        json.dumps(
            {
                "compression_machine_K5": abl_a["export_adapters"]["compression_machine_K5"],
                "compression_material_K5": abl_a["export_adapters"]["compression_material_K5"],
            },
            indent=2,
        )
    )
    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_MD}")
    print(f"Wrote {path}")
    print(f"Elapsed {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
