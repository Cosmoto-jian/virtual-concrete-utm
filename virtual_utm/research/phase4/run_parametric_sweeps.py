#!/usr/bin/env python3
"""Phase 4 parametric sweeps — meso structure, friction, size-effect, frame compliance."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "surrogate"))
sys.path.insert(0, str(ROOT / "phase3_sim2real"))
sys.path.insert(0, str(ROOT / "phase4"))

from calibrate_sim2real import load_ensemble  # noqa: E402
from machine_coupled import apparent_strain  # noqa: E402
from train_surrogate import (  # noqa: E402
    encode_static,
    ensemble_predict,
    grid_s,
    physics_scales,
)

WEIGHTS = ROOT.parent / "src" / "sim" / "surrogateWeights.json"
OUT_DIR = Path(__file__).resolve().parent / "sweeps"
FIG_DIR = ROOT / "figures"
ART = Path("/opt/cursor/artifacts")
REPORT_JSON = Path(__file__).resolve().parent / "parametric_sweep_report.json"
SEED = 42


def style():
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.labelsize": 10,
            "axes.titlesize": 10,
            "legend.fontsize": 7.5,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
        }
    )


def packed_for(mode: str, **kwargs) -> dict:
    p = {
        "mode": mode,
        "f_cu": float(kwargs.get("f_cu", 40.0)),
        "L_mm": float(kwargs.get("L_mm", 150.0)),
        "mu_platen": float(kwargs.get("mu_platen", 0.20)),
        "phi_agg": float(kwargs.get("phi_agg", 0.36)),
        "alpha_ITZ": float(kwargs.get("alpha_ITZ", 0.65)),
        "K_m": float(kwargs.get("K_m", 800.0)),
    }
    scales = physics_scales(p)
    return {
        "params": p,
        "scales": scales,
        "sigma": np.zeros(len(grid_s())),
        "damage": np.zeros(len(grid_s())),
        "id": "sweep",
    }


def thermo_ok(pred: dict) -> bool:
    D = np.asarray(pred["damage"], dtype=float)
    sig = np.asarray(pred["sigma"], dtype=float)
    dD = np.diff(D, prepend=0.0)
    return bool(not np.any(dD < -1e-9) and abs(float(sig[0])) <= 1e-9)


def predict(members, T, packed):
    return ensemble_predict(members, packed, temperature=T)


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def sweep_meso(comp_m, comp_T):
    phis = np.linspace(0.25, 0.50, 6)
    alphas = np.linspace(0.40, 0.90, 6)
    rows = []
    grid_fc = np.zeros((len(alphas), len(phis)))
    n_ok = 0
    for i, a in enumerate(alphas):
        for j, phi in enumerate(phis):
            packed = packed_for("compression", phi_agg=phi, alpha_ITZ=a, f_cu=40, L_mm=150, mu_platen=0.20)
            pred = predict(comp_m, comp_T, packed)
            fc = float(np.max(pred["sigma"]))
            ok = thermo_ok(pred)
            n_ok += int(ok)
            grid_fc[i, j] = fc
            rows.append(
                {
                    "phi_agg": float(phi),
                    "alpha_ITZ": float(a),
                    "f_c_MPa": fc,
                    "thermo_ok": int(ok),
                }
            )
    write_csv(OUT_DIR / "sweep_meso_phi_alpha.csv", rows, ["phi_agg", "alpha_ITZ", "f_c_MPa", "thermo_ok"])
    return {
        "phis": phis.tolist(),
        "alphas": alphas.tolist(),
        "f_c_grid": grid_fc.tolist(),
        "n_points": len(rows),
        "thermo_ok_count": n_ok,
        "thermo_violation_count": len(rows) - n_ok,
        "f_c_min": float(np.min(grid_fc)),
        "f_c_max": float(np.max(grid_fc)),
        "rows": rows,
    }


def sweep_friction(comp_m, comp_T):
    mus = [0.02, 0.10, 0.20, 0.35, 0.50]
    rows = []
    curves = {}
    base_peak = None
    for mu in mus:
        packed = packed_for("compression", mu_platen=mu, f_cu=40, L_mm=150, phi_agg=0.36, alpha_ITZ=0.65)
        pred = predict(comp_m, comp_T, packed)
        eps = pred["eps"]
        sig = pred["sigma"]
        peak = float(np.max(sig))
        if base_peak is None:
            base_peak = peak
        # Post-peak ductility proxy: strain at 50% of peak after peak / peak strain
        i_p = int(np.argmax(sig))
        eps_p = float(eps[i_p])
        post = sig[i_p:]
        ep = eps[i_p:]
        idx50 = int(np.argmin(np.abs(post - 0.5 * peak))) if len(post) else 0
        duct = float(ep[idx50] / max(eps_p, 1e-9))
        gain = (peak / max(base_peak, 1e-9) - 1.0) * 100.0
        rows.append(
            {
                "mu": mu,
                "f_c_MPa": peak,
                "peak_gain_pct_vs_mu002": gain,
                "ductility_eps50_over_eps_peak": duct,
                "thermo_ok": int(thermo_ok(pred)),
            }
        )
        curves[str(mu)] = {"eps": eps.tolist(), "sigma": sig.tolist()}
    write_csv(
        OUT_DIR / "sweep_friction_mu.csv",
        rows,
        ["mu", "f_c_MPa", "peak_gain_pct_vs_mu002", "ductility_eps50_over_eps_peak", "thermo_ok"],
    )
    return {"rows": rows, "curves": curves, "thermo_ok_count": sum(r["thermo_ok"] for r in rows)}


def bazant_type2(L, B=1.0, D0=120.0):
    """Normalized Type-2 size-effect trend σ_N / f_∞ ∝ 1/√(1+L/D0)."""
    return B / np.sqrt(1.0 + L / D0)


def sweep_size(comp_m, comp_T, tens_m, tens_T):
    Ls = [40, 70, 100, 150, 200]
    rows = []
    for L in Ls:
        for mode, members, T in (("compression", comp_m, comp_T), ("tension", tens_m, tens_T)):
            packed = packed_for(mode, L_mm=L, f_cu=40, mu_platen=0.20 if mode == "compression" else 0.05)
            pred = predict(members, T, packed)
            peak = float(np.max(pred["sigma"]))
            rows.append(
                {
                    "L_mm": L,
                    "mode": mode,
                    "f_peak_MPa": peak,
                    "bazant_norm": float(bazant_type2(L)),
                    "thermo_ok": int(thermo_ok(pred)),
                }
            )
    # Normalize peaks to L=150 reference per mode
    for mode in ("compression", "tension"):
        ref = next(r["f_peak_MPa"] for r in rows if r["mode"] == mode and r["L_mm"] == 150)
        for r in rows:
            if r["mode"] == mode:
                r["f_peak_norm_L150"] = r["f_peak_MPa"] / max(ref, 1e-9)
                bz150 = bazant_type2(150)
                r["bazant_norm_L150"] = r["bazant_norm"] / max(bz150, 1e-9)
    write_csv(
        OUT_DIR / "sweep_size_effect.csv",
        rows,
        ["L_mm", "mode", "f_peak_MPa", "f_peak_norm_L150", "bazant_norm", "bazant_norm_L150", "thermo_ok"],
    )
    return {"rows": rows, "thermo_ok_count": sum(r["thermo_ok"] for r in rows)}


def sweep_Km(comp_m, comp_T):
    Kms = [50.0, 150.0, 500.0, 2000.0, None]  # None = rigid ∞
    rows = []
    curves = {}
    # Vu-like 40×80 mm cylinder geometry for realistic LVDT apparent-strain shifts.
    L_mm, diameter = 80.0, 40.0
    area = 0.25 * np.pi * diameter * diameter
    packed = packed_for("compression", f_cu=40, L_mm=L_mm, mu_platen=0.20, K_m=800)
    pred = predict(comp_m, comp_T, packed)
    eps_spec = pred["eps"]
    sigma = pred["sigma"]
    for Km in Kms:
        label = "inf" if Km is None else str(int(Km))
        if Km is None:
            eps_app = eps_spec.copy()
            Km_val = 1e12
        else:
            Km_val = Km
            eps_app = apparent_strain(
                eps_spec,
                sigma,
                L_mm=L_mm,
                area_mm2=area,
                K_m=Km_val,
                eps_bedding=0.0012,
                bedding_k=2.5,
                L_ref_mm=80.0,
            )
        i_p = int(np.argmax(sigma))
        rows.append(
            {
                "K_m_kN_per_mm": label,
                "peak_stress_MPa": float(sigma[i_p]),
                "eps_spec_peak": float(eps_spec[i_p]),
                "eps_app_peak": float(eps_app[i_p]),
                "peak_strain_shift_pct": float((eps_app[i_p] / max(eps_spec[i_p], 1e-12) - 1.0) * 100.0),
                "thermo_ok": int(thermo_ok(pred)),
            }
        )
        curves[label] = {"eps_app": eps_app.tolist(), "sigma": sigma.tolist()}
    write_csv(
        OUT_DIR / "sweep_frame_Km.csv",
        rows,
        ["K_m_kN_per_mm", "peak_stress_MPa", "eps_spec_peak", "eps_app_peak", "peak_strain_shift_pct", "thermo_ok"],
    )
    return {"rows": rows, "curves": curves, "thermo_ok_count": sum(r["thermo_ok"] for r in rows)}


def make_fig4(meso, fric, size, km):
    style()
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.6), facecolor="white")

    # (a) meso heatmap
    ax = axes[0, 0]
    phis = np.asarray(meso["phis"])
    alphas = np.asarray(meso["alphas"])
    Z = np.asarray(meso["f_c_grid"])
    im = ax.imshow(
        Z,
        origin="lower",
        aspect="auto",
        extent=[phis[0], phis[-1], alphas[0], alphas[-1]],
        cmap="viridis",
    )
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label(r"$f_c$ (MPa)")
    ax.set_xlabel(r"$\varphi_{\mathrm{agg}}$")
    ax.set_ylabel(r"$\alpha_{\mathrm{ITZ}}$")
    ax.set_title(f"(a) Meso sweep — thermo OK {meso['thermo_ok_count']}/{meso['n_points']}")
    ax.set_facecolor("white")

    # (b) friction
    ax = axes[0, 1]
    for mu, color in zip(["0.02", "0.1", "0.2", "0.35", "0.5"], ["#0072B2", "#56B4E9", "#009E73", "#E69F00", "#D55E00"]):
        key = mu if mu in fric["curves"] else str(float(mu))
        # normalize keys
        c = None
        for k, v in fric["curves"].items():
            if abs(float(k) - float(mu)) < 1e-9:
                c = v
                break
        if c is None:
            continue
        ax.plot(np.asarray(c["eps"]) * 1e6, c["sigma"], color=color, lw=1.4, label=rf"$\mu={mu}$")
    ax.set_xlabel(r"Strain ($\mu\varepsilon$)")
    ax.set_ylabel("Stress (MPa)")
    ax.set_title("(b) End-platen friction sweep")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, ncol=2)
    ax.grid(True, alpha=0.25)
    ax.set_facecolor("white")

    # (c) size effect
    ax = axes[1, 0]
    Lc = [r["L_mm"] for r in size["rows"] if r["mode"] == "compression"]
    nc = [r["f_peak_norm_L150"] for r in size["rows"] if r["mode"] == "compression"]
    bc = [r["bazant_norm_L150"] for r in size["rows"] if r["mode"] == "compression"]
    Lt = [r["L_mm"] for r in size["rows"] if r["mode"] == "tension"]
    nt = [r["f_peak_norm_L150"] for r in size["rows"] if r["mode"] == "tension"]
    ax.plot(Lc, nc, "o-", color="#0072B2", lw=1.5, label="PINN compression")
    ax.plot(Lt, nt, "s-", color="#D55E00", lw=1.5, label="PINN tension")
    ax.plot(Lc, bc, "--", color="0.35", lw=1.2, label="Bažant Type-2 trend")
    ax.set_xlabel(r"Specimen size $L$ (mm)")
    ax.set_ylabel(r"Normalized strength ($L{=}150$)")
    ax.set_title("(c) Size-effect sweep")
    ax.legend(frameon=False)
    ax.grid(True, alpha=0.25)
    ax.set_facecolor("white")

    # (d) Km
    ax = axes[1, 1]
    colors = {"50": "#D55E00", "150": "#E69F00", "500": "#009E73", "2000": "#0072B2", "inf": "#000000"}
    for label, c in km["curves"].items():
        ax.plot(
            np.asarray(c["eps_app"]) * 1e6,
            c["sigma"],
            color=colors.get(label, "#333"),
            lw=1.5 if label != "inf" else 1.8,
            ls="-" if label != "inf" else "--",
            label=r"$K_m=\infty$" if label == "inf" else rf"$K_m={label}$ kN/mm",
        )
    ax.set_xlabel(r"Apparent LVDT strain ($\mu\varepsilon$)")
    ax.set_ylabel("Stress (MPa)")
    ax.set_title("(d) Frame compliance $K_m$ sweep")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=7)
    ax.grid(True, alpha=0.25)
    ax.set_facecolor("white")

    fig.suptitle("Parametric Sweeps — Validity Envelope Evidence", fontweight="bold", y=1.01)
    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    ART.mkdir(parents=True, exist_ok=True)
    for dest in (FIG_DIR, ART, ROOT.parent / "artifacts"):
        dest.mkdir(parents=True, exist_ok=True)
        fig.savefig(dest / "fig4_parametric_sweep.png", dpi=300, bbox_inches="tight", facecolor="white")
        fig.savefig(dest / "fig4_parametric_sweep.pdf", bbox_inches="tight", facecolor="white")
    # SVG
    fig.savefig(FIG_DIR / "fig4_parametric_sweep.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote fig4_parametric_sweep")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = json.loads(WEIGHTS.read_text())
    comp_m, comp_T = load_ensemble(payload, "compression")
    tens_m, tens_T = load_ensemble(payload, "tension")

    print("sweep meso...")
    meso = sweep_meso(comp_m, comp_T)
    print("sweep friction...")
    fric = sweep_friction(comp_m, comp_T)
    print("sweep size...")
    size = sweep_size(comp_m, comp_T, tens_m, tens_T)
    print("sweep Km...")
    km = sweep_Km(comp_m, comp_T)

    report = {
        "seed": SEED,
        "meso_phi_alpha": {k: v for k, v in meso.items() if k != "rows"},
        "friction_mu": {"rows": fric["rows"], "thermo_ok_count": fric["thermo_ok_count"]},
        "size_effect": {"rows": size["rows"], "thermo_ok_count": size["thermo_ok_count"]},
        "frame_Km": {"rows": km["rows"], "thermo_ok_count": km["thermo_ok_count"]},
        "total_thermo_ok": meso["thermo_ok_count"]
        + fric["thermo_ok_count"]
        + size["thermo_ok_count"]
        + km["thermo_ok_count"],
        "total_points": meso["n_points"] + len(fric["rows"]) + len(size["rows"]) + len(km["rows"]),
    }
    REPORT_JSON.write_text(json.dumps(report, indent=2))
    (OUT_DIR / "parametric_sweep_report.json").write_text(json.dumps(report, indent=2))
    make_fig4(meso, fric, size, km)
    print(json.dumps({k: report[k] for k in ("meso_phi_alpha", "total_thermo_ok", "total_points")}, indent=2)[:2000])
    print(f"Wrote {REPORT_JSON}")


if __name__ == "__main__":
    main()
