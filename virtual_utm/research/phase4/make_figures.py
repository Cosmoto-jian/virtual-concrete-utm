#!/usr/bin/env python3
"""Publication-grade Phase 4 figures (300 DPI PNG + PDF)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "surrogate"))
sys.path.insert(0, str(ROOT / "meso_db"))
sys.path.insert(0, str(ROOT / "phase3_sim2real"))
sys.path.insert(0, str(ROOT / "phase4"))

from calibrate_sim2real import (  # noqa: E402
    apply_adapter,
    lab_to_params,
    load_ensemble,
    pinn_curve,
    split_blind,
)
from machine_coupled import (  # noqa: E402
    fit_machine_coupled,
    interpolate_on_lab_strain,
    material_then_machine,
    specimen_geometry,
)
from train_surrogate import (  # noqa: E402
    ensemble_predict,
    grid_s,
    resample_traj,
)

FIG = ROOT / "figures"
ART = Path("/opt/cursor/artifacts")
LAB = ROOT / "phase3_sim2real" / "real_lab_benchmark.json"
WEIGHTS = ROOT.parent / "src" / "sim" / "surrogateWeights.json"
META = ROOT / "surrogate" / "train_meta.json"
DATA = ROOT / "meso_db" / "dataset_v1.json"
REPORT = Path(__file__).resolve().parent / "phase4_ablation_report.json"
BENCH = ROOT / "eval" / "benchmark_report.json"

# Colorblind-safe palette (Tol)
C = {
    "gt": "#000000",
    "pinn": "#0072B2",
    "anal": "#E69F00",
    "mat": "#D55E00",
    "mach": "#009E73",
    "band": "#56B4E9",
    "zero": "#CC79A7",
}


def style():
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.labelsize": 10,
            "axes.titlesize": 11,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 300,
            "figure.dpi": 150,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def save(fig, name: str):
    FIG.mkdir(parents=True, exist_ok=True)
    ART.mkdir(parents=True, exist_ok=True)
    png = FIG / f"{name}.png"
    pdf = FIG / f"{name}.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    fig.savefig(ART / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", png, pdf)


def fig1_synthetic(comp_m, comp_T, tens_m, tens_T):
    raw = json.loads(DATA.read_text())
    meta = json.loads(META.read_text())
    by_id = {int(t["id"]): t for t in raw["trajectories"]}
    # One compression + one tension held-out sample near C40
    comp_ids = [i for i in meta["compression_test_ids"] if i in by_id]
    tens_ids = [i for i in meta["tension_test_ids"] if i in by_id]
    c_traj = min(comp_ids, key=lambda i: abs(by_id[i]["params"]["f_cu"] - 40))
    t_traj = min(tens_ids, key=lambda i: abs(by_id[i]["params"]["f_cu"] - 40))
    packs = []
    for tid, members, T, title in (
        (c_traj, comp_m, comp_T, "Compression"),
        (t_traj, tens_m, tens_T, "Tension"),
    ):
        packed = resample_traj(by_id[tid])
        pred = ensemble_predict(members, packed, temperature=T)
        packs.append((title, packed, pred, by_id[tid]))

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.8))
    panel_tags = (("(a)", "(b)"), ("(c)", "(d)"))
    for ax_row, (title, packed, pred, raw_t), tags in zip(axes, packs, panel_tags):
        s = grid_s()
        eps = packed["scales"]["eps_max"] * s * 1e6
        gt = packed["sigma"]
        ax = ax_row[0]
        ax.fill_between(eps, pred["sigma_low"], pred["sigma_high"], color=C["band"], alpha=0.35, label="95% UQ", linewidth=0)
        ax.plot(eps, gt, color=C["gt"], lw=1.8, label="Meso-GT (reduced solver)")
        ax.plot(eps, pred["sigma"], color=C["pinn"], lw=1.6, label="Constrained surrogate (5×)")
        # analytical from raw if present
        if "analytical_sigma" in raw_t:
            ea = np.asarray(raw_t["eps"], dtype=float)
            aa = np.asarray(raw_t["analytical_sigma"], dtype=float)
            ax.plot(ea * 1e6, aa, color=C["anal"], lw=1.2, ls="--", label="Analytical baseline (GB/Hordijk)")
        ax.set_xlabel("Strain (με)")
        ax.set_ylabel("Stress (MPa)")
        ax.set_title(f"{tags[0]} {title} curve")
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
        ax.legend(loc="best", frameon=False)
        ax.grid(True, alpha=0.25)

        ax2 = ax_row[1]
        ax2.scatter(gt, pred["sigma"], s=12, c=C["pinn"], alpha=0.75, edgecolors="none")
        lim = max(float(np.max(gt)), float(np.max(pred["sigma"]))) * 1.05
        ax2.plot([0, lim], [0, lim], color="0.4", lw=1.0, ls="--")
        ax2.set_xlabel("Meso-GT stress (MPa)")
        ax2.set_ylabel("PINN stress (MPa)")
        ax2.set_title(f"{tags[1]} {title} parity")
        ax2.set_xlim(0, lim)
        ax2.set_ylim(0, lim)
        ax2.set_aspect("equal", adjustable="box")
        ax2.grid(True, alpha=0.25)

    fig.suptitle(r"Constrained $H^1$ surrogate vs reduced Meso-GT (held-out trajectories)", fontweight="bold", y=1.01)
    fig.tight_layout()
    save(fig, "fig1_synthetic_benchmark")


def fig2_sim2real(comp_m, comp_T, tens_m, tens_T, lab, adapters):
    vu40 = [c for c in lab["compression"] if c["diameter_mm"] == 40]
    vu70 = [c for c in lab["compression"] if c["diameter_mm"] == 70]
    vu_large = [c for c in lab["compression"] if c["diameter_mm"] in (110, 160)]
    marcos = sorted(lab["tension_cmod_sfrc"], key=lambda c: c["id"])
    cal40, test40 = split_blind(vu40, 5, seed=16)
    ad_mat = adapters["compression_material_K5"]
    ad_mach = adapters["compression_machine_K5"]
    # pick representative blind curves
    c_in = test40[0]
    c_x = vu_large[0]
    c_t = marcos[4]

    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.2))

    def plot_comp(ax, curve, title):
        params = lab_to_params(curve, "compression")
        pred, scales = pinn_curve(comp_m, comp_T, params)
        s = grid_s()
        eps_spec = s * float(scales["eps_max"])
        eps_lab = np.asarray(curve["strain"])
        sig_lab = np.asarray(curve["stress_MPa"])
        geom = specimen_geometry(curve)
        # zero-shot
        z = np.interp(eps_lab, eps_spec, pred["sigma"], left=0, right=float(pred["sigma"][-1]))
        mat = apply_adapter(pred["sigma"], pred["damage"], s, ad_mat)
        m = np.interp(eps_lab, eps_spec, mat["sigma"], left=0, right=float(mat["sigma"][-1]))
        out = material_then_machine(pred["sigma"], pred["damage"], s, eps_spec, ad_mach, geom)
        mach = interpolate_on_lab_strain(out["eps_app"], out["sigma"], eps_lab)
        # UQ for machine
        ep = (pred["sigma_high"] - pred["sigma_low"]) / (2 * 1.96 + 1e-9)
        ep_lab = np.interp(np.linspace(0, 1, len(eps_lab)), s, ep)
        std2 = ad_mach["uq_scale"] * ep_lab + ad_mach["resid_floor"] * ad_mach["resid_std"]
        lo = np.maximum(0, mach - 1.96 * std2)
        hi = mach + 1.96 * std2
        ax.fill_between(eps_lab * 1e6, lo, hi, color=C["mach"], alpha=0.22, linewidth=0, label="Machine 95% UQ")
        ax.plot(eps_lab * 1e6, sig_lab, color=C["gt"], lw=1.8, label="Real lab curve")
        ax.plot(eps_lab * 1e6, z, color=C["zero"], lw=1.2, ls=":", label="Zero-shot")
        ax.plot(eps_lab * 1e6, m, color=C["mat"], lw=1.3, ls="--", label="Material-only")
        ax.plot(eps_lab * 1e6, mach, color=C["mach"], lw=1.6, label="Machine-coupled")
        ax.set_title(title)
        ax.set_xlabel("LVDT strain (με)")
        ax.set_ylabel("Stress (MPa)")
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
        ax.grid(True, alpha=0.25)

    plot_comp(axes[0], c_in, "(a) Vu 40×80 mm (in-size blind)")
    plot_comp(axes[1], c_x, "(b) Vu cross-size blind")

    # Marcos CMOD
    ax = axes[2]
    params = lab_to_params(c_t, "tension_cmod")
    pred, scales = pinn_curve(tens_m, tens_T, params)
    s = grid_s()
    cmod = np.asarray(c_t["cmod_mm"])
    sig_lab = np.asarray(c_t["stress_MPa"])
    # normalize map
    sg = np.linspace(0, 1, len(cmod))
    z = np.interp(sg, s, pred["sigma"])
    from calibrate_sim2real import fit_adapter

    ad_t = fit_adapter(tens_m, tens_T, marcos[:3], "tension_cmod", enable_bridge=True)
    mat = apply_adapter(pred["sigma"], pred["damage"], s, ad_t)
    m = np.interp(sg, s, mat["sigma"])
    ax.plot(cmod, sig_lab, color=C["gt"], lw=1.8, label="Real lab curve")
    ax.plot(cmod, z, color=C["zero"], lw=1.2, ls=":", label="Zero-shot")
    ax.plot(cmod, m, color=C["mat"], lw=1.5, label="Few-shot + bridge")
    ax.set_title("(c) Marcos-Meson CMOD (OOD SFRC)")
    ax.set_xlabel("CMOD (mm)")
    ax.set_ylabel("Stress (MPa)")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.25)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.08))
    fig.suptitle("Real-Data Sim-to-Real Blind Curves", fontweight="bold", y=1.16)
    fig.tight_layout()
    save(fig, "fig2_sim2real_curves")


def fig3_ablations(report):
    Csw = report["ablation_C"]
    B = report["ablation_B"]
    Ks = [0, 1, 3, 5, 10, 20]

    def series(kind, key):
        means = [Csw[kind][f"K{k}"][key]["mean"] for k in Ks]
        stds = [Csw[kind][f"K{k}"][key]["std"] for k in Ks]
        return np.array(means), np.array(stds)

    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.6))

    ax = axes[0, 0]
    for kind, color, label in (
        ("material", C["mat"], "Material-only"),
        ("machine_coupled", C["mach"], "Machine-coupled"),
    ):
        m, s = series(kind, "rmse")
        ax.errorbar(Ks, m, yerr=s, marker="o", color=color, lw=1.5, capsize=3, label=label)
    ax.set_xlabel("K calibration curves")
    ax.set_ylabel("RMSE (MPa)")
    ax.set_title("(a) Sample efficiency — RMSE")
    ax.legend(frameon=False)
    ax.grid(True, alpha=0.25)

    ax = axes[0, 1]
    for kind, color, label in (
        ("material", C["mat"], "Material-only"),
        ("machine_coupled", C["mach"], "Machine-coupled"),
    ):
        m, s = series(kind, "peak_err_pct")
        ax.errorbar(Ks, m, yerr=s, marker="s", color=color, lw=1.5, capsize=3, label=label)
    ax.set_xlabel("K calibration curves")
    ax.set_ylabel("Peak stress error (%)")
    ax.set_title("(b) Sample efficiency — peak error")
    ax.legend(frameon=False)
    ax.grid(True, alpha=0.25)

    ax = axes[1, 0]
    for kind, color, label in (
        ("material", C["mat"], "Material-only"),
        ("machine_coupled", C["mach"], "Machine-coupled"),
    ):
        m, s = series(kind, "uq_coverage_pct")
        ax.errorbar(Ks, m, yerr=s, marker="^", color=color, lw=1.5, capsize=3, label=label)
    ax.axhspan(88, 97, color="0.85", alpha=0.5, label="Target 88–97%")
    ax.set_xlabel("K calibration curves")
    ax.set_ylabel("95% UQ coverage (%)")
    ax.set_title("(c) Sample efficiency — UQ coverage")
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, fontsize=7)
    ax.grid(True, alpha=0.25)

    ax = axes[1, 1]
    labels = ["Unc. MLP\ncomp.", "PINN\ncomp.", "Unc. MLP\ntens.", "PINN\ntens."]
    thermo = [
        B["unconstrained_mlp"]["compression"]["thermo_violation_pct"],
        B["physics_constrained"]["compression"]["thermo_violation_pct"],
        B["unconstrained_mlp"]["tension"]["thermo_violation_pct"],
        B["physics_constrained"]["tension"]["thermo_violation_pct"],
    ]
    rmse = [
        B["unconstrained_mlp"]["compression"]["rmse"],
        B["physics_constrained"]["compression"]["rmse"],
        B["unconstrained_mlp"]["tension"]["rmse"],
        B["physics_constrained"]["tension"]["rmse"],
    ]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, thermo, w, color=C["zero"], label="Thermo viol. %")
    ax2 = ax.twinx()
    b2 = ax2.bar(x + w / 2, rmse, w, color=C["pinn"], label="RMSE (MPa)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Thermodynamic violation (%)")
    ax2.set_ylabel("RMSE (MPa)")
    ax.set_title("(d) Physics-constraint ablation")
    ax.set_ylim(0, 110)
    ax.legend(handles=[b1, b2], frameon=False, loc="upper right")
    ax.grid(True, axis="y", alpha=0.25)

    fig.suptitle("Ablation C — Sample Efficiency & Ablation B — Physics Guardrail ($H^1$)", fontweight="bold", y=1.02)
    fig.tight_layout()
    save(fig, "fig3_sample_efficiency_ablation")


def main():
    style()
    lab = json.loads(LAB.read_text())
    payload = json.loads(WEIGHTS.read_text())
    report = json.loads(REPORT.read_text())
    adapters = json.loads((Path(__file__).resolve().parent / "adapters_export.json").read_text())
    comp_m, comp_T = load_ensemble(payload, "compression")
    tens_m, tens_T = load_ensemble(payload, "tension")
    print("fig1...")
    fig1_synthetic(comp_m, comp_T, tens_m, tens_T)
    print("fig2...")
    fig2_sim2real(comp_m, comp_T, tens_m, tens_T, lab, adapters)
    print("fig3...")
    fig3_ablations(report)
    print("done")


if __name__ == "__main__":
    main()
