#!/usr/bin/env python3
"""Application 5.2 — Verifiable few-shot Virtual Monte Carlo augmentation for f_ck.

Fixed seed 42. Downloads / uses full Vu et al. (2020) 40×80 mm B1 batches
(mixes C/F/M, N≥40). Strict K-shot blind draws vs full-batch empirical GT.
Zero fabricated metrics — every reported number is computed here.
"""

from __future__ import annotations

import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "surrogate"))
sys.path.insert(0, str(ROOT / "phase3_sim2real"))
sys.path.insert(0, str(ROOT / "phase4"))

from calibrate_sim2real import apply_adapter, lab_to_params, load_ensemble, pinn_curve  # noqa: E402
from machine_coupled import (  # noqa: E402
    fit_machine_coupled,
    interpolate_on_lab_strain,
    material_then_machine,
    specimen_geometry,
)
from train_surrogate import N_GRID, grid_s, physics_scales  # noqa: E402

SEED = 42
N_DRAWS = 30
N_MC = 1000
K_LIST = (3, 5)
WEIGHTS = ROOT.parent / "src" / "sim" / "surrogateWeights.json"
RAW_DIR = ROOT / "phase3_sim2real" / "_raw_cache" / "vu_full_40mm"
OUT = Path(__file__).resolve().parent / "augmentation"
FIG = ROOT / "figures"
ART = Path("/opt/cursor/artifacts")
REPO_ART = ROOT.parent / "artifacts"

# EN 1990 Annex D / ISO 12491: 5% characteristic, unknown σ, 75% confidence.
KN_EN1990 = {3: 3.37, 4: 2.63, 5: 2.33, 6: 2.18, 8: 2.00, 10: 1.92, 20: 1.76, 30: 1.73}
KN_GAUSS = 1.645

# Literature-typical 3D meso-FEM wall-clock for one concrete compression analysis
# on a workstation (order-of-magnitude; cited as estimate in Table E4/E5).
ABAQUS_HOURS_PER_RUN = 3.0


def parse_vu_txt(text: str) -> tuple[np.ndarray, np.ndarray]:
    eps, sig = [], []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.lower().startswith("strain"):
            continue
        parts = re.split(r"[\s,;]+", line)
        if len(parts) < 2:
            continue
        try:
            e, s = float(parts[0]), float(parts[1])
        except ValueError:
            continue
        if e < 0:
            continue
        eps.append(e)
        sig.append(max(0.0, s))
    return np.asarray(eps, dtype=float), np.asarray(sig, dtype=float)


def load_batch(mix: str) -> list[dict]:
    """Load one Vu 40×80 mm B1 batch (mix ∈ {C,F,M})."""
    curves = []
    for p in sorted(RAW_DIR.glob(f"{mix}4-B1-*.txt")):
        eps, sig = parse_vu_txt(p.read_text(errors="ignore"))
        if len(sig) < 8 or float(np.max(sig)) < 5.0:
            continue
        peak = float(np.max(sig))
        peak_i = int(np.argmax(sig))
        m = re.match(rf"^{mix}4-B1-(\d+)\.txt$", p.name)
        curves.append(
            {
                "id": p.stem,
                "source": "vu_2020",
                "doi": "10.17632/vy8prn3dfg.1",
                "paper_doi": "10.1016/j.dib.2020.106477",
                "license": "CC BY 4.0",
                "mode": "compression",
                "mix": mix,
                "mix_note": f"mix {mix} (Vu 2020 normal-weight)",
                "diameter_mm": 40.0,
                "height_mm": 80.0,
                "batch": 1,
                "replicate": int(m.group(1)) if m else -1,
                "f_peak_MPa": peak,
                "eps_peak": float(eps[peak_i]),
                "n_points": int(len(eps)),
                "has_full_softening": bool(sig[-1] < 0.25 * peak),
                "strain": eps.tolist(),
                "stress_MPa": sig.tolist(),
            }
        )
    return curves


def empirical_fck(peaks: np.ndarray) -> dict:
    peaks = np.asarray(peaks, dtype=float)
    n = len(peaks)
    # Empirical 5th percentile (Eurocode/GB-style characteristic from full population).
    fck_emp = float(np.percentile(peaks, 5.0, method="linear"))
    mu = float(np.mean(peaks))
    sd = float(np.std(peaks, ddof=1)) if n > 1 else 0.0
    fck_gauss = float(mu - KN_GAUSS * sd)
    return {
        "n": n,
        "mean_MPa": mu,
        "std_MPa": sd,
        "fck_empirical_5pct_MPa": fck_emp,
        "fck_gaussian_mean_minus_1p645s_MPa": fck_gauss,
        "min_MPa": float(np.min(peaks)),
        "max_MPa": float(np.max(peaks)),
    }


def common_strain_grid(curves: list[dict], n: int = 128) -> np.ndarray:
    """Physical strain grid covering 0 … 95th percentile of each curve's max strain."""
    maxima = [float(np.max(c["strain"])) for c in curves]
    emax = float(np.percentile(maxima, 75.0))
    emax = max(emax, 1e-4)
    return np.linspace(0.0, emax, n)


def resample_curve(curve: dict, eps_grid: np.ndarray) -> np.ndarray:
    eps = np.asarray(curve["strain"], dtype=float)
    sig = np.asarray(curve["stress_MPa"], dtype=float)
    # Make strain non-decreasing for interp.
    order = np.argsort(eps)
    eps = eps[order]
    sig = sig[order]
    eps = np.maximum.accumulate(eps)
    out = np.interp(eps_grid, eps, sig, left=0.0, right=float(sig[-1]))
    out[0] = 0.0
    return out


def empirical_envelope(curves: list[dict], eps_grid: np.ndarray) -> dict:
    mat = np.stack([resample_curve(c, eps_grid) for c in curves], axis=0)
    return {
        "eps": eps_grid.tolist(),
        "q05": np.percentile(mat, 5.0, axis=0).tolist(),
        "q50": np.percentile(mat, 50.0, axis=0).tolist(),
        "q95": np.percentile(mat, 95.0, axis=0).tolist(),
        "mean": np.mean(mat, axis=0).tolist(),
    }


def trad_fck(peaks_k: np.ndarray, kn: float) -> float:
    peaks_k = np.asarray(peaks_k, dtype=float)
    mu = float(np.mean(peaks_k))
    if len(peaks_k) < 2:
        return mu
    s = float(np.std(peaks_k, ddof=1))
    return float(mu - kn * s)


def thermo_ok(sigma: np.ndarray, damage: np.ndarray) -> bool:
    if abs(float(sigma[0])) > 1e-6:
        return False
    dD = np.diff(damage, prepend=0.0)
    return bool(np.all(dD >= -1e-9))


def virtual_population(
    members,
    T: float,
    cal_curves: list[dict],
    adapter: dict,
    rng: np.random.Generator,
    n_mc: int = N_MC,
) -> dict:
    """1,000 Virtual UTM trajectories from machine-coupled H¹ Meso-PINN + meso noise."""
    peaks_cal = np.asarray([c["f_peak_MPa"] for c in cal_curves], dtype=float)
    f_peak_mean = float(np.mean(peaks_cal))
    f_peak_std = float(np.std(peaks_cal, ddof=1)) if len(peaks_cal) > 1 else 0.05 * f_peak_mean
    # Map cylinder peak → cube-grade context used by the surrogate.
    f_cu_mean = float(np.clip(f_peak_mean / 0.82, 20.0, 80.0))
    f_cu_std = float(np.clip(f_peak_std / 0.82, 0.5, 12.0))

    geom0 = specimen_geometry(cal_curves[0])
    L_mm, area = geom0
    s = grid_s()
    # Common specimen-strain axis from a reference PINN scale.
    params0 = lab_to_params(cal_curves[0], "compression")
    params0["f_cu"] = f_cu_mean
    scales0 = physics_scales(params0)
    eps_spec0 = s * float(scales0["eps_max"])

    # Lab-aligned strain grid for envelope (use median lab max among cal).
    eps_lab_max = float(np.median([float(np.max(c["strain"])) for c in cal_curves]))
    eps_grid = np.linspace(0.0, max(eps_lab_max, 1e-4), 128)

    peaks = np.zeros(n_mc)
    curves = np.zeros((n_mc, len(eps_grid)))
    viol = 0
    t0 = time.perf_counter()
    for i in range(n_mc):
        f_cu = float(np.clip(rng.normal(f_cu_mean, f_cu_std), 18.0, 85.0))
        phi = float(np.clip(rng.normal(0.36, 0.035), 0.25, 0.50))
        alpha = float(np.clip(rng.normal(0.65, 0.06), 0.45, 0.85))
        mu = float(np.clip(rng.normal(0.12, 0.03), 0.02, 0.40))
        params = {
            "mode": "compression",
            "f_cu": f_cu,
            "L_mm": 100.0,  # nearest surrogate size for 80 mm gauge
            "mu_platen": mu,
            "phi_agg": phi,
            "alpha_ITZ": alpha,
            "K_m": float(adapter.get("K_m", 600.0)),
        }
        pred, scales = pinn_curve(members, T, params)
        eps_spec = s * float(scales["eps_max"])
        out = material_then_machine(pred["sigma"], pred["damage"], s, eps_spec, adapter, (L_mm, area))
        # Additive residual aleatoric noise (calibrated resid_std), keeping σ≥0 and σ(0)=0.
        noise_amp = float(adapter.get("resid_std", 0.5)) * float(adapter.get("resid_floor", 0.4))
        noise = rng.normal(0.0, max(noise_amp, 1e-6), size=out["sigma"].shape)
        # Fade noise at origin; keep thermo.
        noise = noise * np.clip(s * 3.0, 0.0, 1.0)
        sigma = np.maximum(0.0, out["sigma"] + noise)
        sigma[0] = 0.0
        damage = out["damage"]
        if not thermo_ok(sigma, damage):
            viol += 1
            # Hard repair: enforce constraints (should be rare).
            damage = np.maximum.accumulate(np.clip(damage, 0.0, 0.999))
            damage[0] = 0.0
            sigma[0] = 0.0
        # Map to apparent LVDT strain axis then onto common lab grid.
        sig_lab = interpolate_on_lab_strain(out["eps_app"], sigma, eps_grid)
        sig_lab[0] = 0.0
        peaks[i] = float(np.max(sig_lab))
        curves[i] = sig_lab
    dt = time.perf_counter() - t0

    fck_virt = float(np.percentile(peaks, 5.0, method="linear"))
    return {
        "n_mc": n_mc,
        "wall_clock_s": float(dt),
        "thermo_violation_count": int(viol),
        "thermo_violation_pct": float(100.0 * viol / max(n_mc, 1)),
        "peaks_MPa": peaks,
        "eps_grid": eps_grid,
        "curves": curves,
        "fck_virt_5pct_MPa": fck_virt,
        "peak_mean_MPa": float(np.mean(peaks)),
        "peak_std_MPa": float(np.std(peaks, ddof=1)),
        "q05": np.percentile(curves, 5.0, axis=0),
        "q50": np.percentile(curves, 50.0, axis=0),
        "q95": np.percentile(curves, 95.0, axis=0),
        "f_cu_mean": f_cu_mean,
        "adapter_Km": float(adapter.get("K_m", np.nan)),
        "adapter_eps_bedding": float(adapter.get("eps_bedding", np.nan)),
    }


def pinball_loss(y: np.ndarray, yhat: np.ndarray, q: float) -> float:
    e = y - yhat
    return float(np.mean(np.where(e >= 0.0, q * e, (q - 1.0) * e)))


def curve_fidelity(heldout: list[dict], virt: dict) -> dict:
    eps = virt["eps_grid"]
    mat = np.stack([resample_curve(c, eps) for c in heldout], axis=0)
    q05, q50, q95 = virt["q05"], virt["q50"], virt["q95"]
    # Pointwise coverage of held-out curves inside virtual 5–95% band.
    inside = (mat >= q05 - 1e-9) & (mat <= q95 + 1e-9)
    # Empirical held-out quantiles for pinball / Q-RMSE vs virtual.
    h05 = np.percentile(mat, 5.0, axis=0)
    h50 = np.percentile(mat, 50.0, axis=0)
    h95 = np.percentile(mat, 95.0, axis=0)

    def qrmse(a, b):
        return float(np.sqrt(np.mean((a - b) ** 2)))

    return {
        "heldout_n": len(heldout),
        "band_coverage_pointwise": float(np.mean(inside)),
        "band_coverage_curve_mean": float(np.mean(np.mean(inside, axis=1))),
        "pinball_q05": pinball_loss(h05, q05, 0.05),
        "pinball_q50": pinball_loss(h50, q50, 0.50),
        "pinball_q95": pinball_loss(h95, q95, 0.95),
        "qrmse_q05_MPa": qrmse(h05, q05),
        "qrmse_q50_MPa": qrmse(h50, q50),
        "qrmse_q95_MPa": qrmse(h95, q95),
    }


def run_batch(mix: str, curves: list[dict], members, T: float, rng: np.random.Generator) -> dict:
    peaks_all = np.asarray([c["f_peak_MPa"] for c in curves], dtype=float)
    gt = empirical_fck(peaks_all)
    fck_true = gt["fck_empirical_5pct_MPa"]
    eps_grid = common_strain_grid(curves)
    env_true = empirical_envelope(curves, eps_grid)

    results_by_k = {}
    fig_payload = None  # store one representative K=5 draw for Fig. 6

    for K in K_LIST:
        kn = KN_EN1990[K]
        rows = []
        for draw in range(N_DRAWS):
            idx = rng.choice(len(curves), size=K, replace=False)
            cal = [curves[int(i)] for i in idx]
            held_idx = [i for i in range(len(curves)) if i not in set(int(x) for x in idx)]
            held = [curves[i] for i in held_idx]
            peaks_k = np.asarray([c["f_peak_MPa"] for c in cal], dtype=float)

            fck_gauss = trad_fck(peaks_k, KN_GAUSS)
            fck_en = trad_fck(peaks_k, kn)

            t_fit0 = time.perf_counter()
            adapter = fit_machine_coupled(members, T, cal, "compression")
            t_fit = time.perf_counter() - t_fit0

            # Independent RNG stream per draw for MC reproducibility.
            rng_mc = np.random.default_rng(SEED * 100000 + ord(mix) * 1000 + K * 100 + draw)
            virt = virtual_population(members, T, cal, adapter, rng_mc, n_mc=N_MC)
            fid = curve_fidelity(held, virt)

            # Conservative coverage: does predicted lower bound sit ≤ fck_true?
            # For traditional: the fck estimator itself is the conservative bound.
            # For virtual: fck_virt (5% of MC) + optional UQ (mean - 1.645 s_MC).
            cover_gauss = float(fck_gauss <= fck_true + 1e-9)
            cover_en = float(fck_en <= fck_true + 1e-9)
            cover_virt = float(virt["fck_virt_5pct_MPa"] <= fck_true + 1e-9)

            row = {
                "mix": mix,
                "K": K,
                "draw": draw,
                "cal_ids": [c["id"] for c in cal],
                "fck_true_MPa": fck_true,
                "fck_trad_gauss_MPa": fck_gauss,
                "fck_trad_en1990_MPa": fck_en,
                "fck_virt_MPa": virt["fck_virt_5pct_MPa"],
                "err_trad_gauss_MPa": float(fck_gauss - fck_true),
                "err_trad_en1990_MPa": float(fck_en - fck_true),
                "err_virt_MPa": float(virt["fck_virt_5pct_MPa"] - fck_true),
                "cover_trad_gauss": cover_gauss,
                "cover_trad_en1990": cover_en,
                "cover_virt": cover_virt,
                "kn_en1990": kn,
                "kn_gauss": KN_GAUSS,
                "fit_wall_clock_s": float(t_fit),
                "mc_wall_clock_s": virt["wall_clock_s"],
                "mc_thermo_violation_pct": virt["thermo_violation_pct"],
                "adapter_Km": virt["adapter_Km"],
                "adapter_eps_bedding": virt["adapter_eps_bedding"],
                **{f"fid_{k}": v for k, v in fid.items()},
            }
            rows.append(row)

            if K == 5 and draw == 0:
                fig_payload = {
                    "mix": mix,
                    "K": K,
                    "draw": draw,
                    "cal": cal,
                    "held": held,
                    "virt": {
                        "eps_grid": virt["eps_grid"].tolist(),
                        "q05": virt["q05"].tolist(),
                        "q50": virt["q50"].tolist(),
                        "q95": virt["q95"].tolist(),
                        "peaks": virt["peaks_MPa"].tolist(),
                        "fck_virt": virt["fck_virt_5pct_MPa"],
                    },
                    "peaks_all": peaks_all.tolist(),
                    "fck_true": fck_true,
                    "fck_trad_en": fck_en,
                    "fck_trad_gauss": fck_gauss,
                }
            print(
                f"  [{mix} K={K} draw={draw:02d}] "
                f"trad_en={fck_en:.2f} virt={virt['fck_virt_5pct_MPa']:.2f} "
                f"true={fck_true:.2f} thermo={virt['thermo_violation_pct']:.2f}% "
                f"mc={virt['wall_clock_s']:.2f}s"
            )

        def summarize(key_err: str, key_est: str, key_cover: str) -> dict:
            errs = np.asarray([r[key_err] for r in rows], dtype=float)
            ests = np.asarray([r[key_est] for r in rows], dtype=float)
            covers = np.asarray([r[key_cover] for r in rows], dtype=float)
            return {
                "MAE_MPa": float(np.mean(np.abs(errs))),
                "RMSE_MPa": float(np.sqrt(np.mean(errs**2))),
                "Bias_MPa": float(np.mean(errs)),
                "Std_estimator_MPa": float(np.std(ests, ddof=1)),
                "coverage_fraction": float(np.mean(covers)),
                "mean_estimate_MPa": float(np.mean(ests)),
                "std_err_MPa": float(np.std(errs, ddof=1)),
            }

        sum_gauss = summarize("err_trad_gauss_MPa", "fck_trad_gauss_MPa", "cover_trad_gauss")
        sum_en = summarize("err_trad_en1990_MPa", "fck_trad_en1990_MPa", "cover_trad_en1990")
        sum_virt = summarize("err_virt_MPa", "fck_virt_MPa", "cover_virt")
        # Variance reduction of virtual vs EN1990 traditional estimator.
        var_trad = sum_en["Std_estimator_MPa"] ** 2
        var_virt = sum_virt["Std_estimator_MPa"] ** 2
        var_red = float(100.0 * (1.0 - var_virt / max(var_trad, 1e-12)))

        fid_keys = [
            "fid_band_coverage_pointwise",
            "fid_band_coverage_curve_mean",
            "fid_pinball_q05",
            "fid_pinball_q50",
            "fid_pinball_q95",
            "fid_qrmse_q05_MPa",
            "fid_qrmse_q50_MPa",
            "fid_qrmse_q95_MPa",
        ]
        fid_sum = {
            k.replace("fid_", ""): {
                "mean": float(np.mean([r[k] for r in rows])),
                "std": float(np.std([r[k] for r in rows], ddof=1)),
            }
            for k in fid_keys
        }

        mc_times = np.asarray([r["mc_wall_clock_s"] for r in rows], dtype=float)
        thermo = np.asarray([r["mc_thermo_violation_pct"] for r in rows], dtype=float)

        results_by_k[f"K{K}"] = {
            "K": K,
            "kn_en1990": kn,
            "n_draws": N_DRAWS,
            "traditional_gauss": sum_gauss,
            "traditional_en1990": sum_en,
            "virtual_utm": sum_virt,
            "variance_reduction_pct_vs_en1990": var_red,
            "full_curve_fidelity": fid_sum,
            "mc_wall_clock_s_mean": float(np.mean(mc_times)),
            "mc_wall_clock_s_std": float(np.std(mc_times, ddof=1)),
            "mc_thermo_violation_pct_mean": float(np.mean(thermo)),
            "abaqus_1000_runs_estimated_hours": float(N_MC * ABAQUS_HOURS_PER_RUN),
            "rows": rows,
        }

    return {
        "mix": mix,
        "geometry": "40x80 mm cylinder",
        "batch": 1,
        "N": len(curves),
        "ground_truth": gt,
        "empirical_envelope": env_true,
        "by_K": results_by_k,
        "fig_payload": fig_payload,
    }


def write_csv_rows(path: Path, rows: list[dict]):
    if not rows:
        return
    keys = list(rows[0].keys())
    # Flatten list fields.
    lines = [",".join(keys)]
    for r in rows:
        vals = []
        for k in keys:
            v = r[k]
            if isinstance(v, list):
                vals.append('"' + ";".join(map(str, v)) + '"')
            else:
                vals.append(str(v))
        lines.append(",".join(vals))
    path.write_text("\n".join(lines) + "\n")


def clean_lab_curve(eps, sig) -> tuple[np.ndarray, np.ndarray]:
    """Plot-ready lab curve: no stray return-to-origin / y≈0 walk-back.

    After the peak, once stress has softened near zero and strain begins to
    reverse (unload / snap-back along the axis), truncate — that is what drew
    the horizontal orange line along y≈0 back to the origin on Vu F4-B1-12.
    Mild geometric snap-back at still-elevated stress is retained.
    """
    e = np.asarray(eps, dtype=float)
    s = np.asarray(sig, dtype=float)
    m = np.isfinite(e) & np.isfinite(s)
    e, s = e[m], s[m]
    if e.size < 2:
        return e, s
    i_peak = int(np.argmax(s))
    peak = float(s[i_peak])
    soft_floor = max(0.5, 0.02 * peak)
    cut = e.size
    for i in range(i_peak + 1, e.size):
        # Near-zero residual + strain reversal → axis walk-back artifact.
        if float(s[i]) <= soft_floor and float(e[i]) < float(e[i - 1]) - 1e-9:
            cut = i
            break
        # Absolute collapse to the origin after loading has progressed.
        max_e = float(np.max(e[: i + 1]))
        if max_e > 5e-4 and float(e[i]) <= max(1e-6, 0.02 * max_e) and float(s[i]) <= 1.0:
            cut = i
            break
    e, s = e[:cut], s[:cut]
    while e.size > 2 and float(e[-1]) <= 1e-6 and float(s[-1]) <= 1e-3:
        e, s = e[:-1], s[:-1]
    return e, s


def make_fig6(batch_results: list[dict], path_stem: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    # Prefer mix F (largest N) with a valid fig payload.
    payload = None
    for br in batch_results:
        if br.get("fig_payload") is not None:
            payload = br["fig_payload"]
            if br["mix"] == "F":
                break
    if payload is None:
        raise RuntimeError("No fig_payload available for Fig. 6")

    # Aggregate fck estimates across all mixes for panel (b) — all 3 estimators × K.
    gauss3, en3, virt3, gauss5, en5, virt5 = [], [], [], [], [], []
    fck_trues = []
    for br in batch_results:
        fck_trues.append(br["ground_truth"]["fck_empirical_5pct_MPa"])
        for r in br["by_K"]["K3"]["rows"]:
            gauss3.append(r["fck_trad_gauss_MPa"])
            en3.append(r["fck_trad_en1990_MPa"])
            virt3.append(r["fck_virt_MPa"])
        for r in br["by_K"]["K5"]["rows"]:
            gauss5.append(r["fck_trad_gauss_MPa"])
            en5.append(r["fck_trad_en1990_MPa"])
            virt5.append(r["fck_virt_MPa"])

    fig = plt.figure(figsize=(12.8, 4.3), facecolor="#FFFFFF")
    gs = GridSpec(1, 3, figure=fig, wspace=0.34)

    # ---- (a) full-curve envelope ----
    ax = fig.add_subplot(gs[0, 0])
    ax.set_facecolor("#FFFFFF")
    eps = np.asarray(payload["virt"]["eps_grid"]) * 1e6
    q05 = np.asarray(payload["virt"]["q05"])
    q95 = np.asarray(payload["virt"]["q95"])
    q50 = np.asarray(payload["virt"]["q50"])
    # Domain = virtual strain grid exactly (band fills axis edge-to-edge; no floating cutoff).
    xmax = float(np.nanmax(eps))
    # Soften the terminal vertical edge of the quantile band (linear taper → median).
    q05_plot = q05.copy()
    q95_plot = q95.copy()
    n_taper = min(8, max(2, len(eps) // 10))
    for k in range(n_taper):
        w = (k + 1) / n_taper  # 0→1 toward the end
        i = len(eps) - n_taper + k
        q05_plot[i] = (1.0 - w) * q05[i] + w * q50[i]
        q95_plot[i] = (1.0 - w) * q95[i] + w * q50[i]
    ax.fill_between(eps, q05_plot, q95_plot, color="#9ecae1", alpha=0.55, label="Virtual 5–95% (N=1000)", linewidth=0)
    ax.plot(eps, q50, color="#2171b5", lw=1.8, label="Virtual median")
    for c in payload["held"][:12]:
        ee, ss = clean_lab_curve(c["strain"], c["stress_MPa"])
        ee = ee * 1e6
        msk = ee <= xmax * 1.001
        ax.plot(ee[msk], ss[msk], color="#636363", lw=0.7, alpha=0.45)
    ax.plot([], [], color="#636363", lw=1.0, alpha=0.7, label=f"Held-out real (n={len(payload['held'])})")
    for c in payload["cal"]:
        ee, ss = clean_lab_curve(c["strain"], c["stress_MPa"])
        ee = ee * 1e6
        msk = ee <= xmax * 1.001
        ax.plot(ee[msk], ss[msk], color="#e6550d", lw=1.6, alpha=0.95)
    ax.plot([], [], color="#e6550d", lw=1.8, label=f"K={payload['K']} calibration")
    ax.set_xlabel(r"Strain ($\mu\varepsilon$)")
    ax.set_ylabel("Stress (MPa)")
    ax.set_title(f"(a) Mix {payload['mix']} 40×80 — full-curve envelope", loc="left", fontsize=10)
    # Upper-right is empty white space above the residual plateau (15k–30k με, 50–70 MPa).
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    ax.set_xlim(0.0, xmax)
    ax.set_ylim(bottom=0)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    # ---- (b) fck stability — all 3 methods × K=3,5 (matches Table E4) ----
    ax = fig.add_subplot(gs[0, 1])
    ax.set_facecolor("#FFFFFF")
    data = [gauss3, en3, virt3, gauss5, en5, virt5]
    positions = [1, 2, 3, 4.6, 5.6, 6.6]
    bp = ax.boxplot(
        data,
        positions=positions,
        widths=0.55,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="#000000", lw=1.4),
    )
    colors = ["#fdae6b", "#fdd0a2", "#9ecae1", "#fdae6b", "#fdd0a2", "#9ecae1"]
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.92)
    gt_mean = float(np.mean(fck_trues))
    ax.axhline(gt_mean, color="#31a354", ls="--", lw=1.5, label=fr"mean $f_{{ck,\mathrm{{true}}}}$={gt_mean:.1f} MPa")
    for y in fck_trues:
        ax.axhline(y, color="#31a354", ls=":", lw=0.8, alpha=0.5)
    ax.set_xticks(positions)
    ax.set_xticklabels(
        ["Gauss\n1.645s\nK=3", "EN 1990\nK=3", "Virtual\nUTM\nK=3", "Gauss\n1.645s\nK=5", "EN 1990\nK=5", "Virtual\nUTM\nK=5"],
        fontsize=6.5,
    )
    ax.set_ylabel(r"$\hat{f}_{ck}$ (MPa)")
    ax.set_title("(b) 30 blind draws × 3 mixes (Table E4)", loc="left", fontsize=10)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    # ---- (c) peak histogram ----
    ax = fig.add_subplot(gs[0, 2])
    ax.set_facecolor("#FFFFFF")
    peaks_real = np.asarray(payload["peaks_all"], dtype=float)
    peaks_virt = np.asarray(payload["virt"]["peaks"], dtype=float)
    bins = np.linspace(
        min(peaks_real.min(), peaks_virt.min()) - 1,
        max(peaks_real.max(), peaks_virt.max()) + 1,
        28,
    )
    ax.hist(peaks_virt, bins=bins, density=True, color="#9ecae1", alpha=0.75, label="Virtual UTM (1000)")
    ax.hist(peaks_real, bins=bins, density=True, color="#636363", alpha=0.45, label=f"Real Vu batch (N={len(peaks_real)})")
    ax.axvline(payload["fck_true"], color="#31a354", ls="--", lw=1.6, label=fr"$f_{{ck,\mathrm{{true}}}}$={payload['fck_true']:.2f}")
    ax.axvline(payload["virt"]["fck_virt"], color="#2171b5", ls="-.", lw=1.6, label=fr"$\hat f_{{ck,\mathrm{{virt}}}}$={payload['virt']['fck_virt']:.2f}")
    ax.set_xlabel("Peak strength (MPa)")
    ax.set_ylabel("Density")
    ax.set_title(f"(c) Mix {payload['mix']} peak distribution", loc="left", fontsize=10)
    ax.set_ylim(0.0, 0.125)
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    fig.suptitle(
        "Fig. 6  Virtual Monte Carlo augmentation for characteristic strength (Vu 2020)",
        fontsize=11,
        y=1.02,
    )
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(
            Path(str(path_stem) + f".{ext}"),
            dpi=300 if ext == "png" else None,
            bbox_inches="tight",
            facecolor="#FFFFFF",
            edgecolor="none",
        )
    plt.close(fig)
    print("wrote", path_stem)


def aggregate_table_e4(batch_results: list[dict]) -> dict:
    """Pool metrics across mixes for LaTeX Table E4."""
    table = {}
    for K in K_LIST:
        # Pool all draw-level rows across mixes.
        rows = []
        for br in batch_results:
            rows.extend(br["by_K"][f"K{K}"]["rows"])
        errs_g = np.asarray([r["err_trad_gauss_MPa"] for r in rows])
        errs_e = np.asarray([r["err_trad_en1990_MPa"] for r in rows])
        errs_v = np.asarray([r["err_virt_MPa"] for r in rows])
        est_e = np.asarray([r["fck_trad_en1990_MPa"] for r in rows])
        est_v = np.asarray([r["fck_virt_MPa"] for r in rows])
        var_red = float(100.0 * (1.0 - np.var(est_v, ddof=1) / max(np.var(est_e, ddof=1), 1e-12)))
        table[f"K{K}"] = {
            "n_rows": len(rows),
            "trad_gauss": {
                "MAE": float(np.mean(np.abs(errs_g))),
                "RMSE": float(np.sqrt(np.mean(errs_g**2))),
                "Bias": float(np.mean(errs_g)),
                "Std": float(np.std(np.asarray([r["fck_trad_gauss_MPa"] for r in rows]), ddof=1)),
                "coverage": float(np.mean([r["cover_trad_gauss"] for r in rows])),
            },
            "trad_en1990": {
                "MAE": float(np.mean(np.abs(errs_e))),
                "RMSE": float(np.sqrt(np.mean(errs_e**2))),
                "Bias": float(np.mean(errs_e)),
                "Std": float(np.std(est_e, ddof=1)),
                "coverage": float(np.mean([r["cover_trad_en1990"] for r in rows])),
            },
            "virtual": {
                "MAE": float(np.mean(np.abs(errs_v))),
                "RMSE": float(np.sqrt(np.mean(errs_v**2))),
                "Bias": float(np.mean(errs_v)),
                "Std": float(np.std(est_v, ddof=1)),
                "coverage": float(np.mean([r["cover_virt"] for r in rows])),
            },
            "variance_reduction_pct_vs_en1990": var_red,
            "band_coverage_pointwise_mean": float(np.mean([r["fid_band_coverage_pointwise"] for r in rows])),
            "band_coverage_pointwise_std": float(np.std([r["fid_band_coverage_pointwise"] for r in rows], ddof=1)),
            "pinball_q05_mean": float(np.mean([r["fid_pinball_q05"] for r in rows])),
            "pinball_q50_mean": float(np.mean([r["fid_pinball_q50"] for r in rows])),
            "pinball_q95_mean": float(np.mean([r["fid_pinball_q95"] for r in rows])),
            "qrmse_q50_mean": float(np.mean([r["fid_qrmse_q50_MPa"] for r in rows])),
            "mc_wall_clock_s_mean": float(np.mean([r["mc_wall_clock_s"] for r in rows])),
            "mc_thermo_violation_pct_mean": float(np.mean([r["mc_thermo_violation_pct"] for r in rows])),
            "abaqus_1000_estimated_hours": float(N_MC * ABAQUS_HOURS_PER_RUN),
        }
    return table


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    ART.mkdir(parents=True, exist_ok=True)
    REPO_ART.mkdir(parents=True, exist_ok=True)

    assert RAW_DIR.exists(), f"Missing Vu full-batch cache at {RAW_DIR}"
    payload = json.loads(WEIGHTS.read_text())
    members, T = load_ensemble(payload, "compression")
    print(f"Loaded H¹ Meso-PINN ensemble (T={T:.3f}, version={payload.get('version')})")

    batches = {}
    for mix in ("C", "F", "M"):
        curves = load_batch(mix)
        assert len(curves) >= 20, f"Mix {mix} has N={len(curves)} < 20"
        batches[mix] = curves
        peaks = [c["f_peak_MPa"] for c in curves]
        print(f"Batch mix={mix} 40×80 B1: N={len(curves)} "
              f"mean={np.mean(peaks):.2f} fck_emp={np.percentile(peaks,5):.2f}")

    rng = np.random.default_rng(SEED)
    batch_results = []
    all_rows = []
    t_all0 = time.perf_counter()
    for mix, curves in batches.items():
        print(f"\n=== Mix {mix} (N={len(curves)}) ===")
        # Independent sub-stream per mix for draw indices.
        rng_mix = np.random.default_rng(SEED + 17 * ord(mix))
        br = run_batch(mix, curves, members, T, rng_mix)
        batch_results.append(br)
        for K in K_LIST:
            all_rows.extend(br["by_K"][f"K{K}"]["rows"])
        # Persist per-mix JSON (drop bulky fig peaks duplication later).
        slim = dict(br)
        # Keep fig_payload for fig6 but strip huge arrays from the main report copy.
        by_k_slim = {}
        for k, blk in br["by_K"].items():
            by_k_slim[k] = {kk: vv for kk, vv in blk.items() if kk != "rows"}
            by_k_slim[k]["n_rows"] = len(blk["rows"])
        (OUT / f"batch_{mix}_40x80_B1.json").write_text(
            json.dumps(
                {
                    "mix": br["mix"],
                    "N": br["N"],
                    "ground_truth": br["ground_truth"],
                    "by_K": by_k_slim,
                },
                indent=2,
            )
        )

    write_csv_rows(OUT / "fck_blind_draws.csv", all_rows)
    e4 = aggregate_table_e4(batch_results)
    report = {
        "seed": SEED,
        "n_draws": N_DRAWS,
        "n_mc": N_MC,
        "K_list": list(K_LIST),
        "kn_en1990": KN_EN1990,
        "kn_gauss": KN_GAUSS,
        "abaqus_hours_per_run_estimate": ABAQUS_HOURS_PER_RUN,
        "batches": [
            {
                "mix": br["mix"],
                "N": br["N"],
                "ground_truth": br["ground_truth"],
                "K3": {k: v for k, v in br["by_K"]["K3"].items() if k != "rows"},
                "K5": {k: v for k, v in br["by_K"]["K5"].items() if k != "rows"},
            }
            for br in batch_results
        ],
        "table_E4_pooled": e4,
        "wall_clock_total_s": float(time.perf_counter() - t_all0),
        "notes": {
            "fck_true": "Empirical 5th percentile of ALL N real peak stresses in the batch.",
            "traditional_gauss": "mean_K - 1.645 * s_K (large-sample Gaussian).",
            "traditional_en1990": "mean_K - k_n(K) * s_K with EN 1990 Annex D k_n (unknown σ, 5% fractile, 75% conf).",
            "virtual": "5th percentile of 1000 Virtual UTM peaks after machine-coupled few-shot calibration on K curves only.",
            "abaqus_runtime": "Estimated from typical workstation 3D meso-FEM cost (~3 h/run); not measured in this study.",
        },
    }
    (OUT / "augmentation_report.json").write_text(json.dumps(report, indent=2))
    print("\nWrote", OUT / "augmentation_report.json")
    print("Table E4 pooled:")
    print(json.dumps(e4, indent=2))

    stem = FIG / "fig6_virtual_augmentation_fck"
    make_fig6(batch_results, stem)
    import shutil

    shutil.copy2(str(stem) + ".png", ART / "fig6_virtual_augmentation_fck.png")
    shutil.copy2(str(stem) + ".png", REPO_ART / "fig6_virtual_augmentation_fck.png")
    print("copied Fig.6 →", ART / "fig6_virtual_augmentation_fck.png")


if __name__ == "__main__":
    main()
