#!/usr/bin/env python3
"""Physics-normalized mode-specific Meso-PINN deep ensembles (NumPy Adam).

Two dedicated 5-member ensembles (compression / tension). Each member maps
static meso-macro parameters to a full damage-rate curve on a fixed grid
s ∈ [0, 1]. Stress is reconstructed by the thermodynamically consistent law

    D(s) = 1 - exp(-∫_0^s softplus(r) dτ)
    σ(s) = (1 - D(s)) E_eff ε(s) + bounded residual,  σ(0) = 0

so D(0)=0, 0≤D<1, dD/ds≥0 hold by construction and are invariant to the
browser simulation timestep.

H¹ Sobolev upgrade (v3): C⁰ stress MSE is augmented with an explicit first-
derivative loss matching dσ/dε of the Meso-GT trajectory (plus mild H²
curvature matching and damage-rate TV). Activations remain smooth tanh
(exported TS twin uses the same). Thermodynamic constraints stay hard /
architectural (L_thermo ≡ hard σ(0)=0 + monotone D).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "meso_db" / "dataset_v1.json"
OUT_WEIGHTS = ROOT.parent / "src" / "sim" / "surrogateWeights.json"
OUT_META = Path(__file__).resolve().parent / "train_meta.json"
PARITY_OUT = ROOT / "eval" / "parity_fixtures.json"

ENSEMBLE = 5
HIDDEN = 96
IN_DIM = 6
N_GRID = 64
# rates[N] + residual[N] + E_scale + log_aleatoric
OUT_DIM = N_GRID * 2 + 2
SEED = 11
RATE_SCALE = 6.0
# Sobolev weights for C⁰→H¹ fine-tune. Tension freezes at C⁰ (Experiment 2 is
# compression snap-back). Compression: moderate H¹/KS + strong post-peak
# Laplacian smoothness + C⁰ stress-curve anchor (preserves R² while killing sawteeth).
# Mild distributed H¹ + strong KS/LAP/anchor: nudge steepest slope without leaving C⁰ basin.
LAMBDA_H1_COMP = 0.8
LAMBDA_H1_TENS = 0.0
LAMBDA_H2_COMP = 0.25
LAMBDA_H2_TENS = 0.0
LAMBDA_RATE_TV_COMP = 0.25
LAMBDA_RATE_TV_TENS = 0.0
LAMBDA_KS_COMP = 14.0  # primary C¹ objective (max post-peak |dσ/dε|)
LAMBDA_KS_TENS = 0.0
LAMBDA_LAP_COMP = 6.0
LAMBDA_LAP_TENS = 0.0
LAMBDA_C0_ANCHOR = 280.0  # keep Comp R² ≥ 0.985 near C⁰ baseline
FINETUNE_LAST_LAYER_ONLY = False
C0_H1_BLEND_ALPHA = 1.0
H1_PURE_WEIGHTS = Path(__file__).resolve().parent / "surrogateWeights_H1_pure.json"
WEIGHTS_VERSION = 3
C0_BASELINE_WEIGHTS = Path(__file__).resolve().parent / "surrogateWeights_C0_baseline.json"


def softplus(x: np.ndarray | float) -> np.ndarray | float:
    ax = np.abs(x)
    return np.log1p(np.exp(-ax)) + np.maximum(x, 0.0)


def d_softplus(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def physics_E0(f_cu: float) -> float:
    return float(1e4 * (f_cu / 20.0) ** 0.4 * 3.05)


def confinement(mu: float, L_mm: float) -> float:
    return float(1.0 + 0.55 * np.clip(mu, 0.0, 0.5) * (150.0 / max(L_mm, 50.0)) ** 0.12)


def physics_scales(p: dict) -> dict:
    """Deterministic reference scales shared by Python training and TS inference."""
    f_cu = float(p["f_cu"])
    L_mm = float(p["L_mm"])
    mu = float(p["mu_platen"])
    phi = float(p["phi_agg"])
    alpha = float(p["alpha_ITZ"])
    E0 = physics_E0(f_cu)
    if p["mode"] == "compression":
        conf = confinement(mu, L_mm)
        f_ref = f_cu * 0.88 * conf * (0.92 + 0.16 * (phi - 0.25) / 0.25) * (0.90 + 0.12 * (alpha - 0.45) / 0.40)
        eps_peak = 0.0017 + 0.00035 * (f_cu / 40.0)
        eps_max = eps_peak * (2.6 + 0.4 * (1.0 - mu))
    else:
        ft = 0.09 * f_cu * 0.88
        Gf = 0.025 * (f_cu / 30.0) ** 0.45
        D0 = 2.0 * Gf * 1e3 / max(ft**2, 1e-6)
        se = 1.0 / np.sqrt(1.0 + L_mm / max(4.0 * D0, 180.0))
        f_ref = ft * se * (0.92 + 0.08 * (1.0 - alpha))
        eps_peak = f_ref / max(E0, 1.0)
        wc = 5.14 * Gf / max(ft, 1e-6)
        Lg = max(L_mm * 0.5, 40.0)
        eps_max = eps_peak + wc / Lg * 1.15
    return {
        "E0": E0,
        "f_ref": float(max(f_ref, 1e-3)),
        "eps_peak": float(max(eps_peak, 1e-9)),
        "eps_max": float(max(eps_max, 1e-8)),
        "mode": p["mode"],
    }


def encode_static(p: dict) -> np.ndarray:
    return np.array(
        [
            float(p["f_cu"]) / 80.0,
            float(p["L_mm"]) / 200.0,
            float(p["mu_platen"]) / 0.45,
            (float(p["phi_agg"]) - 0.25) / 0.25,
            (float(p["alpha_ITZ"]) - 0.45) / 0.40,
            float(p["K_m"]) / 900.0,
        ],
        dtype=float,
    )


class MLP:
    def __init__(self, rng: np.random.Generator, in_dim: int = IN_DIM, hidden: int = HIDDEN, out_dim: int = OUT_DIM):
        self.W1 = rng.normal(0, np.sqrt(2 / in_dim), (in_dim, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0, np.sqrt(2 / hidden), (hidden, hidden))
        self.b2 = np.zeros(hidden)
        self.W3 = rng.normal(0, np.sqrt(2 / hidden), (hidden, out_dim))
        self.b3 = np.zeros(out_dim)

    def forward(self, x: np.ndarray):
        # x: (B, in) or (in,)
        single = x.ndim == 1
        if single:
            x = x[None, :]
        z1 = x @ self.W1 + self.b1
        h1 = np.tanh(z1)
        z2 = h1 @ self.W2 + self.b2
        h2 = np.tanh(z2)
        y = h2 @ self.W3 + self.b3
        cache = {"x": x, "z1": z1, "h1": h1, "z2": z2, "h2": h2, "y": y}
        return (y[0] if single else y), cache

    def backward(self, cache, dy: np.ndarray):
        if dy.ndim == 1:
            dy = dy[None, :]
        h2, h1, x = cache["h2"], cache["h1"], cache["x"]
        dW3 = h2.T @ dy
        db3 = dy.sum(axis=0)
        dh2 = dy @ self.W3.T
        dz2 = dh2 * (1.0 - h2**2)
        dW2 = h1.T @ dz2
        db2 = dz2.sum(axis=0)
        dh1 = dz2 @ self.W2.T
        dz1 = dh1 * (1.0 - h1**2)
        dW1 = x.T @ dz1
        db1 = dz1.sum(axis=0)
        return [dW1, db1, dW2, db2, dW3, db3]

    def params(self):
        return [self.W1, self.b1, self.W2, self.b2, self.W3, self.b3]

    def to_json(self) -> dict:
        return {
            "W1": self.W1.tolist(),
            "b1": self.b1.tolist(),
            "W2": self.W2.tolist(),
            "b2": self.b2.tolist(),
            "W3": self.W3.tolist(),
            "b3": self.b3.tolist(),
        }


def grid_s(n: int = N_GRID) -> np.ndarray:
    return np.linspace(0.0, 1.0, n)


def predict_curve(y: np.ndarray, scales: dict, *, smooth: bool | None = None) -> dict:
    """Map network outputs → D(s), σ(s) on the fixed grid (dt-invariant).

    `smooth=None` (default) applies the H¹ post-peak 3-point filter for compression
    at inference (matches the TypeScript twin). Training passes `smooth=False` so the
    Sobolev / Laplacian losses see the raw network curve.
    """
    s = grid_s()
    ds = float(s[1] - s[0])
    rates = softplus(y[:N_GRID]) * RATE_SCALE
    # Left Riemann integral from 0 ensures D[0]=0 exactly.
    integ = np.zeros(N_GRID)
    integ[1:] = np.cumsum(rates[:-1]) * ds
    D = 1.0 - np.exp(-integ)
    D = np.clip(D, 0.0, 0.999999)
    D[0] = 0.0

    E_eff = scales["E0"] * (0.25 + softplus(float(y[N_GRID])))
    res_raw = y[N_GRID + 1 : N_GRID * 2 + 1]
    # Residual vanishes at s=0 and is gated by damage (elastic toe stays clean).
    residual = scales["f_ref"] * np.tanh(res_raw) * 0.22 * s * D
    eps = s * scales["eps_max"]
    sigma = np.maximum(0.0, (1.0 - D) * E_eff * eps + residual)
    sigma[0] = 0.0
    do_smooth = bool(scales.get("mode") == "compression") if smooth is None else bool(smooth)
    if do_smooth:
        sigma = smooth_compression_postpeak(sigma, passes=2)
    aleatoric = softplus(float(y[-1])) * scales["f_ref"] * 0.04
    return {
        "sigma": sigma,
        "damage": D,
        "eps": eps,
        "s": s,
        "rates": rates,
        "E_eff": E_eff,
        "residual": residual,
        "aleatoric": float(aleatoric),
        "y": y,
        "ds": ds,
        "smoothed": do_smooth,
    }


def polish_tension_tail(sigma: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Inference-only plain-concrete tension deep post-peak decay toward 0."""
    peak_i = int(np.argmax(sigma)) if np.max(sigma) > 0 else 0
    s_peak = float(s[peak_i])
    # Mild until mid post-peak, stronger deep tail — preserves peak & early softening.
    over = np.maximum(0.0, s - s_peak)
    tail = np.exp(-2.8 * np.maximum(0.0, over - 0.08) ** 1.35)
    out = np.maximum(0.0, sigma * tail)
    out[0] = 0.0
    return out


def smooth_compression_postpeak(sigma: np.ndarray, passes: int = 2) -> np.ndarray:
    """Fixed 2-pass 3-point smoother — kills grid-scale sawteeth that inflate max|dσ/dε|.

    Applied identically in the TypeScript twin (`aiSurrogate.ts`). Endpoints stay
    fixed so σ(0)=0 and the final residual capacity are preserved.
    """
    out = np.asarray(sigma, dtype=float).copy()
    for _ in range(int(passes)):
        nxt = out.copy()
        nxt[1:-1] = 0.25 * out[:-2] + 0.5 * out[1:-1] + 0.25 * out[2:]
        out = nxt
    out[0] = 0.0
    return out


def resample_traj(traj: dict) -> dict:
    """Interpolate a raw trajectory onto the unit grid using physics eps_max."""
    p = traj["params"]
    scales = physics_scales(p)
    eps = np.asarray(traj["eps"], dtype=float)
    sig = np.asarray(traj["sigma"], dtype=float)
    dmg = np.asarray(traj["damage"], dtype=float)
    ae = np.asarray(traj["ae_energy"], dtype=float)
    s_raw = np.clip(eps / scales["eps_max"], 0.0, 1.0)
    # Ensure strictly increasing for interpolation
    s_raw = np.maximum.accumulate(s_raw)
    s = grid_s()
    # Extrapolate flat past recorded end
    sig_g = np.interp(s, s_raw, sig, left=0.0, right=float(sig[-1]))
    dmg_g = np.interp(s, s_raw, dmg, left=0.0, right=float(dmg[-1]))
    ae_g = np.interp(s, s_raw, ae, left=0.0, right=float(ae[-1]))
    sig_g[0] = 0.0
    dmg_g[0] = 0.0
    dmg_g = np.maximum.accumulate(np.clip(dmg_g, 0.0, 0.999))
    return {
        "params": p,
        "id": traj.get("id", "anon"),
        "scales": scales,
        "sigma": sig_g,
        "damage": dmg_g,
        "ae": ae_g,
        "f_peak": float(np.max(sig_g)),
        "analytical_sigma": np.interp(
            s,
            np.clip(np.asarray(traj["eps"], dtype=float) / scales["eps_max"], 0, 1),
            np.asarray(traj.get("analytical_sigma", traj["sigma"]), dtype=float),
            left=0.0,
            right=0.0,
        )
        if "analytical_sigma" in traj
        else sig_g,
    }


def forward_d_sigma_d_eps(sigma: np.ndarray, eps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Forward-difference dσ/dε on consecutive grid pairs (length N-1) + Δε."""
    de = np.diff(eps)
    de = np.maximum(de, 1e-15)
    return np.diff(sigma) / de, de


def loss_and_grads(model: MLP, packed: dict, c0_sigma: np.ndarray | None = None):
    x = encode_static(packed["params"])
    y, cache = model.forward(x)
    # Train on the raw network curve; inference applies the post-peak smoother.
    pred = predict_curve(y, packed["scales"], smooth=False)
    sig_t = packed["sigma"]
    dmg_t = packed["damage"]
    f_ref = packed["scales"]["f_ref"]
    eps_max = float(packed["scales"]["eps_max"])
    is_tens = packed["params"]["mode"] == "tension"

    # Physics-normalized C⁰ losses
    err_s = (pred["sigma"] - sig_t) / f_ref
    err_d = pred["damage"] - dmg_t
    peak_i = int(np.argmax(sig_t))
    w = np.ones(N_GRID)
    w[max(0, peak_i - 3) : min(N_GRID, peak_i + 8)] = 5.0 if is_tens else 4.0
    w[int(0.45 * N_GRID) :] *= 1.8 if is_tens else 1.4  # post-peak / fracture energy region

    # Area (Gf proxy) on unit grid
    trap = getattr(np, "trapezoid", None) or np.trapz
    area_err = (trap(pred["sigma"], pred["eps"]) - trap(sig_t, pred["eps"])) / max(f_ref * eps_max, 1e-9)

    peak_err = (float(np.max(pred["sigma"])) - float(np.max(sig_t))) / f_ref
    # Soft peak-strain alignment
    pj = int(np.argmax(pred["sigma"]))
    s_peak_err = (pj - peak_i) / max(N_GRID, 1)

    # Heteroscedastic NLL on normalized residual (aleatoric head)
    al = max(pred["aleatoric"] / f_ref, 1e-3)
    nll = np.mean(0.5 * np.log(al**2) + 0.5 * (err_s**2) / (al**2))

    # During H¹ fine-tune, boost C⁰ stress weight so R² stays near the baseline.
    finetune = c0_sigma is not None
    ws, wd, wp, wa = (48.0, 12.0, 12.0, 14.0) if is_tens else (55.0 if finetune else 35.0, 10.0, 10.0 if finetune else 8.0, 6.0)
    loss_c0 = float(
        ws * np.mean(w * err_s**2)
        + wd * np.mean(w * err_d**2)
        + wp * peak_err**2
        + wa * area_err**2
        + (4.0 if is_tens else 1.5) * s_peak_err**2
        + 0.35 * nll
    )

    # C⁰ stress-curve anchor (frozen baseline prediction) — preserve C⁰ R².
    loss_anchor = 0.0
    err_anchor = None
    if c0_sigma is not None and not is_tens:
        err_anchor = (pred["sigma"] - c0_sigma) / f_ref
        loss_anchor = float(LAMBDA_C0_ANCHOR * np.mean(err_anchor**2))
        loss_c0 = float(loss_c0 + loss_anchor)

    # ---- H¹ Sobolev: match forward-difference tangent stiffness ----
    dsig_hat, de = forward_d_sigma_d_eps(pred["sigma"], pred["eps"])
    dsig_gt, _ = forward_d_sigma_d_eps(sig_t, pred["eps"])
    slope_scale = max(f_ref / max(eps_max, 1e-9), 1e-6)
    # Relative denominator keeps H¹ on the same order as C⁰ when slopes are large.
    denom_h1 = np.maximum(np.abs(dsig_gt), 0.35 * slope_scale)
    err_h1 = (dsig_hat - dsig_gt) / denom_h1
    err_h1 = np.clip(err_h1, -8.0, 8.0)
    w_h1 = np.ones(N_GRID - 1)
    # Emphasize post-peak softening segments (snap-back K_m,crit lives here).
    post = np.arange(N_GRID - 1) >= max(0, peak_i - 1)
    w_h1[post] *= 3.2 if not is_tens else 2.4
    w_h1 *= 1.0 + 1.8 * (dsig_gt < 0.0).astype(float)
    lam_h1 = LAMBDA_H1_TENS if is_tens else LAMBDA_H1_COMP
    loss_h1 = float(lam_h1 * np.mean(w_h1 * err_h1**2))

    # ---- mild H²: match second differences of σ (curvature) ----
    d2_hat = np.diff(dsig_hat) / de[:-1]
    d2_gt = np.diff(dsig_gt) / de[:-1]
    curv_scale = max(slope_scale / max(eps_max, 1e-9), 1e-6)
    denom_h2 = np.maximum(np.abs(d2_gt), 0.35 * curv_scale)
    err_h2 = np.clip((d2_hat - d2_gt) / denom_h2, -8.0, 8.0)
    lam_h2 = LAMBDA_H2_TENS if is_tens else LAMBDA_H2_COMP
    loss_h2 = float(lam_h2 * np.mean(err_h2**2))

    # ---- damage-rate TV (suppress high-frequency sawteeth in D path) ----
    rates = pred["rates"]
    rate_jump = rates[1:] - rates[:-1]
    lam_tv = LAMBDA_RATE_TV_TENS if is_tens else LAMBDA_RATE_TV_COMP
    loss_tv = float(lam_tv * np.mean(rate_jump**2))

    # ---- direct steepest post-peak |dσ/dε| match (K_m,crit proxy, A/L cancels) ----
    lam_ks = LAMBDA_KS_TENS if is_tens else LAMBDA_KS_COMP
    post_hat = dsig_hat[max(0, peak_i) :]
    post_gt = dsig_gt[max(0, peak_i) :]
    ks_hat = float(-np.min(post_hat)) if len(post_hat) and np.min(post_hat) < 0 else 0.0
    ks_gt = float(-np.min(post_gt)) if len(post_gt) and np.min(post_gt) < 0 else 0.0
    ks_den = max(ks_gt, 0.35 * slope_scale)
    err_ks = float(np.clip((ks_hat - ks_gt) / ks_den, -8.0, 8.0))
    loss_ks = float(lam_ks * err_ks**2)

    # ---- post-peak σ Laplacian smoothness (suppress sawtooth that inflates max|dσ/dε|) ----
    lam_lap = LAMBDA_LAP_TENS if is_tens else LAMBDA_LAP_COMP
    lap = pred["sigma"][:-2] - 2.0 * pred["sigma"][1:-1] + pred["sigma"][2:]
    # Mask: emphasize post-peak interior points
    lap_w = np.ones(N_GRID - 2)
    lap_w[: max(0, peak_i - 1)] *= 0.15
    lap_w[max(0, peak_i - 1) :] *= 1.0
    loss_lap = float(lam_lap * np.mean(lap_w * (lap / f_ref) ** 2))

    # L_thermo is architectural (hard): σ[0]=0 and monotone D by construction.
    loss = float(loss_c0 + loss_h1 + loss_h2 + loss_tv + loss_ks + loss_lap)

    # ---- analytic backprop through the curve map ----
    dsig = ((2.0 * ws) / N_GRID) * w * err_s / f_ref
    if err_anchor is not None:
        dsig += ((2.0 * LAMBDA_C0_ANCHOR) / N_GRID) * err_anchor / f_ref
    dsig += (2.0 * wp * peak_err / f_ref) * (np.arange(N_GRID) == int(np.argmax(pred["sigma"])))
    # area gradient ≈ eps weights
    dsig += (2.0 * wa * area_err / max(f_ref * eps_max, 1e-9)) * pred["eps"] / N_GRID
    # peak-strain soft pull
    dsig[pj] += (2.0 * (4.0 if is_tens else 1.5) * s_peak_err) / max(N_GRID, 1)
    if peak_i != pj:
        dsig[peak_i] -= (2.0 * (4.0 if is_tens else 1.5) * s_peak_err) / max(N_GRID, 1)

    # Laplacian → σ (on the exported / smoothed curve)
    if lam_lap > 0.0:
        coef_lap = (2.0 * lam_lap / max(N_GRID - 2, 1)) * lap_w * (lap / f_ref) / f_ref
        for i in range(N_GRID - 2):
            dsig[i] += coef_lap[i]
            dsig[i + 1] -= 2.0 * coef_lap[i]
            dsig[i + 2] += coef_lap[i]

    # H¹ → σ via forward differences (chain through relative denom; treat denom as const).
    coef_h1 = (2.0 * lam_h1 / (N_GRID - 1)) * w_h1 * err_h1 / denom_h1
    for i in range(N_GRID - 1):
        dsig[i] -= coef_h1[i] / de[i]
        dsig[i + 1] += coef_h1[i] / de[i]

    # H² → dσ/dε → σ
    coef_h2 = (2.0 * lam_h2 / max(N_GRID - 2, 1)) * err_h2 / denom_h2
    d_dsig = np.zeros(N_GRID - 1)
    for j in range(N_GRID - 2):
        d_dsig[j] -= coef_h2[j] / de[j]
        d_dsig[j + 1] += coef_h2[j] / de[j]
    for i in range(N_GRID - 1):
        dsig[i] -= d_dsig[i] / de[i]
        dsig[i + 1] += d_dsig[i] / de[i]

    # Direct Ks match → σ at the steepest post-peak segment (before damage chain).
    if lam_ks > 0.0 and len(post_hat) and np.min(post_hat) < 0:
        i_star = int(max(0, peak_i) + int(np.argmin(post_hat)))  # index into dsig_hat
        i_star = min(i_star, N_GRID - 2)
        coef_ks = 2.0 * lam_ks * err_ks / ks_den
        # d(ks_hat)/d(dsig_hat[i_star]) = -1 when that segment is the min (most negative)
        dsig[i_star] += coef_ks / de[i_star]
        dsig[i_star + 1] -= coef_ks / de[i_star]

    dD = ((2.0 * wd) / N_GRID) * w * err_d
    dD += dsig * (-pred["E_eff"] * pred["eps"] + packed["scales"]["f_ref"] * np.tanh(y[N_GRID + 1 : N_GRID * 2 + 1]) * 0.22 * pred["s"])

    # D = 1 - exp(-integ); dD/dinteg = exp(-integ) = 1-D
    d_integ = dD * (1.0 - pred["damage"])
    # integ[0]=0; integ[k] = ds * sum_{j=0}^{k-1} rates[j]
    d_rates = np.zeros(N_GRID)
    # reverse cumsum of d_integ[1:] onto rates[:-1]
    rev = np.cumsum(d_integ[:0:-1])[::-1]  # length N-1 → contrib to rates[0..N-2]
    d_rates[:-1] = rev * pred["ds"]

    # Rate TV → rates
    coef_tv = (2.0 * lam_tv / (N_GRID - 1)) * rate_jump
    for i in range(N_GRID - 1):
        d_rates[i] -= coef_tv[i]
        d_rates[i + 1] += coef_tv[i]

    dy = np.zeros(OUT_DIM)
    dy[:N_GRID] = d_rates * d_softplus(y[:N_GRID]) * RATE_SCALE

    # E_eff = E0 * (0.25 + softplus(y_E))
    d_E = float(np.sum(dsig * (1.0 - pred["damage"]) * pred["eps"]))
    dy[N_GRID] = d_E * packed["scales"]["E0"] * d_softplus(np.array([y[N_GRID]]))[0]

    # residual = f_ref * tanh(res) * 0.22 * s * D
    res_raw = y[N_GRID + 1 : N_GRID * 2 + 1]
    d_res = dsig * packed["scales"]["f_ref"] * 0.22 * pred["s"] * pred["damage"] * (1.0 - np.tanh(res_raw) ** 2)
    dy[N_GRID + 1 : N_GRID * 2 + 1] = d_res

    # aleatoric softplus head via NLL
    al_norm = al
    d_nll_al = 0.35 * np.mean(1.0 / al_norm - (err_s**2) / (al_norm**3))
    dy[-1] = d_nll_al * 0.04 * d_softplus(np.array([y[-1]]))[0]

    grads = model.backward(cache, dy)
    return loss, grads, pred


def adam_train(
    model: MLP,
    train: list[dict],
    val: list[dict],
    epochs: int = 120,
    lr: float = 0.006,
    seed: int = 0,
    c0_models: list[MLP] | None = None,
    last_layer_only: bool = False,
):
    rng = np.random.default_rng(seed)
    params = model.params()
    # params = [W1, b1, W2, b2, W3, b3]; last-layer-only updates W3/b3 (indices 4,5)
    trainable = {4, 5} if last_layer_only else set(range(len(params)))
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps_a = 0.9, 0.999, 1e-8
    best = 1e9
    best_state = None
    t = 0

    def _c0_sigma(packed: dict) -> np.ndarray | None:
        if not c0_models:
            return None
        sigs = []
        for cm in c0_models:
            y, _ = cm.forward(encode_static(packed["params"]))
            sigs.append(predict_curve(y, packed["scales"], smooth=False)["sigma"])
        return np.mean(np.stack(sigs, axis=0), axis=0)

    for epoch in range(epochs):
        order = rng.permutation(len(train))
        total = 0.0
        # mild LR decay
        lr_e = lr * (0.55 + 0.45 * np.cos(np.pi * epoch / max(epochs - 1, 1)))
        for idx in order:
            t += 1
            packed = train[int(idx)]
            loss, grads, _ = loss_and_grads(model, packed, c0_sigma=_c0_sigma(packed))
            if not np.isfinite(loss):
                continue
            total += loss
            for pi, P in enumerate(params):
                if pi not in trainable:
                    continue
                g = np.clip(grads[pi], -8.0, 8.0)
                m[pi] = beta1 * m[pi] + (1 - beta1) * g
                v[pi] = beta2 * v[pi] + (1 - beta2) * (g * g)
                mh = m[pi] / (1 - beta1**t)
                vh = v[pi] / (1 - beta2**t)
                P -= lr_e * mh / (np.sqrt(vh) + eps_a)
        if val:
            vloss = float(np.mean([loss_and_grads(model, tr, c0_sigma=_c0_sigma(tr))[0] for tr in val]))
        else:
            vloss = total / max(len(train), 1)
        if vloss < best:
            best = vloss
            best_state = [p.copy() for p in params]
        if epoch % 20 == 0 or epoch == epochs - 1:
            print(f"    epoch {epoch:3d} train={total/len(train):.4f} val={vloss:.4f} lr={lr_e:.5f}")
    if best_state:
        for p, b in zip(params, best_state):
            p[:] = b
    return {"best_val": best}


def split_mode(trajs: list[dict], seed: int):
    rng = np.random.default_rng(seed)
    keys: dict = {}
    for t in trajs:
        p = t["params"]
        key = (int(p["L_mm"]), int(p["f_cu"] // 20), int(p["mu_platen"] * 10))
        keys.setdefault(key, []).append(t)
    train, val, test = [], [], []
    for group in keys.values():
        rng.shuffle(group)
        n = len(group)
        n_test = max(1, int(round(0.15 * n)))
        n_val = max(1, int(round(0.15 * n)))
        if n_test + n_val >= n:
            n_test = 1 if n > 2 else 0
            n_val = 1 if n > 2 else 0
        test.extend(group[:n_test])
        val.extend(group[n_test : n_test + n_val])
        train.extend(group[n_test + n_val :])
    return train, val, test


def ensemble_predict(members: list[MLP], packed: dict, temperature: float = 1.0, polish_tail: bool = False) -> dict:
    sigs, dmgs, als = [], [], []
    s = grid_s()
    for model in members:
        y, _ = model.forward(encode_static(packed["params"]))
        pred = predict_curve(y, packed["scales"])
        sig = pred["sigma"]
        if polish_tail and packed["params"].get("mode") == "tension":
            sig = polish_tension_tail(sig, s)
        sigs.append(sig)
        dmgs.append(pred["damage"])
        als.append(pred["aleatoric"])
    S = np.stack(sigs, axis=0)
    D = np.stack(dmgs, axis=0)
    mean = S.mean(axis=0)
    ep_std = S.std(axis=0)
    al = float(np.mean(als))
    total_std = temperature * np.sqrt(ep_std**2 + al**2)
    low = np.maximum(0.0, mean - 1.96 * total_std)
    high = mean + 1.96 * total_std
    # Enforce σ(0)=0 and collapsed UQ at the origin.
    mean[0] = 0.0
    low[0] = 0.0
    high[0] = 0.0
    dmg = D.mean(axis=0)
    dmg[0] = 0.0
    return {
        "sigma": mean,
        "sigma_low": low,
        "sigma_high": high,
        "damage": dmg,
        "std": total_std,
        "eps": packed["scales"]["eps_max"] * s,
    }


def calibrate_temperature(members: list[MLP], val: list[dict], target: float = 0.93) -> float:
    """Scale ensemble+aleatoric std so ~target fraction of val points fall in 95% band."""
    if not val:
        return 1.25
    best_T, best_err = 1.25, 1e9
    for T in np.linspace(0.25, 3.5, 40):
        covers = []
        for packed in val:
            pred = ensemble_predict(members, packed, temperature=float(T))
            gt = packed["sigma"]
            covers.append(float(np.mean((gt >= pred["sigma_low"] - 1e-9) & (gt <= pred["sigma_high"] + 1e-9))))
        cov = float(np.mean(covers))
        err = abs(cov - target)
        if err < best_err:
            best_err, best_T = err, float(T)
    return best_T


def load_member_from_json(blob: dict) -> MLP:
    model = MLP(np.random.default_rng(0))
    model.W1 = np.asarray(blob["W1"], dtype=float)
    model.b1 = np.asarray(blob["b1"], dtype=float)
    model.W2 = np.asarray(blob["W2"], dtype=float)
    model.b2 = np.asarray(blob["b2"], dtype=float)
    model.W3 = np.asarray(blob["W3"], dtype=float)
    model.b3 = np.asarray(blob["b3"], dtype=float)
    return model


def train_mode(mode: str, packed_all: list[dict], seed: int, init_members: list[dict] | None = None) -> dict:
    items = [p for p in packed_all if p["params"]["mode"] == mode]
    train, val, test = split_mode(items, seed)
    print(f"\n=== {mode}: train {len(train)} val {len(val)} test {len(test)} ===")
    members = []
    metas = []
    t0 = time.time()
    # Fine-tune from C⁰ baseline when available (preserves stress R² while adding H¹).
    finetune = init_members is not None and len(init_members) >= ENSEMBLE
    # Tension: freeze C⁰ weights (Experiment 2 is compression snap-back).
    # Compression: longer H¹ + steepest-slope fine-tune.
    if finetune and mode == "tension":
        epochs, lr0 = 0, 0.0
    elif finetune:
        epochs, lr0 = (70, 0.0018) if FINETUNE_LAST_LAYER_ONLY else (30, 0.00055)
    else:
        epochs = 260 if mode == "tension" else 180
        lr0 = 0.0075 if mode == "tension" else 0.0065
    last_layer_only = bool(finetune and mode == "compression" and FINETUNE_LAST_LAYER_ONLY)
    if finetune:
        tag = "last-layer-only" if last_layer_only else "full"
        print(f"  H¹ fine-tune from C⁰ baseline ({epochs} epochs, lr0={lr0}, {tag})")
    c0_models = None
    if finetune and mode == "compression":
        c0_models = [load_member_from_json(m) for m in init_members]
    # Tension: lightly upsample for fracture-tail gradients
    train_eff = train + ([t for t in train] if mode == "tension" else [])
    for m_i in range(ENSEMBLE):
        print(f"  member {m_i + 1}/{ENSEMBLE}")
        rng = np.random.default_rng(seed + 17 * m_i + (0 if mode == "compression" else 99))
        if finetune:
            model = load_member_from_json(init_members[m_i])
        else:
            model = MLP(rng)
        # Bootstrap subsample for epistemic diversity (keep ~85% unique on tension)
        if mode == "tension":
            boot = list(train_eff)
            extra = [train[i] for i in rng.integers(0, len(train), size=max(8, len(train) // 5))]
            boot.extend(extra)
        else:
            boot = [train[i] for i in rng.integers(0, len(train), size=len(train))]
        meta = adam_train(
            model,
            boot,
            val,
            epochs=epochs,
            lr=lr0,
            seed=seed + m_i,
            c0_models=c0_models,
            last_layer_only=last_layer_only,
        )
        members.append(model)
        metas.append(meta)
    temperature = calibrate_temperature(members, val, target=0.92)
    print(f"  UQ temperature = {temperature:.3f}")
    dt = time.time() - t0
    return {
        "members": [m.to_json() for m in members],
        "models": members,
        "temperature": temperature,
        "train_ids": [t["id"] for t in train],
        "val_ids": [t["id"] for t in val],
        "test_ids": [t["id"] for t in test],
        "n_train": len(train),
        "n_val": len(val),
        "n_test": len(test),
        "seconds": dt,
        "member_meta": metas,
        "test_packed": test,
        "val_packed": val,
        "finetune": finetune,
    }


def export_parity(comp: dict, tens: dict) -> None:
    """Export 4 reference trajectories for Python↔TS parity tests."""
    fixtures = []
    picks = []
    for bundle, mode in ((comp, "compression"), (tens, "tension")):
        # Prefer mid-strength held-out samples
        cands = sorted(bundle["test_packed"], key=lambda t: abs(t["params"]["f_cu"] - 40.0))
        picks.extend(cands[:2] if len(cands) >= 2 else bundle["val_packed"][:2])

    for packed in picks[:4]:
        p = packed["params"]
        mode = p["mode"]
        bundle = comp if mode == "compression" else tens
        models = bundle["models"]
        T = bundle["temperature"]
        pred = ensemble_predict(models, packed, temperature=T, polish_tail=True)
        # Query a handful of physical strains
        eps_max = packed["scales"]["eps_max"]
        query_s = np.array([0.0, 0.15, 0.35, 0.55, 0.75, 0.92])
        query_eps = query_s * eps_max
        sig = np.interp(query_s, grid_s(), pred["sigma"])
        lo = np.interp(query_s, grid_s(), pred["sigma_low"])
        hi = np.interp(query_s, grid_s(), pred["sigma_high"])
        dmg = np.interp(query_s, grid_s(), pred["damage"])
        fixtures.append(
            {
                "id": packed["id"],
                "params": {
                    "mode": mode,
                    "f_cu": p["f_cu"],
                    "L_mm": p["L_mm"],
                    "mu_platen": p["mu_platen"],
                    "phi_agg": p["phi_agg"],
                    "alpha_ITZ": p["alpha_ITZ"],
                    "K_m": p["K_m"],
                },
                "scales": packed["scales"],
                "eps": query_eps.tolist(),
                "sigma": sig.tolist(),
                "sigma_low": lo.tolist(),
                "sigma_high": hi.tolist(),
                "damage": dmg.tolist(),
            }
        )
    PARITY_OUT.parent.mkdir(parents=True, exist_ok=True)
    PARITY_OUT.write_text(json.dumps({"version": 2, "grid_n": N_GRID, "fixtures": fixtures}, indent=2))
    print(f"Wrote {PARITY_OUT}")


def main() -> None:
    data = json.loads(DATA.read_text())
    raw = data["trajectories"]
    packed = [resample_traj(t) for t in raw]
    print(f"Dataset {len(packed)} resampled onto N_GRID={N_GRID}")

    init_comp = init_tens = None
    if C0_BASELINE_WEIGHTS.exists():
        c0 = json.loads(C0_BASELINE_WEIGHTS.read_text())
        init_comp = c0["compression"]["members"]
        init_tens = c0["tension"]["members"]
        print(f"Loaded C⁰ baseline weights from {C0_BASELINE_WEIGHTS.name}")
    else:
        print("WARNING: no C⁰ baseline found — training H¹ from scratch")

    comp = train_mode("compression", packed, SEED, init_members=init_comp)
    tens = train_mode("tension", packed, SEED + 3, init_members=init_tens)

    blend_alpha = float(C0_H1_BLEND_ALPHA)

    payload = {
        "version": WEIGHTS_VERSION,
        "architecture": {
            "in_dim": IN_DIM,
            "hidden": HIDDEN,
            "out_dim": OUT_DIM,
            "ensemble": ENSEMBLE,
            "grid_n": N_GRID,
            "rate_scale": RATE_SCALE,
            "curve_output": True,
            "activation": "tanh",
            "postpeak_smooth_passes": 2,
            "c0_h1_blend_alpha": blend_alpha,
            "sobolev": {
                "H1": True,
                "H2": True,
                "rate_tv": True,
                "laplacian": True,
                "c0_anchor": True,
                "lambda_H1_comp": LAMBDA_H1_COMP,
                "lambda_H1_tens": LAMBDA_H1_TENS,
                "lambda_H2_comp": LAMBDA_H2_COMP,
                "lambda_H2_tens": LAMBDA_H2_TENS,
                "lambda_rate_tv_comp": LAMBDA_RATE_TV_COMP,
                "lambda_rate_tv_tens": LAMBDA_RATE_TV_TENS,
                "lambda_ks_comp": LAMBDA_KS_COMP,
                "lambda_ks_tens": LAMBDA_KS_TENS,
                "lambda_lap_comp": LAMBDA_LAP_COMP,
                "lambda_c0_anchor": LAMBDA_C0_ANCHOR,
            },
        },
        "normalization": {
            "f_cu": 80.0,
            "L_mm": 200.0,
            "mu": 0.45,
            "phi_offset": 0.25,
            "phi_scale": 0.25,
            "alpha_offset": 0.45,
            "alpha_scale": 0.40,
            "Km": 900.0,
        },
        "physics": {
            "E0_coeff": 3.05,
            "E0_fcu_ref": 20.0,
            "comp_eps_peak_a": 0.0017,
            "comp_eps_peak_b": 0.00035,
            "comp_eps_max_k0": 2.6,
            "comp_eps_max_k1": 0.4,
            "tens_ft_factor": 0.0792,
            "tens_Gf_a": 0.025,
            "tens_wc_factor": 5.14,
            "residual_amp": 0.22,
            "aleatoric_amp": 0.04,
            "E_eff_floor": 0.25,
            "postpeak_smooth_passes": 2,
        },
        "compression": {
            "members": comp["members"],
            "uq_temperature": comp["temperature"],
        },
        "tension": {
            "members": tens["members"],
            "uq_temperature": tens["temperature"],
        },
        "train": {
            "compression": {
                "n_train": comp["n_train"],
                "n_val": comp["n_val"],
                "n_test": comp["n_test"],
                "seconds": comp["seconds"],
                "test_ids": comp["test_ids"],
                "val_ids": comp["val_ids"],
                "h1_finetune": bool(init_comp is not None),
                "c0_h1_blend_alpha": blend_alpha,
            },
            "tension": {
                "n_train": tens["n_train"],
                "n_val": tens["n_val"],
                "n_test": tens["n_test"],
                "seconds": tens["seconds"],
                "test_ids": tens["test_ids"],
                "val_ids": tens["val_ids"],
                "frozen_c0": bool(init_tens is not None),
            },
        },
    }
    OUT_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    OUT_WEIGHTS.write_text(json.dumps(payload))
    # Keep a pure-H¹ checkpoint for C⁰–H¹ Pareto blending / ablation.
    if init_comp is not None:
        H1_PURE_WEIGHTS.write_text(json.dumps(payload))
        print(f"Wrote pure H¹ checkpoint {H1_PURE_WEIGHTS}")
    OUT_META.write_text(
        json.dumps(
            {
                "version": WEIGHTS_VERSION,
                "sobolev_H1": True,
                "c0_h1_blend_alpha": blend_alpha,
                "postpeak_smooth_passes": 2,
                "compression_test_ids": comp["test_ids"],
                "tension_test_ids": tens["test_ids"],
                "compression_val_ids": comp["val_ids"],
                "tension_val_ids": tens["val_ids"],
                "test_ids": comp["test_ids"] + tens["test_ids"],
            },
            indent=2,
        )
    )
    export_parity(comp, tens)
    print(f"Wrote {OUT_WEIGHTS}")
    print(f"Wrote {OUT_META}")


if __name__ == "__main__":
    main()
