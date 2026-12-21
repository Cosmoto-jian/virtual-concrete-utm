"""
Meso-scale heterogeneous concrete fracture/damage solver (Phase 2).

3-phase medium (aggregate / ITZ / mortar) via a confinement-aware lattice
fiber-bundle coupled to continuum damage & fracture-energy softening.
Designed for fast, reproducible offline database generation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

N_FIBERS = 96
N_STEPS = 160


@dataclass
class MesoParams:
    mode: str  # 'compression' | 'tension'
    f_cu: float  # MPa, 20–80
    L_mm: float  # 100 | 150 | 200
    mu_platen: float  # 0.02–0.45
    phi_agg: float  # 0.25–0.50
    alpha_ITZ: float  # 0.45–0.85
    K_m: float  # kN/mm machine stiffness
    seed: int = 0


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(int(seed) & 0xFFFFFFFF)


def _E0(f_cu: float) -> float:
    # GB 50010-like mean modulus, MPa
    return 1e4 * (f_cu / 20.0) ** 0.4 * 3.05


def _ft(f_cu: float) -> float:
    # GB 50010-like mean tensile strength from cube grade (lab-scale).
    return 0.09 * f_cu * 0.88


def _Gf(f_cu: float, d_agg_mm: float = 16.0) -> float:
    # Aggregate-size dependent fracture energy, N/mm
    return 0.025 * (f_cu / 30.0) ** 0.45 * (d_agg_mm / 16.0) ** 0.25


def _weibull(rng: np.random.Generator, n: int, mean: float, k: float = 4.5) -> np.ndarray:
    # Scale so E[X] ≈ mean
    scale = mean / max(1e-9, float(np.exp(np.log(1.0 - 1.0 / k) / k) if False else 1.0))
    # Use Gamma(1+1/k) approximation via scipy-free mean of Weibull:
    # mean = scale * Gamma(1+1/k); Gamma(1+1/4.5)≈0.906
    gamma = 0.906 if abs(k - 4.5) < 0.2 else 0.9
    scale = mean / gamma
    u = rng.random(n)
    return scale * (-np.log(np.clip(u, 1e-12, 1.0))) ** (1.0 / k)


def assign_phases(phi_agg: float, rng: np.random.Generator, n: int = N_FIBERS) -> np.ndarray:
    """Return phase ids: 0=mortar, 1=ITZ, 2=aggregate."""
    # ITZ shell volume ≈ 0.35 * phi_agg for typical packing
    phi_itz = np.clip(0.32 * phi_agg, 0.08, 0.20)
    phi_m = 1.0 - phi_agg - phi_itz
    counts = np.array(
        [
            max(1, int(round(phi_m * n))),
            max(1, int(round(phi_itz * n))),
            max(1, int(round(phi_agg * n))),
        ],
        dtype=int,
    )
    while counts.sum() > n:
        counts[int(np.argmax(counts))] -= 1
    while counts.sum() < n:
        counts[0] += 1
    phases = np.concatenate(
        [np.full(counts[0], 0), np.full(counts[1], 1), np.full(counts[2], 2)]
    )
    rng.shuffle(phases)
    return phases


def confinement_factor(mu: float, L_mm: float) -> float:
    """End-friction triaxial confinement boost (cube > prism)."""
    size_term = (150.0 / max(L_mm, 50.0)) ** 0.12
    return 1.0 + 0.55 * np.clip(mu, 0.0, 0.5) * size_term


def size_effect_factor(L_mm: float, Gf: float, ft: float) -> float:
    """Mild Bažant-like size effect for lab-scale (100–200 mm) specimens."""
    D0 = 2.0 * Gf * 1e3 / max(ft**2, 1e-6)  # characteristic length proxy, mm
    return 1.0 / np.sqrt(1.0 + L_mm / max(4.0 * D0, 180.0))


def simulate_trajectory(params: MesoParams, n_steps: int = N_STEPS) -> dict[str, Any]:
    rng = _rng(params.seed)
    E0 = _E0(params.f_cu)
    ft = _ft(params.f_cu)
    Gf = _Gf(params.f_cu)
    phases = assign_phases(params.phi_agg, rng)
    conf = confinement_factor(params.mu_platen, params.L_mm)
    se = size_effect_factor(params.L_mm, Gf, ft)

    # Phase stiffness / strength multipliers
    E_mult = np.ones(N_FIBERS)
    f_mult = np.ones(N_FIBERS)
    for i, p in enumerate(phases):
        if p == 2:  # aggregate — stiff, strong
            E_mult[i] = 1.55
            f_mult[i] = 1.8
        elif p == 1:  # ITZ — weak
            E_mult[i] = 0.55 + 0.25 * params.alpha_ITZ
            f_mult[i] = params.alpha_ITZ
        else:  # mortar
            E_mult[i] = 1.0
            f_mult[i] = 1.0

    if params.mode == "compression":
        f_peak_macro = params.f_cu * 0.88 * conf  # structural peak under confinement
        eps_peak = 0.0017 + 0.00035 * (params.f_cu / 40.0)
        eps_max = eps_peak * (2.6 + 0.4 * (1.0 - params.mu_platen))
        strengths = _weibull(rng, N_FIBERS, f_peak_macro, k=5.0) * f_mult
        # Softening ductility rises with confinement (hourglass shear bands)
        ductility = 1.8 + 2.2 * params.mu_platen
    else:
        f_peak_macro = ft * se * (0.92 + 0.08 * (1.0 - params.alpha_ITZ))
        eps_peak = f_peak_macro / E0
        wc = critical_opening(Gf, ft)  # mm
        Lg = max(params.L_mm * 0.5, 40.0)
        eps_max = eps_peak + wc / Lg * 1.15
        strengths = _weibull(rng, N_FIBERS, f_peak_macro, k=3.8) * f_mult
        ductility = 0.55 + 0.35 * se

    E_fib = E0 * E_mult
    broken = np.zeros(N_FIBERS, dtype=bool)
    dmg_fib = np.zeros(N_FIBERS)

    eps = np.linspace(0.0, eps_max, n_steps)
    sigma = np.zeros(n_steps)
    damage = np.zeros(n_steps)
    eps_t = np.zeros(n_steps)
    eps_v = np.zeros(n_steps)
    ae = np.zeros(n_steps)
    cmod = np.zeros(n_steps)
    diss = np.zeros(n_steps)
    ae_cum = 0.0
    diss_cum = 0.0
    nu0 = 0.20

    for i in range(n_steps):
        e = float(eps[i])
        # Fiber stresses with progressive damage
        for j in range(N_FIBERS):
            if broken[j]:
                continue
            s = E_fib[j] * e * (1.0 - dmg_fib[j])
            if s >= strengths[j]:
                # Start damaging
                over = (s - strengths[j]) / max(strengths[j], 1e-6)
                dmg_fib[j] = min(0.999, dmg_fib[j] + over / ductility)
                if dmg_fib[j] > 0.97:
                    broken[j] = True
                    dmg_fib[j] = 0.999
                    ae_cum += 0.4 + 0.6 * rng.random()
        alive = ~broken
        if not np.any(alive):
            s_mean = 0.0
            D = 0.999
        else:
            s_fib = E_fib * e * (1.0 - dmg_fib)
            s_fib[broken] = 0.0
            s_mean = float(np.mean(s_fib))
            D = float(np.mean(dmg_fib))
        # Continuum effective-stress blend for smoothness
        if params.mode == "compression":
            x = e / max(eps_peak, 1e-9)
            if x <= 1.0:
                env = f_peak_macro * (1.2 * x - 0.2 * x * x)  # mild toe + rise
            else:
                # Softening with confinement-dependent residual
                residual = 0.12 + 0.35 * params.mu_platen
                xd = x - 1.0
                env = f_peak_macro * (residual + (1.0 - residual) / (1.0 + 3.5 * xd**2))
            # Blend fiber mean with continuum envelope
            s_out = 0.55 * s_mean + 0.45 * env * (1.0 - 0.35 * D)
            # Volumetric: compaction then dilation
            nu = nu0 + 0.35 * max(0.0, (e / eps_peak - 0.75)) / (1.0 + 2.0 * abs(e / eps_peak - 0.75))
            et = nu * e * (1.0 + 0.8 * D)
            ev = e - 2.0 * et
            cmod_i = 0.0
        else:
            x = e / max(eps_peak, 1e-9)
            if x <= 1.0:
                env = f_peak_macro * x
            else:
                w_over = (e - eps_peak) * Lg
                env = f_peak_macro * hordijk(w_over / max(wc, 1e-6))
            s_out = 0.5 * max(0.0, s_mean) + 0.5 * max(0.0, env)
            et = -nu0 * e * 0.15
            ev = e + 2.0 * et
            cmod_i = max(0.0, (e - eps_peak) * Lg) if e > eps_peak else 0.0

        s_out = max(0.0, float(s_out))
        if i > 0:
            d_eps = e - float(eps[i - 1])
            # Dissipation increment ≈ σ dε_inelastic
            d_inel = max(0.0, d_eps - (s_out - float(sigma[i - 1])) / max(E0, 1.0) * 0.5)
            diss_cum += max(0.0, s_out * max(0.0, d_eps) * D)
            if D > float(damage[i - 1]) + 1e-6:
                ae_cum += 8.0 * (D - float(damage[i - 1])) * (0.5 + rng.random())

        # Soft machine coupling: slight post-peak snap tendency when Km low
        if params.mode == "compression" and e > eps_peak and params.K_m < 400:
            soft = np.clip((400.0 - params.K_m) / 400.0, 0.0, 1.0)
            s_out *= 1.0 - 0.12 * soft * min(1.0, (e - eps_peak) / eps_peak)

        sigma[i] = s_out
        damage[i] = min(0.999, max(float(damage[i - 1]) if i else 0.0, D))
        eps_t[i] = et
        eps_v[i] = ev
        ae[i] = ae_cum
        cmod[i] = cmod_i
        diss[i] = diss_cum

    # Enforce σ(0)=0, D(0)=0, monotonic D
    sigma[0] = 0.0
    damage[0] = 0.0
    damage = np.maximum.accumulate(np.clip(damage, 0.0, 0.999))
    # Initial tangent positive
    if n_steps > 2 and eps[2] > 0:
        E_obs = sigma[2] / eps[2]
        if E_obs < 0.2 * E0:
            sigma[1:4] = E0 * eps[1:4] * 0.95

    peak_i = int(np.argmax(sigma))
    # Fracture energy proxy from post-peak area (tension) or softening area
    trap = getattr(np, "trapezoid", None) or np.trapz
    if params.mode == "tension":
        Gf_meas = float(trap(sigma[peak_i:], eps[peak_i:]) * Lg)
    else:
        Gf_meas = float(trap(sigma, eps) * params.L_mm * 0.15)

    return {
        "params": asdict(params),
        "E0": float(E0),
        "ft": float(ft),
        "Gf": float(Gf),
        "Gf_measured": float(max(Gf_meas, 1e-6)),
        "f_peak": float(sigma[peak_i]),
        "eps_peak": float(eps[peak_i]),
        "eps": eps.tolist(),
        "sigma": sigma.tolist(),
        "damage": damage.tolist(),
        "eps_t": eps_t.tolist(),
        "eps_v": eps_v.tolist(),
        "ae_energy": ae.tolist(),
        "cmod_mm": cmod.tolist(),
        "dissipation": diss.tolist(),
        "confinement": float(conf),
        "size_effect": float(se),
    }


def critical_opening(Gf: float, ft: float) -> float:
    # Hordijk wc ≈ 5.14 Gf / ft
    return 5.14 * Gf / max(ft, 1e-6)


def hordijk(w_over_wc: float) -> float:
    w = max(0.0, float(w_over_wc))
    if w >= 1.0:
        return 0.0
    c1, c2 = 3.0, 6.93
    return float(
        (1.0 + (c1 * w) ** 3) * np.exp(-c2 * w) - w * (1.0 + c1**3) * np.exp(-c2)
    )


def analytical_baseline(params: MesoParams, n_steps: int = N_STEPS) -> dict[str, Any]:
    """GB 50010 / Hordijk analytical baseline for the same macro inputs."""
    E0 = _E0(params.f_cu)
    ft = _ft(params.f_cu)
    Gf = _Gf(params.f_cu)
    conf = confinement_factor(params.mu_platen, params.L_mm)
    se = size_effect_factor(params.L_mm, Gf, ft)
    if params.mode == "compression":
        f_peak = params.f_cu * 0.76 * conf  # prism-like * confinement
        eps_peak = 0.0018 + 0.0003 * (params.f_cu / 40.0)
        eps = np.linspace(0.0, eps_peak * 2.8, n_steps)
        sigma = np.zeros(n_steps)
        for i, e in enumerate(eps):
            x = e / eps_peak
            if x <= 1.0:
                sigma[i] = f_peak * (1.1 * x - 0.1 * x * x)
            else:
                sigma[i] = f_peak * x / (1.8 * (x - 1.0) ** 2 + x)
        damage = 1.0 - np.clip(sigma / (E0 * np.maximum(eps, 1e-12)), 0.0, 0.999)
    else:
        f_peak = ft * se
        eps_peak = f_peak / E0
        wc = critical_opening(Gf, ft)
        Lg = max(params.L_mm * 0.5, 40.0)
        eps = np.linspace(0.0, eps_peak + wc / Lg, n_steps)
        sigma = np.zeros(n_steps)
        for i, e in enumerate(eps):
            if e <= eps_peak:
                sigma[i] = E0 * e
            else:
                sigma[i] = f_peak * hordijk((e - eps_peak) * Lg / wc)
        damage = 1.0 - np.clip(sigma / (E0 * np.maximum(eps, 1e-12)), 0.0, 0.999)
    damage = np.maximum.accumulate(np.clip(damage, 0.0, 0.999))
    damage[0] = 0.0
    sigma[0] = 0.0
    peak_i = int(np.argmax(sigma))
    return {
        "params": asdict(params),
        "E0": float(E0),
        "f_peak": float(sigma[peak_i]),
        "eps_peak": float(eps[peak_i]),
        "eps": eps.tolist(),
        "sigma": sigma.tolist(),
        "damage": damage.tolist(),
        "Gf": float(Gf),
    }
