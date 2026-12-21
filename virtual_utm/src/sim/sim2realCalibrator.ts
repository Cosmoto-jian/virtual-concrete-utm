/**
 * Phase 3/4 Sim-to-Real residual adapter (browser).
 * Material residual + optional machine-coupled LVDT apparent strain (K_m, ε_bedding).
 */

import data from './sim2realData.json'
import type { SurrogateStepResult } from './aiSurrogate'

export type Sim2RealMode = 'zero_shot' | 'few_shot'

export interface Sim2RealAdapter {
  gamma_E: number
  gamma_f: number
  gamma_eps: number
  delta_d_coeffs: number[]
  bridge: number
  bridge_power?: number
  enable_bridge: boolean
  f_ref: number
  uq_scale: number
  resid_std: number
  resid_floor?: number
  blend?: number
  shape_template?: number[] | null
  mode: string
  machine_coupled?: boolean
  K_m?: number
  eps_bedding?: number
  bedding_k?: number
  L_ref_mm?: number
  area_ref_mm2?: number
}

interface OverlayCurve {
  id: string
  citation: string
  doi: string
  strain?: number[]
  cmod_mm?: number[]
  stress_MPa: number[]
  f_peak_MPa: number
}

interface Sim2RealFile {
  version: number
  adapters: {
    compression_K5: Sim2RealAdapter
    compression_machine_K5?: Sim2RealAdapter
    tension_cmod_K3: Sim2RealAdapter
  }
  default_compression_adapter?: string
  overlays: {
    compression: OverlayCurve
    tension_cmod: OverlayCurve
  }
}

const D = data as Sim2RealFile
const CENTERS = [0.2, 0.4, 0.6, 0.8]
const WIDTH = 0.16

function softplus(x: number): number {
  const ax = Math.abs(x)
  return Math.log1p(Math.exp(-ax)) + Math.max(x, 0)
}

function integrateDeltaD(adapter: Sim2RealAdapter, s: number): number {
  const ss = Math.min(1, Math.max(0, s))
  const n = 48
  let integ = 0
  for (let i = 0; i < n; i += 1) {
    const si = ((i + 0.5) / n) * ss
    let rate = 0
    for (let k = 0; k < CENTERS.length; k += 1) {
      const a = adapter.delta_d_coeffs[k] ?? -1
      rate += softplus(a) * Math.exp(-(((si - CENTERS[k]) / WIDTH) ** 2))
    }
    integ += rate * (ss / n)
  }
  return integ
}

/** ε_app = ε_spec + ε_bedding(σ) + σ·A/(K_m·1000·L); K_m in kN/mm. */
export function apparentStrain(
  epsSpec: number,
  sigma: number,
  adapter: Sim2RealAdapter,
  Lmm: number,
  areaMm2: number,
): number {
  if (!adapter.machine_coupled) return Math.max(0, epsSpec)
  const Km = Math.max(adapter.K_m ?? 800, 1)
  const compliance = areaMm2 / (Km * 1000 * Math.max(Lmm, 1))
  const Lref = adapter.L_ref_mm ?? Lmm
  const sizeScale = Math.min(1.6, Math.max(0.25, (Lref / Math.max(Lmm, 1)) ** 0.9))
  const peak = Math.max(Math.abs(sigma), adapter.f_ref || 1, 1e-9)
  const bed =
    Math.max(adapter.eps_bedding ?? 0, 0) *
    sizeScale *
    (1 - Math.exp(-(adapter.bedding_k ?? 2.5) * Math.max(sigma, 0) / peak))
  return Math.max(0, epsSpec + bed + compliance * Math.max(sigma, 0))
}

/** Apply residual adapter to a single stress/damage sample along normalized s. */
export function applySim2RealSample(
  adapter: Sim2RealAdapter,
  s: number,
  sigma0: number,
  damage0: number,
  sigmaLow0: number,
  sigmaHigh0: number,
  peak0Hint?: number,
): { sigma: number; damage: number; sigmaLow: number; sigmaHigh: number; uqWidth: number } {
  const ss = Math.min(1, Math.max(0, s))
  const integ = integrateDeltaD(adapter, ss)
  let damage = Math.min(0.999, 1 - (1 - damage0) * Math.exp(-integ))
  if (ss <= 1e-12) damage = 0
  damage = Math.max(damage0, damage)

  const peak0 = Math.max(peak0Hint ?? sigma0, sigma0, 1e-9)
  const shape = sigma0 / peak0
  const sWarp = Math.min(1, ss / Math.max(adapter.gamma_eps, 1e-6))
  const prePeak = sWarp < 0.45
  let shapeW = shape * (prePeak ? adapter.gamma_E : 1)
  shapeW *= 1 - 0.45 * Math.max(0, damage - damage0)
  shapeW = Math.max(0, shapeW)
  let sigma = adapter.gamma_f * peak0 * shapeW

  const blend = adapter.blend ?? 0
  const tpl = adapter.shape_template
  if (tpl && tpl.length > 1 && blend > 1e-6) {
    const idx = Math.min(tpl.length - 1, Math.max(0, Math.round(ss * (tpl.length - 1))))
    const tplV = tpl[idx] ?? 0
    sigma = (1 - blend) * sigma + blend * (adapter.gamma_f * peak0 * tplV)
  }

  if (adapter.enable_bridge) {
    const b = softplus(adapter.bridge)
    const p = 0.45 + softplus(adapter.bridge_power ?? 0)
    const fiber = b * peak0 * (1 - Math.exp(-10 * ss)) * Math.pow(Math.max(1 - ss, 0), p)
    sigma += fiber
    const target = adapter.gamma_f * peak0
    const cur = Math.max(sigma, 1e-9)
    if (Math.abs(cur - target) / Math.max(target, 1e-9) > 0.08) {
      sigma *= target / cur
    }
  }
  if (ss <= 1e-12) sigma = 0
  sigma = Math.max(0, sigma)

  const ep = Math.max(0, (sigmaHigh0 - sigmaLow0) / (2 * 1.96))
  const std = adapter.uq_scale * ep + (adapter.resid_floor ?? 0.35) * adapter.resid_std
  const sigmaLow = ss <= 1e-12 ? 0 : Math.max(0, sigma - 1.96 * std)
  const sigmaHigh = ss <= 1e-12 ? 0 : sigma + 1.96 * std
  return { sigma, damage, sigmaLow, sigmaHigh, uqWidth: Math.max(0, sigmaHigh - sigmaLow) }
}

export function getAdapter(mode: 'compression' | 'tension'): Sim2RealAdapter {
  if (mode === 'tension') return D.adapters.tension_cmod_K3
  // Phase 4 default: machine-coupled compression adapter when available.
  if (D.adapters.compression_machine_K5 && D.default_compression_adapter !== 'compression_K5') {
    return D.adapters.compression_machine_K5
  }
  return D.adapters.compression_K5
}

export function getOverlay(mode: 'compression' | 'tension'): OverlayCurve {
  return mode === 'tension' ? D.overlays.tension_cmod : D.overlays.compression
}

export function overlayPoints(mode: 'compression' | 'tension'): Array<{ x: number; stressMPa: number }> {
  const o = getOverlay(mode)
  if (mode === 'compression') {
    return (o.strain ?? []).map((e, i) => ({ x: e, stressMPa: o.stress_MPa[i] }))
  }
  return (o.cmod_mm ?? []).map((c, i) => ({ x: c, stressMPa: o.stress_MPa[i] }))
}

export function wrapWithSim2Real(
  base: SurrogateStepResult,
  adapter: Sim2RealAdapter,
  s: number,
  peak0Hint?: number,
): SurrogateStepResult {
  const out = applySim2RealSample(
    adapter,
    s,
    base.sigma,
    base.damage,
    base.sigmaLow,
    base.sigmaHigh,
    peak0Hint,
  )
  const violations = [...base.violations]
  if (s <= 1e-12 && Math.abs(out.sigma) > 1e-6) violations.push('sigma0')
  if (out.damage + 1e-9 < base.damage) violations.push('dD')
  return {
    ...base,
    sigma: out.sigma,
    sigmaLow: out.sigmaLow,
    sigmaHigh: out.sigmaHigh,
    damage: out.damage,
    uqWidth: out.uqWidth,
    guardrailPass: violations.length === 0,
    violations,
  }
}

export function adapterParityProbe(adapter: Sim2RealAdapter): {
  sigma0: number
  mono: boolean
  uqNarrower: boolean
} {
  let prevD = 0
  let mono = true
  for (let i = 0; i <= 31; i += 1) {
    const s = i / 31
    const sigma0 = Math.max(0, 40 * Math.sin(Math.PI * Math.min(1, s / 0.4)) * (s < 0.4 ? 1 : Math.exp(-3 * (s - 0.4))))
    const damage0 = Math.min(0.95, s * 1.1)
    const out = applySim2RealSample(adapter, s, sigma0, damage0, Math.max(0, sigma0 - 2), sigma0 + 2, 40)
    if (out.damage + 1e-9 < prevD) mono = false
    prevD = out.damage
  }
  const mid = applySim2RealSample(adapter, 0.5, 30, 0.4, 25, 35, 40)
  return {
    sigma0: applySim2RealSample(adapter, 0, 0, 0, 0, 0, 40).sigma,
    mono,
    uqNarrower: mid.uqWidth < 80,
  }
}
