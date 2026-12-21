/**
 * Browser Meso-PINN deep-ensemble inference (Phase 2, v2).
 *
 * Dual mode-specific 5-member ensembles. Each member emits a full damage-rate
 * curve on a fixed grid s∈[0,1]; stress is reconstructed by the same
 * thermodynamically consistent map used in Python training — invariant to
 * simulation dt and playback speed.
 */

import weights from './surrogateWeights.json'

export type ConstitutiveEngineId = 'analytical' | 'meso_pinn'

export interface MesoStructureParams {
  phiAgg: number
  alphaItz: number
}

export interface SurrogateInput {
  mode: 'compression' | 'tension'
  fcu: number
  Lmm: number
  mu: number
  phiAgg: number
  alphaItz: number
  Km: number
  eps: number
  /** retained for API compat; eps_max is computed from physics formulas */
  epsPeakHint?: number
  /** retained for API compat; E0 is computed from fcu */
  E0?: number
}

export interface SurrogateStepResult {
  sigma: number
  sigmaLow: number
  sigmaHigh: number
  damage: number
  epsT: number
  aeEnergy: number
  inferenceMs: number
  uqWidth: number
  guardrailPass: boolean
  violations: string[]
}

interface MemberWeights {
  W1: number[][]
  b1: number[]
  W2: number[][]
  b2: number[]
  W3: number[][]
  b3: number[]
}

interface ModeBlock {
  members: MemberWeights[]
  uq_temperature: number
}

interface WeightFile {
  version: number
  architecture: {
    in_dim: number
    hidden: number
    out_dim: number
    ensemble: number
    grid_n: number
    rate_scale: number
    curve_output: boolean
  }
  normalization: {
    f_cu: number
    L_mm: number
    mu: number
    phi_offset: number
    phi_scale: number
    alpha_offset: number
    alpha_scale: number
    Km: number
  }
  physics: {
    E0_coeff: number
    E0_fcu_ref: number
    comp_eps_peak_a: number
    comp_eps_peak_b: number
    comp_eps_max_k0: number
    comp_eps_max_k1: number
    tens_ft_factor: number
    tens_Gf_a: number
    tens_wc_factor: number
    residual_amp: number
    aleatoric_amp: number
    E_eff_floor: number
  }
  compression: ModeBlock
  tension: ModeBlock
}

const W = weights as WeightFile
const N_GRID = W.architecture.grid_n
const RATE_SCALE = W.architecture.rate_scale
const S_GRID = Array.from({ length: N_GRID }, (_, i) => i / (N_GRID - 1))
const DS = 1 / (N_GRID - 1)

function softplus(x: number): number {
  const ax = Math.abs(x)
  return Math.log1p(Math.exp(-ax)) + Math.max(x, 0)
}

function tanh(x: number): number {
  if (x > 20) return 1
  if (x < -20) return -1
  const e = Math.exp(2 * x)
  return (e - 1) / (e + 1)
}

function forwardMember(m: MemberWeights, x: number[]): number[] {
  const h1 = new Array(m.b1.length)
  for (let j = 0; j < m.b1.length; j += 1) {
    let s = m.b1[j]
    for (let i = 0; i < x.length; i += 1) s += x[i] * m.W1[i][j]
    h1[j] = tanh(s)
  }
  const h2 = new Array(m.b2.length)
  for (let j = 0; j < m.b2.length; j += 1) {
    let s = m.b2[j]
    for (let i = 0; i < h1.length; i += 1) s += h1[i] * m.W2[i][j]
    h2[j] = tanh(s)
  }
  const y = new Array(m.b3.length)
  for (let j = 0; j < m.b3.length; j += 1) {
    let s = m.b3[j]
    for (let i = 0; i < h2.length; i += 1) s += h2[i] * m.W3[i][j]
    y[j] = s
  }
  return y
}

export function physicsE0(fcu: number): number {
  return 1e4 * (fcu / W.physics.E0_fcu_ref) ** 0.4 * W.physics.E0_coeff
}

export function physicsScales(input: {
  mode: 'compression' | 'tension'
  fcu: number
  Lmm: number
  mu: number
  phiAgg: number
  alphaItz: number
}): { E0: number; fRef: number; epsPeak: number; epsMax: number } {
  const E0 = physicsE0(input.fcu)
  if (input.mode === 'compression') {
    const conf = 1 + 0.55 * Math.min(Math.max(input.mu, 0), 0.5) * (150 / Math.max(input.Lmm, 50)) ** 0.12
    const fRef =
      input.fcu *
      0.88 *
      conf *
      (0.92 + (0.16 * (input.phiAgg - 0.25)) / 0.25) *
      (0.9 + (0.12 * (input.alphaItz - 0.45)) / 0.4)
    const epsPeak = W.physics.comp_eps_peak_a + W.physics.comp_eps_peak_b * (input.fcu / 40)
    const epsMax = epsPeak * (W.physics.comp_eps_max_k0 + W.physics.comp_eps_max_k1 * (1 - input.mu))
    return { E0, fRef: Math.max(fRef, 1e-3), epsPeak, epsMax }
  }
  const ft = W.physics.tens_ft_factor * input.fcu
  const Gf = W.physics.tens_Gf_a * (input.fcu / 30) ** 0.45
  const D0 = (2 * Gf * 1e3) / Math.max(ft ** 2, 1e-6)
  const se = 1 / Math.sqrt(1 + input.Lmm / Math.max(4 * D0, 180))
  const fRef = ft * se * (0.92 + 0.08 * (1 - input.alphaItz))
  const epsPeak = fRef / Math.max(E0, 1)
  const wc = (W.physics.tens_wc_factor * Gf) / Math.max(ft, 1e-6)
  const Lg = Math.max(input.Lmm * 0.5, 40)
  const epsMax = epsPeak + (wc / Lg) * 1.15
  return { E0, fRef: Math.max(fRef, 1e-3), epsPeak, epsMax }
}

function encodeStatic(input: SurrogateInput): number[] {
  const n = W.normalization
  return [
    input.fcu / n.f_cu,
    input.Lmm / n.L_mm,
    input.mu / n.mu,
    (input.phiAgg - n.phi_offset) / n.phi_scale,
    (input.alphaItz - n.alpha_offset) / n.alpha_scale,
    input.Km / n.Km,
  ]
}

interface CurveResult {
  sigma: number[]
  damage: number[]
  aleatoric: number
}

function predictCurve(
  y: number[],
  scales: { E0: number; fRef: number; epsMax: number; mode?: 'compression' | 'tension' },
): CurveResult {
  const rates = new Array(N_GRID)
  for (let i = 0; i < N_GRID; i += 1) rates[i] = softplus(y[i]) * RATE_SCALE

  const integ = new Array(N_GRID)
  integ[0] = 0
  let acc = 0
  for (let i = 1; i < N_GRID; i += 1) {
    acc += rates[i - 1] * DS
    integ[i] = acc
  }

  const damage = new Array(N_GRID)
  for (let i = 0; i < N_GRID; i += 1) {
    damage[i] = Math.min(0.999999, 1 - Math.exp(-integ[i]))
  }
  damage[0] = 0

  const Eeff = scales.E0 * (W.physics.E_eff_floor + softplus(y[N_GRID]))
  const sigma = new Array(N_GRID)
  for (let i = 0; i < N_GRID; i += 1) {
    const s = S_GRID[i]
    const eps = s * scales.epsMax
    const resRaw = y[N_GRID + 1 + i]
    const residual = scales.fRef * tanh(resRaw) * W.physics.residual_amp * s * damage[i]
    sigma[i] = Math.max(0, (1 - damage[i]) * Eeff * eps + residual)
  }
  if (scales.mode === 'tension') {
    let peakI = 0
    let peakV = -1
    for (let i = 0; i < N_GRID; i += 1) {
      if (sigma[i] > peakV) {
        peakV = sigma[i]
        peakI = i
      }
    }
    const sPeak = S_GRID[peakI]
    for (let i = 0; i < N_GRID; i += 1) {
      const over = Math.max(0, S_GRID[i] - sPeak)
      const tail = Math.exp(-2.8 * Math.max(0, over - 0.08) ** 1.35)
      sigma[i] = Math.max(0, sigma[i] * tail)
    }
  }
  // H¹-consistent reconstruction: 2-pass 3-point smoother (matches Python twin).
  if (scales.mode === 'compression') {
    for (let pass = 0; pass < 2; pass += 1) {
      const nxt = sigma.slice()
      for (let i = 1; i < N_GRID - 1; i += 1) {
        nxt[i] = 0.25 * sigma[i - 1] + 0.5 * sigma[i] + 0.25 * sigma[i + 1]
      }
      for (let i = 0; i < N_GRID; i += 1) sigma[i] = nxt[i]
    }
  }
  sigma[0] = 0
  const aleatoric = softplus(y[y.length - 1]) * scales.fRef * W.physics.aleatoric_amp
  return { sigma, damage, aleatoric }
}

function lerpCurve(curve: number[], s: number): number {
  if (s <= 0) return curve[0]
  if (s >= 1) return curve[N_GRID - 1]
  const pos = s * (N_GRID - 1)
  const i = Math.min(N_GRID - 2, Math.floor(pos))
  const t = pos - i
  return curve[i] * (1 - t) + curve[i + 1] * t
}

function modeBlock(mode: 'compression' | 'tension'): ModeBlock {
  return mode === 'tension' ? W.tension : W.compression
}

function ensembleCurves(
  input: SurrogateInput,
  scales: { E0: number; fRef: number; epsMax: number; mode?: 'compression' | 'tension' },
): { sigma: number[]; sigmaLow: number[]; sigmaHigh: number[]; damage: number[] } {
  const x = encodeStatic(input)
  const block = modeBlock(input.mode)
  const sigs: number[][] = []
  const dmgs: number[][] = []
  let aleatoricSum = 0
  const scalesWithMode = { ...scales, mode: input.mode }

  for (const member of block.members) {
    const y = forwardMember(member, x)
    const curve = predictCurve(y, scalesWithMode)
    sigs.push(curve.sigma)
    dmgs.push(curve.damage)
    aleatoricSum += curve.aleatoric
  }

  const n = block.members.length
  const mean = new Array(N_GRID)
  const lo = new Array(N_GRID)
  const hi = new Array(N_GRID)
  const dMean = new Array(N_GRID)
  const al = aleatoricSum / n
  const T = block.uq_temperature

  for (let i = 0; i < N_GRID; i += 1) {
    let m = 0
    let md = 0
    for (let k = 0; k < n; k += 1) {
      m += sigs[k][i]
      md += dmgs[k][i]
    }
    m /= n
    md /= n
    let varSum = 0
    for (let k = 0; k < n; k += 1) varSum += (sigs[k][i] - m) ** 2
    const ep = Math.sqrt(varSum / n)
    const std = T * Math.sqrt(ep * ep + al * al)
    mean[i] = m
    lo[i] = Math.max(0, m - 1.96 * std)
    hi[i] = m + 1.96 * std
    dMean[i] = md
  }
  mean[0] = 0
  lo[0] = 0
  hi[0] = 0
  dMean[0] = 0
  return { sigma: mean, sigmaLow: lo, sigmaHigh: hi, damage: dMean }
}

/** Stateful path tracker; curve evaluation itself is dt-invariant. */
export class MesoPinnEnsemble {
  private ae = 0
  private lastS = 0
  private lastDamage = 0

  reset(): void {
    this.ae = 0
    this.lastS = 0
    this.lastDamage = 0
  }

  evaluate(input: SurrogateInput): SurrogateStepResult {
    const t0 = performance.now()
    const scales = physicsScales(input)
    const curves = ensembleCurves(input, scales)

    const s = Math.min(1, Math.max(0, input.eps / scales.epsMax))
    const sigma = input.eps <= 1e-15 ? 0 : lerpCurve(curves.sigma, s)
    const sigmaLow = input.eps <= 1e-15 ? 0 : lerpCurve(curves.sigmaLow, s)
    const sigmaHigh = input.eps <= 1e-15 ? 0 : Math.max(lerpCurve(curves.sigmaHigh, s), sigma)
    const damage = input.eps <= 1e-15 ? 0 : lerpCurve(curves.damage, s)

    const violations: string[] = []
    if (input.eps <= 1e-15 && Math.abs(sigma) > 1e-6) violations.push('sigma0')
    if (s + 1e-12 >= this.lastS && damage + 1e-9 < this.lastDamage) violations.push('dD')

    if (s + 1e-12 >= this.lastS) {
      this.ae += 40 * Math.max(0, damage - this.lastDamage) * (0.5 + s)
      this.lastS = s
      this.lastDamage = damage
    }

    const nu = input.mode === 'compression' ? 0.2 + 0.25 * damage : -0.05
    const inferenceMs = performance.now() - t0

    return {
      sigma,
      sigmaLow,
      sigmaHigh,
      damage,
      epsT: nu * input.eps,
      aeEnergy: this.ae,
      inferenceMs,
      uqWidth: Math.max(0, sigmaHigh - sigmaLow),
      guardrailPass: violations.length === 0,
      violations,
    }
  }

  /** Full-grid prediction for parity tests (matches Python ensemble_predict). */
  predictGrid(input: Omit<SurrogateInput, 'eps'>): {
    eps: number[]
    sigma: number[]
    sigmaLow: number[]
    sigmaHigh: number[]
    damage: number[]
  } {
    const scales = physicsScales(input)
    const curves = ensembleCurves({ ...input, eps: 0 }, scales)
    return {
      eps: S_GRID.map((s) => s * scales.epsMax),
      sigma: curves.sigma,
      sigmaLow: curves.sigmaLow,
      sigmaHigh: curves.sigmaHigh,
      damage: curves.damage,
    }
  }
}

export const defaultMesoParams = (): MesoStructureParams => ({
  phiAgg: 0.35,
  alphaItz: 0.65,
})

export function ensembleSize(mode: 'compression' | 'tension' = 'compression'): number {
  return modeBlock(mode).members.length
}
