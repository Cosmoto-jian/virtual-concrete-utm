import { GRADES } from './grades'
import type { CubeSizeMm, FailureMode, GradeId, MaterialState, ModelId, SpecimenKind } from './types'
import { clamp } from './types'

/** Mulberry32 — deterministic specimen heterogeneity. */
export function createRng(seed: number): () => number {
  let t = seed >>> 0
  return () => {
    t += 0x6d2b79f5
    let r = Math.imul(t ^ (t >>> 15), 1 | t)
    r ^= r + Math.imul(r ^ (r >>> 7), 61 | r)
    return ((r ^ (r >>> 14)) >>> 0) / 4294967296
  }
}

export function gaussian(rng: () => number): number {
  const u = Math.max(1e-9, rng())
  const v = rng()
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v)
}

/**
 * End-platen friction confinement multiplier on apparent peak strength.
 * Intrinsic uniaxial law peaks at fc; dry steel platens on H/B=1 cubes raise
 * the structural peak toward the laboratory fcu/fc ratio (~1.25–1.43).
 * Lubricated PTFE (μ ≈ 0.02) recovers nearly pure uniaxial response (≈ 1.0).
 */
export function confinementFactor(mu: number, aspectRatio = 1, dryRatio = 1.32): number {
  const m = clamp(mu, 0, 0.6)
  const target = clamp(dryRatio, 1.2, 1.5)
  const aspectRelief = clamp((aspectRatio - 1) / 1.2, 0, 1)
  let base: number
  if (m <= 0.02) base = 1.0
  else if (m < 0.35) {
    const t = (m - 0.02) / (0.35 - 0.02)
    const s = t * t * (3 - 2 * t)
    base = 1.0 + (target - 1.0) * s
  } else {
    base = target + 0.03 * ((m - 0.35) / 0.25)
  }
  return 1 + (base - 1) * (1 - 0.85 * aspectRelief)
}

/** Relative strength factor vs dry steel platens (for legacy tests). */
export function frictionStrengthFactor(mu: number): number {
  const dry = confinementFactor(0.4, 1, 1.32)
  const wet = confinementFactor(mu, 1, 1.32)
  return wet / dry
}

export function failureModeFromFriction(mu: number, damage: number, tension = false): FailureMode {
  if (tension) return damage < 0.25 ? 'intact' : 'tensile_crack'
  if (damage < 0.35) return 'intact'
  return mu < 0.12 ? 'splitting' : 'hourglass'
}

/** GB/T 50081 size conversion: measured × factor → 150 mm equivalent. */
export function sizeConversionFactor(sizeMm: CubeSizeMm, grade: GradeId): number {
  if (sizeMm === 150) return 1
  if (sizeMm === 100) return 0.95
  void grade
  return 1.05
}

export function sizeStrengthFactor(sizeMm: CubeSizeMm): number {
  if (sizeMm === 100) return 1 / 0.95
  if (sizeMm === 200) return 1 / 1.05
  return 1
}

export function heterogeneityFactor(seed: number): number {
  const rng = createRng(seed)
  const z = gaussian(rng)
  return clamp(1 + 0.028 * z, 0.92, 1.08)
}

export function aspectRatioFor(kind: SpecimenKind): number {
  if (kind === 'cylinder' || kind === 'prism') return 2
  if (kind === 'dogbone') return 2.5
  if (kind === 'rilem_notched') return 4
  return 1
}

export function gaugeLengthMm(kind: SpecimenKind, sizeMm: number): number {
  if (kind === 'dogbone') return 80
  if (kind === 'rilem_notched') return sizeMm * 0.5
  if (kind === 'glued_prism') return sizeMm * 1.5
  if (kind === 'cylinder' || kind === 'prism') return sizeMm * 2 * 0.5
  return sizeMm
}

export function buildMaterial(options: {
  grade: GradeId
  model: ModelId
  sizeMm: CubeSizeMm
  friction: number
  seed: number
  specimenKind?: SpecimenKind
}): MaterialState {
  const spec = GRADES[options.grade]
  const kind = options.specimenKind ?? 'cube'
  const aspect = aspectRatioFor(kind)
  const hetero = heterogeneityFactor(options.seed)
  // Intrinsic uniaxial prism strength — constitutive law basis.
  const fc = spec.fcMean * hetero
  const dryRatio = spec.fcuMean / spec.fcMean
  const conf =
    kind === 'cube'
      ? confinementFactor(options.friction, aspect, dryRatio)
      : confinementFactor(options.friction * 0.35, aspect, Math.min(1.15, dryRatio))
  const sizeF = kind === 'cube' ? sizeStrengthFactor(options.sizeMm) : 1
  // Structural peak as measured by the load cell on this specimen geometry.
  const fPeak = fc * conf * sizeF
  const ft = spec.ftMean * (0.97 + 0.06 * createRng(options.seed ^ 0xabc)())

  const rng = createRng(options.seed ^ 0x51f15e)
  const epsC0 = spec.epsC0 * (0.99 + 0.02 * rng())
  // αa from prism fc so Ec and εc0 stay consistent for every grade including C80.
  const alphaA = clamp((spec.Ec * epsC0) / fc, 1.05, 2.55)
  const Lg = gaugeLengthMm(kind, options.sizeMm)
  const epsT0 = ft / spec.Ec

  return {
    grade: options.grade,
    model: options.model,
    sizeMm: options.sizeMm,
    friction: options.friction,
    seed: options.seed,
    specimenKind: kind,
    aspectRatio: aspect,
    fc,
    fPeak,
    ft,
    epsC0,
    epsT0,
    Gf: spec.Gf,
    Lg,
    E0: spec.Ec,
    alphaA,
    alphaD: spec.alphaD,
    nu0: spec.nu0,
    Ec: spec.Ec,
    confinement: conf,
  }
}

/**
 * C¹-smooth secant Poisson / dilatancy law.
 * Compaction → dilation reversal near 0.75–0.85 fPeak with continuous derivative.
 */
export function poissonRatio(material: MaterialState, eps: number, stressRatio: number): number {
  const x = material.epsC0 > 0 ? eps / material.epsC0 : 0
  const nu0 = material.nu0
  if (x <= 0) return nu0
  // Logistic centred near 0.82 fPeak so εv reversal lands in the 75–85% band.
  const centre = 0.84
  const k = 16
  const s = 1 / (1 + Math.exp(-k * (stressRatio - centre)))
  const nuPeak = 0.46
  const nuPost = 0.68
  let nu = nu0 + (nuPeak - nu0) * s
  if (x > 1) {
    const t = 1 - Math.exp(-(x - 1) * 1.4)
    nu = nu + (nuPost - nu) * t
  }
  const restraint = clamp((material.friction - 0.02) / 0.4, 0, 1)
  nu *= 1 - 0.04 * restraint
  return nu
}

/** Analytic derivative dν/d(stressRatio) for C¹ checks (logistic branch). */
export function poissonRatioDerivative(stressRatio: number): number {
  const centre = 0.84
  const k = 16
  const e = Math.exp(-k * (stressRatio - centre))
  const s = 1 / (1 + e)
  const nu0 = 0.2
  const nuPeak = 0.46
  return (nuPeak - nu0) * k * e * s * s
}

/** Lateral strain, expansion positive. */
export function lateralStrain(material: MaterialState, epsA: number, sigma: number): number {
  if (epsA <= 0) return 0
  const ratio = material.fPeak > 0 ? clamp(sigma / material.fPeak, 0, 1.2) : 0
  return poissonRatio(material, epsA, Math.min(ratio, 1)) * epsA
}

export function lateralStrainSigned(epsTExpansion: number): number {
  return -epsTExpansion
}

/** εv = εa + 2 εt with compression-positive strains. Compaction > 0, dilation < 0. */
export function volumetricStrain(epsA: number, epsTExpansion: number): number {
  return epsA + 2 * lateralStrainSigned(epsTExpansion)
}

/** Platen seating: soft toe as micro-asperities close. */
export function seatingMaterialStrain(platenStrain: number, seatStrain = 5.2e-5): number {
  if (platenStrain <= 0) return 0
  const closed = seatStrain * (1 - Math.exp(-platenStrain / (seatStrain * 0.9)))
  return Math.max(0, platenStrain - closed)
}

export function platenStrainFromMaterial(materialStrain: number, seatStrain = 5.2e-5): number {
  let platen = Math.max(0, materialStrain) + seatStrain
  for (let i = 0; i < 10; i += 1) {
    const mat = seatingMaterialStrain(platen, seatStrain)
    platen += materialStrain - mat
  }
  return Math.max(0, platen)
}

/**
 * Tension eccentricity strength reduction.
 * σ_max = σ0 (1 + 6e/b) ⇒ apparent mean strength drops as ft / (1 + 6e/b).
 */
export function eccentricityStrengthFactor(eccentricityMm: number, widthMm: number): number {
  const e = Math.max(0, eccentricityMm)
  const b = Math.max(widthMm, 1)
  return 1 / (1 + (6 * e) / b)
}
