import { GRADES } from './grades'
import type {
  FailureMode,
  GradeId,
  MaterialState,
  ModelId,
  SpecimenKind,
  SpecimenSizeMm,
} from './types'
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

/** GB/T 50081 size conversion: measured × factor → 150 mm equivalent (cubes only). */
export function sizeConversionFactor(sizeMm: SpecimenSizeMm, grade: GradeId): number {
  void grade
  if (sizeMm === 150) return 1
  if (sizeMm === 100) return 0.95
  if (sizeMm === 200) return 1.05
  // Non-standard / cylinder diameters: no GB/T cube conversion.
  return 1
}

export function sizeStrengthFactor(sizeMm: SpecimenSizeMm): number {
  if (sizeMm === 100) return 1 / 0.95
  if (sizeMm === 200) return 1 / 1.05
  return 1
}

export function heterogeneityFactor(seed: number): number {
  const rng = createRng(seed)
  const z = gaussian(rng)
  return clamp(1 + 0.028 * z, 0.92, 1.08)
}

export function aspectRatioFor(kind: SpecimenKind, heightMm?: number, sizeMm?: number): number {
  if (heightMm != null && sizeMm != null && sizeMm > 0) return heightMm / sizeMm
  if (kind === 'cylinder' || kind === 'prism') return 2
  if (kind === 'dogbone') return 2.5
  if (kind === 'rilem_notched') return 4
  return 1
}

export function gaugeLengthMm(kind: SpecimenKind, sizeMm: number, heightMm?: number): number {
  if (kind === 'dogbone') return 80
  if (kind === 'rilem_notched') return sizeMm * 0.5
  if (kind === 'glued_prism') return sizeMm * 1.5
  if (kind === 'cylinder' || kind === 'prism') {
    const H = heightMm ?? sizeMm * 2
    return H * 0.5
  }
  return sizeMm
}

/**
 * Approximate ACI/GB elastic modulus from mean compressive strength [MPa].
 * Used when mix-predicted f_c overrides the discrete grade table.
 */
export function estimateEcFromFc(fcMPa: number): number {
  return clamp(4700 * Math.sqrt(Math.max(fcMPa, 1)), 18000, 45000)
}

export function buildMaterial(options: {
  grade: GradeId
  model: ModelId
  sizeMm: SpecimenSizeMm
  friction: number
  seed: number
  specimenKind?: SpecimenKind
  /** Optional cylinder/cube height [mm]; defaults from aspect ratio. */
  heightMm?: number
  /**
   * Optional laboratory compressive strength override [MPa] (e.g. Yeh mix predictor).
   * Treated as structural cube/cylinder strength before confinement split.
   */
  fcOverrideMPa?: number | null
}): MaterialState {
  const spec = GRADES[options.grade]
  const kind = options.specimenKind ?? 'cube'
  const aspect = aspectRatioFor(kind, options.heightMm, options.sizeMm)
  const hetero = heterogeneityFactor(options.seed)
  const dryRatio = spec.fcuMean / spec.fcMean

  let fc: number
  let Ec: number
  let epsC0: number
  let alphaD: number
  let ft: number
  let Gf: number
  let nu0: number

  if (options.fcOverrideMPa != null && options.fcOverrideMPa > 0) {
    // Override is interpreted as measured cube/cylinder strength; strip confinement
    // to recover an intrinsic uniaxial prism-like peak for the constitutive law.
    const confGuess =
      kind === 'cube'
        ? confinementFactor(options.friction, aspect, dryRatio)
        : confinementFactor(options.friction * 0.35, aspect, Math.min(1.15, dryRatio))
    const sizeF = kind === 'cube' ? sizeStrengthFactor(options.sizeMm) : 1
    const structural = options.fcOverrideMPa * hetero
    fc = structural / Math.max(confGuess * sizeF, 1e-6)
    Ec = estimateEcFromFc(fc)
    // Guo-like peak strain band ~1600–2200 με rising with strength
    epsC0 = clamp(0.0016 + 0.000012 * fc, 0.0015, 0.0024)
    alphaD = clamp(0.4 + 0.04 * fc, 0.4, 4.5)
    ft = 0.09 * fc * (0.97 + 0.06 * createRng(options.seed ^ 0xabc)())
    Gf = clamp(0.05 + 0.0015 * fc, 0.05, 0.2)
    nu0 = fc >= 60 ? 0.18 : 0.2
  } else {
    fc = spec.fcMean * hetero
    Ec = spec.Ec
    const rng0 = createRng(options.seed ^ 0x51f15e)
    epsC0 = spec.epsC0 * (0.99 + 0.02 * rng0())
    alphaD = spec.alphaD
    ft = spec.ftMean * (0.97 + 0.06 * createRng(options.seed ^ 0xabc)())
    Gf = spec.Gf
    nu0 = spec.nu0
  }

  const conf =
    kind === 'cube'
      ? confinementFactor(options.friction, aspect, dryRatio)
      : confinementFactor(options.friction * 0.35, aspect, Math.min(1.15, dryRatio))
  const sizeF = kind === 'cube' ? sizeStrengthFactor(options.sizeMm) : 1
  const fPeak = fc * conf * sizeF

  const rng = createRng(options.seed ^ 0x51f15e)
  if (options.fcOverrideMPa == null) {
    void rng
  } else {
    epsC0 *= 0.99 + 0.02 * rng()
  }
  const alphaA = clamp((Ec * epsC0) / fc, 1.05, 2.55)
  const Lg = gaugeLengthMm(kind, options.sizeMm, options.heightMm)
  const epsT0 = ft / Ec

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
    Gf,
    Lg,
    E0: Ec,
    alphaA,
    alphaD,
    nu0,
    Ec,
    confinement: conf,
    fcOverrideMPa: options.fcOverrideMPa ?? null,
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
