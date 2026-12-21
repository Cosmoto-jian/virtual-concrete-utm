import type { ConstitutiveMemory, MaterialState, ModelId } from './types'
import { clamp } from './types'

export function createMemory(): ConstitutiveMemory {
  return {
    eps: 0,
    epsMax: 0,
    sigma: 0,
    damageC: 0,
    damageT: 0,
    damage: 0,
    plasticStrain: 0,
    elasticStrain: 0,
    unloading: false,
    unloadOriginEps: 0,
    unloadOriginSigma: 0,
    dissipatedEnergy: 0,
    aeEnergy: 0,
    aeHits: 0,
    cmodMm: 0,
  }
}

/** Guo Zhenhai / GB 50010 normalized uniaxial compression. y = σ/fc, x = ε/εc0. */
export function guoNormalized(x: number, alphaA: number, alphaD: number): number {
  if (x <= 0) return 0
  if (x <= 1) {
    return alphaA * x + (3 - 2 * alphaA) * x * x + (alphaA - 2) * x * x * x
  }
  const dx = x - 1
  return x / (alphaD * dx * dx + x)
}

export function popovicsN(Ec: number, fPeak: number, epsC0: number): number {
  const secant = fPeak / epsC0
  const denom = Ec - secant
  if (denom <= 1) return 2
  return Ec / denom
}

export function thorenfeldtK(fPeak: number, x: number): number {
  if (x <= 1) return 1
  return 0.67 + fPeak / 62
}

export function popovicsNormalized(x: number, n: number, fPeak: number): number {
  if (x <= 0) return 0
  const k = thorenfeldtK(fPeak, x)
  const nk = n * k
  return (n * x) / (n - 1 + x ** nk)
}

export function cdpNormalized(
  x: number,
  Ec: number,
  fPeak: number,
  epsC0: number,
  alphaD: number,
): { y: number; damage: number } {
  if (x <= 0) return { y: 0, damage: 0 }
  const rho = fPeak / (Ec * epsC0)
  const n = (Ec * epsC0) / (Ec * epsC0 - fPeak)
  let damage: number
  if (x <= 1) {
    damage = 1 - (rho * n) / (n - 1 + x ** n)
  } else {
    damage = 1 - rho / (alphaD * (x - 1) * (x - 1) + x)
  }
  damage = clamp(damage, 0, 0.999)
  const sigma = (1 - damage) * Ec * (x * epsC0)
  return { y: sigma / fPeak, damage }
}

/**
 * Hermite ascending branch with initial tangent Ec, peaking at fPeak @ epsC0.
 * Uses prism fc for elastic consistency; structural fPeak may be higher (cube confinement).
 */
function hermiteAscending(material: MaterialState, eps: number, fPeak: number): number {
  const elasticEnd = Math.min(material.epsC0 * 0.35, (0.32 * material.fc) / material.Ec)
  if (eps <= elasticEnd) return material.Ec * eps
  const span = Math.max(1e-9, material.epsC0 - elasticEnd)
  const t = Math.min(1, (eps - elasticEnd) / span)
  const t2 = t * t
  const t3 = t2 * t
  const s0 = material.Ec * elasticEnd
  const s1 = fPeak
  const m0 = material.Ec * span
  const m1 = 0
  return (2 * t3 - 3 * t2 + 1) * s0 + (t3 - 2 * t2 + t) * m0 + (-2 * t3 + 3 * t2) * s1 + (t3 - t2) * m1
}

export function envelopeNormalized(material: MaterialState, x: number): number {
  if (material.model === 'guo') {
    return guoNormalized(x, material.alphaA, material.alphaD)
  }
  if (material.model === 'popovics') {
    const n = popovicsN(material.Ec, material.fc, material.epsC0)
    return popovicsNormalized(x, n, material.fc)
  }
  return cdpNormalized(x, material.Ec, material.fc, material.epsC0, material.alphaD).y
}

/** Compression envelope using structural peak fPeak while elastic tangent stays Ec. */
export function envelopeStress(material: MaterialState, eps: number): number {
  if (eps <= 0) return 0
  if (eps < material.epsC0) return hermiteAscending(material, eps, material.fPeak)
  const x = eps / material.epsC0
  // Post-peak: descend from structural peak with Guo/Popovics/CDP shape on prism fc.
  const y = envelopeNormalized(material, x)
  // Scale so y(1)=1 maps to fPeak; descending uses alphaD of the grade.
  return y * material.fPeak
}

/**
 * Hordijk / Cornelissen exponential softening in crack opening.
 * σ/ft = (1+(c1 w/wc)³) e^{-c2 w/wc} − (w/wc)(1+c1³)e^{-c2}, with c1=3, c2=6.93.
 */
export function hordijkSoftening(wOverWc: number): number {
  const c1 = 3
  const c2 = 6.93
  const x = Math.max(0, wOverWc)
  if (x >= 1) return 0
  return (1 + (c1 * x) ** 3) * Math.exp(-c2 * x) - x * (1 + c1 ** 3) * Math.exp(-c2)
}

/** Critical crack opening wc from Gf and ft: ∫σ dw = Gf ⇒ wc = 5.14 Gf / ft (Hordijk). */
export function criticalOpeningMm(Gf: number, ft: number): number {
  if (ft <= 1e-9) return 0.2
  return (5.14 * Gf) / ft
}

/**
 * Uniaxial tension envelope. Pre-peak linear to ft at εt0 = ft/Ec.
 * Post-peak: crack opening w = (ε − εt0)·Lg mapped through Hordijk, energy = Gf.
 */
export function tensionEnvelope(material: MaterialState, eps: number): number {
  if (eps <= 0) return 0
  const ft = material.ft
  const epsT0 = material.epsT0
  if (eps <= epsT0) return material.Ec * eps
  const w = (eps - epsT0) * material.Lg
  const wc = criticalOpeningMm(material.Gf, ft)
  return Math.max(0, ft * hordijkSoftening(w / Math.max(wc, 1e-9)))
}

export function initialModulus(material: MaterialState): number {
  return material.Ec
}

/**
 * Stiffness damage D so that σ = (1−D) E0 (ε − εp) on the envelope with εp > 0.
 * Using D = 1 − √(σ/(E0 ε)) yields Eur = (1−D)E0 strictly above the secant,
 * leaving a positive irreversible plastic strain.
 */
export function damageFromEnvelope(material: MaterialState, eps: number): number {
  if (eps <= 1e-10) return 0
  const sigma = envelopeStress(material, eps)
  const E0 = initialModulus(material)
  const ratio = clamp(sigma / (E0 * eps), 1e-9, 1)
  return clamp(1 - Math.sqrt(ratio), 0, 0.999)
}

export function tensionDamageFromEnvelope(material: MaterialState, eps: number): number {
  if (eps <= 1e-10) return 0
  const sigma = tensionEnvelope(material, eps)
  const E0 = initialModulus(material)
  const ratio = clamp(sigma / (E0 * eps), 1e-9, 1)
  return clamp(1 - Math.sqrt(ratio), 0, 0.999)
}

/** Secant damage 1 − σ/(E0 ε), useful for energy bookkeeping. */
export function secantDamageFromEnvelope(material: MaterialState, eps: number, tension = false): number {
  if (eps <= 1e-10) return 0
  const sigma = tension ? tensionEnvelope(material, eps) : envelopeStress(material, eps)
  return clamp(1 - sigma / (initialModulus(material) * eps), 0, 0.999)
}

/** Unloading modulus is exactly (1 − D) E0. */
export function unloadingModulus(material: MaterialState, damage: number): number {
  return initialModulus(material) * (1 - clamp(damage, 0, 0.999))
}

/**
 * Plastic strain from σ = (1−D) E0 (ε − εp) on the envelope point:
 * εp = ε − σ / ((1−D) E0).
 */
export function plasticStrainAt(material: MaterialState, epsMax: number, damage: number): number {
  if (epsMax <= 0) return 0
  const sigma = envelopeStress(material, epsMax)
  const Eur = Math.max(unloadingModulus(material, damage), 1)
  return Math.max(0, epsMax - sigma / Eur)
}

export function tensionPlasticStrainAt(material: MaterialState, epsMax: number, damage: number): number {
  if (epsMax <= 0) return 0
  const sigma = tensionEnvelope(material, epsMax)
  const Eur = Math.max(unloadingModulus(material, damage), 1)
  return Math.max(0, epsMax - sigma / Eur)
}

export function secantModulus(material: MaterialState, eps: number, sigma: number): number {
  if (Math.abs(eps) <= 1e-10) return initialModulus(material)
  return Math.abs(sigma / eps)
}

/** Legacy alias used by a few call sites; compressive D maps 1:1 now. */
export function stiffnessDamage(damage: number): number {
  return clamp(damage, 0, 0.999)
}

function aeFromDissipation(dPsi: number, rng: () => number): { energy: number; hits: number } {
  if (dPsi <= 1e-12) return { energy: 0, hits: 0 }
  const energy = dPsi * 1e3
  const hits = dPsi > 2e-5 && rng() > 0.55 ? 1 + Math.floor(rng() * 3) : dPsi > 5e-6 ? 1 : 0
  return { energy, hits }
}

/**
 * Drive a compression-positive point with thermodynamic elastoplastic damage.
 * σ = (1−D) E0 (ε − εp), Ḋ ≥ 0, unloading on (1−D)E0.
 */
export function stepConstitutive(
  material: MaterialState,
  memory: ConstitutiveMemory,
  epsTarget: number,
  opts?: { tension?: boolean; rng?: () => number },
): ConstitutiveMemory {
  const tension = opts?.tension === true
  const rng = opts?.rng ?? (() => 0.5)
  const eps = Math.max(0, epsTarget)
  const next: ConstitutiveMemory = { ...memory, eps }

  const onEnvelope = eps >= memory.epsMax - 1e-12
  if (onEnvelope) {
    const sigma = tension ? tensionEnvelope(material, eps) : envelopeStress(material, eps)
    const damage = tension
      ? Math.max(memory.damageT, tensionDamageFromEnvelope(material, eps))
      : Math.max(memory.damageC, damageFromEnvelope(material, eps))
    const plastic = tension
      ? tensionPlasticStrainAt(material, eps, damage)
      : plasticStrainAt(material, eps, damage)
    const elastic = Math.max(0, eps - plastic)
    const dD = Math.max(0, damage - (tension ? memory.damageT : memory.damageC))
    const dPsi = 0.5 * material.Ec * elastic * elastic * dD
    const ae = aeFromDissipation(dPsi, rng)

    next.epsMax = eps
    next.sigma = sigma
    if (tension) {
      next.damageT = damage
      next.damage = damage
    } else {
      next.damageC = damage
      next.damage = damage
    }
    next.plasticStrain = plastic
    next.elasticStrain = elastic
    next.unloading = false
    next.unloadOriginEps = eps
    next.unloadOriginSigma = sigma
    next.dissipatedEnergy = memory.dissipatedEnergy + dPsi
    next.aeEnergy = memory.aeEnergy + ae.energy
    next.aeHits = memory.aeHits + ae.hits
    if (tension && eps > material.epsT0) {
      next.cmodMm = (eps - material.epsT0) * material.Lg
    }
    return next
  }

  // Unilateral crack closure: compression recovers tensile damage contribution to stiffness.
  const activeDamage = tension
    ? memory.damageT
    : memory.damageC * 0.85 + memory.damageT * 0.15 * (1 - 0.9)
  const Eur = unloadingModulus(material, activeDamage)
  const plastic = memory.plasticStrain
  let sigma = Eur * (eps - plastic)
  if (sigma < 0) sigma = 0

  const envelope = tension ? tensionEnvelope(material, eps) : envelopeStress(material, eps)
  if (sigma > envelope && eps > plastic) sigma = envelope

  next.sigma = sigma
  next.damage = tension ? memory.damageT : memory.damageC
  next.damageC = memory.damageC
  next.damageT = memory.damageT
  next.plasticStrain = plastic
  next.elasticStrain = Math.max(0, eps - plastic)
  next.unloading = sigma < memory.sigma - 1e-8 || eps < memory.eps - 1e-12
  if (!memory.unloading && next.unloading) {
    next.unloadOriginEps = memory.eps
    next.unloadOriginSigma = memory.sigma
  }
  next.dissipatedEnergy = memory.dissipatedEnergy
  next.aeEnergy = memory.aeEnergy
  next.aeHits = memory.aeHits
  next.cmodMm = memory.cmodMm
  return next
}

export function strainAtStressAscending(material: MaterialState, sigma: number): number | null {
  if (sigma <= 0) return 0
  if (sigma >= material.fPeak - 1e-6) return material.epsC0
  let lo = 0
  let hi = material.epsC0
  for (let i = 0; i < 40; i += 1) {
    const mid = 0.5 * (lo + hi)
    if (envelopeStress(material, mid) < sigma) lo = mid
    else hi = mid
  }
  return 0.5 * (lo + hi)
}

export function tensionStrainAtStress(material: MaterialState, sigma: number): number | null {
  if (sigma <= 0) return 0
  if (sigma >= material.ft - 1e-6) return material.epsT0
  return sigma / material.Ec
}

/** Specimen tangent stiffness Ks (kN/mm) from current σ–ε slope and area. */
export function specimenTangentKNPerMm(
  material: MaterialState,
  eps: number,
  areaMm2: number,
  tension = false,
): number {
  const dEps = Math.max(2e-6, material.epsC0 * 0.002)
  const s1 = tension ? tensionEnvelope(material, Math.max(0, eps)) : envelopeStress(material, Math.max(0, eps))
  const s2 = tension
    ? tensionEnvelope(material, Math.max(0, eps) + dEps)
    : envelopeStress(material, Math.max(0, eps) + dEps)
  const dSigma = (s2 - s1) / dEps
  // Ks = (dσ/dε) · A / L ; L ≈ sizeMm for cubes, use Lg for tension gauge.
  const L = tension ? material.Lg : material.sizeMm
  return (dSigma * areaMm2) / Math.max(L, 1) / 1000
}

export function modelLabel(model: ModelId): { zh: string; en: string } {
  if (model === 'guo') return { zh: 'GB 50010 过镇海', en: 'GB 50010 Guo Zhenhai' }
  if (model === 'popovics') return { zh: 'Popovics / Thorenfeldt', en: 'Popovics / Thorenfeldt' }
  return { zh: '混凝土损伤塑性 CDP', en: 'CDP-like damaged plasticity' }
}
