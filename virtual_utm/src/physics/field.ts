import { damageFromEnvelope, envelopeStress } from './constitutive'
import { createRng, lateralStrain } from './specimen'
import type { FailureMode, MaterialState } from './types'
import { clamp } from './types'

export const FIELD_N = 12

export interface SpatialField {
  n: number
  /** Local compressive stress, MPa, length n³, index = ix + n*(iy + n*iz), z axial. */
  stress: Float32Array
  damage: Float32Array
  lateral: Float32Array
  strength: Float32Array
  crack: Float32Array
}

function idx(n: number, ix: number, iy: number, iz: number): number {
  return ix + n * (iy + n * iz)
}

export function createField(material: MaterialState, n = FIELD_N): SpatialField {
  const count = n * n * n
  const strength = new Float32Array(count)
  const rng = createRng(material.seed ^ 0x9e3779b9)
  for (let i = 0; i < count; i += 1) {
    strength[i] = 0.9 + 0.2 * rng()
  }
  return {
    n,
    stress: new Float32Array(count),
    damage: new Float32Array(count),
    lateral: new Float32Array(count),
    strength,
    crack: new Float32Array(count),
  }
}

/**
 * End-platen friction confines a conical zone at each loaded face.
 * High μ → strong confinement near the platens (hourglass core).
 * Low μ → nearly uniform uniaxial stress and vertical splitting.
 */
export function confinementFactor(
  material: MaterialState,
  x: number,
  y: number,
  z: number,
): number {
  const mu = material.friction
  const endDist = Math.min(z, 1 - z)
  const radial = Math.hypot(x - 0.5, y - 0.5) / 0.5
  const cone = clamp(1 - endDist / 0.42, 0, 1)
  const core = clamp(1 - radial, 0, 1)
  return 1 + mu * 1.15 * cone * (0.35 + 0.65 * core)
}

export function updateField(
  field: SpatialField,
  material: MaterialState,
  epsA: number,
  sigmaGlobal: number,
  damageGlobal: number,
): void {
  const n = field.n
  const epsTGlobal = lateralStrain(material, epsA, sigmaGlobal)
  for (let iz = 0; iz < n; iz += 1) {
    const z = (iz + 0.5) / n
    for (let iy = 0; iy < n; iy += 1) {
      const y = (iy + 0.5) / n
      for (let ix = 0; ix < n; ix += 1) {
        const x = (ix + 0.5) / n
        const i = idx(n, ix, iy, iz)
        const conf = confinementFactor(material, x, y, z)
        const localPeak = material.fPeak * field.strength[i] * (0.92 + 0.08 * conf)
        const localMat = { ...material, fPeak: localPeak }
        const localSigma = Math.min(envelopeStress(localMat, epsA) * (sigmaGlobal > 0 ? 1 : 0), localPeak * 1.02)
        // Scale local stress so the volume average stays close to the global stress.
        const scaled = sigmaGlobal <= 0 ? 0 : localSigma * (0.85 + 0.15 * conf)
        const localDamage = Math.max(field.damage[i], damageFromEnvelope(localMat, epsA))
        const endDist = Math.min(z, 1 - z)
        const lateralRelease = material.friction < 0.12 ? 1 : 0.25 + 0.75 * clamp(endDist / 0.35, 0, 1)
        const lateral = epsTGlobal * lateralRelease * (1 + 0.8 * localDamage)
        const crackDrive =
          material.friction < 0.12
            ? localDamage * (0.55 + 0.45 * Math.abs(x - 0.5) * 2)
            : localDamage * clamp((endDist - 0.08) / 0.4, 0, 1) * (0.4 + 0.6 * Math.hypot(x - 0.5, y - 0.5) * 2)
        field.stress[i] = scaled
        field.damage[i] = Math.max(localDamage, damageGlobal * 0.15)
        field.lateral[i] = lateral
        field.crack[i] = clamp(crackDrive, 0, 1)
      }
    }
  }
}

export function sampleFaceDamage(field: SpatialField, face: 'front' | 'right', u: number, v: number): number {
  const n = field.n
  const iu = clamp(Math.floor(u * n), 0, n - 1)
  const iv = clamp(Math.floor(v * n), 0, n - 1)
  if (face === 'front') return field.damage[idx(n, iu, n - 1, iv)]
  return field.damage[idx(n, n - 1, iu, iv)]
}

export function dominantFailure(material: MaterialState, damage: number): FailureMode {
  if (damage < 0.4) return 'intact'
  return material.friction < 0.12 ? 'splitting' : 'hourglass'
}
