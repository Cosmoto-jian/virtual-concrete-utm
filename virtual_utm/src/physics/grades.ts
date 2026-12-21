import type { FrameId, FrameSpec, GradeId, GradeSpec, GuoParams } from './types'

/**
 * GB 50010 Guo table indexed by prism compressive strength (N/mm²).
 * Peak strain and αd increase with strength; αa falls.
 */
const GUO_TABLE: Array<{ fc: number } & GuoParams> = [
  { fc: 15, epsC0: 1370e-6, alphaA: 2.21, alphaD: 0.41 },
  { fc: 20, epsC0: 1470e-6, alphaA: 2.15, alphaD: 0.74 },
  { fc: 25, epsC0: 1560e-6, alphaA: 2.09, alphaD: 1.06 },
  { fc: 30, epsC0: 1640e-6, alphaA: 2.03, alphaD: 1.36 },
  { fc: 35, epsC0: 1720e-6, alphaA: 1.96, alphaD: 1.65 },
  { fc: 40, epsC0: 1790e-6, alphaA: 1.9, alphaD: 1.94 },
  { fc: 45, epsC0: 1850e-6, alphaA: 1.84, alphaD: 2.21 },
  { fc: 50, epsC0: 1920e-6, alphaA: 1.78, alphaD: 2.48 },
  { fc: 55, epsC0: 1980e-6, alphaA: 1.71, alphaD: 2.74 },
  { fc: 60, epsC0: 2030e-6, alphaA: 1.65, alphaD: 3.0 },
]

function interpolateGuo(fc: number): GuoParams {
  if (fc <= GUO_TABLE[0].fc) {
    const a = GUO_TABLE[0]
    const b = GUO_TABLE[1]
    const t = (fc - a.fc) / (b.fc - a.fc)
    return {
      epsC0: a.epsC0 + (b.epsC0 - a.epsC0) * t,
      alphaA: a.alphaA + (b.alphaA - a.alphaA) * t,
      alphaD: a.alphaD + (b.alphaD - a.alphaD) * t,
    }
  }
  for (let i = 0; i < GUO_TABLE.length - 1; i += 1) {
    const a = GUO_TABLE[i]
    const b = GUO_TABLE[i + 1]
    if (fc <= b.fc) {
      const t = (fc - a.fc) / (b.fc - a.fc)
      return {
        epsC0: a.epsC0 + (b.epsC0 - a.epsC0) * t,
        alphaA: a.alphaA + (b.alphaA - a.alphaA) * t,
        alphaD: a.alphaD + (b.alphaD - a.alphaD) * t,
      }
    }
  }
  const last = GUO_TABLE[GUO_TABLE.length - 1]
  const prev = GUO_TABLE[GUO_TABLE.length - 2]
  const t = Math.min(1.5, (fc - last.fc) / Math.max(1, last.fc - prev.fc))
  return {
    epsC0: last.epsC0 + (last.epsC0 - prev.epsC0) * t * 0.35,
    alphaA: Math.max(1.2, last.alphaA - 0.08 * t),
    alphaD: last.alphaD + 0.45 * t,
  }
}

interface GradeBase {
  id: GradeId
  fcuK: number
  fck: number
  fc: number
  Ec: number
  fcuMean: number
  /** Laboratory mean prism strength — constitutive peak basis. */
  fcMean: number
  nu0: number
  Gf: number
}

/**
 * Prism mean strengths keep Ec × εc0 / fcMean ≥ ~1.05 so Guo ascending
 * parameters stay physically consistent for every grade including C80.
 * Cube mean strengths remain higher (end-friction confinement).
 */
const BASE: GradeBase[] = [
  { id: 'C20', fcuK: 20, fck: 13.4, fc: 9.6, Ec: 25500, fcuMean: 26.5, fcMean: 20.5, nu0: 0.2, Gf: 0.07 },
  { id: 'C30', fcuK: 30, fck: 20.1, fc: 14.3, Ec: 30000, fcuMean: 37.2, fcMean: 28.5, nu0: 0.2, Gf: 0.085 },
  { id: 'C40', fcuK: 40, fck: 26.8, fc: 19.1, Ec: 32500, fcuMean: 47.6, fcMean: 36.5, nu0: 0.2, Gf: 0.1 },
  { id: 'C50', fcuK: 50, fck: 32.4, fc: 23.1, Ec: 34500, fcuMean: 57.4, fcMean: 43.5, nu0: 0.2, Gf: 0.11 },
  { id: 'C60', fcuK: 60, fck: 38.5, fc: 27.5, Ec: 36000, fcuMean: 67.8, fcMean: 50.5, nu0: 0.2, Gf: 0.12 },
  { id: 'C80', fcuK: 80, fck: 50.2, fc: 35.9, Ec: 38000, fcuMean: 88.5, fcMean: 62.0, nu0: 0.18, Gf: 0.14 },
]

/** Uniaxial prism / cylinder peak strain band 1600–2200 με, rising with grade. */
export const PRISM_PEAK_STRAIN: Record<GradeId, number> = {
  C20: 0.00172,
  C30: 0.00188,
  C40: 0.00198,
  C50: 0.00206,
  C60: 0.00214,
  C80: 0.0022,
}

/** @deprecated alias kept for tests / older call sites */
export const CUBE_PEAK_STRAIN = PRISM_PEAK_STRAIN

export const GRADES: Record<GradeId, GradeSpec> = Object.fromEntries(
  BASE.map((grade) => {
    const guo = interpolateGuo(grade.fcMean)
    const ftMean = 0.09 * grade.fcMean
    const spec: GradeSpec = {
      ...grade,
      ...guo,
      ftMean,
      epsC0: PRISM_PEAK_STRAIN[grade.id],
      density: 2400,
    }
    return [grade.id, spec]
  }),
) as Record<GradeId, GradeSpec>

export const GRADE_IDS: GradeId[] = ['C20', 'C30', 'C40', 'C50', 'C60', 'C80']

export const FRAMES: Record<FrameId, FrameSpec> = {
  yaw2000: { id: 'yaw2000', name: 'YAW-2000D', capacityKN: 2000, KmKNmm: 800, supportsTension: false },
  yaw3000: { id: 'yaw3000', name: 'YAW-3000D', capacityKN: 3000, KmKNmm: 1200, supportsTension: false },
  utm300: { id: 'utm300', name: 'UTM-300T', capacityKN: 300, KmKNmm: 450, supportsTension: true },
}

export const FRAME_IDS: FrameId[] = ['yaw2000', 'yaw3000', 'utm300']

export function standardStressRate(grade: GradeId): { min: number; max: number; nominal: number } {
  if (grade === 'C20') return { min: 0.3, max: 0.5, nominal: 0.4 }
  if (grade === 'C30' || grade === 'C40' || grade === 'C50') return { min: 0.5, max: 0.8, nominal: 0.6 }
  return { min: 0.8, max: 1.0, nominal: 0.9 }
}

export function guoInitialModulus(fPeak: number, epsC0: number, alphaA: number): number {
  return (alphaA * fPeak) / epsC0
}

/** Typical cube / prism strength ratio under dry steel platens (μ ≈ 0.35, H/B = 1). */
export function cubeToPrismRatio(grade: GradeId): number {
  const g = GRADES[grade]
  return g.fcuMean / g.fcMean
}
