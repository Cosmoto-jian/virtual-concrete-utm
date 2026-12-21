/**
 * Live snap-back stability indicator Π = K_m / K_{m,crit}.
 * Uses the same consecutive forward-difference stencil as snapback.ts.
 */
import { criticalFrameStiffness, type SnapbackCurve } from './snapback'
import { specimenTangentKNPerMm } from './constitutive'
import type { MaterialState, SpecimenKind } from './types'
import { specimenAreaMm2 } from './types'

export interface StabilityState {
  /** Estimated critical frame stiffness [kN/mm] from history or local tangent. */
  KmCrit: number
  /** Π = K_m / K_m,crit (Infinity when KmCrit≈0). */
  pi: number
  /** True when K_m < K_m,crit (elastic recoil / snap-back risk). */
  elasticRecoilRisk: boolean
  /** Local specimen tangent stiffness [kN/mm] (negative post-peak). */
  KsLocal: number
  source: 'history' | 'local_tangent' | 'none'
}

export interface DisplacementSplit {
  /** Specimen gauge (LVDT) shortening [mm] = ε_gauge · L_g. */
  specimenLvdtMm: number
  /** Frame elastic compliance [mm] = |F| / K_m. */
  frameComplianceMm: number
  /** Crosshead / actuator travel [mm] (includes contact gap + seating in engine). */
  crossheadMm: number
  /** Gauge strain (LVDT). */
  epsGauge: number
  /** Crosshead displacement expressed as strain on gauge length L. */
  epsCrosshead: number
}

export function displacementSplit(opts: {
  epsGauge: number
  gaugeLengthMm: number
  loadKN: number
  KmKNmm: number
  crossheadMm: number
}): DisplacementSplit {
  const specimenLvdtMm = Math.abs(opts.epsGauge) * opts.gaugeLengthMm
  const frameComplianceMm = Math.abs(opts.loadKN) / Math.max(opts.KmKNmm, 1e-9)
  const L = Math.max(opts.gaugeLengthMm, 1e-9)
  return {
    specimenLvdtMm,
    frameComplianceMm,
    crossheadMm: opts.crossheadMm,
    epsGauge: opts.epsGauge,
    epsCrosshead: opts.crossheadMm / L,
  }
}

export function estimateStability(opts: {
  history: Array<{ epsGauge: number; stressMPa: number }>
  material: MaterialState
  KmKNmm: number
  sizeMm: number
  specimenKind: SpecimenKind
  tension?: boolean
}): StabilityState {
  const area = specimenAreaMm2(opts.specimenKind, opts.sizeMm)
  const hist = opts.history
  if (hist.length >= 8) {
    const curve: SnapbackCurve = {
      eps: hist.map((h) => h.epsGauge),
      sigma: hist.map((h) => h.stressMPa),
    }
    const geom = { areaMm2: area, Lmm: opts.material.Lg }
    const { KmCrit } = criticalFrameStiffness(curve, geom)
    if (KmCrit > 1e-9) {
      return {
        KmCrit,
        pi: opts.KmKNmm / KmCrit,
        elasticRecoilRisk: opts.KmKNmm < KmCrit,
        KsLocal: -KmCrit,
        source: 'history',
      }
    }
  }

  const epsNow = hist.length ? hist[hist.length - 1].epsGauge : 0
  const ks = specimenTangentKNPerMm(opts.material, epsNow, area, opts.tension ?? false)
  if (ks < 0) {
    const KmCrit = -ks
    return {
      KmCrit,
      pi: opts.KmKNmm / KmCrit,
      elasticRecoilRisk: opts.KmKNmm < KmCrit,
      KsLocal: ks,
      source: 'local_tangent',
    }
  }
  return {
    KmCrit: 0,
    pi: Number.POSITIVE_INFINITY,
    elasticRecoilRisk: false,
    KsLocal: ks,
    source: 'none',
  }
}
