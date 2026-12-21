/**
 * Series-spring snap-back criterion (Bažant & Cedolin 1991; Rokugo et al. 1986).
 *
 * Specimen (A [mm²], L [mm]) in series with frame stiffness K_m [kN/mm]:
 *   δ_tot(ε_s) = L ε_s + A σ(ε_s) / (1000 K_m)     [mm]
 *
 * Forward-difference specimen tangent on post-peak softening segments:
 *   K_s,i = (A/L) · (σ_{i+1}−σ_i)/(ε_{i+1}−ε_i) / 1000     [kN/mm]
 *
 * Critical frame stiffness:
 *   K_m,crit = max_{i: ε_i ≥ ε_peak, K_s,i < 0} |K_s,i|
 *
 * Algebraic snap-back:  K_m < K_m,crit
 * Geometric snap-back:  min_i Δδ_tot,i < 0
 * With the SAME forward stencil these two statements are equivalent.
 */

export interface SnapbackCurve {
  eps: number[]
  sigma: number[]
}

export interface SnapbackGeometry {
  /** Cross-section area [mm²] */
  areaMm2: number
  /** Gauge / specimen length [mm] */
  Lmm: number
}

export interface SnapbackAnalysis {
  epsPeak: number
  peakIdx: number
  /** Critical frame stiffness [kN/mm]; 0 if no post-peak softening segment. */
  KmCrit: number
  /** Forward-difference K_s on consecutive pairs [kN/mm] (NaN pre-peak / non-softening). */
  KsSegments: number[]
  /** Algebraic vs geometric equivalence holds for every tested K_m. */
  equivalenceOk: boolean
  equivalenceMismatches: number
}

/** Forward-difference post-peak critical stiffness [kN/mm]. */
export function criticalFrameStiffness(
  curve: SnapbackCurve,
  geom: SnapbackGeometry,
): { KmCrit: number; epsPeak: number; peakIdx: number; KsSegments: number[] } {
  const eps = curve.eps
  const sig = curve.sigma
  const n = Math.min(eps.length, sig.length)
  if (n < 3) {
    return { KmCrit: 0, epsPeak: 0, peakIdx: 0, KsSegments: [] }
  }
  let peakIdx = 0
  let peak = -Infinity
  for (let i = 0; i < n; i += 1) {
    if (sig[i] > peak) {
      peak = sig[i]
      peakIdx = i
    }
  }
  const epsPeak = eps[peakIdx]
  const A = geom.areaMm2
  const L = Math.max(geom.Lmm, 1e-9)
  const KsSegments: number[] = []
  let KmCrit = 0
  for (let i = peakIdx; i < n - 1; i += 1) {
    const de = eps[i + 1] - eps[i]
    if (de <= 0) {
      KsSegments.push(Number.NaN)
      continue
    }
    const dsig = sig[i + 1] - sig[i]
    const Ks = ((A / L) * (dsig / de)) / 1000
    KsSegments.push(Ks)
    if (Ks < 0) KmCrit = Math.max(KmCrit, -Ks)
  }
  return { KmCrit, epsPeak, peakIdx, KsSegments }
}

/** Total actuator displacement [mm] along the specimen strain grid. */
export function totalDisplacement(
  curve: SnapbackCurve,
  geom: SnapbackGeometry,
  KmKNmm: number,
): number[] {
  const A = geom.areaMm2
  const L = geom.Lmm
  const Km = Math.max(KmKNmm, 1e-12)
  const n = Math.min(curve.eps.length, curve.sigma.length)
  const out = new Array<number>(n)
  for (let i = 0; i < n; i += 1) {
    out[i] = L * curve.eps[i] + (A * Math.max(curve.sigma[i], 0)) / (1000 * Km)
  }
  return out
}

/** Geometric snap-back: any forward Δδ_tot < −atol on post-peak pairs. */
export function geometricSnapBack(
  curve: SnapbackCurve,
  geom: SnapbackGeometry,
  KmKNmm: number,
  peakIdx: number,
  atol = 1e-12,
): boolean {
  const delta = totalDisplacement(curve, geom, KmKNmm)
  const n = delta.length
  for (let i = peakIdx; i < n - 1; i += 1) {
    if (delta[i + 1] - delta[i] < -atol) return true
  }
  return false
}

/** Exact stencil twin: snap-back iff K_m < −K_s on some softening segment. */
export function geometricSnapBackFromKs(KsSegments: number[], KmKNmm: number, peakIdx: number): boolean {
  for (let i = peakIdx; i < KsSegments.length; i += 1) {
    const ks = KsSegments[i]
    if (Number.isFinite(ks) && ks < 0 && KmKNmm < -ks) return true
  }
  return false
}

/**
 * Assert algebraic ↔ geometric equivalence on a dense K_m probe set
 * spanning well below / above K_m,crit.
 */
export function analyzeSnapbackEquivalence(
  curve: SnapbackCurve,
  geom: SnapbackGeometry,
  probeCount = 41,
): SnapbackAnalysis {
  const { KmCrit, epsPeak, peakIdx, KsSegments } = criticalFrameStiffness(curve, geom)
  let mismatches = 0
  const probes: number[] =
    KmCrit <= 0
      ? [50, 200, 800, 2000, 1e6]
      : Array.from({ length: probeCount }, (_, k) => KmCrit * (0.25 + (2.25 * k) / (probeCount - 1))).concat([
          KmCrit,
        ])
  for (const Km of probes) {
    const alg = Km < KmCrit
    const geoKs = geometricSnapBackFromKs(KsSegments, Km, peakIdx)
    const geoD = geometricSnapBack(curve, geom, Km, peakIdx)
    if (alg !== geoKs) mismatches += 1
    if (geoKs !== geoD) mismatches += 1
  }
  return {
    epsPeak,
    peakIdx,
    KmCrit,
    KsSegments,
    equivalenceOk: mismatches === 0,
    equivalenceMismatches: mismatches,
  }
}

/** Synthetic bilinear post-peak softening for unit tests (σ in MPa, ε unitless). */
export function syntheticSofteningCurve(opts?: {
  fPeak?: number
  epsPeak?: number
  epsEnd?: number
  residual?: number
  n?: number
}): SnapbackCurve {
  const fPeak = opts?.fPeak ?? 40
  const epsPeak = opts?.epsPeak ?? 0.002
  const epsEnd = opts?.epsEnd ?? 0.006
  const residual = opts?.residual ?? 8
  const n = opts?.n ?? 64
  const eps: number[] = []
  const sigma: number[] = []
  for (let i = 0; i < n; i += 1) {
    const t = i / (n - 1)
    const e = epsEnd * t
    eps.push(e)
    if (e <= epsPeak) {
      sigma.push(fPeak * (e / epsPeak))
    } else {
      const x = (e - epsPeak) / (epsEnd - epsPeak)
      sigma.push(fPeak + (residual - fPeak) * x)
    }
  }
  return { eps, sigma }
}
