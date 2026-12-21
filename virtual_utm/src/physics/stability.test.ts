import { describe, expect, it } from 'vitest'
import { syntheticSofteningCurve } from './snapback'
import { displacementSplit, estimateStability } from './stability'
import { buildMaterial } from './specimen'

describe('displacementSplit', () => {
  it('separates LVDT specimen shortening from frame compliance', () => {
    const d = displacementSplit({
      epsGauge: 0.002,
      gaugeLengthMm: 150,
      loadKN: 400,
      KmKNmm: 800,
      crossheadMm: 8.8,
    })
    expect(d.specimenLvdtMm).toBeCloseTo(0.3, 6)
    expect(d.frameComplianceMm).toBeCloseTo(0.5, 6)
    expect(d.epsGauge).toBeCloseTo(0.002, 6)
    expect(d.crossheadMm).toBeCloseTo(8.8, 6)
  })
})

describe('estimateStability', () => {
  it('flags elastic recoil when Km < KmCrit on a softening history', () => {
    const curve = syntheticSofteningCurve({ fPeak: 40, epsPeak: 0.002, epsEnd: 0.008, residual: 5, n: 80 })
    const material = buildMaterial({
      grade: 'C40',
      model: 'guo',
      sizeMm: 150,
      friction: 0.02,
      seed: 1,
      specimenKind: 'cube',
    })
    const history = curve.eps.map((epsGauge, i) => ({ epsGauge, stressMPa: curve.sigma[i] }))
    const soft = estimateStability({
      history,
      material,
      KmKNmm: 50,
      sizeMm: 150,
      specimenKind: 'cube',
    })
    expect(soft.KmCrit).toBeGreaterThan(0)
    expect(soft.elasticRecoilRisk).toBe(true)
    expect(soft.pi).toBeLessThan(1)

    const stiff = estimateStability({
      history,
      material,
      KmKNmm: soft.KmCrit * 5,
      sizeMm: 150,
      specimenKind: 'cube',
    })
    expect(stiff.elasticRecoilRisk).toBe(false)
    expect(stiff.pi).toBeGreaterThan(1)
  })
})

describe('buildMaterial fcOverride', () => {
  it('scales intrinsic fc from mix-predicted strength', () => {
    const m = buildMaterial({
      grade: 'C30',
      model: 'guo',
      sizeMm: 40,
      friction: 0.05,
      seed: 42,
      specimenKind: 'cylinder',
      heightMm: 80,
      fcOverrideMPa: 45,
    })
    expect(m.aspectRatio).toBeCloseTo(2, 6)
    expect(m.Lg).toBeCloseTo(40, 6)
    expect(m.fcOverrideMPa).toBe(45)
    expect(m.fPeak).toBeGreaterThan(20)
    expect(m.Ec).toBeGreaterThan(20000)
  })
})
