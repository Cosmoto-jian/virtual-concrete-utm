import { describe, expect, it } from 'vitest'
import { DEFAULT_MIX, mixPredictorMeta, nearestGradeId, predictMixStrength } from './mixStrength'

describe('Yeh mix→f_c predictor', () => {
  it('exposes honest held-out metrics in metadata', () => {
    const meta = mixPredictorMeta()
    expect(meta.protocol.seed).toBe(20261221)
    expect(meta.rfHeldOut.R2).toBeGreaterThan(0.7)
    expect(meta.ridgeHeldOut.R2).toBeGreaterThan(0.4)
    expect(meta.scope.toLowerCase()).toContain('scalar')
  })

  it('predicts a plausible strength for a default mix', () => {
    const rf = predictMixStrength(DEFAULT_MIX, 'random_forest_compact')
    const ridge = predictMixStrength(DEFAULT_MIX, 'ridge')
    expect(rf.fcMPa).toBeGreaterThan(10)
    expect(rf.fcMPa).toBeLessThan(90)
    expect(ridge.fcMPa).toBeGreaterThan(5)
    expect(ridge.fcMPa).toBeLessThan(90)
    expect(rf.scopeNoteZh.length).toBeGreaterThan(10)
  })

  it('maps predicted f_c to a nearby grade id', () => {
    expect(nearestGradeId(37)).toBe('C30')
    expect(nearestGradeId(88)).toBe('C80')
  })
})
