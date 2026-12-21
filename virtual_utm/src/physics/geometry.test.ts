import { describe, expect, it } from 'vitest'
import { GEOMETRY_PRESETS, aspectFromPreset } from './geometry'

describe('geometry presets', () => {
  it('includes Vu 2020 cylinder sizes with H/D = 2', () => {
    for (const id of ['cyl_40x80', 'cyl_70x140', 'cyl_110x220', 'cyl_160x320'] as const) {
      const g = GEOMETRY_PRESETS[id]
      expect(g.vu2020).toBe(true)
      expect(g.kind).toBe('cylinder')
      expect(aspectFromPreset(id)).toBeCloseTo(2, 6)
    }
  })

  it('keeps standard cube presets', () => {
    expect(GEOMETRY_PRESETS.cube_150.sizeMm).toBe(150)
    expect(GEOMETRY_PRESETS.cube_150.heightMm).toBe(150)
  })
})
