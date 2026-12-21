import { describe, expect, it } from 'vitest'
import {
  adapterParityProbe,
  apparentStrain,
  applySim2RealSample,
  getAdapter,
  wrapWithSim2Real,
} from './sim2realCalibrator'
import { MesoPinnEnsemble } from './aiSurrogate'

describe('Sim2RealCalibrator', () => {
  it('enforces σ(0)=0 and monotone damage for compression & tension adapters', () => {
    for (const mode of ['compression', 'tension'] as const) {
      const ad = getAdapter(mode)
      const probe = adapterParityProbe(ad)
      expect(probe.sigma0).toBeCloseTo(0, 6)
      expect(probe.mono).toBe(true)

      let prev = 0
      for (let i = 0; i <= 40; i += 1) {
        const s = i / 40
        const out = applySim2RealSample(ad, s, 20 * s, Math.min(0.9, s), 0, 25, 40)
        expect(out.damage + 1e-12).toBeGreaterThanOrEqual(prev)
        prev = out.damage
        if (s === 0) expect(out.sigma).toBeCloseTo(0, 6)
        expect(Number.isFinite(out.sigma)).toBe(true)
      }
    }
  })

  it('narrows epistemic UQ via uq_scale < 1 while keeping a residual floor', () => {
    const ad = getAdapter('compression')
    expect(ad.uq_scale).toBeLessThan(1)
    const wide = applySim2RealSample({ ...ad, uq_scale: 1, resid_floor: 0 }, 0.4, 40, 0.3, 10, 70, 50)
    const out = applySim2RealSample({ ...ad, resid_floor: 0 }, 0.4, 40, 0.3, 10, 70, 50)
    expect(out.uqWidth).toBeGreaterThan(0)
    expect(out.uqWidth).toBeLessThan(wide.uqWidth)
  })

  it('machine-coupled apparent strain exceeds specimen strain and preserves thermo', () => {
    const ad = getAdapter('compression')
    expect(ad.machine_coupled).toBe(true)
    const eps = 0.002
    const sigma = 40
    const app = apparentStrain(eps, sigma, ad, 80, Math.PI * 20 * 20)
    expect(app).toBeGreaterThan(eps)
    expect(app).toBeLessThan(0.02)
  })

  it('wraps Meso-PINN outputs with few-shot adapter without breaking thermo guards', () => {
    const ens = new MesoPinnEnsemble()
    const ad = getAdapter('compression')
    const base = ens.evaluate({
      mode: 'compression',
      fcu: 47.6,
      Lmm: 150,
      mu: 0.35,
      phiAgg: 0.38,
      alphaItz: 0.62,
      Km: 1200,
      eps: 0.002,
    })
    const wrapped = wrapWithSim2Real(base, ad, 0.35, base.sigma)
    expect(wrapped.sigma).toBeGreaterThanOrEqual(0)
    expect(wrapped.damage + 1e-12).toBeGreaterThanOrEqual(base.damage)
    expect(wrapped.guardrailPass).toBe(true)
  })
})
