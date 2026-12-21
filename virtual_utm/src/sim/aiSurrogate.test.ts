import { readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { describe, expect, it } from 'vitest'
import { MesoPinnEnsemble, ensembleSize, physicsScales } from './aiSurrogate'

const root = join(dirname(fileURLToPath(import.meta.url)), '../..')

function baseInput(over: Partial<Parameters<MesoPinnEnsemble['evaluate']>[0]> = {}) {
  return {
    mode: 'compression' as const,
    fcu: 40,
    Lmm: 150,
    mu: 0.25,
    phiAgg: 0.35,
    alphaItz: 0.65,
    Km: 500,
    eps: 0,
    ...over,
  }
}

describe('MesoPinnEnsemble v2', () => {
  it('loads dual 5-member ensembles', () => {
    expect(ensembleSize('compression')).toBe(5)
    expect(ensembleSize('tension')).toBe(5)
  })

  it('enforces σ(0)=0, D(0)=0, monotone dD/ds, and positive UQ width', () => {
    const ens = new MesoPinnEnsemble()
    const z = ens.evaluate(baseInput({ eps: 0 }))
    expect(z.sigma).toBeCloseTo(0, 6)
    expect(z.damage).toBeCloseTo(0, 6)
    expect(z.guardrailPass).toBe(true)

    const scales = physicsScales(baseInput())
    let prevD = 0
    let maxSigma = 0
    let maxUq = 0
    for (let i = 1; i <= 80; i += 1) {
      const eps = (scales.epsMax * i) / 80
      const r = ens.evaluate(baseInput({ eps }))
      expect(r.damage + 1e-12).toBeGreaterThanOrEqual(prevD)
      prevD = r.damage
      expect(Number.isFinite(r.sigma)).toBe(true)
      expect(r.sigma).toBeGreaterThanOrEqual(0)
      expect(r.sigmaHigh + 1e-9).toBeGreaterThanOrEqual(r.sigmaLow)
      maxSigma = Math.max(maxSigma, r.sigma)
      maxUq = Math.max(maxUq, r.uqWidth)
    }
    expect(maxSigma).toBeGreaterThan(30)
    expect(maxUq).toBeGreaterThan(0.5)
  })

  it('is invariant to simulation timestep (dense vs sparse strain samples)', () => {
    const dense = new MesoPinnEnsemble()
    const sparse = new MesoPinnEnsemble()
    const scales = physicsScales(baseInput())
    const target = scales.epsMax * 0.55
    let lastDense = dense.evaluate(baseInput({ eps: 0 }))
    for (let i = 1; i <= 200; i += 1) {
      lastDense = dense.evaluate(baseInput({ eps: (target * i) / 200 }))
    }
    let lastSparse = sparse.evaluate(baseInput({ eps: 0 }))
    for (let i = 1; i <= 20; i += 1) {
      lastSparse = sparse.evaluate(baseInput({ eps: (target * i) / 20 }))
    }
    expect(Math.abs(lastDense.sigma - lastSparse.sigma)).toBeLessThan(1e-3)
    expect(Math.abs(lastDense.damage - lastSparse.damage)).toBeLessThan(1e-3)
  })

  it('supports tension with realistic peak stress and monotone damage', () => {
    const ens = new MesoPinnEnsemble()
    const scales = physicsScales(baseInput({ mode: 'tension', Lmm: 100, mu: 0.05 }))
    let prev = 0
    let peak = 0
    for (let i = 0; i <= 60; i += 1) {
      const r = ens.evaluate(
        baseInput({
          mode: 'tension',
          Lmm: 100,
          mu: 0.05,
          eps: (scales.epsMax * i) / 60,
        }),
      )
      expect(r.damage + 1e-12).toBeGreaterThanOrEqual(prev)
      prev = r.damage
      peak = Math.max(peak, r.sigma)
      expect(Number.isFinite(r.sigma)).toBe(true)
    }
    expect(peak).toBeGreaterThan(2.0)
    expect(peak).toBeLessThan(5.5)
  })

  it('runs a single step in well under 1 ms', () => {
    const ens = new MesoPinnEnsemble()
    ens.evaluate(baseInput({ eps: 0.001 }))
    const times: number[] = []
    for (let i = 0; i < 40; i += 1) {
      const r = ens.evaluate(baseInput({ eps: 0.001 + i * 1e-5 }))
      times.push(r.inferenceMs)
    }
    const mean = times.reduce((a, b) => a + b, 0) / times.length
    expect(mean).toBeLessThan(1)
    expect(mean).toBeGreaterThan(0)
  })

  it('matches Python reference trajectories to < 1e-3 MPa (parity fixtures)', () => {
    const raw = JSON.parse(readFileSync(join(root, 'research/eval/parity_fixtures.json'), 'utf8'))
    expect(raw.fixtures.length).toBeGreaterThanOrEqual(4)
    const ens = new MesoPinnEnsemble()
    for (const fix of raw.fixtures) {
      ens.reset()
      const p = fix.params
      for (let i = 0; i < fix.eps.length; i += 1) {
        const r = ens.evaluate({
          mode: p.mode,
          fcu: p.f_cu,
          Lmm: p.L_mm,
          mu: p.mu_platen,
          phiAgg: p.phi_agg,
          alphaItz: p.alpha_ITZ,
          Km: p.K_m,
          eps: fix.eps[i],
        })
        expect(Math.abs(r.sigma - fix.sigma[i]), `sigma ${fix.id} i=${i}`).toBeLessThan(1e-3)
        expect(Math.abs(r.damage - fix.damage[i]), `damage ${fix.id} i=${i}`).toBeLessThan(1e-3)
        expect(Math.abs(r.sigmaLow - fix.sigma_low[i]), `low ${fix.id} i=${i}`).toBeLessThan(1e-3)
        expect(Math.abs(r.sigmaHigh - fix.sigma_high[i]), `high ${fix.id} i=${i}`).toBeLessThan(1e-3)
      }
    }
  })
})
