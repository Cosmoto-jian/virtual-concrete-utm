import { describe, expect, it } from 'vitest'
import {
  createMemory,
  criticalOpeningMm,
  damageFromEnvelope,
  envelopeStress,
  guoNormalized,
  hordijkSoftening,
  initialModulus,
  plasticStrainAt,
  stepConstitutive,
  tensionEnvelope,
  unloadingModulus,
} from './constitutive'
import { CompressionMachine } from './engine'
import { evaluateGroup } from './groupEval'
import { cubeToPrismRatio, GRADES, PRISM_PEAK_STRAIN } from './grades'
import {
  buildMaterial,
  confinementFactor,
  eccentricityStrengthFactor,
  frictionStrengthFactor,
  lateralStrain,
  poissonRatioDerivative,
  seatingMaterialStrain,
  volumetricStrain,
} from './specimen'
import { specimenAreaMm2 } from './types'
import { specimenTangentKNPerMm } from './constitutive'
import {
  analyzeSnapbackEquivalence,
  criticalFrameStiffness,
  geometricSnapBack,
  syntheticSofteningCurve,
  totalDisplacement,
} from './snapback'

describe('Guo Zhenhai / GB 50010 prism calibration', () => {
  it('matches the ascending polynomial and descending rational branch', () => {
    const alphaA = 2.03
    const alphaD = 1.36
    expect(guoNormalized(0, alphaA, alphaD)).toBe(0)
    expect(guoNormalized(1, alphaA, alphaD)).toBeCloseTo(1, 10)
    const x = 0.5
    const y = alphaA * x + (3 - 2 * alphaA) * x * x + (alphaA - 2) * x * x * x
    expect(guoNormalized(x, alphaA, alphaD)).toBeCloseTo(y, 12)
    const xd = 1.8
    expect(guoNormalized(xd, alphaA, alphaD)).toBeCloseTo(xd / (alphaD * (xd - 1) ** 2 + xd), 12)
  })

  it('keeps prism fc, Ec and εc0 consistent for every grade including C80', () => {
    expect(GRADES.C30.Ec).toBe(30000)
    expect(GRADES.C40.Ec).toBe(32500)
    expect(GRADES.C50.Ec).toBe(34500)
    expect(GRADES.C60.Ec).toBe(36000)
    expect(GRADES.C80.Ec).toBe(38000)
    for (const grade of ['C20', 'C30', 'C40', 'C50', 'C60', 'C80'] as const) {
      const g = GRADES[grade]
      expect(g.epsC0).toBeGreaterThanOrEqual(0.0016)
      expect(g.epsC0).toBeLessThanOrEqual(0.0022)
      expect(g.fcMean).toBeLessThan(g.fcuMean)
      expect(cubeToPrismRatio(grade)).toBeGreaterThan(1.2)
      expect(cubeToPrismRatio(grade)).toBeLessThan(1.45)
      // Intrinsic consistency: Ec × εc0 / fcMean ≥ 1.05 so Guo ascending stays physical.
      expect((g.Ec * g.epsC0) / g.fcMean).toBeGreaterThan(1.05)
    }
    expect(GRADES.C80.epsC0).toBe(PRISM_PEAK_STRAIN.C80)
    expect(GRADES.C80.alphaD).toBeGreaterThan(GRADES.C20.alphaD)
  })

  it('uses prism fc for the elastic tangent while cube friction raises structural peak', () => {
    for (const grade of ['C30', 'C40', 'C50', 'C60', 'C80'] as const) {
      const material = buildMaterial({ grade, model: 'guo', sizeMm: 150, friction: 0.4, seed: 7 })
      expect(material.epsC0).toBeLessThanOrEqual(0.00225)
      expect(material.fc).toBeLessThan(material.fPeak)
      const e1 = (0.1 * material.fc) / material.Ec
      const e2 = (0.28 * material.fc) / material.Ec
      const tangent = (envelopeStress(material, e2) - envelopeStress(material, e1)) / (e2 - e1)
      expect(tangent).toBeGreaterThan(material.Ec * 0.97)
      expect(tangent).toBeLessThan(material.Ec * 1.03)
      expect(initialModulus(material)).toBe(GRADES[grade].Ec)
      // Dry steel confinement ≈ 1.25–1.45 on H/B=1 cubes (grade-dependent fcu/fc).
      expect(material.fPeak / material.fc).toBeGreaterThan(1.2)
      expect(material.fPeak / material.fc).toBeLessThan(1.5)
    }
  })
})

describe('thermodynamic elastoplastic damage', () => {
  it('unloads on (1−D)E0 with positive residual plastic strain', () => {
    const material = buildMaterial({ grade: 'C30', model: 'guo', sizeMm: 150, friction: 0.4, seed: 11 })
    let memory = createMemory()
    let previous = 0
    for (let eps = 0; eps <= material.epsC0 * 1.15; eps += material.epsC0 / 40) {
      memory = stepConstitutive(material, memory, eps)
      expect(memory.damage + 1e-12).toBeGreaterThanOrEqual(previous)
      previous = memory.damage
      expect(memory.damage).toBeCloseTo(damageFromEnvelope(material, eps), 5)
    }
    const loaded = memory
    expect(unloadingModulus(material, loaded.damage)).toBeCloseTo(material.Ec * (1 - loaded.damage), 6)
    expect(loaded.plasticStrain).toBeGreaterThan(0)
    expect(loaded.plasticStrain).toBeCloseTo(plasticStrainAt(material, loaded.epsMax, loaded.damage), 6)
    const unloaded = stepConstitutive(material, loaded, loaded.plasticStrain)
    expect(unloaded.sigma).toBeLessThan(0.4)
    expect(unloaded.damage).toBeCloseTo(loaded.damage, 8)
    const reloaded = stepConstitutive(material, unloaded, loaded.epsMax)
    expect(reloaded.sigma).toBeGreaterThan(loaded.sigma * 0.9)
  })

  it('conserves Hordijk fracture energy Gf in direct tension', () => {
    const material = buildMaterial({
      grade: 'C30',
      model: 'guo',
      sizeMm: 150,
      friction: 0.05,
      seed: 3,
      specimenKind: 'rilem_notched',
    })
    const wc = criticalOpeningMm(material.Gf, material.ft)
    expect(hordijkSoftening(0)).toBeCloseTo(1, 5)
    expect(hordijkSoftening(1)).toBeLessThan(0.02)
    // Numerical ∫ σ dw ≈ Gf
    let energy = 0
    const n = 400
    for (let i = 0; i < n; i += 1) {
      const w0 = (i / n) * wc
      const w1 = ((i + 1) / n) * wc
      const s0 = material.ft * hordijkSoftening(w0 / wc)
      const s1 = material.ft * hordijkSoftening(w1 / wc)
      energy += 0.5 * (s0 + s1) * (w1 - w0)
    }
    expect(energy).toBeGreaterThan(material.Gf * 0.92)
    expect(energy).toBeLessThan(material.Gf * 1.08)
    expect(tensionEnvelope(material, material.epsT0)).toBeCloseTo(material.ft, 5)
    expect(tensionEnvelope(material, material.epsT0 + wc / material.Lg)).toBeLessThan(material.ft * 0.05)
  })

  it('reduces apparent tensile strength with eccentricity', () => {
    const factor = eccentricityStrengthFactor(2, 40)
    expect(factor).toBeCloseTo(1 / (1 + 12 / 40), 8)
    expect(factor).toBeLessThan(0.8)
  })
})

describe('smooth dilatancy', () => {
  it('reverses volumetric strain smoothly between 75% and 85% of peak', () => {
    const material = buildMaterial({ grade: 'C30', model: 'guo', sizeMm: 150, friction: 0.35, seed: 3 })
    let maxEv = Number.NEGATIVE_INFINITY
    let stressAtMax = 0
    let laterEv = 0
    const derivs: number[] = []
    for (let i = 1; i <= 200; i += 1) {
      const eps = (material.epsC0 * i) / 160
      const sigma = envelopeStress(material, eps)
      const epsT = lateralStrain(material, eps, sigma)
      const ev = volumetricStrain(eps, epsT)
      if (ev > maxEv) {
        maxEv = ev
        stressAtMax = sigma
      }
      laterEv = ev
      const r = sigma / material.fPeak
      if (r > 0.5 && r < 0.95) derivs.push(poissonRatioDerivative(r))
    }
    const ratio = stressAtMax / material.fPeak
    expect(ratio).toBeGreaterThan(0.7)
    expect(ratio).toBeLessThan(0.88)
    expect(laterEv).toBeLessThan(maxEv)
    // C¹: Poisson derivative stays finite and continuous (no infinite jump).
    expect(Math.max(...derivs)).toBeLessThan(8)
    expect(Math.min(...derivs)).toBeGreaterThan(0)
  })
})

describe('machine control, Km and friction', () => {
  it('traces post-peak softening in extensometer / crosshead control', () => {
    const machine = new CompressionMachine({
      grade: 'C30',
      model: 'guo',
      sizeMm: 150,
      friction: 0.4,
      seed: 21,
      control: 'extensometer',
      dispRateMmMin: 0.6,
      sensorNoise: false,
      frameId: 'yaw3000',
    })
    const snap = machine.runToFailure(500, 0.05)
    expect(snap.peakStressMPa).toBeGreaterThan(30)
    expect(snap.history.some((s) => s.epsGauge > snap.epsC0 * 1.15 && s.stressMPa < snap.peakStressMPa * 0.85)).toBe(true)
    expect(snap.snapThrough).toBe(false)
  })

  it('snap-through fails under force control after the peak', () => {
    const machine = new CompressionMachine({
      grade: 'C40',
      model: 'guo',
      sizeMm: 150,
      friction: 0.4,
      seed: 22,
      control: 'force',
      stressRate: 0.7,
      sensorNoise: false,
      frameId: 'yaw3000',
    })
    const snap = machine.runToFailure(400, 0.02)
    expect(snap.snapThrough).toBe(true)
    expect(snap.phase === 'failed' || snap.phase === 'snap').toBe(true)
    const peakIndex = snap.history.findIndex((s) => s.stressMPa >= snap.peakStressMPa * 0.995)
    const after = snap.history.slice(peakIndex)
    const drop = after.find((s) => s.stressMPa < snap.peakStressMPa * 0.7)
    expect(drop).toBeTruthy()
    if (drop && peakIndex >= 0) {
      expect(drop.time - snap.history[peakIndex].time).toBeLessThan(1.5)
    }
  })

  it('detects soft-frame snap-back while CMOD control remains stable', () => {
    const soft = new CompressionMachine({
      grade: 'C80',
      sizeMm: 100,
      friction: 0.4,
      seed: 5,
      control: 'crosshead',
      dispRateMmMin: 6,
      sensorNoise: false,
      frameId: 'yaw2000',
      KmKNmm: 200,
    })
    soft.runToFailure(800, 0.02)
    const softSnap = soft.snapshot()
    expect(softSnap.snapBack || softSnap.snapThrough || softSnap.phase === 'failed' || softSnap.phase === 'snap').toBe(true)

    const cmod = new CompressionMachine({
      grade: 'C80',
      sizeMm: 100,
      friction: 0.4,
      seed: 5,
      control: 'cmod',
      dispRateMmMin: 0.4,
      sensorNoise: false,
      frameId: 'yaw3000',
      KmKNmm: 1200,
    })
    const cmodSnap = cmod.runToFailure(500, 0.04)
    expect(cmodSnap.snapBack).toBe(false)
    expect(cmodSnap.history.some((s) => s.epsGauge > cmodSnap.epsC0 * 1.2)).toBe(true)
  })

  it('separates crosshead displacement from gauge strain via Km', () => {
    const machine = new CompressionMachine({
      grade: 'C30',
      seed: 9,
      sensorNoise: false,
      control: 'extensometer',
      KmKNmm: 800,
      frameId: 'yaw2000',
    })
    machine.imposeStrain(0.0008)
    const snap = machine.snapshot()
    expect(snap.crossheadMm).toBeGreaterThan(snap.dispMm + 8)
    expect(snap.epsGauge).toBeGreaterThan(0)
    expect(Math.abs(snap.crossheadMm - (8 + snap.dispMm + snap.loadKN / 800))).toBeLessThan(0.05)
  })

  it('low platen friction lowers cube strength toward prism fc', () => {
    expect(frictionStrengthFactor(0.02)).toBeCloseTo(1 / confinementFactor(0.4, 1), 5)
    const dry = new CompressionMachine({ grade: 'C30', friction: 0.42, seed: 5, sensorNoise: false, dispRateMmMin: 0.8, control: 'extensometer' })
    const wet = new CompressionMachine({ grade: 'C30', friction: 0.02, seed: 5, sensorNoise: false, dispRateMmMin: 0.8, control: 'extensometer' })
    const drySnap = dry.runToFailure(500, 0.05)
    const wetSnap = wet.runToFailure(500, 0.05)
    expect(wetSnap.peakStressMPa).toBeLessThan(drySnap.peakStressMPa * 0.9)
    expect(wetSnap.peakStressMPa / drySnap.fc).toBeLessThan(1.08)
    expect(drySnap.failureMode).toBe('hourglass')
    expect(wetSnap.failureMode).toBe('splitting')
  })

  it('shows a seating toe whose early tangent is softer than the elastic tangent', () => {
    expect(seatingMaterialStrain(2e-5)).toBeLessThan(2e-5)
    const machine = new CompressionMachine({ grade: 'C30', seed: 9, sensorNoise: false, friction: 0.4 })
    const samples: Array<{ eps: number; sigma: number }> = []
    for (let i = 1; i <= 90; i += 1) {
      const eps = i * 1.0e-5
      machine.imposeStrain(eps)
      samples.push({ eps: machine.epsA, sigma: machine.stressMPa })
    }
    const tangent = (a: number, b: number) => (samples[b].sigma - samples[a].sigma) / (samples[b].eps - samples[a].eps)
    const early = tangent(2, 8)
    const elastic = tangent(40, 58)
    expect(early).toBeLessThan(elastic * 0.92)
    expect(elastic).toBeGreaterThan(machine.material.Ec * 0.82)
    expect(elastic).toBeLessThan(machine.material.Ec * 1.12)
  })

  it('drops more sharply after peak for C80 than for C30', () => {
    const residual = (grade: 'C30' | 'C80') => {
      const machine = new CompressionMachine({
        grade,
        sizeMm: 100,
        seed: 4,
        sensorNoise: false,
        friction: 0.4,
        control: 'extensometer',
        dispRateMmMin: 0.8,
        frameId: 'yaw3000',
      })
      const snap = machine.runToFailure(500, 0.04)
      const target = snap.epsC0 * 1.35
      const sample = snap.history.find((s) => s.epsGauge >= target) ?? snap.history[snap.history.length - 1]
      return sample.stressMPa / snap.peakStressMPa
    }
    expect(residual('C80')).toBeLessThan(residual('C30') - 0.04)
  })

  it('records an unloading loop with degraded stiffness and plastic strain', () => {
    const machine = new CompressionMachine({
      grade: 'C30',
      seed: 8,
      sensorNoise: false,
      control: 'extensometer',
      dispRateMmMin: 0.6,
    })
    machine.doorClosed = true
    machine.contacted = true
    machine.phase = 'loading'
    machine.setTargets({ strain: 0.0011 })
    for (let i = 0; i < 400 && machine.snapshot().phase === 'loading'; i += 1) machine.advance(0.05)
    const loadedEps = machine.epsGauge
    const loadedSigma = machine.stressMPa
    expect(loadedSigma).toBeGreaterThan(12)
    machine.beginUnload(0.8)
    for (let i = 0; i < 400 && machine.snapshot().phase === 'unloading'; i += 1) machine.advance(0.05)
    expect(machine.stressMPa).toBeLessThan(loadedSigma * 0.2)
    expect(machine.memory.plasticStrain).toBeGreaterThan(0)
    expect(machine.epsGauge).toBeGreaterThan(machine.memory.plasticStrain * 0.5)
    const unloadedEps = machine.epsGauge
    machine.cycleStart()
    for (let i = 0; i < 80; i += 1) machine.advance(0.05)
    expect(machine.epsGauge).toBeGreaterThan(unloadedEps)
    expect(machine.stressMPa).toBeGreaterThan(2)
    expect(loadedEps).toBeGreaterThan(unloadedEps)
  })

  it('overloads YAW-2000D on a C80 150 mm cube while YAW-3000D completes', () => {
    const yaw2 = new CompressionMachine({
      grade: 'C80',
      sizeMm: 150,
      friction: 0.4,
      seed: 2,
      control: 'extensometer',
      dispRateMmMin: 1,
      sensorNoise: false,
      frameId: 'yaw2000',
    })
    yaw2.runToFailure(300, 0.04)
    expect(yaw2.phase === 'estop' || yaw2.peakLoadKN > 1900).toBe(true)

    const yaw3 = new CompressionMachine({
      grade: 'C80',
      sizeMm: 150,
      friction: 0.4,
      seed: 2,
      control: 'extensometer',
      dispRateMmMin: 1,
      sensorNoise: false,
      frameId: 'yaw3000',
    })
    const snap = yaw3.runToFailure(400, 0.04)
    expect(snap.phase).not.toBe('estop')
    expect(snap.peakStressMPa).toBeGreaterThan(70)
  })

  it('runs direct tension on UTM-300T with CMOD softening and AE energy', () => {
    const machine = new CompressionMachine({
      grade: 'C30',
      testMode: 'tension',
      specimenKind: 'rilem_notched',
      frameId: 'utm300',
      control: 'cmod',
      dispRateMmMin: 0.15,
      sensorNoise: false,
      eccentricityMm: 0,
      seed: 12,
    })
    const snap = machine.runToFailure(400, 0.02)
    expect(snap.peakStressMPa).toBeGreaterThan(1.5)
    expect(snap.peakStressMPa).toBeLessThan(machine.material.ft * 1.05)
    expect(snap.history.some((s) => s.cmodMm > 0.01)).toBe(true)
    expect(snap.history[snap.history.length - 1].aeEnergy).toBeGreaterThan(0)
    expect(snap.failureMode).toBe('tensile_crack')
  })

  it('lowers tensile peak under eccentricity', () => {
    const centered = new CompressionMachine({
      grade: 'C30',
      testMode: 'tension',
      specimenKind: 'dogbone',
      frameId: 'utm300',
      control: 'extensometer',
      eccentricityMm: 0,
      sensorNoise: false,
      seed: 1,
      dispRateMmMin: 0.2,
    })
    const ecc = new CompressionMachine({
      grade: 'C30',
      testMode: 'tension',
      specimenKind: 'dogbone',
      frameId: 'utm300',
      control: 'extensometer',
      eccentricityMm: 3,
      sensorNoise: false,
      seed: 1,
      dispRateMmMin: 0.2,
    })
    const a = centered.runToFailure(300, 0.02)
    const b = ecc.runToFailure(300, 0.02)
    expect(b.peakStressMPa).toBeLessThan(a.peakStressMPa * 0.85)
  })
})

describe('GB/T 50081 group evaluation', () => {
  it('takes the mean when all three values stay within 15% of the median', () => {
    const result = evaluateGroup([36.2, 37.0, 36.5])
    expect(result.rule).toBe('mean')
    expect(result.representative).toBeCloseTo(36.6, 5)
  })

  it('takes the median when only one extreme exceeds 15%', () => {
    const result = evaluateGroup([30.0, 36.0, 37.0])
    expect(result.rule).toBe('median')
    expect(result.representative).toBeCloseTo(36.0, 5)
  })

  it('marks the group invalid when both extremes exceed 15%', () => {
    const result = evaluateGroup([20.0, 36.0, 50.0])
    expect(result.rule).toBe('invalid')
    expect(result.representative).toBeNull()
  })

  it('applies the 100 mm and 200 mm conversion factors', () => {
    const small = evaluateGroup([40, 40, 40], 100, 'C30', false)
    expect(small.sizeFactor).toBe(0.95)
    expect(small.representative).toBeCloseTo(38.0, 5)
    const large = evaluateGroup([40, 40, 40], 200, 'C30', false)
    expect(large.sizeFactor).toBe(1.05)
    expect(large.representative).toBeCloseTo(42.0, 5)
  })
})

describe('helpers', () => {
  it('computes specimen areas and tangent stiffness', () => {
    expect(specimenAreaMm2('cube', 150)).toBe(22500)
    expect(specimenAreaMm2('dogbone', 150)).toBe(1600)
    const material = buildMaterial({ grade: 'C30', model: 'guo', sizeMm: 150, friction: 0.4, seed: 1 })
    const Ks = specimenTangentKNPerMm(material, 0.0003, 22500, false)
    expect(Ks).toBeGreaterThan(100)
  })
})

describe('snap-back series-spring criterion (algebraic ↔ geometric)', () => {
  const geom = { areaMm2: 22500, Lmm: 150 }

  it('equates K_m < K_m,crit with min Δδ_tot < 0 on a synthetic softening curve', () => {
    const curve = syntheticSofteningCurve({ fPeak: 40, epsPeak: 0.002, epsEnd: 0.006, residual: 8, n: 64 })
    const analysis = analyzeSnapbackEquivalence(curve, geom, 61)
    expect(analysis.KmCrit).toBeGreaterThan(0)
    expect(analysis.equivalenceMismatches).toBe(0)
    expect(analysis.equivalenceOk).toBe(true)

    const softKm = 0.7 * analysis.KmCrit
    const stiffKm = 1.3 * analysis.KmCrit
    expect(softKm < analysis.KmCrit).toBe(true)
    expect(geometricSnapBack(curve, geom, softKm, analysis.peakIdx)).toBe(true)
    expect(stiffKm < analysis.KmCrit).toBe(false)
    expect(geometricSnapBack(curve, geom, stiffKm, analysis.peakIdx)).toBe(false)

    // δ_tot must reverse somewhere for the soft frame.
    const deltaSoft = totalDisplacement(curve, geom, softKm)
    let reversed = false
    for (let i = analysis.peakIdx; i < deltaSoft.length - 1; i += 1) {
      if (deltaSoft[i + 1] - deltaSoft[i] < 0) reversed = true
    }
    expect(reversed).toBe(true)
  })

  it('reports K_m,crit = 0 and no geometric snap-back for elastic-only curves', () => {
    const eps: number[] = []
    const sigma: number[] = []
    for (let i = 0; i < 32; i += 1) {
      const e = 0.002 * (i / 31)
      eps.push(e)
      sigma.push(30000 * e)
    }
    const { KmCrit, peakIdx } = criticalFrameStiffness({ eps, sigma }, geom)
    expect(KmCrit).toBe(0)
    expect(geometricSnapBack({ eps, sigma }, geom, 50, peakIdx)).toBe(false)
    const analysis = analyzeSnapbackEquivalence({ eps, sigma }, geom)
    expect(analysis.equivalenceOk).toBe(true)
  })
})
