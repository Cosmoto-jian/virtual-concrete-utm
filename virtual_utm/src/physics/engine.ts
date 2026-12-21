import {
  createMemory,
  envelopeStress,
  initialModulus,
  secantModulus,
  specimenTangentKNPerMm,
  stepConstitutive,
  strainAtStressAscending,
  tensionEnvelope,
  tensionStrainAtStress,
} from './constitutive'
import { createField, dominantFailure, updateField, type SpatialField } from './field'
import { FRAMES, GRADES, standardStressRate } from './grades'
import {
  buildMaterial,
  createRng,
  eccentricityStrengthFactor,
  failureModeFromFriction,
  lateralStrain,
  platenStrainFromMaterial,
  seatingMaterialStrain,
  volumetricStrain,
} from './specimen'
import { displacementSplit, estimateStability, type DisplacementSplit, type StabilityState } from './stability'
import { MesoPinnEnsemble, physicsScales } from '../sim/aiSurrogate'
import { apparentStrain, getAdapter, wrapWithSim2Real } from '../sim/sim2realCalibrator'
import type {
  AlarmItem,
  ConstitutiveEngineId,
  ConstitutiveMemory,
  ControlMode,
  FailureMode,
  FrameId,
  GradeId,
  MachinePhase,
  MaterialState,
  ModelId,
  OperatorMode,
  Sim2RealModeId,
  SpecimenKind,
  SpecimenSizeMm,
  TelemetrySample,
  TestMode,
} from './types'
import { clamp, loadFromStress, specimenAreaMm2, stressFromLoad } from './types'

export interface MachineConfig {
  grade: GradeId
  model: ModelId
  sizeMm: SpecimenSizeMm
  friction: number
  seed: number
  control: ControlMode
  testMode: TestMode
  specimenKind: SpecimenKind
  frameId: FrameId
  stressRate: number
  dispRateMmMin: number
  capacityKN: number
  /** Machine stiffness Km, kN/mm. */
  KmKNmm: number
  sensorNoise: boolean
  /** Tension eccentricity e, mm. */
  eccentricityMm: number
  /** Phase-1 analytical vs Phase-2 Meso-PINN ensemble. */
  constitutiveEngine: ConstitutiveEngineId
  /** Meso aggregate volume fraction (AI mode). */
  phiAgg: number
  /** ITZ weakness ratio (AI mode). */
  alphaItz: number
  /** Phase-3 Sim-to-Real calibration mode (AI only). */
  sim2realMode: Sim2RealModeId
  /** Optional specimen height [mm] (Vu cylinders etc.). */
  heightMm?: number
  /** Optional mix-predicted / user compressive strength override [MPa]. */
  fcOverrideMPa?: number | null
}

export interface MachineSnapshot {
  phase: MachinePhase
  operatorMode: OperatorMode
  doorClosed: boolean
  doorHidden: boolean
  contacted: boolean
  time: number
  loadKN: number
  peakLoadKN: number
  stressMPa: number
  peakStressMPa: number
  epsA: number
  epsGauge: number
  epsT: number
  epsV: number
  dispMm: number
  crossheadMm: number
  platenMm: number
  damage: number
  damageC: number
  damageT: number
  secantMPa: number
  rateMPaps: number
  rateKNps: number
  plasticStrain: number
  E0: number
  fPeak: number
  fc: number
  ft: number
  epsC0: number
  failureMode: FailureMode
  snapThrough: boolean
  snapBack: boolean
  rawStressMPa: number
  rawLoadKN: number
  aeEnergy: number
  aeHits: number
  cmodMm: number
  material: MaterialState
  memory: ConstitutiveMemory
  history: TelemetrySample[]
  alarms: AlarmItem[]
  field: SpatialField
  config: MachineConfig
  aiInferenceMs: number
  aiUqWidth: number
  aiGuardrailPass: boolean
  sigmaLow: number
  sigmaHigh: number
  sim2realRmse: number | null
  /** LVDT vs crosshead displacement split (frame compliance explicit). */
  displacement: DisplacementSplit
  /** Snap-back stability Π = K_m / K_m,crit. */
  stability: StabilityState
}

const CONTACT_GAP_MM = 8
const STRAIN_LIMIT = 0.012
const TENSION_STRAIN_LIMIT = 0.008

export class CompressionMachine {
  config: MachineConfig
  material: MaterialState
  memory: ConstitutiveMemory
  field: SpatialField
  phase: MachinePhase = 'idle'
  operatorMode: OperatorMode = 'auto'
  doorClosed = true
  doorHidden = false
  contacted = false
  time = 0
  platenMm = 0
  dispMm = 0
  crossheadMm = 0
  loadKN = 0
  peakLoadKN = 0
  stressMPa = 0
  peakStressMPa = 0
  epsA = 0
  epsGauge = 0
  peakEps = 0
  damage = 0
  rateMPaps = 0
  rateKNps = 0
  snapThrough = false
  snapBack = false
  history: TelemetrySample[] = []
  alarms: AlarmItem[] = []
  private lastStress = 0
  private lastLoad = 0
  private targetStress: number | null = null
  private targetStrain: number | null = null
  private unloadTarget = 0
  private jogDir = 0
  private sampleClock = 0
  private pendingLoad = false
  private platenStrain = 0
  private serration = 0
  private noiseRng = createRng(15031)
  private filteredStress = 0
  rawStressMPa = 0
  rawLoadKN = 0
  aiInferenceMs = 0
  aiUqWidth = 0
  aiGuardrailPass = true
  sigmaLow = 0
  sigmaHigh = 0
  sim2realRmse: number | null = null
  private readonly pinn = new MesoPinnEnsemble()
  private pinnPeakHint = 0

  constructor(config?: Partial<MachineConfig>) {
    const frameId = config?.frameId ?? 'yaw3000'
    const frame = FRAMES[frameId]
    this.config = {
      grade: 'C30',
      model: 'guo',
      sizeMm: 150,
      friction: 0.4,
      seed: 15031,
      control: 'crosshead',
      testMode: 'compression',
      specimenKind: 'cube',
      frameId,
      stressRate: standardStressRate('C30').nominal,
      dispRateMmMin: 0.3,
      capacityKN: frame.capacityKN,
      KmKNmm: frame.KmKNmm,
      sensorNoise: true,
      eccentricityMm: 0,
      constitutiveEngine: 'analytical',
      phiAgg: 0.35,
      alphaItz: 0.65,
      sim2realMode: 'zero_shot',
      heightMm: undefined,
      fcOverrideMPa: null,
      ...config,
    }
    if (config?.capacityKN == null) this.config.capacityKN = FRAMES[this.config.frameId].capacityKN
    if (config?.KmKNmm == null) this.config.KmKNmm = FRAMES[this.config.frameId].KmKNmm
    this.material = buildMaterial(this.config)
    this.applyEccentricity()
    this.memory = createMemory()
    this.field = createField(this.material)
  }

  private applyEccentricity(): void {
    if (this.config.testMode !== 'tension' || this.config.eccentricityMm <= 0) return
    const width = this.config.specimenKind === 'dogbone' ? 40 : this.config.sizeMm
    const factor = eccentricityStrengthFactor(this.config.eccentricityMm, width)
    const ft = this.material.ft * factor
    this.material = { ...this.material, ft, epsT0: ft / this.material.Ec }
  }

  snapshot(): MachineSnapshot {
    const tension = this.config.testMode === 'tension'
    const epsT = tension ? 0 : lateralStrain(this.material, this.epsGauge, this.stressMPa)
    return {
      phase: this.phase,
      operatorMode: this.operatorMode,
      doorClosed: this.doorClosed,
      doorHidden: this.doorHidden,
      contacted: this.contacted,
      time: this.time,
      loadKN: this.loadKN,
      peakLoadKN: this.peakLoadKN,
      stressMPa: this.stressMPa,
      peakStressMPa: this.peakStressMPa,
      epsA: this.epsA,
      epsGauge: this.epsGauge,
      epsT,
      epsV: volumetricStrain(this.epsGauge, epsT),
      dispMm: this.dispMm,
      crossheadMm: this.crossheadMm,
      platenMm: this.platenMm,
      damage: this.damage,
      damageC: this.memory.damageC,
      damageT: this.memory.damageT,
      secantMPa: secantModulus(this.material, this.epsGauge, this.stressMPa),
      rateMPaps: this.rateMPaps,
      rateKNps: this.rateKNps,
      plasticStrain: this.memory.plasticStrain,
      E0: initialModulus(this.material),
      fPeak: this.material.fPeak,
      fc: this.material.fc,
      ft: this.material.ft,
      epsC0: this.material.epsC0,
      failureMode: failureModeFromFriction(this.config.friction, this.damage, tension),
      snapThrough: this.snapThrough,
      snapBack: this.snapBack,
      rawStressMPa: this.rawStressMPa,
      rawLoadKN: this.rawLoadKN,
      aeEnergy: this.memory.aeEnergy,
      aeHits: this.memory.aeHits,
      cmodMm: this.memory.cmodMm,
      material: this.material,
      memory: this.memory,
      history: this.history,
      alarms: this.alarms,
      field: this.field,
      config: this.config,
      aiInferenceMs: this.aiInferenceMs,
      aiUqWidth: this.aiUqWidth,
      aiGuardrailPass: this.aiGuardrailPass,
      sigmaLow: this.sigmaLow,
      sigmaHigh: this.sigmaHigh,
      sim2realRmse: this.sim2realRmse,
      displacement: displacementSplit({
        epsGauge: this.epsGauge,
        gaugeLengthMm: this.gaugeLength(),
        loadKN: this.loadKN,
        KmKNmm: this.config.KmKNmm,
        crossheadMm: this.crossheadMm,
      }),
      stability: estimateStability({
        history: this.history,
        material: this.material,
        KmKNmm: this.config.KmKNmm,
        sizeMm: this.config.sizeMm,
        specimenKind: this.config.specimenKind,
        tension,
      }),
    }
  }

  configure(partial: Partial<MachineConfig>, rebuildSpecimen = false): void {
    const prevFrame = this.config.frameId
    this.config = { ...this.config, ...partial }
    if (partial.frameId && partial.frameId !== prevFrame) {
      const frame = FRAMES[partial.frameId]
      if (partial.capacityKN == null) this.config.capacityKN = frame.capacityKN
      if (partial.KmKNmm == null) this.config.KmKNmm = frame.KmKNmm
      if (partial.frameId === 'utm300' && this.config.testMode === 'compression' && !partial.testMode) {
        // keep current mode
      }
      if (partial.frameId !== 'utm300' && this.config.testMode === 'tension') {
        this.config.testMode = 'compression'
        this.config.specimenKind = 'cube'
      }
    }
    if (partial.testMode === 'tension') {
      this.config.frameId = 'utm300'
      this.config.capacityKN = FRAMES.utm300.capacityKN
      this.config.KmKNmm = FRAMES.utm300.KmKNmm
      if (!partial.specimenKind) this.config.specimenKind = 'rilem_notched'
      if (!partial.control || partial.control === 'force') this.config.control = 'cmod'
    }
    if (
      rebuildSpecimen ||
      partial.grade ||
      partial.model ||
      partial.sizeMm ||
      partial.friction ||
      partial.seed ||
      partial.specimenKind ||
      partial.testMode ||
      partial.constitutiveEngine ||
      partial.phiAgg != null ||
      partial.alphaItz != null ||
      partial.heightMm != null ||
      partial.fcOverrideMPa !== undefined
    ) {
      this.swapSpecimen(partial.seed ?? this.config.seed)
    }
  }

  swapSpecimen(seed = Math.floor(Math.random() * 1e9)): void {
    this.config.seed = seed
    this.material = buildMaterial(this.config)
    this.applyEccentricity()
    this.memory = createMemory()
    this.field = createField(this.material)
    this.contacted = false
    this.time = 0
    this.platenMm = 0
    this.dispMm = 0
    this.crossheadMm = 0
    this.loadKN = 0
    this.peakLoadKN = 0
    this.stressMPa = 0
    this.peakStressMPa = 0
    this.epsA = 0
    this.epsGauge = 0
    this.peakEps = 0
    this.damage = 0
    this.rateMPaps = 0
    this.rateKNps = 0
    this.snapThrough = false
    this.snapBack = false
    this.history = []
    this.alarms = []
    this.lastStress = 0
    this.lastLoad = 0
    this.targetStress = null
    this.targetStrain = null
    this.jogDir = 0
    this.sampleClock = 0
    this.pendingLoad = false
    this.platenStrain = 0
    this.serration = 0
    this.noiseRng = createRng(seed)
    this.filteredStress = 0
    this.rawStressMPa = 0
    this.rawLoadKN = 0
    this.aiInferenceMs = 0
    this.aiUqWidth = 0
    this.aiGuardrailPass = true
    this.sigmaLow = 0
    this.sigmaHigh = 0
    this.sim2realRmse = null
    this.pinnPeakHint = 0
    this.pinn.reset()
    updateField(this.field, this.material, 0, 0, 0)
    this.phase = this.doorClosed ? 'idle' : 'idle'
  }

  setDoor(closed: boolean): void {
    if (!closed && (this.phase === 'loading' || this.phase === 'snap' || this.phase === 'unloading')) {
      this.raise('SAFE-DOOR', 'alarm', '加载过程中防护门打开，已联锁停机。', 'Safety door opened during loading; motion interlocked.')
      this.emergencyStop()
    }
    this.doorClosed = closed
  }

  setDoorHidden(hidden: boolean): void {
    this.doorHidden = hidden
  }

  zeroSensors(): void {
    if (this.phase === 'loading' || this.phase === 'snap') return
    this.dispMm = 0
    this.crossheadMm = 0
    this.loadKN = 0
    this.stressMPa = 0
    this.epsA = 0
    this.epsGauge = 0
    this.memory = createMemory()
  }

  jog(direction: number): void {
    if (this.phase === 'estop' || this.phase === 'loading' || this.phase === 'snap') return
    this.operatorMode = 'jog'
    this.jogDir = Math.sign(direction)
    this.phase = 'contacting'
  }

  stopJog(): void {
    this.jogDir = 0
    if (this.phase === 'contacting') this.phase = this.contacted ? 'ready' : 'idle'
  }

  seat(): void {
    if (this.phase === 'estop' || this.contacted) return
    this.pendingLoad = false
    this.phase = 'contacting'
  }

  cycleStart(): boolean {
    if (this.phase === 'estop') {
      this.raise('ESTOP', 'alarm', '急停未复位。', 'Emergency stop is latched.')
      return false
    }
    if (!this.doorClosed) {
      this.raise('SAFE-DOOR', 'alarm', '防护门未关闭，禁止加载。', 'Safety door is open; loading is inhibited.')
      return false
    }
    if (this.config.testMode === 'tension' && !FRAMES[this.config.frameId].supportsTension) {
      this.raise('FRAME', 'alarm', '当前机架不支持拉伸，请切换至 UTM-300T。', 'Current frame does not support tension; switch to UTM-300T.')
      return false
    }
    if (this.phase === 'failed') return false
    if (!this.contacted) {
      this.pendingLoad = true
      this.phase = 'contacting'
      return true
    }
    this.phase = 'loading'
    this.snapThrough = false
    this.snapBack = false
    if (this.targetStrain == null && this.targetStress == null) {
      this.targetStrain = this.config.testMode === 'tension' ? TENSION_STRAIN_LIMIT : STRAIN_LIMIT
    }
    return true
  }

  hold(): void {
    if (this.phase === 'loading' || this.phase === 'unloading' || this.phase === 'snap' || this.phase === 'contacting') {
      this.phase = 'holding'
      this.jogDir = 0
    }
  }

  resume(): void {
    if (this.phase === 'holding') this.phase = this.contacted ? 'loading' : 'contacting'
  }

  emergencyStop(): void {
    this.phase = 'estop'
    this.jogDir = 0
    this.raise('ESTOP', 'alarm', '紧急停止已触发。', 'Emergency stop actuated.')
  }

  resetEstop(): void {
    if (this.phase !== 'estop') return
    this.phase = this.contacted ? 'ready' : 'idle'
    this.alarms = this.alarms.filter((a) => a.code !== 'ESTOP')
  }

  beginUnload(targetStress = 0.5): void {
    this.phase = 'unloading'
    this.unloadTarget = Math.max(0, targetStress)
    this.targetStress = null
  }

  setTargets(target: { stress?: number | null; strain?: number | null }): void {
    this.targetStress = target.stress ?? null
    this.targetStrain = target.strain ?? null
  }

  advance(dt: number): void {
    if (dt <= 0) return
    if (this.phase === 'estop' || this.phase === 'holding' || this.phase === 'failed' || this.phase === 'idle' || this.phase === 'ready') {
      if (this.phase === 'holding') this.time += dt
      return
    }

    this.time += dt
    this.clearTransientAlarms()

    if (this.phase === 'contacting') {
      this.advanceContact(dt)
      this.record(dt)
      return
    }

    if (this.phase === 'unloading') {
      this.advanceUnload(dt)
      this.record(dt)
      return
    }

    if (this.phase === 'loading' || this.phase === 'snap') {
      this.advanceLoad(dt)
      this.record(dt)
    }
  }

  imposeStrain(eps: number): void {
    this.contacted = true
    this.config.sensorNoise = false
    const tension = this.config.testMode === 'tension'
    if (tension) {
      this.applyGaugeStrain(Math.max(0, eps))
    } else {
      this.applyStrain(platenStrainFromMaterial(eps))
    }
    this.dispMm = this.epsGauge * this.gaugeLength()
    this.updateCrossheadFromForce()
    this.platenMm = CONTACT_GAP_MM + Math.abs(this.dispMm)
  }

  runToFailure(maxTime = 400, dt = 0.02): MachineSnapshot {
    this.doorClosed = true
    this.contacted = true
    this.phase = 'loading'
    this.targetStrain = this.config.testMode === 'tension' ? TENSION_STRAIN_LIMIT : STRAIN_LIMIT
    this.targetStress = null
    let t = 0
    while (t < maxTime) {
      const phase = this.snapshot().phase
      if (phase === 'failed' || phase === 'estop') break
      this.advance(dt)
      t += dt
    }
    return this.snapshot()
  }

  private gaugeLength(): number {
    return this.material.Lg
  }

  private areaMm2(): number {
    return specimenAreaMm2(this.config.specimenKind, this.config.sizeMm)
  }

  private advanceContact(dt: number): void {
    const speed = this.jogDir !== 0 ? this.jogDir * 4 : 6
    this.platenMm = clamp(this.platenMm + speed * dt, 0, CONTACT_GAP_MM + 2)
    this.crossheadMm = this.platenMm
    if (this.platenMm >= CONTACT_GAP_MM) {
      this.contacted = true
      this.platenMm = CONTACT_GAP_MM
      this.dispMm = 0
      this.crossheadMm = CONTACT_GAP_MM
      this.jogDir = 0
      this.raise('CONTACT', 'info', '夹具已接触试件，可清零后加载。', 'Fixtures are in contact; zero sensors, then load.')
      if (this.pendingLoad) {
        this.pendingLoad = false
        this.phase = 'loading'
        this.targetStrain = this.targetStrain ?? (this.config.testMode === 'tension' ? TENSION_STRAIN_LIMIT : STRAIN_LIMIT)
      } else {
        this.phase = 'ready'
      }
    }
    if (this.jogDir < 0 && this.platenMm <= 0) {
      this.jogDir = 0
      this.phase = 'idle'
    }
  }

  private advanceLoad(dt: number): void {
    const mode = this.config.control
    if (mode === 'force' || this.phase === 'snap') {
      this.advanceForceControl(dt)
    } else if (mode === 'cmod') {
      this.advanceCmodControl(dt)
    } else if (mode === 'extensometer') {
      this.advanceExtensometerControl(dt)
    } else {
      this.advanceCrossheadControl(dt)
    }

    if (Math.abs(this.loadKN) > this.config.capacityKN) {
      this.raise('OVERLOAD', 'alarm', '荷载超过试验机量程。', 'Load exceeds machine capacity.')
      this.emergencyStop()
      return
    }

    const limit = this.config.testMode === 'tension' ? TENSION_STRAIN_LIMIT : STRAIN_LIMIT
    const peakRef = this.config.testMode === 'tension' ? this.material.ft : this.material.fPeak
    if (
      this.epsGauge >= limit ||
      (this.peakStressMPa > 0 && this.stressMPa < 0.2 * this.peakStressMPa && this.epsGauge > (this.config.testMode === 'tension' ? this.material.epsT0 : this.material.epsC0))
    ) {
      void peakRef
      this.finishFailure()
    }
  }

  /** Force control: brittle snap-through once the peak cannot carry the commanded load. */
  private advanceForceControl(dt: number): void {
    const tension = this.config.testMode === 'tension'
    const rate = this.config.stressRate
    if (this.phase !== 'snap') {
      const desired = this.stressMPa + rate * dt
      const peak = tension ? this.material.ft : this.material.fPeak
      if (this.targetStress != null && desired >= this.targetStress && this.peakStressMPa < peak * 0.995) {
        const eps = tension ? tensionStrainAtStress(this.material, this.targetStress) : strainAtStressAscending(this.material, this.targetStress)
        if (eps != null) {
          if (tension) this.applyGaugeStrain(eps)
          else this.applyStrain(platenStrainFromMaterial(eps))
          this.phase = 'holding'
          return
        }
      }
      if (desired < peak * 0.999 && this.memory.eps <= (tension ? this.material.epsT0 : this.material.epsC0)) {
        const eps = tension ? tensionStrainAtStress(this.material, desired) : strainAtStressAscending(this.material, desired)
        if (eps != null) {
          if (tension) this.applyGaugeStrain(eps)
          else this.applyStrain(platenStrainFromMaterial(eps))
          return
        }
      }
      this.phase = 'snap'
      this.snapThrough = true
      this.raise('SNAP', 'warn', '力控加载越过峰值，试件发生脆性失稳破坏。', 'Force control passed the peak; brittle snap-through failure.')
    }
    const snapRate = this.config.grade === 'C80' || this.config.grade === 'C60' || tension ? 0.02 : 0.011
    if (tension) this.applyGaugeStrain(this.epsGauge + snapRate * dt)
    else this.applyStrain(this.platenStrain + snapRate * dt)
    if (this.stressMPa < 0.3 * this.peakStressMPa) this.finishFailure()
  }

  /**
   * Crosshead stroke control with finite Km.
   * Instability when Km + Ks(ε) ≤ 0 → snap-back / sudden drop.
   */
  private advanceCrossheadControl(dt: number): void {
    const tension = this.config.testMode === 'tension'
    const rateMmS = this.config.dispRateMmMin / 60
    const dCross = rateMmS * dt
    const area = this.areaMm2()
    const L = this.gaugeLength()
    const Ks = specimenTangentKNPerMm(this.material, this.epsGauge, area, tension)
    const Km = Math.max(50, this.config.KmKNmm)
    const denom = Km + Ks

    if (this.phase !== 'snap' && Ks < 0 && denom <= 0) {
      this.phase = 'snap'
      this.snapBack = true
      this.snapThrough = true
      this.raise('SNAPBACK', 'warn', '机架刚度不足，试件发生回跳失稳（snap-back）。', 'Frame too soft; specimen snap-back instability.')
    }

    if (this.phase === 'snap') {
      const surge = Math.max(0.01, (-Ks) / Math.max(Km, 1) * 0.025)
      if (tension) this.applyGaugeStrain(this.epsGauge + surge * dt * 80)
      else this.applyStrain(this.platenStrain + surge * dt)
      this.updateCrossheadFromForce()
      if (this.stressMPa < 0.25 * this.peakStressMPa) this.finishFailure()
      return
    }

    // δ̇_s = δ̇_c · Km / (Km + Ks) while the closed loop remains stable.
    const dSpecMm = dCross * (Km / Math.max(denom, 1e-3))
    const dEps = dSpecMm / L
    let nextGauge = this.epsGauge + Math.max(0, dEps)
    if (!Number.isFinite(nextGauge)) nextGauge = this.epsGauge + dCross / L

    if (this.targetStrain != null && nextGauge >= this.targetStrain && this.stressMPa < this.peakStressMPa * 0.98) {
      nextGauge = this.targetStrain
      if (tension) this.applyGaugeStrain(nextGauge)
      else this.applyStrain(platenStrainFromMaterial(nextGauge))
      this.phase = 'holding'
      return
    }
    if (tension) this.applyGaugeStrain(nextGauge)
    else this.applyStrain(platenStrainFromMaterial(nextGauge))
    this.updateCrossheadFromForce()
  }

  /** Axial extensometer closed loop — drives gauge strain directly (stiff measurement). */
  private advanceExtensometerControl(dt: number): void {
    const tension = this.config.testMode === 'tension'
    const rateMmS = this.config.dispRateMmMin / 60
    const dEps = (rateMmS * dt) / this.gaugeLength()
    let next = this.epsGauge + dEps
    if (this.targetStrain != null && next >= this.targetStrain && this.stressMPa < this.peakStressMPa * 0.98) {
      next = this.targetStrain
      if (tension) this.applyGaugeStrain(next)
      else this.applyStrain(platenStrainFromMaterial(next))
      this.phase = 'holding'
      return
    }
    if (tension) this.applyGaugeStrain(next)
    else this.applyStrain(platenStrainFromMaterial(next))
    this.updateCrossheadFromForce()
  }

  /** CMOD / circumferential control — stabilises post-peak for C80 and tension. */
  private advanceCmodControl(dt: number): void {
    const tension = this.config.testMode === 'tension'
    const rateMmS = Math.max(this.config.dispRateMmMin, 0.05) / 60
    if (tension) {
      const dW = rateMmS * dt
      const dEps = dW / Math.max(this.material.Lg, 1)
      this.applyGaugeStrain(this.epsGauge + dEps)
    } else {
      // Circumferential proxy: advance lateral strain demand → axial via Poisson map.
      const dEpsT = (rateMmS * dt) / Math.max(this.config.sizeMm, 1)
      const nu = Math.max(0.2, this.stressMPa / Math.max(this.material.fPeak, 1) > 0.7 ? 0.45 : 0.22)
      const dEpsA = dEpsT / nu
      this.applyStrain(platenStrainFromMaterial(this.epsGauge + dEpsA))
    }
    this.updateCrossheadFromForce()
    // CMOD control never triggers snap-back.
    this.snapBack = false
  }

  private advanceUnload(dt: number): void {
    const unloadRateMmS = Math.max(this.config.dispRateMmMin, 0.45) / 60
    const dEps = (unloadRateMmS * dt) / this.gaugeLength()
    const next = Math.max(this.memory.plasticStrain, this.epsGauge - dEps)
    if (this.config.testMode === 'tension') this.applyGaugeStrain(next)
    else this.applyStrain(platenStrainFromMaterial(next))
    this.updateCrossheadFromForce()
    if (this.stressMPa <= this.unloadTarget + 0.05) this.phase = 'holding'
  }

  private applyStrain(platenStrain: number): void {
    this.platenStrain = Math.max(0, platenStrain)
    const materialStrain = seatingMaterialStrain(this.platenStrain)
    if (this.config.constitutiveEngine === 'meso_pinn') {
      this.applyPinn(materialStrain, false)
    } else {
      this.memory = stepConstitutive(this.material, this.memory, materialStrain, {
        tension: false,
        rng: this.noiseRng,
      })
      this.sigmaLow = this.memory.sigma
      this.sigmaHigh = this.memory.sigma
      this.aiUqWidth = 0
      this.aiInferenceMs = 0
      this.aiGuardrailPass = true
    }
    this.epsA = this.platenStrain
    this.epsGauge = materialStrain
    this.commitStress(this.memory.sigma)
  }

  private applyGaugeStrain(eps: number): void {
    const e = Math.max(0, eps)
    if (this.config.constitutiveEngine === 'meso_pinn') {
      this.applyPinn(e, true)
    } else {
      this.memory = stepConstitutive(this.material, this.memory, e, {
        tension: true,
        rng: this.noiseRng,
      })
      this.sigmaLow = this.memory.sigma
      this.sigmaHigh = this.memory.sigma
      this.aiUqWidth = 0
      this.aiInferenceMs = 0
      this.aiGuardrailPass = true
    }
    this.epsGauge = e
    this.epsA = e
    this.platenStrain = e
    this.commitStress(this.memory.sigma)
  }

  private applyPinn(eps: number, tension: boolean): void {
    const grade = GRADES[this.config.grade]
    const mode = tension ? 'tension' : 'compression'
    const fcu =
      this.config.fcOverrideMPa != null && this.config.fcOverrideMPa > 0
        ? this.config.fcOverrideMPa
        : grade.fcuMean
    const input = {
      mode: mode as 'compression' | 'tension',
      fcu,
      Lmm: this.config.sizeMm,
      mu: this.config.friction,
      phiAgg: this.config.phiAgg,
      alphaItz: this.config.alphaItz,
      Km: this.config.KmKNmm,
      eps,
      epsPeakHint: tension ? this.material.epsT0 : this.material.epsC0,
      E0: this.material.Ec,
    }
    let out = this.pinn.evaluate(input)
    this.pinnPeakHint = Math.max(this.pinnPeakHint, out.sigma)
    if (this.config.sim2realMode === 'few_shot') {
      const scales = physicsScales(input)
      const s = Math.min(1, Math.max(0, eps / scales.epsMax))
      out = wrapWithSim2Real(out, getAdapter(mode), s, this.pinnPeakHint)
    }
    this.memory.eps = eps
    this.memory.epsMax = Math.max(this.memory.epsMax, eps)
    this.memory.sigma = out.sigma
    this.memory.damage = out.damage
    if (tension) this.memory.damageT = out.damage
    else this.memory.damageC = out.damage
    this.memory.aeEnergy = out.aeEnergy
    this.memory.cmodMm = tension ? Math.max(0, (eps - this.material.epsT0) * this.material.Lg) : 0
    this.memory.elasticStrain = eps * (1 - out.damage)
    this.memory.plasticStrain = Math.max(0, eps - this.memory.elasticStrain)
    this.sigmaLow = out.sigmaLow
    this.sigmaHigh = out.sigmaHigh
    this.aiInferenceMs = out.inferenceMs
    this.aiUqWidth = out.uqWidth
    this.aiGuardrailPass = out.guardrailPass
  }

  private commitStress(sigma: number): void {
    this.stressMPa = sigma
    this.damage = this.memory.damage
    this.updateSensors(sigma)
    this.dispMm = this.epsGauge * this.gaugeLength()
    this.platenMm = CONTACT_GAP_MM + Math.abs(this.dispMm)
    this.updateCrossheadFromForce()
    if (this.stressMPa >= this.peakStressMPa) {
      this.peakStressMPa = this.stressMPa
      this.peakLoadKN = this.loadKN
      this.peakEps = this.epsGauge
    }
    updateField(this.field, this.material, this.epsGauge, this.stressMPa, this.damage)
  }

  private updateCrossheadFromForce(): void {
    const seat = Math.min(0.04, Math.abs(this.loadKN) * 0.00002)
    this.crossheadMm = CONTACT_GAP_MM + Math.abs(this.dispMm) + Math.abs(this.loadKN) / Math.max(this.config.KmKNmm, 1) + seat
  }

  private finishFailure(): void {
    this.phase = 'failed'
    this.failureNote()
  }

  private failureNote(): void {
    const tension = this.config.testMode === 'tension'
    if (tension) {
      this.raise('FAIL', 'info', '试件发生拉伸断裂 / 裂缝局部化。', 'Tensile fracture / crack localisation.')
      return
    }
    const mode = dominantFailure(this.material, this.damage)
    if (mode === 'hourglass') {
      this.raise('FAIL', 'info', '试件呈双锥/沙漏型破坏，侧边剥落。', 'Hourglass / double-pyramid failure with side spalling.')
    } else if (mode === 'splitting') {
      this.raise('FAIL', 'info', '试件呈竖向劈裂破坏。', 'Vertical columnar splitting failure.')
    }
  }

  private applySerration(sigma: number): number {
    // Micro-serrations only when AE burst fires — energy-coupled, not arbitrary.
    if (this.memory.aeHits > 0 && this.memory.eps >= this.memory.epsMax - 1e-12) {
      const lastBurst = this.history.length > 0 ? this.memory.aeHits - (this.history[this.history.length - 1]?.aeHits ?? 0) : 0
      if (lastBurst > 0) {
        const drop = 0.002 * lastBurst * Math.max(sigma, this.peakStressMPa * 0.5)
        this.serration = Math.max(this.serration, drop)
      }
    }
    this.serration *= 0.78
    return Math.max(0, sigma - this.serration)
  }

  private updateSensors(trueStress: number): void {
    const areaLoad = loadFromStress(trueStress, this.config.sizeMm, this.config.specimenKind)
    if (!this.config.sensorNoise) {
      this.rawStressMPa = trueStress
      this.rawLoadKN = areaLoad
      this.filteredStress = trueStress
      this.loadKN = areaLoad
      this.stressMPa = trueStress
      return
    }
    const n1 = this.noiseRng() - 0.5
    const ripple = Math.sin(this.time * 37.0) * 0.01 + Math.sin(this.time * 11.0) * 0.005
    const serrated = this.applySerration(trueStress)
    const loadNoise = n1 * 0.35 + ripple * 1.4
    const area = this.areaMm2()
    this.rawStressMPa = Math.max(0, serrated + loadNoise * (1000 / area))
    this.rawLoadKN = Math.max(0, loadFromStress(this.rawStressMPa, this.config.sizeMm, this.config.specimenKind) + loadNoise * 0.15)
    this.filteredStress = this.filteredStress === 0 ? trueStress : this.filteredStress * 0.72 + trueStress * 0.28
    this.stressMPa = this.filteredStress
    this.loadKN = loadFromStress(this.stressMPa, this.config.sizeMm, this.config.specimenKind)
  }

  private record(dt: number): void {
    this.rateMPaps = dt > 0 ? (this.stressMPa - this.lastStress) / dt : 0
    this.rateKNps = dt > 0 ? (this.loadKN - this.lastLoad) / dt : 0
    this.lastStress = this.stressMPa
    this.lastLoad = this.loadKN
    this.sampleClock += dt
    if (this.sampleClock < 0.04 && this.history.length > 0) return
    this.sampleClock = 0
    const strainNoise = this.config.sensorNoise ? (this.noiseRng() - 0.5) * 4e-6 : 0
    const epsShown = Math.max(0, this.epsA + strainNoise)
    const epsGaugeShown = Math.max(0, this.epsGauge + strainNoise * 0.5)
    const tension = this.config.testMode === 'tension'
    const epsT = tension ? 0 : lateralStrain(this.material, this.epsGauge, this.stressMPa)
    let epsApparent: number | undefined
    if (!tension && this.config.sim2realMode === 'few_shot' && this.config.constitutiveEngine === 'meso_pinn') {
      const ad = getAdapter('compression')
      if (ad.machine_coupled) {
        epsApparent = apparentStrain(epsGaugeShown, this.stressMPa, ad, this.gaugeLength(), this.areaMm2())
      }
    }
    this.history.push({
      time: this.time,
      loadKN: this.loadKN,
      stressMPa: this.stressMPa,
      rawLoadKN: this.rawLoadKN,
      rawStressMPa: this.rawStressMPa,
      filteredLoadKN: this.loadKN,
      filteredStressMPa: this.stressMPa,
      epsA: epsShown,
      epsGauge: epsGaugeShown,
      epsApparent,
      epsT,
      epsV: volumetricStrain(this.epsGauge, epsT),
      dispMm: this.dispMm,
      crossheadMm: this.crossheadMm,
      damage: this.damage,
      damageC: this.memory.damageC,
      sigmaLow: this.sigmaLow,
      sigmaHigh: this.sigmaHigh,
      aiInferenceMs: this.aiInferenceMs,
      damageT: this.memory.damageT,
      secantMPa: secantModulus(this.material, this.epsGauge, this.stressMPa),
      rateMPaps: this.rateMPaps,
      rateKNps: this.rateKNps,
      aeEnergy: this.memory.aeEnergy,
      aeHits: this.memory.aeHits,
      cmodMm: this.memory.cmodMm,
      plasticStrain: this.memory.plasticStrain,
    })
    if (this.history.length > 6000) this.history.splice(0, this.history.length - 6000)
  }

  private raise(code: string, level: AlarmItem['level'], zh: string, en: string): void {
    if (this.alarms.some((a) => a.code === code && a.level === level)) return
    this.alarms.unshift({ code, level, zh, en })
    if (this.alarms.length > 30) this.alarms.pop()
  }

  private clearTransientAlarms(): void {
    if (this.doorClosed) this.alarms = this.alarms.filter((a) => a.code !== 'SAFE-DOOR' || a.level === 'alarm')
  }
}

export function measuredStrength(machine: CompressionMachine): number {
  return machine.peakStressMPa
}

export function previewPeakLoad(grade: GradeId, sizeMm: SpecimenSizeMm, kind: SpecimenKind = 'cube'): number {
  const f = kind === 'cube' ? GRADES[grade].fcuMean : GRADES[grade].fcMean
  return loadFromStress(f, sizeMm, kind)
}

export function stressRateFromLoadRate(loadKNps: number, sizeMm: number, kind: SpecimenKind = 'cube'): number {
  return stressFromLoad(loadKNps, sizeMm, kind)
}

export { envelopeStress, tensionEnvelope }
