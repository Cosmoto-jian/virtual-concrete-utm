export type GradeId = 'C20' | 'C30' | 'C40' | 'C50' | 'C60' | 'C80'

export type ModelId = 'guo' | 'popovics' | 'cdp'

/** Constitutive engine: Phase-1 analytical vs Phase-2 Meso-PINN ensemble. */
export type ConstitutiveEngineId = 'analytical' | 'meso_pinn'

/** Phase-3 Sim-to-Real calibration mode on top of Meso-PINN. */
export type Sim2RealModeId = 'zero_shot' | 'few_shot'

/** Four closed-loop servo modes (Phase 1 SCI). */
export type ControlMode = 'force' | 'crosshead' | 'extensometer' | 'cmod'

export type TestMode = 'compression' | 'tension'

export type FrameId = 'yaw2000' | 'yaw3000' | 'utm300'

/** Legacy GB/T cube edge lengths. */
export type CubeSizeMm = 100 | 150 | 200

/**
 * Characteristic specimen size [mm]: cube edge or cylinder diameter.
 * Includes Vu (2020) cylinder diameters 40 / 70 / 110 / 160.
 */
export type SpecimenSizeMm = number

export type SpecimenKind =
  | 'cube'
  | 'cylinder'
  | 'prism'
  | 'dogbone'
  | 'glued_prism'
  | 'rilem_notched'

export type FailureMode = 'hourglass' | 'splitting' | 'intact' | 'tensile_crack'

export type HeatmapMode = 'texture' | 'damage' | 'stress' | 'lateral'

export type OperatorMode = 'jog' | 'auto' | 'cyclic' | 'program'

export type MachinePhase =
  | 'idle'
  | 'contacting'
  | 'ready'
  | 'loading'
  | 'holding'
  | 'unloading'
  | 'snap'
  | 'failed'
  | 'estop'

export interface GuoParams {
  alphaA: number
  alphaD: number
  epsC0: number
}

export interface GradeSpec {
  id: GradeId
  fcuK: number
  fck: number
  /** Design prism compressive strength, MPa (GB 50010). */
  fc: number
  Ec: number
  /** Laboratory mean cube strength under standard steel platens, MPa. */
  fcuMean: number
  /** Laboratory mean prism / cylinder strength used by the uniaxial law, MPa. */
  fcMean: number
  /** Mean tensile strength ft ≈ 0.09 fcMean. */
  ftMean: number
  /** Fracture energy Gf, N/mm (MPa·mm). */
  Gf: number
  epsC0: number
  alphaA: number
  alphaD: number
  nu0: number
  density: number
}

export interface FrameSpec {
  id: FrameId
  name: string
  capacityKN: number
  /** Machine stiffness Km, kN/mm. */
  KmKNmm: number
  supportsTension: boolean
}

export interface MaterialState {
  grade: GradeId
  model: ModelId
  sizeMm: SpecimenSizeMm
  friction: number
  seed: number
  specimenKind: SpecimenKind
  aspectRatio: number
  /** Intrinsic uniaxial prism peak (compression-positive), MPa. */
  fc: number
  /** Structural peak after end-friction confinement (cube/prism as tested), MPa. */
  fPeak: number
  /** Uniaxial tensile strength, MPa. */
  ft: number
  epsC0: number
  epsT0: number
  Gf: number
  /** Gauge / crack-band length for tension softening, mm. */
  Lg: number
  E0: number
  alphaA: number
  alphaD: number
  nu0: number
  Ec: number
  confinement: number
  /** Optional explicit cube/cylinder strength override from mix predictor [MPa]. */
  fcOverrideMPa?: number | null
}

export interface ConstitutiveMemory {
  /** Compression-positive axial strain for compression tests; tension-positive for tension tests. */
  eps: number
  epsMax: number
  sigma: number
  /** Compressive damage Dc ∈ [0,1). */
  damageC: number
  /** Tensile damage Dt ∈ [0,1). */
  damageT: number
  /** Active damage for current loading polarity. */
  damage: number
  plasticStrain: number
  elasticStrain: number
  unloading: boolean
  unloadOriginEps: number
  unloadOriginSigma: number
  /** Cumulative dissipated damage energy density, MPa (N·mm/mm³). */
  dissipatedEnergy: number
  aeEnergy: number
  aeHits: number
  cmodMm: number
}

export interface TelemetrySample {
  time: number
  loadKN: number
  stressMPa: number
  rawLoadKN: number
  rawStressMPa: number
  filteredLoadKN: number
  filteredStressMPa: number
  epsA: number
  epsGauge: number
  /** LVDT-apparent strain when Phase-4 machine-coupled Sim-to-Real is active. */
  epsApparent?: number
  epsT: number
  epsV: number
  dispMm: number
  crossheadMm: number
  damage: number
  damageC: number
  damageT: number
  secantMPa: number
  rateMPaps: number
  rateKNps: number
  aeEnergy: number
  aeHits: number
  cmodMm: number
  plasticStrain: number
  /** Meso-PINN 95% UQ band (MPa); equal to stress when analytical. */
  sigmaLow?: number
  sigmaHigh?: number
  aiInferenceMs?: number
}

export interface GroupSpecimen {
  id: number
  grade: GradeId
  sizeMm: SpecimenSizeMm
  seed: number
  friction: number
  peakLoadKN: number
  measuredMPa: number
  convertedMPa: number
  failureMode: FailureMode
  epsAtPeak: number
}

export interface GroupEvaluation {
  values: number[]
  mean: number
  median: number
  representative: number | null
  rule: 'mean' | 'median' | 'invalid' | 'incomplete'
  maxDev: number
  minDev: number
  sizeFactor: number
  noteZh: string
  noteEn: string
}

export interface AlarmItem {
  code: string
  level: 'info' | 'warn' | 'alarm'
  zh: string
  en: string
}

export function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value))
}

export function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t
}

export function round1(value: number): number {
  return Math.round(value * 10) / 10
}

export function cubeAreaMm2(sizeMm: number): number {
  return sizeMm * sizeMm
}

export function specimenAreaMm2(kind: SpecimenKind, sizeMm: number): number {
  if (kind === 'cylinder') {
    const d = sizeMm
    return (Math.PI * d * d) / 4
  }
  if (kind === 'dogbone') return 40 * 40
  if (kind === 'rilem_notched') return sizeMm * (sizeMm * 0.5)
  return sizeMm * sizeMm
}

/** Load kN from stress MPa and area mm². 1 MPa = 1 N/mm². */
export function loadFromStress(stressMPa: number, sizeMm: number, kind: SpecimenKind = 'cube'): number {
  return (stressMPa * specimenAreaMm2(kind, sizeMm)) / 1000
}

export function stressFromLoad(loadKN: number, sizeMm: number, kind: SpecimenKind = 'cube'): number {
  return (loadKN * 1000) / specimenAreaMm2(kind, sizeMm)
}
