import type { TelemetrySample } from './types'
import type { MachineConfig } from './engine'
import { GRADES } from './grades'

function metaHeader(config?: MachineConfig): string {
  if (!config) return ''
  const g = GRADES[config.grade]
  return [
    `# frame=${config.frameId}`,
    `# Km_kN_per_mm=${config.KmKNmm}`,
    `# control_mode=${config.control}`,
    `# test_mode=${config.testMode}`,
    `# friction_mu=${config.friction}`,
    `# eccentricity_mm=${config.eccentricityMm}`,
    `# G_f=${g.Gf}`,
    `# grade=${config.grade}`,
    `# size_mm=${config.sizeMm}`,
    `# specimen=${config.specimenKind}`,
    `# capacity_kN=${config.capacityKN}`,
  ].join('\n')
}

const HEADER =
  'time,load_kN,stress_MPa,raw_stress_MPa,eps_a,eps_gauge,eps_t,eps_v,disp_mm,crosshead_mm,damage,damage_c,damage_t,secant_MPa,ae_energy,ae_hits,cmod_mm,plastic_strain'

export function exportTelemetryCsv(history: TelemetrySample[], config?: MachineConfig): string {
  const rows = history.map((s) =>
    [
      s.time,
      s.loadKN,
      s.stressMPa,
      s.rawStressMPa,
      s.epsA,
      s.epsGauge,
      s.epsT,
      s.epsV,
      s.dispMm,
      s.crossheadMm,
      s.damage,
      s.damageC,
      s.damageT,
      s.secantMPa,
      s.aeEnergy,
      s.aeHits,
      s.cmodMm,
      s.plasticStrain,
    ]
      .map((v) => (typeof v === 'number' ? v.toPrecision(7) : v))
      .join(','),
  )
  const meta = metaHeader(config)
  return [meta, HEADER, ...rows].filter(Boolean).join('\n')
}

export interface OverlayPoint {
  epsA: number
  stressMPa: number
  time?: number
  loadKN?: number
}

export function parseOverlayCsv(text: string): OverlayPoint[] {
  const lines = text
    .trim()
    .split(/\r?\n/)
    .filter((line) => line && !line.startsWith('#'))
  if (lines.length < 2) return []
  const header = lines[0].split(',').map((h) => h.trim().toLowerCase())
  const idx = (names: string[]) => header.findIndex((h) => names.includes(h))
  const iEps = idx(['eps_a', 'epsa', 'eps_gauge', 'strain', 'eax', 'eps'])
  const iStress = idx(['stress_mpa', 'stress', 'sigma', 'fcc'])
  const iTime = idx(['time', 't'])
  const iLoad = idx(['load_kn', 'load', 'force'])
  const points: OverlayPoint[] = []
  for (const line of lines.slice(1)) {
    const cols = line.split(',').map((c) => c.trim())
    const epsA = iEps >= 0 ? Number(cols[iEps]) : Number.NaN
    let stress = iStress >= 0 ? Number(cols[iStress]) : Number.NaN
    const load = iLoad >= 0 ? Number(cols[iLoad]) : undefined
    if (!Number.isFinite(stress) && load != null && Number.isFinite(load)) stress = load
    if (!Number.isFinite(epsA) || !Number.isFinite(stress)) continue
    points.push({
      epsA,
      stressMPa: stress,
      time: iTime >= 0 ? Number(cols[iTime]) : undefined,
      loadKN: load,
    })
  }
  return points
}

export function rmseAgainstOverlay(history: TelemetrySample[], overlay: OverlayPoint[]): number | null {
  if (history.length < 2 || overlay.length < 2) return null
  let sum = 0
  let n = 0
  for (const point of overlay) {
    const model = interpolateStress(history, point.epsA)
    if (model == null) continue
    const err = model - point.stressMPa
    sum += err * err
    n += 1
  }
  if (n == 0) return null
  return Math.sqrt(sum / n)
}

function interpolateStress(history: TelemetrySample[], epsA: number): number | null {
  if (epsA < history[0].epsA || epsA > history[history.length - 1].epsA) {
    let best = history[0]
    let bestD = Math.abs(history[0].epsA - epsA)
    for (const sample of history) {
      const d = Math.abs(sample.epsA - epsA)
      if (d < bestD) {
        best = sample
        bestD = d
      }
    }
    return bestD < 2e-4 ? best.stressMPa : null
  }
  for (let i = 1; i < history.length; i += 1) {
    const a = history[i - 1]
    const b = history[i]
    if (epsA >= a.epsA && epsA <= b.epsA) {
      const t = (epsA - a.epsA) / Math.max(1e-12, b.epsA - a.epsA)
      return a.stressMPa + (b.stressMPa - a.stressMPa) * t
    }
  }
  return null
}
