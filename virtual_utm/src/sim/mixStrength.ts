/**
 * Browser-side Yeh mix-proportion → compressive strength predictor.
 *
 * Scope: scalar f_c (MPa) from 8 UCI inputs + age. Does NOT generate
 * stress–strain curves and does NOT claim virtual-UTM laboratory fidelity.
 */
import predictorJson from './yehMixPredictor.json'

export interface MixProportionInput {
  cement: number
  slag: number
  flyAsh: number
  water: number
  superplasticizer: number
  coarseAgg: number
  fineAgg: number
  ageDays: number
}

export type MixPredictorKind = 'ridge' | 'random_forest_compact'

export interface MixPrediction {
  fcMPa: number
  model: MixPredictorKind
  heldOut: { RMSE: number; MAE: number; R2: number; MAPE_pct: number }
  scopeNoteZh: string
  scopeNoteEn: string
}

interface TreeExport {
  children_left: number[]
  children_right: number[]
  feature: number[]
  threshold: number[]
  value: number[]
}

const SCOPE_ZH =
  '配合比+龄期 → 标量抗压强度 f_c；不生成应力-应变曲线，也不表示虚拟试验机复现真实试验机。'
const SCOPE_EN =
  'Mix + age → scalar compressive strength f_c only; no stress–strain generation and no claim that the virtual UTM reproduces a real machine.'

function vector(m: MixProportionInput): number[] {
  return [
    m.cement,
    m.slag,
    m.flyAsh,
    m.water,
    m.superplasticizer,
    m.coarseAgg,
    m.fineAgg,
    m.ageDays,
  ]
}

function predictRidge(x: number[]): number {
  const ridge = predictorJson.ridge
  let s = ridge.intercept
  for (let i = 0; i < x.length; i += 1) {
    const z = (x[i] - ridge.mean[i]) / ridge.scale[i]
    s += ridge.coef[i] * z
  }
  return s
}

function predictTree(tree: TreeExport, x: number[]): number {
  let node = 0
  for (;;) {
    const left = tree.children_left[node]
    const right = tree.children_right[node]
    if (left === -1 && right === -1) return tree.value[node]
    const f = tree.feature[node]
    node = x[f] <= tree.threshold[node] ? left : right
  }
}

function predictRf(x: number[]): number {
  const trees = predictorJson.random_forest_compact.trees as TreeExport[]
  let sum = 0
  for (const t of trees) sum += predictTree(t, x)
  return sum / trees.length
}

/** Default Yeh-like example mix (kg/m³) at 28 days — for UI presets only. */
export const DEFAULT_MIX: MixProportionInput = {
  cement: 350,
  slag: 0,
  flyAsh: 0,
  water: 180,
  superplasticizer: 0,
  coarseAgg: 1000,
  fineAgg: 800,
  ageDays: 28,
}

export function mixPredictorMeta() {
  return {
    version: predictorJson.version,
    dataset: predictorJson.dataset,
    citation: predictorJson.citation,
    scope: predictorJson.scope,
    protocol: predictorJson.protocol,
    ridgeHeldOut: predictorJson.ridge.held_out,
    rfHeldOut: predictorJson.random_forest_compact.held_out,
    studyReferenceRf500: predictorJson.study_reference_rf500_held_out,
    defaultModel: predictorJson.default_model as MixPredictorKind,
  }
}

export function predictMixStrength(
  mix: MixProportionInput,
  model: MixPredictorKind = 'random_forest_compact',
): MixPrediction {
  const x = vector(mix)
  const fc = model === 'ridge' ? predictRidge(x) : predictRf(x)
  const held =
    model === 'ridge' ? predictorJson.ridge.held_out : predictorJson.random_forest_compact.held_out
  return {
    fcMPa: Math.max(0, fc),
    model,
    heldOut: held,
    scopeNoteZh: SCOPE_ZH,
    scopeNoteEn: SCOPE_EN,
  }
}

/** Map predicted cube-ish f_c to nearest UI grade for Meso-PINN grade slot. */
export function nearestGradeId(fcMPa: number): 'C20' | 'C30' | 'C40' | 'C50' | 'C60' | 'C80' {
  const targets: Array<{ id: 'C20' | 'C30' | 'C40' | 'C50' | 'C60' | 'C80'; fcu: number }> = [
    { id: 'C20', fcu: 26.5 },
    { id: 'C30', fcu: 37.2 },
    { id: 'C40', fcu: 47.6 },
    { id: 'C50', fcu: 57.4 },
    { id: 'C60', fcu: 67.8 },
    { id: 'C80', fcu: 88.5 },
  ]
  let best = targets[0]
  let bestD = Math.abs(fcMPa - best.fcu)
  for (const t of targets) {
    const d = Math.abs(fcMPa - t.fcu)
    if (d < bestD) {
      best = t
      bestD = d
    }
  }
  return best.id
}
