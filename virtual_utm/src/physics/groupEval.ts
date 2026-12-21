import { sizeConversionFactor } from './specimen'
import type { GradeId, GroupEvaluation, SpecimenSizeMm } from './types'
import { round1 } from './types'

/**
 * GB/T 50081 three-cube group evaluation.
 * Strengths are the values already converted to the 150 mm equivalent, MPa.
 */
export function evaluateGroup(
  measuredOrConverted: number[],
  sizeMm: SpecimenSizeMm = 150,
  grade: GradeId = 'C30',
  alreadyConverted = true,
): GroupEvaluation {
  const sizeFactor = sizeConversionFactor(sizeMm, grade)
  const values = measuredOrConverted.map((v) => round1(alreadyConverted ? v : v * sizeFactor))

  if (values.length < 3) {
    return {
      values,
      mean: values.length ? round1(values.reduce((a, b) => a + b, 0) / values.length) : 0,
      median: 0,
      representative: null,
      rule: 'incomplete',
      maxDev: 0,
      minDev: 0,
      sizeFactor,
      noteZh: '一组试件应为 3 块，当前数量不足。',
      noteEn: 'A standard group requires 3 cubes; the set is incomplete.',
    }
  }

  const trio = values.slice(0, 3)
  const sorted = [...trio].sort((a, b) => a - b)
  const min = sorted[0]
  const median = sorted[1]
  const max = sorted[2]
  const mean = round1((trio[0] + trio[1] + trio[2]) / 3)
  const maxDev = median > 0 ? (max - median) / median : 0
  const minDev = median > 0 ? (median - min) / median : 0
  const maxOut = maxDev > 0.15
  const minOut = minDev > 0.15

  if (maxOut && minOut) {
    return {
      values: trio,
      mean,
      median,
      representative: null,
      rule: 'invalid',
      maxDev,
      minDev,
      sizeFactor,
      noteZh: '最大值与最小值与中间值的差值均超过中间值的 15%，该组试验结果无效。',
      noteEn: 'Both the maximum and the minimum deviate from the median by more than 15%; the group is invalid.',
    }
  }

  if (maxOut || minOut) {
    return {
      values: trio,
      mean,
      median: round1(median),
      representative: round1(median),
      rule: 'median',
      maxDev,
      minDev,
      sizeFactor,
      noteZh: '最大值或最小值中有一个与中间值的差值超过中间值的 15%，剔除最大及最小值，取中间值。',
      noteEn: 'One extreme deviates from the median by more than 15%; discard max and min and take the median.',
    }
  }

  return {
    values: trio,
    mean,
    median: round1(median),
    representative: mean,
    rule: 'mean',
    maxDev,
    minDev,
    sizeFactor,
    noteZh: '三个测值均未超差，取算术平均值作为该组抗压强度。',
    noteEn: 'No value deviates from the median by more than 15%; the group strength is the arithmetic mean.',
  }
}

export function convertMeasured(measuredMPa: number, sizeMm: SpecimenSizeMm, grade: GradeId): number {
  return round1(measuredMPa * sizeConversionFactor(sizeMm, grade))
}
