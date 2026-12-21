import type { OverlayPoint } from '../physics/csv'
import type { TelemetrySample } from '../physics/types'

export interface PlotSeries {
  xs: number[]
  ys: number[]
  color: string
  label: string
  axis?: 'left' | 'right'
}

export interface PlotBand {
  xs: number[]
  yLow: number[]
  yHigh: number[]
  color?: string
}

export interface PlotOptions {
  formatX?: (value: number) => string
  formatY?: (value: number) => string
  formatY2?: (value: number) => string
  y2Label?: string
  clampY0?: boolean
  /** Optional translucent UQ confidence band (left axis). */
  band?: PlotBand
}

/** Collapse signed zero so tick labels never render as `-0` / `-0.0`. */
function sanitizeZero(value: number): number {
  return Math.abs(value) < 1e-12 ? 0 : value
}

function niceFormat(value: number): string {
  const v = sanitizeZero(value)
  const a = Math.abs(v)
  if (a >= 100) return v.toFixed(0)
  if (a >= 10) return v.toFixed(1)
  if (a >= 1) return v.toFixed(2)
  if (a >= 0.01) return v.toFixed(3)
  return v.toFixed(4)
}

function wrapFormat(fn: (value: number) => string): (value: number) => string {
  return (value) => {
    const text = fn(sanitizeZero(value))
    // Collapse `-0`, `-0.0`, `-0.00` (incl. toFixed rounding of tiny negatives).
    return /^-0(?:\.0+)?$/.test(text) ? text.slice(1) : text
  }
}

export function drawPlot(
  canvas: HTMLCanvasElement,
  title: string,
  xLabel: string,
  yLabel: string,
  series: PlotSeries[],
  marks: Array<{ x: number; y: number; label: string; color: string }> = [],
  options: PlotOptions = {},
): void {
  const dpr = Math.min(window.devicePixelRatio || 1, 2)
  const w = canvas.clientWidth || 320
  const h = canvas.clientHeight || 180
  if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
    canvas.width = Math.floor(w * dpr)
    canvas.height = Math.floor(h * dpr)
  }
  const ctx = canvas.getContext('2d')
  if (!ctx) return
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
  ctx.fillStyle = '#0c1116'
  ctx.fillRect(0, 0, w, h)

  // Dedicated header bar so titles never collide with Y-max ticks.
  ctx.fillStyle = '#121820'
  ctx.fillRect(0, 0, w, 22)
  ctx.fillStyle = '#d5dee8'
  ctx.font = '11px sans-serif'
  ctx.fillText(title, 8, 15)

  const hasRight = series.some((s) => s.axis === 'right')
  const padL = 48
  const padR = hasRight ? 44 : 10
  const padT = 30
  const padB = 34
  const plotW = Math.max(10, w - padL - padR)
  const plotH = Math.max(10, h - padT - padB)

  const left = series.filter((s) => s.axis !== 'right')
  const right = series.filter((s) => s.axis === 'right')
  const bounds = (items: PlotSeries[]) => {
    let minX = Infinity
    let maxX = -Infinity
    let minY = Infinity
    let maxY = -Infinity
    for (const s of items) {
      for (let i = 0; i < s.xs.length; i += 1) {
        minX = Math.min(minX, s.xs[i])
        maxX = Math.max(maxX, s.xs[i])
        minY = Math.min(minY, s.ys[i])
        maxY = Math.max(maxY, s.ys[i])
      }
    }
    return { minX, maxX, minY, maxY }
  }

  const all = bounds(series)
  let minX = all.minX
  let maxX = all.maxX
  let minY = bounds(left.length ? left : series).minY
  let maxY = bounds(left.length ? left : series).maxY
  let minY2 = bounds(right).minY
  let maxY2 = bounds(right).maxY
  if (options.band && options.band.xs.length) {
    for (let i = 0; i < options.band.xs.length; i += 1) {
      minX = Math.min(minX, options.band.xs[i])
      maxX = Math.max(maxX, options.band.xs[i])
      minY = Math.min(minY, options.band.yLow[i])
      maxY = Math.max(maxY, options.band.yHigh[i])
    }
  }
  if (!Number.isFinite(minX)) {
    minX = 0
    maxX = 1
    minY = 0
    maxY = 1
    minY2 = 0
    maxY2 = 1
  }
  if (maxX - minX < 1e-9) maxX = minX + 1
  if (maxY - minY < 1e-9) maxY = minY + 1
  if (!Number.isFinite(minY2) || maxY2 - minY2 < 1e-9) {
    minY2 = 0
    maxY2 = 1
  }
  const rawMinY = Number.isFinite(minY) ? minY : 0
  const rawMinY2 = Number.isFinite(minY2) ? minY2 : 0
  const leftSeries = left.length ? left : series
  // Empty / ready plots (no samples) and non-negative channels (σ, F, Es, CMOD, …) clamp to 0.
  const leftEmpty = leftSeries.every((s) => s.ys.length === 0)
  const leftNonNeg = leftEmpty || leftSeries.every((s) => s.ys.every((v) => v >= -1e-9))
  const rightEmpty = right.every((s) => s.ys.length === 0)
  const rightNonNeg = rightEmpty || (right.length > 0 && right.every((s) => s.ys.every((v) => v >= -1e-9)))
  const yPad = (maxY - minY) * 0.08
  minY -= yPad
  maxY += yPad
  if ((options.clampY0 || leftNonNeg) && rawMinY >= -1e-9) minY = 0
  const yPad2 = (maxY2 - minY2) * 0.08
  minY2 -= yPad2
  maxY2 += yPad2
  // Always clamp non-negative right-axis series (D, δLVDT, AE, CMOD) to yMin=0.
  if (rightNonNeg && rawMinY2 >= -1e-9) minY2 = 0
  minY = sanitizeZero(minY)
  minY2 = sanitizeZero(minY2)

  const xOf = (x: number) => padL + ((x - minX) / (maxX - minX)) * plotW
  const yOf = (y: number) => padT + (1 - (y - minY) / (maxY - minY)) * plotH
  const y2Of = (y: number) => padT + (1 - (y - minY2) / (maxY2 - minY2)) * plotH
  const formatX = wrapFormat(options.formatX ?? niceFormat)
  const formatY = wrapFormat(options.formatY ?? niceFormat)
  const formatY2 = wrapFormat(options.formatY2 ?? niceFormat)

  ctx.strokeStyle = '#24303a'
  ctx.lineWidth = 1
  ctx.beginPath()
  for (let i = 0; i <= 4; i += 1) {
    const y = padT + (plotH * i) / 4
    ctx.moveTo(padL, y)
    ctx.lineTo(padL + plotW, y)
  }
  ctx.stroke()

  ctx.fillStyle = '#7f8f9e'
  ctx.font = '10px sans-serif'
  ctx.fillText(yLabel, 4, padT - 4)
  ctx.fillText(formatY(maxY), 4, padT + 10)
  ctx.fillText(formatY(minY), 4, padT + plotH)
  ctx.fillText(formatX(minX), padL, h - 18)
  ctx.fillText(formatX(maxX), padL + plotW - 40, h - 18)
  ctx.fillText(xLabel, padL + plotW / 2 - 18, h - 4)
  if (hasRight) {
    ctx.fillStyle = '#f0b429'
    ctx.fillText(options.y2Label ?? '', w - padR + 2, padT - 4)
    ctx.fillText(formatY2(maxY2), w - padR + 2, padT + 10)
    ctx.fillText(formatY2(minY2), w - padR + 2, padT + plotH)
  }

  const band = options.band
  if (band && band.xs.length > 1) {
    ctx.beginPath()
    ctx.moveTo(xOf(band.xs[0]), yOf(band.yHigh[0]))
    for (let i = 1; i < band.xs.length; i += 1) ctx.lineTo(xOf(band.xs[i]), yOf(band.yHigh[i]))
    for (let i = band.xs.length - 1; i >= 0; i -= 1) ctx.lineTo(xOf(band.xs[i]), yOf(band.yLow[i]))
    ctx.closePath()
    ctx.fillStyle = band.color ?? 'rgba(63, 208, 255, 0.18)'
    ctx.fill()
  }

  for (const s of series) {
    if (s.xs.length < 2) continue
    const mapY = s.axis === 'right' ? y2Of : yOf
    ctx.strokeStyle = s.color
    ctx.lineWidth = 1.6
    ctx.beginPath()
    ctx.moveTo(xOf(s.xs[0]), mapY(s.ys[0]))
    for (let i = 1; i < s.xs.length; i += 1) ctx.lineTo(xOf(s.xs[i]), mapY(s.ys[i]))
    ctx.stroke()
  }

  for (const mark of marks) {
    ctx.fillStyle = mark.color
    ctx.beginPath()
    ctx.arc(xOf(mark.x), yOf(mark.y), 3.2, 0, Math.PI * 2)
    ctx.fill()
    ctx.fillText(mark.label, xOf(mark.x) + 5, yOf(mark.y) - 4)
  }

  // Legend in the header strip, right-aligned — never overlaps t=0.
  let lx = w - 8
  ctx.font = '10px sans-serif'
  for (let i = series.length - 1; i >= 0; i -= 1) {
    const s = series[i]
    const tw = ctx.measureText(s.label).width
    lx -= tw + 18
    if (lx < 120) break
    ctx.fillStyle = s.color
    ctx.fillRect(lx, 9, 10, 3)
    ctx.fillStyle = '#c5d0da'
    ctx.fillText(s.label, lx + 13, 14)
  }
}

export function historySeries(
  history: TelemetrySample[],
  x: keyof TelemetrySample,
  y: keyof TelemetrySample,
  scale = 1,
): { xs: number[]; ys: number[] } {
  return {
    xs: history.map((s) => Number(s[x]) * (x === 'epsA' || x === 'epsT' || x === 'epsV' || x === 'epsGauge' ? scale : 1)),
    ys: history.map((s) => Number(s[y]) * scale),
  }
}

export function overlaySeries(points: OverlayPoint[], strainScale = 1): { xs: number[]; ys: number[] } {
  return { xs: points.map((p) => p.epsA * strainScale), ys: points.map((p) => p.stressMPa) }
}
