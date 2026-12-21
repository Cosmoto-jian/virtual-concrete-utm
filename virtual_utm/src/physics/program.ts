export interface ProgramStep {
  line: number
  raw: string
  op: string
  args: Record<string, string>
}

export interface ProgramParseResult {
  steps: ProgramStep[]
  errors: Array<{ line: number; message: string }>
}

const OPS = new Set([
  'DOOR',
  'CONTACT',
  'ZERO',
  'MODE',
  'RATE',
  'FRICTION',
  'LOAD',
  'UNLOAD',
  'HOLD',
  'CYCLIC',
  'SAVE',
  'STOP',
])

export function parseProgram(source: string): ProgramParseResult {
  const steps: ProgramStep[] = []
  const errors: Array<{ line: number; message: string }> = []
  const lines = source.split(/\r?\n/)
  lines.forEach((raw, index) => {
    const line = index + 1
    const trimmed = raw.trim()
    if (!trimmed || trimmed.startsWith(';') || trimmed.startsWith('#')) return
    const parts = trimmed.split(/\s+/)
    const op = parts[0].toUpperCase()
    if (!OPS.has(op)) {
      errors.push({ line, message: `Unknown command ${parts[0]}` })
      return
    }
    const args: Record<string, string> = {}
    for (const token of parts.slice(1)) {
      const eq = token.indexOf('=')
      if (eq > 0) args[token.slice(0, eq).toUpperCase()] = token.slice(eq + 1)
      else args[token.toUpperCase()] = '1'
    }
    steps.push({ line, raw: trimmed, op, args })
  })
  return { steps, errors }
}

export const PRESET_PROGRAMS: Record<string, { zh: string; en: string; source: string }> = {
  gbt: {
    zh: 'GB/T 50081 标准抗压',
    en: 'GB/T 50081 standard compression',
    source: `; GB/T 50081 cube compression
DOOR CLOSE
CONTACT
ZERO
MODE DISP
RATE 0.30
LOAD TO_FAILURE
SAVE
STOP
`,
  },
  tension: {
    zh: 'RILEM / GB 单轴拉伸 (CMOD)',
    en: 'RILEM / GB uniaxial tension (CMOD)',
    source: `; RILEM / GB uniaxial tension (CMOD)
DOOR CLOSE
CONTACT
ZERO
MODE CMOD
RATE 0.05
LOAD TO_FAILURE
SAVE
STOP
`,
  },
  loadctrl: {
    zh: '力控加载（峰值后失稳）',
    en: 'Load control (snap-through)',
    source: `; Load / stress-rate control
DOOR CLOSE
CONTACT
ZERO
MODE LOAD
RATE 0.60
LOAD TO_FAILURE
SAVE
STOP
`,
  },
  cyclic: {
    zh: '循环加卸载',
    en: 'Cyclic load-unload',
    source: `; Unload / reload loops
DOOR CLOSE
CONTACT
ZERO
MODE DISP
RATE 0.25
LOAD TARGET_STRESS=12
UNLOAD TO=1
LOAD TARGET_STRESS=22
UNLOAD TO=1
LOAD TARGET_STRESS=30
UNLOAD TO=1
LOAD TO_FAILURE
SAVE
STOP
`,
  },
}
