import type { CompressionMachine } from '../physics/engine'
import { parseProgram, type ProgramStep } from '../physics/program'

export interface RunnerState {
  steps: ProgramStep[]
  index: number
  running: boolean
  error: string | null
  log: string[]
}

export function createRunner(): RunnerState {
  return { steps: [], index: 0, running: false, error: null, log: [] }
}

export function loadProgram(runner: RunnerState, source: string): void {
  const parsed = parseProgram(source)
  runner.steps = parsed.steps
  runner.index = 0
  runner.running = false
  runner.error = parsed.errors[0] ? `L${parsed.errors[0].line}: ${parsed.errors[0].message}` : null
  runner.log = []
}

export function startProgram(runner: RunnerState): void {
  if (runner.error) return
  runner.running = true
  runner.index = 0
}

export function tickProgram(runner: RunnerState, machine: CompressionMachine): void {
  if (!runner.running) return
  const step = runner.steps[runner.index]
  if (!step) {
    runner.running = false
    return
  }
  const done = executeStep(step, machine, runner)
  if (done) {
    runner.log.unshift(`L${step.line} ${step.raw}`)
    runner.index += 1
    if (runner.index >= runner.steps.length) runner.running = false
  }
}

function executeStep(step: ProgramStep, machine: CompressionMachine, runner: RunnerState): boolean {
  const phase = machine.phase
  switch (step.op) {
    case 'DOOR': {
      machine.setDoor(!('OPEN' in step.args))
      return true
    }
    case 'CONTACT':
      if (!machine.contacted) {
        machine.seat()
        return false
      }
      return true
    case 'ZERO':
      machine.zeroSensors()
      return true
    case 'MODE':
      if ('LOAD' in step.args || step.args.MODE === 'LOAD' || step.args.MODE === 'FORCE') machine.config.control = 'force'
      if ('DISP' in step.args || step.args.MODE === 'DISP' || step.args.MODE === 'CROSSHEAD') machine.config.control = 'crosshead'
      if ('EXT' in step.args || step.args.MODE === 'EXT' || step.args.MODE === 'EXTENSOMETER') machine.config.control = 'extensometer'
      if ('CMOD' in step.args || step.args.MODE === 'CMOD') machine.config.control = 'cmod'
      return true
    case 'RATE': {
      const value = Number(step.args.RATE ?? Object.values(step.args)[0])
      if (Number.isFinite(value)) {
        if (machine.config.control === 'force') machine.config.stressRate = value
        else machine.config.dispRateMmMin = value
      }
      return true
    }
    case 'FRICTION': {
      const mu = Number(step.args.FRICTION ?? Object.values(step.args)[0])
      if (Number.isFinite(mu)) machine.configure({ friction: mu }, true)
      return true
    }
    case 'LOAD': {
      if (phase === 'failed' || phase === 'estop') return true
      if (phase !== 'loading' && phase !== 'snap' && phase !== 'contacting') {
        if (step.args.TARGET_STRESS) machine.setTargets({ stress: Number(step.args.TARGET_STRESS) })
        else if (step.args.TARGET_STRAIN) machine.setTargets({ strain: Number(step.args.TARGET_STRAIN) / 100 })
        else machine.setTargets({ strain: 0.012 })
        machine.cycleStart()
        return false
      }
      if (step.args.TARGET_STRESS && machine.stressMPa >= Number(step.args.TARGET_STRESS) - 0.05) {
        machine.hold()
        return true
      }
      return machine.phase === 'holding' || machine.phase === 'failed'
    }
    case 'UNLOAD': {
      if (phase !== 'unloading' && phase !== 'holding') {
        machine.beginUnload(Number(step.args.TO ?? 0.4))
        return false
      }
      return phase === 'holding'
    }
    case 'HOLD': {
      machine.hold()
      return true
    }
    case 'CYCLIC':
      machine.operatorMode = 'cyclic'
      return true
    case 'SAVE':
      runner.log.unshift('SAVE')
      return true
    case 'STOP':
      machine.hold()
      runner.running = false
      return true
    default:
      return true
  }
}
