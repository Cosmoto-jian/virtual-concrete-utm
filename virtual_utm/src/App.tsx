import { useEffect, useMemo, useRef, useState } from 'react'
import { CompressionMachine } from './physics/engine'
import { exportTelemetryCsv, parseOverlayCsv, rmseAgainstOverlay, type OverlayPoint } from './physics/csv'
import { convertMeasured, evaluateGroup } from './physics/groupEval'
import { GEOMETRY_PRESET_IDS, GEOMETRY_PRESETS, type GeometryPresetId } from './physics/geometry'
import { FRAMES, FRAME_IDS, GRADES, GRADE_IDS, standardStressRate } from './physics/grades'
import { PRESET_PROGRAMS } from './physics/program'
import type {
  ConstitutiveEngineId,
  ControlMode,
  FrameId,
  GradeId,
  GroupSpecimen,
  HeatmapMode,
  ModelId,
  OperatorMode,
  Sim2RealModeId,
  SpecimenKind,
  SpecimenSizeMm,
  TestMode,
} from './physics/types'
import { DICT, type Lang } from './i18n'
import { createRunner, loadProgram, startProgram, tickProgram } from './sim/runner'
import {
  DEFAULT_MIX,
  mixPredictorMeta,
  nearestGradeId,
  predictMixStrength,
  type MixProportionInput,
} from './sim/mixStrength'
import { getOverlay, overlayPoints } from './sim/sim2realCalibrator'
import { MachineScene, type CameraPreset } from './three/machineScene'
import { drawPlot, overlaySeries } from './ui/plots'
import './styles.css'

const SPEEDS = [1, 3, 10, 50, 200] as const

function formatTime(seconds: number): string {
  const m = Math.floor(seconds / 60)
  const s = seconds - m * 60
  return `${String(m).padStart(2, '0')}:${s.toFixed(1).padStart(4, '0')}`
}

export default function App() {
  const machineRef = useRef(new CompressionMachine({ sensorNoise: true }))
  const sceneRef = useRef<MachineScene | null>(null)
  const hostRef = useRef<HTMLDivElement | null>(null)
  const runnerRef = useRef(createRunner())
  const plotRefs = useRef<Array<HTMLCanvasElement | null>>([null, null, null, null])
  const speedRef = useRef(10)
  const overlayRef = useRef<OverlayPoint[]>([])
  const [lang, setLang] = useState<Lang>('zh')
  const [tab, setTab] = useState<'live' | 'setup' | 'script' | 'calib' | 'csv' | 'alarms' | 'group'>('live')
  const [speed, setSpeed] = useState(10)
  const [heatmap, setHeatmap] = useState<HeatmapMode>('texture')
  const [program, setProgram] = useState(PRESET_PROGRAMS.gbt.source)
  const autoScriptRef = useRef(PRESET_PROGRAMS.gbt.source)
  const programRef = useRef(PRESET_PROGRAMS.gbt.source)
  const lastTestModeRef = useRef<TestMode>(machineRef.current.config.testMode)
  const [help, setHelp] = useState(false)
  programRef.current = program

  const syncProgramForMode = (mode: TestMode) => {
    const compressionDefault = PRESET_PROGRAMS.gbt.source
    const tensionDefault = PRESET_PROGRAMS.tension.source
    const current = programRef.current
    const isAuto =
      current === autoScriptRef.current || current === compressionDefault || current === tensionDefault
    if (!isAuto) return
    const next = mode === 'tension' ? tensionDefault : compressionDefault
    if (current === next) {
      autoScriptRef.current = next
      return
    }
    setProgram(next)
    autoScriptRef.current = next
    programRef.current = next
    loadProgram(runnerRef.current, next)
  }
  const [tick, setTick] = useState(0)
  const [group, setGroup] = useState<GroupSpecimen[]>([])
  const [overlay, setOverlay] = useState<OverlayPoint[]>([])
  const [labOverlayOn, setLabOverlayOn] = useState(false)
  const [studioWhite, setStudioWhite] = useState(() => {
    if (typeof window === 'undefined') return false
    return new URLSearchParams(window.location.search).get('bg') === 'white'
  })
  const [pubClean] = useState(() => {
    if (typeof window === 'undefined') return false
    return new URLSearchParams(window.location.search).get('clean') === '1'
  })
  const [loadOffset, setLoadOffset] = useState(0)
  const [dispOffset, setDispOffset] = useState(0)
  const [showRaw, setShowRaw] = useState(true)
  const [inputMode, setInputMode] = useState<'direct' | 'mix'>('direct')
  const [mix, setMix] = useState<MixProportionInput>(DEFAULT_MIX)
  const [mixModel, setMixModel] = useState<'random_forest_compact' | 'ridge'>('random_forest_compact')
  const [geometryId, setGeometryId] = useState<GeometryPresetId>('cube_150')
  const mixMeta = useMemo(() => mixPredictorMeta(), [])
  const mixPred = useMemo(() => predictMixStrength(mix, mixModel), [mix, mixModel])
  const t = DICT[lang]
  const machine = machineRef.current
  const snap = machine.snapshot()

  speedRef.current = speed
  overlayRef.current = overlay

  useEffect(() => {
    const host = hostRef.current
    if (!host) return
    const scene = new MachineScene(host)
    sceneRef.current = scene
    let frame = 0
    let last = performance.now()
    const loop = (now: number) => {
      const dt = Math.min(0.05, (now - last) / 1000)
      last = now
      const simDt = dt * speedRef.current
      const steps = Math.max(1, Math.round(simDt / 0.02))
      const stepDt = simDt / steps
      for (let i = 0; i < steps; i += 1) {
        tickProgram(runnerRef.current, machineRef.current)
        machineRef.current.advance(stepDt)
      }
      scene.setHeatmap(heatmap)
      scene.render(machineRef.current.snapshot(), dt)
      frame = requestAnimationFrame(loop)
    }
    frame = requestAnimationFrame(loop)
    const uiTimer = window.setInterval(() => setTick((n) => n + 1), 100)
    const onResize = () => scene.resize()
    window.addEventListener('resize', onResize)
    const observer = new ResizeObserver(onResize)
    observer.observe(host)
    ;(window as unknown as { __cubeSim?: CompressionMachine; __cubeScene?: MachineScene }).__cubeSim =
      machineRef.current
    ;(window as unknown as { __cubeSim?: CompressionMachine; __cubeScene?: MachineScene }).__cubeScene =
      sceneRef.current ?? undefined
    // Honour URL ?bg=white on first mount.
    const q = new URLSearchParams(window.location.search)
    if (q.get('bg') === 'white') scene.setStudioWhite(true)
    return () => {
      cancelAnimationFrame(frame)
      window.clearInterval(uiTimer)
      window.removeEventListener('resize', onResize)
      observer.disconnect()
      scene.dispose()
    }
  }, [heatmap])

  useEffect(() => {
    const history = machine.history
    const stressKey = showRaw ? 'rawStressMPa' : 'filteredStressMPa'
    const loadKey = showRaw ? 'rawLoadKN' : 'filteredLoadKN'
    const labPts =
      labOverlayOn && machine.config.constitutiveEngine === 'meso_pinn'
        ? overlayPoints(machine.config.testMode === 'tension' ? 'tension' : 'compression')
        : []
    const cmodMax = Math.max(...labPts.map((p) => p.x), 1e-6)
    const histEpsMax = Math.max(...history.map((s) => s.epsA), 1e-4)
    const labAsOverlay: OverlayPoint[] =
      machine.config.testMode === 'tension'
        ? labPts.map((p) => ({
            // Domain-adapt CMOD → Plot-1 ε axis by aligning full CMOD span to current run ε range
            epsA: (p.x / cmodMax) * histEpsMax,
            stressMPa: p.stressMPa,
          }))
        : labPts.map((p) => ({ epsA: p.x, stressMPa: p.stressMPa }))
    const combinedOverlay = [...overlayRef.current, ...labAsOverlay]
    const overlayPts = overlaySeries(combinedOverlay, 1e6)
    const peakSample = history.reduce(
      (best, sample) => (sample[stressKey] > best[stressKey] ? sample : best),
      history[0] ?? { epsA: 0, rawStressMPa: 0, filteredStressMPa: 0, stressMPa: 0 },
    )
    const tension = machine.config.testMode === 'tension'
    const useApparent =
      !tension &&
      labOverlayOn &&
      machine.config.sim2realMode === 'few_shot' &&
      history.some((s) => s.epsApparent != null)
    const plotEps = (s: (typeof history)[number]) => (useApparent ? (s.epsApparent ?? s.epsGauge) : s.epsGauge) * 1e6
    drawPlot(
      plotRefs.current[0]!,
      lang === 'zh'
        ? useApparent
          ? '应力–LVDT表观应变 σ–εapp'
          : '应力–标距应变 σ–εg'
        : useApparent
          ? 'Stress–LVDT apparent strain σ–εapp'
          : 'Stress–gauge strain σ–εg',
      useApparent ? 'εapp (με)' : 'εg (με)',
      'σ (MPa)',
      [
        {
          xs: history.map((s) => plotEps(s)),
          ys: history.map((s) => s[stressKey]),
          color: '#3fd0ff',
          label: showRaw ? 'σ raw' : 'σ',
        },
        ...(showRaw
          ? [
              {
                xs: history.map((s) => plotEps(s)),
                ys: history.map((s) => s.filteredStressMPa),
                color: '#f4f7fb',
                label: 'σ filtered',
              },
            ]
          : []),
        ...(overlayPts.xs.length
          ? [{ ...overlayPts, color: '#f0b429', label: labOverlayOn ? 'Lab' : 'CSV' }]
          : []),
      ],
      peakSample[stressKey] > 0
        ? [{ x: plotEps(peakSample as (typeof history)[number]), y: peakSample[stressKey], label: t.peak, color: '#ef4c4c' }]
        : [],
      {
        formatX: (v) => v.toFixed(0),
        formatY: (v) => v.toFixed(1),
        clampY0: true,
        band:
          machine.config.constitutiveEngine === 'meso_pinn' && history.length > 2
            ? {
                xs: history.map((s) => plotEps(s)),
                yLow: history.map((s) => Math.max(0, s.sigmaLow ?? s[stressKey])),
                yHigh: history.map((s) => Math.max(s.sigmaHigh ?? s[stressKey], s[stressKey])),
                color:
                  machine.config.sim2realMode === 'few_shot'
                    ? 'rgba(120, 220, 160, 0.32)'
                    : 'rgba(63, 208, 255, 0.30)',
              }
            : undefined,
      },
    )
    drawPlot(
      plotRefs.current[1]!,
      lang === 'zh' ? '荷载 / 位移 – 时间' : 'Load / displacement vs time',
      't (s)',
      'F (kN)',
      [
        { xs: history.map((s) => s.time), ys: history.map((s) => s[loadKey]), color: '#7cf0a8', label: 'F' },
        {
          xs: history.map((s) => s.time),
          ys: history.map((s) => s.crossheadMm - 8),
          color: '#f0b429',
          label: 'δLVDT',
          axis: 'right',
        },
      ],
      [],
      { formatY: (v) => v.toFixed(0), formatY2: (v) => v.toFixed(2), y2Label: 'δ mm', clampY0: true },
    )
    drawPlot(
      plotRefs.current[2]!,
      lang === 'zh' ? '损伤 D 与割线模量' : 'Damage D and secant modulus',
      'εg (με)',
      'Es (GPa)',
      [
        {
          xs: history.map((s) => s.epsGauge * 1e6),
          ys: history.map((s) => s.secantMPa / 1000),
          color: '#8ab4ff',
          label: 'Es',
        },
        {
          xs: history.map((s) => s.epsGauge * 1e6),
          ys: history.map((s) => s.damage),
          color: '#ff8a65',
          label: 'D',
          axis: 'right',
        },
      ],
      [],
      { formatX: (v) => v.toFixed(0), formatY: (v) => v.toFixed(1), formatY2: (v) => v.toFixed(2), y2Label: 'D', clampY0: true },
    )
    drawPlot(
      plotRefs.current[3]!,
      tension
        ? lang === 'zh'
          ? 'CMOD 与 AE 能量'
          : 'CMOD and AE energy'
        : lang === 'zh'
          ? '横向应变与体积应变'
          : 'Transverse and volumetric strain',
      tension ? 'εg (με)' : 'εg (με)',
      tension ? 'CMOD mm' : 'με',
      tension
        ? [
            {
              xs: history.map((s) => s.epsGauge * 1e6),
              ys: history.map((s) => s.cmodMm),
              color: '#c792ea',
              label: 'CMOD',
            },
            {
              xs: history.map((s) => s.epsGauge * 1e6),
              ys: history.map((s) => s.aeEnergy),
              color: '#34c46e',
              label: 'AE',
              axis: 'right',
            },
          ]
        : [
            { xs: history.map((s) => s.epsGauge * 1e6), ys: history.map((s) => s.epsT * 1e6), color: '#c792ea', label: 'εt' },
            { xs: history.map((s) => s.epsGauge * 1e6), ys: history.map((s) => s.epsV * 1e6), color: '#34c46e', label: 'εv' },
          ],
      [],
      tension
        ? { formatX: (v) => v.toFixed(0), formatY: (v) => v.toFixed(3), formatY2: (v) => v.toFixed(2), y2Label: 'AE', clampY0: true }
        : { formatX: (v) => v.toFixed(0), formatY: (v) => v.toFixed(0) },
    )
  }, [tick, lang, t.peak, machine.history, showRaw, labOverlayOn])

  const evaluation = useMemo(() => {
    if (group.length < 3) return evaluateGroup(group.map((g) => g.convertedMPa), machine.config.sizeMm, machine.config.grade)
    return evaluateGroup(
      group.slice(-3).map((g) => g.convertedMPa),
      machine.config.sizeMm,
      machine.config.grade,
    )
  }, [group, machine.config.sizeMm, machine.config.grade, tick])

  const labOverlayPts: OverlayPoint[] = labOverlayOn
    ? (() => {
        const pts = overlayPoints(machine.config.testMode === 'tension' ? 'tension' : 'compression')
        if (machine.config.testMode !== 'tension') {
          return pts.map((p) => ({ epsA: p.x, stressMPa: p.stressMPa }))
        }
        const cmodMax = Math.max(...pts.map((p) => p.x), 1e-6)
        const histEpsMax = Math.max(...machine.history.map((s) => s.epsA), 1e-4)
        return pts.map((p) => ({ epsA: (p.x / cmodMax) * histEpsMax, stressMPa: p.stressMPa }))
      })()
    : []
  const histForRmse =
    labOverlayOn && machine.config.testMode === 'compression'
      ? machine.history.map((s) => ({ ...s, epsA: s.epsApparent ?? s.epsA }))
      : machine.history
  const rmse = rmseAgainstOverlay(histForRmse, [...overlay, ...labOverlayPts])
  if (labOverlayOn) machine.sim2realRmse = rmse
  const shownLoad = (showRaw ? snap.rawLoadKN : snap.loadKN) + loadOffset
  const shownStress = showRaw ? snap.rawStressMPa : snap.stressMPa

  const applySetup = (partial: {
    grade?: GradeId
    model?: ModelId
    sizeMm?: SpecimenSizeMm
    friction?: number
    seed?: number
    testMode?: TestMode
    specimenKind?: SpecimenKind
    frameId?: FrameId
    control?: ControlMode
    eccentricityMm?: number
    KmKNmm?: number
    constitutiveEngine?: ConstitutiveEngineId
    phiAgg?: number
    alphaItz?: number
    sim2realMode?: Sim2RealModeId
    heightMm?: number
    fcOverrideMPa?: number | null
  }) => {
    const grade = partial.grade ?? machine.config.grade
    machine.configure(
      {
        ...partial,
        stressRate: partial.grade ? standardStressRate(grade).nominal : machine.config.stressRate,
      },
      true,
    )
    sceneRef.current?.clearDebris()
    // Sync left editor for any path that changes test mode (dropdown, frame, specimen, etc.).
    const mode = machine.config.testMode
    if (mode !== lastTestModeRef.current || partial.testMode) {
      lastTestModeRef.current = mode
      syncProgramForMode(mode)
    }
  }

  const applyGeometry = (id: GeometryPresetId) => {
    setGeometryId(id)
    const g = GEOMETRY_PRESETS[id]
    applySetup({
      specimenKind: g.kind,
      sizeMm: g.sizeMm,
      heightMm: g.heightMm,
      testMode: 'compression',
      control: machine.config.control === 'cmod' ? 'crosshead' : machine.config.control,
    })
  }

  const applyMixPrediction = () => {
    const pred = predictMixStrength(mix, mixModel)
    const grade = nearestGradeId(pred.fcMPa)
    applySetup({ grade, fcOverrideMPa: pred.fcMPa })
  }

  // Catch machine.configure() calls outside React (e.g. automation / __cubeSim) and frame-driven mode flips.
  useEffect(() => {
    const mode = snap.config.testMode
    if (mode === lastTestModeRef.current) return
    lastTestModeRef.current = mode
    syncProgramForMode(mode)
  }, [snap.config.testMode, tick])

  const failureLabel =
    snap.failureMode === 'intact'
      ? t.intact
      : snap.failureMode === 'hourglass'
        ? t.hourglass
        : snap.failureMode === 'splitting'
          ? t.splitting
          : t.tensileCrack

  const addToGroup = () => {
    if (snap.peakStressMPa <= 0) return
    const measured = snap.peakStressMPa
    const item: GroupSpecimen = {
      id: group.length + 1,
      grade: machine.config.grade,
      sizeMm: machine.config.sizeMm,
      seed: machine.config.seed,
      friction: machine.config.friction,
      peakLoadKN: snap.peakLoadKN,
      measuredMPa: measured,
      convertedMPa: convertMeasured(measured, machine.config.sizeMm, machine.config.grade),
      failureMode: snap.failureMode,
      epsAtPeak: snap.epsC0,
    }
    setGroup((prev) => [...prev, item].slice(-3))
  }

  const download = (name: string, text: string) => {
    const blob = new Blob([text], { type: 'text/csv' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = name
    a.click()
    URL.revokeObjectURL(url)
  }

  const applyStudioWhite = (on: boolean) => {
    setStudioWhite(on)
    sceneRef.current?.setStudioWhite(on)
    const url = new URL(window.location.href)
    if (on) url.searchParams.set('bg', 'white')
    else url.searchParams.delete('bg')
    window.history.replaceState({}, '', url)
  }

  return (
    <div className={`app${pubClean ? ' pub-clean' : ''}${studioWhite ? ' studio-white' : ''}`}>
      <header className="topbar">
        <div className="brand">
          <span className="logo">σ</span>
          <div>
            <strong>{t.title}</strong>
            <small>{t.subtitle}</small>
          </div>
        </div>
        <div className="tb-actions">
          <span className="muted">{t.speed}</span>
          <div className="seg">
            {SPEEDS.map((value) => (
              <button key={value} className={speed === value ? 'on' : ''} onClick={() => setSpeed(value)}>
                {value === 200 ? t.max : `×${value}`}
              </button>
            ))}
          </div>
          <button className={studioWhite ? 'on' : ''} onClick={() => applyStudioWhite(!studioWhite)}>
            {t.studioWhite}
          </button>
          <button onClick={() => setLang(lang === 'zh' ? 'en' : 'zh')}>{t.lang}</button>
          <button onClick={() => setHelp(true)}>{t.help}</button>
        </div>
      </header>

      <div className="layout">
        <aside className="panel left">
          <div className="panel-title">
            {t.program}
            <span className="muted">{machine.phase}</span>
          </div>
          <textarea
            className="code"
            value={program}
            onChange={(e) => {
              setProgram(e.target.value)
              programRef.current = e.target.value
            }}
            spellCheck={false}
          />
          <div className="row-btns pad">
            {Object.entries(PRESET_PROGRAMS).map(([key, preset]) => (
              <button
                key={key}
                onClick={() => {
                  setProgram(preset.source)
                  programRef.current = preset.source
                  autoScriptRef.current = preset.source
                  loadProgram(runnerRef.current, preset.source)
                  if (key === 'tension' && machine.config.testMode !== 'tension') {
                    applySetup({ testMode: 'tension', frameId: 'utm300', specimenKind: 'rilem_notched', control: 'cmod' })
                  } else if (key === 'gbt' && machine.config.testMode !== 'compression') {
                    applySetup({ testMode: 'compression', specimenKind: 'cube', control: 'extensometer' })
                  }
                }}
              >
                {lang === 'zh' ? preset.zh : preset.en}
              </button>
            ))}
          </div>
          <ul className="msgs">
            {snap.alarms.map((alarm) => (
              <li key={alarm.code + alarm.zh} className={alarm.level}>
                <span>{alarm.code}</span>
                {lang === 'zh' ? alarm.zh : alarm.en}
              </li>
            ))}
            {runnerRef.current.log.slice(0, 8).map((line) => (
              <li key={line}>{line}</li>
            ))}
          </ul>
        </aside>

        <main className="viewport">
          <div className="three" ref={hostRef} />
          <div className="vp-top">
            <span>{snap.material.grade}</span>
            <span>
              {snap.config.specimenKind === 'cylinder' ? 'Ø' : ''}
              {snap.config.sizeMm}
              {snap.config.heightMm ? `×${snap.config.heightMm}` : ''} mm
            </span>
            <span>μ={snap.config.friction.toFixed(2)}</span>
            <span>
              {snap.config.testMode === 'tension' ? t.tension : t.compression} ·{' '}
              {snap.config.control === 'force'
                ? t.forceCtrl
                : snap.config.control === 'crosshead'
                  ? t.crossheadCtrl
                  : snap.config.control === 'extensometer'
                    ? t.extensometerCtrl
                    : t.cmodCtrl}
              {snap.config.constitutiveEngine === 'meso_pinn' ? ` · ${t.enginePinnBadge}` : ''}
            </span>
            <span>
              Π=
              {Number.isFinite(snap.stability.pi) ? snap.stability.pi.toFixed(2) : '∞'}
              {snap.stability.elasticRecoilRisk || snap.snapBack ? ` · ${t.recoilWarn}` : ''}
            </span>
            <span>{failureLabel}</span>
          </div>
          <div className="vp-right">
            {(['iso', 'front', 'side', 'top', 'platen'] as CameraPreset[]).map((preset) => (
              <button key={preset} onClick={() => sceneRef.current?.setCamera(preset)}>
                {t[preset]}
              </button>
            ))}
            <button className={snap.doorHidden ? 'on' : ''} onClick={() => machine.setDoorHidden(!snap.doorHidden)}>
              {t.hideDoor}
            </button>
          </div>
          {!snap.doorClosed && <div className="alarm-banner">{t.doorOpenWarn}</div>}
          {(snap.stability.elasticRecoilRisk || snap.snapBack) && (
            <div className="recoil-banner">
              {t.recoilWarn} · Π={Number.isFinite(snap.stability.pi) ? snap.stability.pi.toFixed(2) : '∞'} · Km,crit=
              {snap.stability.KmCrit.toFixed(1)} kN/mm
            </div>
          )}
          <div className="vp-legend">
            {(
              [
                ['texture', t.texture],
                ['damage', t.damageMap],
                ['stress', t.stressMap],
                ['lateral', t.lateralMap],
              ] as Array<[HeatmapMode, string]>
            ).map(([mode, label]) => (
              <button key={mode} className={heatmap === mode ? 'on' : ''} onClick={() => setHeatmap(mode)}>
                {label}
              </button>
            ))}
          </div>
        </main>

        <aside className="panel right">
          <div className="dro">
            <Dro label={t.load} value={shownLoad.toFixed(2)} unit="kN" />
            <Dro label={t.peakLoad} value={snap.peakLoadKN.toFixed(2)} unit="kN" />
            <Dro label={t.stress} value={shownStress.toFixed(2)} unit="MPa" />
            <Dro label={t.epsGauge} value={(snap.epsGauge * 1e6).toFixed(0)} unit="με" />
            <Dro label={t.crossheadTrue} value={(snap.displacement.crossheadMm - 8 + dispOffset).toFixed(3)} unit="mm" />
            <Dro label={t.lvdtDisp} value={snap.displacement.specimenLvdtMm.toFixed(3)} unit="mm" />
            <Dro label={t.frameComp} value={snap.displacement.frameComplianceMm.toFixed(3)} unit="mm" />
            <Dro
              label={t.piRatio}
              value={Number.isFinite(snap.stability.pi) ? snap.stability.pi.toFixed(2) : '∞'}
              unit=""
            />
            <Dro label={t.disp} value={(snap.dispMm + dispOffset).toFixed(3)} unit="mm" />
            <Dro label={t.damage} value={snap.damage.toFixed(3)} unit="" />
            <Dro label={t.ae} value={snap.aeEnergy.toFixed(2)} unit="" />
            <Dro label={t.cmod} value={snap.cmodMm.toFixed(3)} unit="mm" />
            <Dro label={t.rate} value={`${snap.rateKNps.toFixed(2)} / ${snap.rateMPaps.toFixed(2)}`} unit="kN/s · MPa/s" />
            <Dro label={t.time} value={formatTime(snap.time)} unit="" />
          </div>

          <div className="tabs">
            {(
              [
                ['live', t.live],
                ['setup', t.setup],
                ['script', t.script],
                ['calib', t.calib],
                ['csv', t.csv],
                ['alarms', t.alarms],
                ['group', t.group],
              ] as const
            ).map(([id, label]) => (
              <button key={id} className={tab === id ? 'on' : ''} onClick={() => setTab(id)}>
                {label}
              </button>
            ))}
          </div>

          {tab === 'setup' && (
            <div className="form">
              <label>
                {t.testMode}
                <select
                  value={machine.config.testMode}
                  onChange={(e) => applySetup({ testMode: e.target.value as TestMode })}
                >
                  <option value="compression">{t.compression}</option>
                  <option value="tension">{t.tension}</option>
                </select>
              </label>
              <label>
                {t.frame}
                <select
                  value={machine.config.frameId}
                  onChange={(e) => applySetup({ frameId: e.target.value as FrameId })}
                >
                  {FRAME_IDS.map((id) => (
                    <option key={id} value={id}>
                      {FRAMES[id].name} ({FRAMES[id].capacityKN} kN)
                    </option>
                  ))}
                </select>
              </label>
              <label>
                {t.inputMode}
                <select
                  value={inputMode}
                  onChange={(e) => {
                    const mode = e.target.value as 'direct' | 'mix'
                    setInputMode(mode)
                    if (mode === 'direct') applySetup({ fcOverrideMPa: null })
                  }}
                >
                  <option value="direct">{t.inputDirect}</option>
                  <option value="mix">{t.inputMix}</option>
                </select>
              </label>
              {inputMode === 'direct' ? (
                <label>
                  {t.grade}
                  <select
                    value={machine.config.grade}
                    onChange={(e) => applySetup({ grade: e.target.value as GradeId, fcOverrideMPa: null })}
                  >
                    {GRADE_IDS.map((id) => (
                      <option key={id}>{id}</option>
                    ))}
                  </select>
                </label>
              ) : (
                <div className="mix-panel">
                  <label>
                    模型
                    <select
                      value={mixModel}
                      onChange={(e) => setMixModel(e.target.value as 'random_forest_compact' | 'ridge')}
                    >
                      <option value="random_forest_compact">随机森林（紧凑导出）</option>
                      <option value="ridge">Ridge</option>
                    </select>
                  </label>
                  {(
                    [
                      ['cement', '水泥'],
                      ['slag', '矿渣'],
                      ['flyAsh', '粉煤灰'],
                      ['water', '水'],
                      ['superplasticizer', '减水剂'],
                      ['coarseAgg', '粗骨料'],
                      ['fineAgg', '细骨料'],
                      ['ageDays', '龄期 (天)'],
                    ] as const
                  ).map(([key, label]) => (
                    <label key={key}>
                      {label}
                      <input
                        type="number"
                        step={key === 'ageDays' ? 1 : 1}
                        value={mix[key]}
                        onChange={(e) => setMix({ ...mix, [key]: Number(e.target.value) })}
                      />
                    </label>
                  ))}
                  <div className="ai-status">
                    <div>
                      {t.mixPredict}: <strong>{mixPred.fcMPa.toFixed(2)} MPa</strong>
                    </div>
                    <div>
                      {t.mixMetrics}: RMSE {mixPred.heldOut.RMSE.toFixed(2)} · MAE {mixPred.heldOut.MAE.toFixed(2)} ·
                      R² {mixPred.heldOut.R2.toFixed(3)} · MAPE {mixPred.heldOut.MAPE_pct.toFixed(1)}%
                    </div>
                    <div className="muted">
                      {lang === 'zh' ? mixPred.scopeNoteZh : mixPred.scopeNoteEn}
                      {mixModel === 'random_forest_compact'
                        ? ` · 研究参考 RF500 R²=${Number(mixMeta.studyReferenceRf500?.R2 ?? 0).toFixed(3)}`
                        : ''}
                    </div>
                  </div>
                  <button type="button" onClick={applyMixPrediction}>
                    {t.mixApply}
                  </button>
                </div>
              )}
              <label>
                {t.constitutiveEngine}
                <select
                  value={machine.config.constitutiveEngine}
                  onChange={(e) => applySetup({ constitutiveEngine: e.target.value as ConstitutiveEngineId })}
                >
                  <option value="analytical">{t.engineAnalytical}</option>
                  <option value="meso_pinn">{t.enginePinn}</option>
                </select>
              </label>
              {machine.config.constitutiveEngine === 'meso_pinn' && (
                <>
                  <label>
                    {t.phiAgg}
                    <input
                      type="range"
                      min={0.25}
                      max={0.5}
                      step={0.01}
                      value={machine.config.phiAgg}
                      onChange={(e) => applySetup({ phiAgg: Number(e.target.value) })}
                    />
                    <span className="muted">{(machine.config.phiAgg * 100).toFixed(0)}%</span>
                  </label>
                  <label>
                    {t.alphaItz}
                    <input
                      type="range"
                      min={0.45}
                      max={0.85}
                      step={0.01}
                      value={machine.config.alphaItz}
                      onChange={(e) => applySetup({ alphaItz: Number(e.target.value) })}
                    />
                    <span className="muted">{machine.config.alphaItz.toFixed(2)}</span>
                  </label>
                  <label>
                    {t.sim2realMode}
                    <select
                      value={machine.config.sim2realMode}
                      onChange={(e) => applySetup({ sim2realMode: e.target.value as Sim2RealModeId })}
                    >
                      <option value="zero_shot">{t.sim2realZero}</option>
                      <option value="few_shot">{t.sim2realFew}</option>
                    </select>
                  </label>
                  <label className="chk">
                    <input
                      type="checkbox"
                      checked={labOverlayOn}
                      onChange={(e) => setLabOverlayOn(e.target.checked)}
                    />
                    {t.overlayLab}
                  </label>
                  <div className="ai-status">
                    <div>
                      {t.aiInfer}: <strong>{snap.aiInferenceMs.toFixed(3)} ms</strong>
                    </div>
                    <div>
                      {t.aiUq}: <strong>{snap.aiUqWidth.toFixed(2)} MPa</strong>
                    </div>
                    <div>
                      {t.aiGuard}:{' '}
                      <strong className={snap.aiGuardrailPass ? 'ok' : 'bad'}>
                        {snap.aiGuardrailPass ? t.aiGuardPass : t.aiGuardFail}
                      </strong>
                    </div>
                    {labOverlayOn && (
                      <div>
                        {t.labRmse}:{' '}
                        <strong>{rmse == null ? '—' : `${rmse.toFixed(2)} MPa`}</strong>
                      </div>
                    )}
                  </div>
                </>
              )}
              <label>
                {t.model}
                <select value={machine.config.model} onChange={(e) => applySetup({ model: e.target.value as ModelId })}>
                  <option value="guo">GB 50010 Guo</option>
                  <option value="popovics">Popovics / Thorenfeldt</option>
                  <option value="cdp">CDP</option>
                </select>
              </label>
              <label>
                {t.geometryPreset}
                <select value={geometryId} onChange={(e) => applyGeometry(e.target.value as GeometryPresetId)}>
                  {GEOMETRY_PRESET_IDS.map((id) => (
                    <option key={id} value={id}>
                      {lang === 'zh' ? GEOMETRY_PRESETS[id].labelZh : GEOMETRY_PRESETS[id].labelEn}
                    </option>
                  ))}
                </select>
              </label>
              <label>
                {t.specimen}
                <select
                  value={machine.config.specimenKind}
                  onChange={(e) => applySetup({ specimenKind: e.target.value as SpecimenKind })}
                >
                  <option value="cube">Cube 100/150/200</option>
                  <option value="cylinder">Cylinder (incl. Vu sizes)</option>
                  <option value="prism">150×150×300 prism</option>
                  <option value="dogbone">Dog-bone</option>
                  <option value="glued_prism">Glued end-plate prism</option>
                  <option value="rilem_notched">RILEM double-notched</option>
                </select>
              </label>
              <label>
                {t.size}
                <select
                  value={machine.config.sizeMm}
                  onChange={(e) => applySetup({ sizeMm: Number(e.target.value) })}
                >
                  <option value={40}>Ø40 (Vu)</option>
                  <option value={70}>Ø70 (Vu)</option>
                  <option value={100}>100 mm</option>
                  <option value={110}>Ø110 (Vu)</option>
                  <option value={150}>150 mm</option>
                  <option value={160}>Ø160 (Vu)</option>
                  <option value={200}>200 mm</option>
                </select>
              </label>
              <label>
                {t.friction}
                <input
                  type="range"
                  min={0.02}
                  max={0.5}
                  step={0.01}
                  value={machine.config.friction}
                  onChange={(e) => applySetup({ friction: Number(e.target.value) })}
                />
                <b>{machine.config.friction.toFixed(2)}</b>
              </label>
              <label>
                {t.eccentricity}
                <input
                  type="number"
                  step={0.1}
                  min={0}
                  value={machine.config.eccentricityMm}
                  onChange={(e) => applySetup({ eccentricityMm: Number(e.target.value) })}
                />
              </label>
              <label>
                {t.km}
                <input
                  type="number"
                  step={50}
                  value={machine.config.KmKNmm}
                  onChange={(e) => {
                    machine.config.KmKNmm = Number(e.target.value)
                  }}
                />
              </label>
              <label>
                {t.control}
                <select
                  value={machine.config.control}
                  onChange={(e) => {
                    machine.config.control = e.target.value as ControlMode
                  }}
                >
                  <option value="force">{t.forceCtrl}</option>
                  <option value="crosshead">{t.crossheadCtrl}</option>
                  <option value="extensometer">{t.extensometerCtrl}</option>
                  <option value="cmod">{t.cmodCtrl}</option>
                </select>
              </label>
              <label>
                {t.stressRate}
                <input
                  type="number"
                  step={0.05}
                  value={machine.config.stressRate}
                  onChange={(e) => {
                    machine.config.stressRate = Number(e.target.value)
                  }}
                />
              </label>
              <label>
                {t.dispRate}
                <input
                  type="number"
                  step={0.05}
                  value={machine.config.dispRateMmMin}
                  onChange={(e) => {
                    machine.config.dispRateMmMin = Number(e.target.value)
                  }}
                />
              </label>
              <label>
                {t.seed}
                <input
                  type="number"
                  value={machine.config.seed}
                  onChange={(e) => applySetup({ seed: Number(e.target.value) })}
                />
              </label>
              <p className="note">
                {t.elastic}: Ec = {(GRADES[machine.config.grade].Ec / 1000).toFixed(1)} GPa · εc0 ={' '}
                {(snap.epsC0 * 1e6).toFixed(0)} με · fc = {snap.fc.toFixed(1)} · fpeak = {snap.fPeak.toFixed(1)} · ft ={' '}
                {snap.ft.toFixed(2)} MPa · Gf = {GRADES[machine.config.grade].Gf.toFixed(3)} N/mm · Km ={' '}
                {machine.config.KmKNmm} kN/mm · {FRAMES[machine.config.frameId].name}
              </p>
              <label className="chk">
                <input
                  type="checkbox"
                  checked={machine.config.sensorNoise}
                  onChange={(e) => {
                    machine.config.sensorNoise = e.target.checked
                  }}
                />
                {t.noise}
              </label>
              <label className="chk">
                <input type="checkbox" checked={!showRaw} onChange={(e) => setShowRaw(!e.target.checked)} />
                {t.filtered}
              </label>
            </div>
          )}

          {tab === 'script' && (
            <div className="form">
              <p className="note">DOOR / CONTACT / ZERO / MODE / RATE / LOAD / UNLOAD / SAVE / STOP</p>
              <button
                onClick={() => {
                  loadProgram(runnerRef.current, program)
                  startProgram(runnerRef.current)
                  machine.operatorMode = 'program'
                }}
              >
                {t.start}
              </button>
            </div>
          )}

          {tab === 'calib' && (
            <div className="form">
              <label>
                {t.offsetLoad}
                <input type="number" step={0.01} value={loadOffset} onChange={(e) => setLoadOffset(Number(e.target.value))} />
              </label>
              <label>
                {t.offsetDisp}
                <input type="number" step={0.001} value={dispOffset} onChange={(e) => setDispOffset(Number(e.target.value))} />
              </label>
            </div>
          )}

          {tab === 'csv' && (
            <div className="form">
              <button onClick={() => download('uniaxial-test.csv', exportTelemetryCsv(machine.history, machine.config))}>
                {t.exportCsv}
              </button>
              <label className="wide-btn">
                {t.importCsv}
                <input
                  type="file"
                  accept=".csv,text/csv"
                  hidden
                  onChange={async (e) => {
                    const file = e.target.files?.[0]
                    if (!file) return
                    setOverlay(parseOverlayCsv(await file.text()))
                  }}
                />
              </label>
              <label className="chk">
                <input
                  type="checkbox"
                  checked={labOverlayOn}
                  onChange={(e) => setLabOverlayOn(e.target.checked)}
                />
                {t.overlayLab} ({getOverlay(machine.config.testMode === 'tension' ? 'tension' : 'compression').citation})
              </label>
              <p className="note">
                {t.rmse}: {rmse == null ? '—' : `${rmse.toFixed(3)} MPa`} · {t.aiGuard}:{' '}
                {snap.aiGuardrailPass ? t.aiGuardPass : t.aiGuardFail}
              </p>
            </div>
          )}

          {tab === 'alarms' && (
            <ul className="msgs tall">
              {snap.alarms.length === 0 && <li>{lang === 'zh' ? '无活动报警' : 'No active alarms'}</li>}
              {snap.alarms.map((alarm) => (
                <li key={alarm.code} className={alarm.level}>
                  {alarm.code} · {lang === 'zh' ? alarm.zh : alarm.en}
                </li>
              ))}
            </ul>
          )}

          {tab === 'group' && (
            <div className="form">
              <button onClick={addToGroup}>{t.saveGroup}</button>
              {group.length === 0 && <p className="note">{t.groupEmpty}</p>}
              <table className="tooltbl">
                <thead>
                  <tr>
                    <th>#</th>
                    <th>{t.measured}</th>
                    <th>{t.converted}</th>
                    <th>{t.failure}</th>
                  </tr>
                </thead>
                <tbody>
                  {group.map((item) => (
                    <tr key={item.id}>
                      <td>{item.id}</td>
                      <td>{item.measuredMPa.toFixed(1)}</td>
                      <td>{item.convertedMPa.toFixed(1)}</td>
                      <td>{item.failureMode}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <p className="note">
                {t.rule}: {evaluation.rule} · {t.mean} {evaluation.mean.toFixed(1)} · {t.median} {evaluation.median.toFixed(1)} ·{' '}
                {t.representative}{' '}
                {evaluation.representative == null ? (evaluation.rule === 'invalid' ? t.invalid : t.incomplete) : evaluation.representative.toFixed(1)}{' '}
                MPa
              </p>
              <p className="note">{lang === 'zh' ? evaluation.noteZh : evaluation.noteEn}</p>
            </div>
          )}

          <div className="mop">
            <div className="seg">
              {(
                [
                  ['jog', t.jog],
                  ['auto', t.auto],
                  ['cyclic', t.cyclic],
                  ['program', t.programMode],
                ] as Array<[OperatorMode, string]>
              ).map(([mode, label]) => (
                <button
                  key={mode}
                  className={machine.operatorMode === mode ? 'on' : ''}
                  onClick={() => {
                    machine.operatorMode = mode
                    if (mode === 'auto') {
                      machine.config.control = machine.config.testMode === 'tension' ? 'cmod' : 'extensometer'
                      machine.config.dispRateMmMin = 0.3
                    }
                    if (mode === 'cyclic') machine.config.control = 'extensometer'
                  }}
                >
                  {label}
                </button>
              ))}
            </div>
            <div className="jog-row">
              <button
                onPointerDown={() => machine.jog(1)}
                onPointerUp={() => machine.stopJog()}
                onPointerLeave={() => machine.stopJog()}
              >
                {t.raise}
              </button>
              <button
                onPointerDown={() => machine.jog(-1)}
                onPointerUp={() => machine.stopJog()}
                onPointerLeave={() => machine.stopJog()}
              >
                {t.lower}
              </button>
              <button onClick={() => machine.seat()}>{t.contact}</button>
              <button onClick={() => machine.zeroSensors()}>{t.zero}</button>
            </div>
            <div className="cycle-row">
              <button
                className="start"
                onClick={() => {
                  if (machine.operatorMode === 'program') {
                    loadProgram(runnerRef.current, program)
                    startProgram(runnerRef.current)
                    return
                  }
                  if (machine.operatorMode === 'cyclic' && snap.peakStressMPa > 1 && machine.phase === 'holding') {
                    machine.cycleStart()
                    return
                  }
                  if (machine.phase === 'holding') machine.resume()
                  else machine.cycleStart()
                }}
              >
                {t.start}
              </button>
              <button className="hold" onClick={() => machine.hold()}>
                {t.hold}
              </button>
              <button className="estop" onClick={() => machine.emergencyStop()}>
                {t.estop}
              </button>
            </div>
            <div className="row-btns">
              <button onClick={() => machine.resetEstop()}>{t.reset}</button>
              <button onClick={() => machine.setDoor(!machine.doorClosed)}>{t.door}</button>
              <button
                onClick={() => {
                  machine.swapSpecimen(machine.config.seed + 17)
                  sceneRef.current?.clearDebris()
                }}
              >
                {t.swap}
              </button>
              <button onClick={() => sceneRef.current?.clearDebris()}>{t.clean}</button>
              <button onClick={() => machine.beginUnload(0.5)}>{lang === 'zh' ? '卸载' : 'Unload'}</button>
            </div>
          </div>
        </aside>
      </div>

      <section className="plots">
        {[0, 1, 2, 3].map((i) => (
          <canvas
            key={i}
            ref={(node) => {
              plotRefs.current[i] = node
            }}
          />
        ))}
      </section>

      {help && (
        <div className="modal" onClick={() => setHelp(false)}>
          <div className="modal-box" onClick={(e) => e.stopPropagation()}>
            <button className="modal-close" onClick={() => setHelp(false)}>
              ×
            </button>
            <h2>{t.help}</h2>
            <p>{t.helpBody}</p>
          </div>
        </div>
      )}
    </div>
  )
}

function Dro({ label, value, unit }: { label: string; value: string; unit: string }) {
  return (
    <div className="dro-cell">
      <span>{label}</span>
      <b>
        {value} <small>{unit}</small>
      </b>
    </div>
  )
}
