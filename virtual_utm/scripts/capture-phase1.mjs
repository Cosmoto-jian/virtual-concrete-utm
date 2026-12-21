import puppeteer from 'puppeteer-core'
import fs from 'node:fs'
import path from 'node:path'

const OUT = '/opt/cursor/artifacts'
const URL = 'http://127.0.0.1:4173/'
fs.mkdirSync(OUT, { recursive: true })

const browser = await puppeteer.launch({
  executablePath: '/usr/bin/google-chrome-stable',
  headless: true,
  args: ['--no-sandbox', '--disable-gpu', '--window-size=1600,1000'],
  defaultViewport: { width: 1600, height: 1000, deviceScaleFactor: 1 },
})

const page = await browser.newPage()
page.setDefaultTimeout(60000)

async function waitSim() {
  await page.waitForFunction(() => window.__cubeSim != null && window.__cubeScene != null, {
    timeout: 30000,
  })
}

async function settle(ms = 900) {
  await new Promise((r) => setTimeout(r, ms))
}

async function waitProgramContains(snippet) {
  await page.waitForFunction(
    (s) => {
      const ta = document.querySelector('textarea.code')
      return ta && ta.value.includes(s)
    },
    { timeout: 8000 },
    snippet,
  )
}

async function runTensionAxes() {
  await page.goto(URL, { waitUntil: 'domcontentloaded' })
  await waitSim()
  await page.evaluate(() => {
    const m = window.__cubeSim
    m.setDoorHidden(true)
    m.setDoor(true)
    m.configure(
      {
        testMode: 'tension',
        frameId: 'utm300',
        grade: 'C40',
        sizeMm: 100,
        specimenKind: 'rilem_notched',
        control: 'cmod',
        eccentricityMm: 2,
        dispRateMmMin: 0.25,
        friction: 0.05,
        sensorNoise: false,
      },
      true,
    )
    m.contacted = true
    m.phase = 'loading'
    m.targetStrain = 0.008
    m.runToFailure(180, 0.02)
  })
  await waitProgramContains('RILEM / GB uniaxial tension (CMOD)')
  await page.evaluate(() => window.__cubeScene?.setCamera('iso'))
  await settle(1600)
  await page.screenshot({ path: path.join(OUT, 'ui_tension_axes_clean.png'), fullPage: false })
}

async function runCloseupCmod() {
  await page.goto(URL, { waitUntil: 'domcontentloaded' })
  await waitSim()
  await page.evaluate(() => {
    const selects = [...document.querySelectorAll('select')]
    const modeSelect = selects.find((s) => [...s.options].some((o) => o.value === 'tension'))
    if (modeSelect) {
      modeSelect.value = 'tension'
      modeSelect.dispatchEvent(new Event('change', { bubbles: true }))
    }
  })
  await page.evaluate(() => {
    const m = window.__cubeSim
    m.setDoorHidden(true)
    m.setDoor(true)
    m.configure(
      {
        testMode: 'tension',
        frameId: 'utm300',
        grade: 'C30',
        sizeMm: 100,
        specimenKind: 'rilem_notched',
        control: 'cmod',
        eccentricityMm: 1,
        friction: 0.05,
        sensorNoise: false,
      },
      true,
    )
    m.contacted = true
    m.phase = 'ready'
    m.platenMm = 7.5
  })
  await waitProgramContains('RILEM / GB uniaxial tension (CMOD)')
  await page.evaluate(() => {
    const scene = window.__cubeScene
    if (!scene) return
    scene.setCamera('platen')
    scene.camera.position.set(0.22, 0.72, 0.48)
    scene.controls.target.set(0, 0.58, 0.05)
    scene.controls.update()
  })
  await settle(1500)
  await page.screenshot({ path: path.join(OUT, 'ui_closeup_cmod_clean.png'), fullPage: false })
}

try {
  console.log('ui_tension_axes_clean...')
  await runTensionAxes()
  console.log('ui_closeup_cmod_clean...')
  await runCloseupCmod()
  for (const f of ['ui_tension_axes_clean.png', 'ui_closeup_cmod_clean.png']) {
    console.log(f, fs.statSync(path.join(OUT, f)).size)
  }
} finally {
  await browser.close()
}
