/**
 * Capture publication-ready pure-white 3D UTM figures (compression + tension).
 * Uses ?bg=white&clean=1 for Studio White + HUD-free framing.
 */
import puppeteer from 'puppeteer-core'
import fs from 'node:fs'
import path from 'node:path'

const OUT = '/opt/cursor/artifacts'
const REPO_FIG = path.join(process.cwd(), 'research/figures')
const ARTIFACTS = path.join(process.cwd(), 'artifacts')
fs.mkdirSync(OUT, { recursive: true })
fs.mkdirSync(REPO_FIG, { recursive: true })
fs.mkdirSync(ARTIFACTS, { recursive: true })

const BASE = 'http://127.0.0.1:4173/?bg=white&clean=1'

const browser = await puppeteer.launch({
  executablePath: '/usr/bin/google-chrome-stable',
  headless: true,
  args: ['--no-sandbox', '--disable-gpu', '--window-size=1800,1200'],
  defaultViewport: { width: 1800, height: 1200, deviceScaleFactor: 2 },
})
const page = await browser.newPage()
page.setDefaultTimeout(90000)
const settle = (ms = 800) => new Promise((r) => setTimeout(r, ms))

async function waitReady() {
  await page.waitForFunction(() => window.__cubeSim != null && window.__cubeScene != null, { timeout: 45000 })
}

async function save(name) {
  const buf = await page.screenshot({ type: 'png', fullPage: false })
  for (const dir of [OUT, REPO_FIG, ARTIFACTS]) {
    fs.writeFileSync(path.join(dir, name), buf)
  }
  console.log(name, buf.length)
}

/** Freeze React sim loop (speed buttons) so the posed frame does not keep advancing. */
async function freezeSim() {
  await page.evaluate(() => {
    const btns = [...document.querySelectorAll('.tb-actions .seg button')]
    const one = btns.find((b) => b.textContent?.trim() === '1')
    one?.click()
    // Best-effort: zero out advance by patching machine.advance during capture.
    const m = window.__cubeSim
    if (m && !m.__fig0Frozen) {
      m.__fig0Frozen = true
      m.__fig0Advance = m.advance.bind(m)
      m.advance = () => m.snapshot()
    }
  })
}

try {
  // ---- Compression (YAW-3000D) ----
  await page.goto(BASE, { waitUntil: 'domcontentloaded' })
  await waitReady()
  await page.evaluate(() => {
    const m = window.__cubeSim
    const s = window.__cubeScene
    s.setStudioWhite(true)
    m.setDoorHidden(true)
    m.setDoor(true)
    m.configure(
      {
        constitutiveEngine: 'meso_pinn',
        sim2realMode: 'few_shot',
        phiAgg: 0.38,
        alphaItz: 0.62,
        testMode: 'compression',
        frameId: 'yaw3000',
        grade: 'C40',
        sizeMm: 150,
        specimenKind: 'cube',
        control: 'extensometer',
        friction: 0.35,
        sensorNoise: false,
      },
      true,
    )
    m.contacted = true
    m.phase = 'loading'
    m.targetStrain = 0.0038
    m.runToFailure(220, 0.016)
    s.setCamera('iso')
    // Extra dolly-out + FOV for generous pure-white headroom above actuator.
    const cam = s.camera
    const ctrl = s.controls
    const t = ctrl.target.clone()
    cam.position.sub(t).multiplyScalar(1.38).add(t)
    cam.position.y += 0.32
    cam.fov = 28
    cam.updateProjectionMatrix()
    ctrl.update()
  })
  await freezeSim()
  await settle(1200)
  await page.evaluate(() => {
    window.__cubeScene?.setStudioWhite(true)
    const s = window.__cubeScene
    const cam = s.camera
    const ctrl = s.controls
    const t = ctrl.target.clone()
    if (cam.position.distanceTo(t) < 4.8) {
      cam.position.sub(t).multiplyScalar(1.15).add(t)
      cam.position.y += 0.15
      cam.fov = 28
      cam.updateProjectionMatrix()
      ctrl.update()
    }
  })
  await settle(400)
  await save('fig0_utm_white_compression.png')

  // ---- Tension (UTM-300T) ----
  await page.goto(BASE, { waitUntil: 'domcontentloaded' })
  await waitReady()
  const tensionMeta = await page.evaluate(() => {
    const m = window.__cubeSim
    const s = window.__cubeScene
    s.setStudioWhite(true)
    m.setDoorHidden(true)
    m.setDoor(true)
    m.configure(
      {
        constitutiveEngine: 'meso_pinn',
        sim2realMode: 'few_shot',
        phiAgg: 0.34,
        alphaItz: 0.7,
        testMode: 'tension',
        frameId: 'utm300',
        grade: 'C40',
        sizeMm: 100,
        specimenKind: 'rilem_notched',
        control: 'cmod',
        eccentricityMm: 1,
        friction: 0.05,
        sensorNoise: false,
      },
      true,
    )
    // Pose near peak so notches + CMOD + grips read clearly (then freeze).
    m.contacted = true
    m.phase = 'loading'
    m.targetStrain = 0.0004
    for (let i = 0; i < 90; i += 1) m.advance(0.012)
    // Freeze advance before rAF loop can overshoot.
    if (!m.__fig0Frozen) {
      m.__fig0Frozen = true
      m.__fig0Advance = m.advance.bind(m)
      m.advance = () => m.snapshot()
    }
    s.setCamera('tension')
    // Pull camera farther back + narrower FOV so the full top actuator
    // cylinder has generous pure-white margin (no upper-edge crop).
    const cam = s.camera
    const ctrl = s.controls
    const t = ctrl.target.clone()
    cam.position.sub(t).multiplyScalar(1.55).add(t)
    cam.position.y += 0.55
    cam.fov = 28
    cam.updateProjectionMatrix()
    ctrl.update()
    return {
      testMode: m.config.testMode,
      frameId: m.config.frameId,
      specimenKind: m.config.specimenKind,
      damage: m.snapshot().damage,
      camY: cam.position.y,
      camDist: cam.position.distanceTo(t),
    }
  })
  console.log('tension mode check:', tensionMeta)
  await settle(1500)
  const vis = await page.evaluate(() => {
    window.__cubeScene?.setStudioWhite(true)
    const s = window.__cubeScene
    // Re-apply dolly (setCamera alone would undo it).
    const cam = s.camera
    const ctrl = s.controls
    const t = ctrl.target.clone()
    // Ensure we are still pulled back with headroom.
    if (cam.position.distanceTo(t) < 5.5) {
      cam.position.sub(t).multiplyScalar(1.25).add(t)
      cam.position.y += 0.35
      cam.fov = 28
      cam.updateProjectionMatrix()
      ctrl.update()
    }
    return {
      tensionStation: s.tensionStation?.visible,
      upperSeat: s.upperSeat?.visible,
      cmod: s.cmodClip?.visible,
      frameId: window.__cubeSim?.config?.frameId,
      lastFrameId: s.lastFrameId,
      camY: cam.position.y,
      camDist: cam.position.distanceTo(t),
    }
  })
  console.log('tension visibility:', vis)
  await settle(400)
  await save('fig0_utm_white_tension.png')
} finally {
  await browser.close()
}
