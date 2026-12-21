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
const settle = (ms = 1000) => new Promise((r) => setTimeout(r, ms))

try {
  await page.goto(URL, { waitUntil: 'domcontentloaded' })
  await page.waitForFunction(() => window.__cubeSim != null && window.__cubeScene != null, { timeout: 30000 })

  await page.evaluate(() => {
    const buttons = [...document.querySelectorAll('button')]
    const setup = buttons.find((b) => /试件|Specimen|setup|材料/i.test(b.textContent || ''))
    setup?.click()
  })
  await settle(400)

  await page.evaluate(() => {
    const selects = [...document.querySelectorAll('select')]
    const eng = selects.find((s) => [...s.options].some((o) => o.value === 'meso_pinn'))
    if (eng) {
      eng.value = 'meso_pinn'
      eng.dispatchEvent(new Event('change', { bubbles: true }))
    }
    const s2r = selects.find((s) => [...s.options].some((o) => o.value === 'few_shot'))
    if (s2r) {
      s2r.value = 'few_shot'
      s2r.dispatchEvent(new Event('change', { bubbles: true }))
    }
    const labels = [...document.querySelectorAll('label')]
    const lab = labels.find((l) => /叠加公开真实|Overlay open lab/i.test(l.textContent || ''))
    const cb = lab?.querySelector('input[type=checkbox]')
    if (cb && !cb.checked) cb.click()
  })
  await settle(500)

  await page.evaluate(() => {
    const m = window.__cubeSim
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
    m.targetStrain = 0.0042
    m.runToFailure(280, 0.02)
  })
  await page.evaluate(() => window.__cubeScene?.setCamera('iso'))
  await settle(2000)
  await page.evaluate(() => {
    const labels = [...document.querySelectorAll('label')]
    const lab = labels.find((l) => /叠加公开真实|Overlay open lab/i.test(l.textContent || ''))
    const cb = lab?.querySelector('input[type=checkbox]')
    if (cb && !cb.checked) cb.click()
  })
  await settle(1200)
  const out = path.join(OUT, 'ui_phase4_compression_aligned.png')
  await page.screenshot({ path: out, fullPage: false })
  console.log(out, fs.statSync(out).size)
} finally {
  await browser.close()
}
