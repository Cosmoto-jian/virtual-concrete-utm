import * as THREE from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js'
import type { HeatmapMode, SpecimenKind } from '../physics/types'
import type { MachineSnapshot } from '../physics/engine'
import { FIELD_N } from '../physics/field'

export type CameraPreset = 'iso' | 'front' | 'side' | 'top' | 'platen' | 'tension'

interface DebrisBit {
  mesh: THREE.Mesh
  velocity: THREE.Vector3
  spin: THREE.Vector3
  active: boolean
}

/** Scene units are metres. A 150 mm cube is 0.15 m. */
const M = 0.001
const CONTACT_GAP_M = 0.008
const LOWER_TOP_REST = 0.545
const CROSSHEAD_Y = 1.5
const CROSSHEAD_H = 0.15
const CROSSHEAD_BOTTOM = CROSSHEAD_Y - CROSSHEAD_H / 2
const GLAND_BOTTOM = CROSSHEAD_BOTTOM - 0.055
/** Nominal unit length for the chrome piston mesh before per-frame scale. */
const PISTON_UNIT = 0.2
const LOAD_CELL_H = 0.072
/** ~1.35× outer tie-column radius (0.036) for a 2000 kN top actuator. */
const COLUMN_RADIUS = 0.036
const PISTON_RADIUS = COLUMN_RADIUS * 1.35
const FRONT_LEFT_COL = { x: -0.3, z: 0.24 } as const
const FRONT_RIGHT_COL = { x: 0.3, z: 0.24 } as const
/** Clear span between front column faces for the safety door. */
const DOOR_SPAN = FRONT_RIGHT_COL.x - FRONT_LEFT_COL.x - COLUMN_RADIUS * 2 + 0.02

function lacquer(color: number, roughness = 0.38, metalness = 0.18): THREE.MeshStandardMaterial {
  return new THREE.MeshStandardMaterial({ color, roughness, metalness, envMapIntensity: 0.85 })
}

function steel(color = 0xc5ced6, roughness = 0.22, metalness = 0.92): THREE.MeshStandardMaterial {
  return new THREE.MeshStandardMaterial({ color, roughness, metalness, envMapIntensity: 1.15 })
}

function chamferBox(w: number, h: number, d: number, bevel = 0.012): THREE.BufferGeometry {
  const shape = new THREE.Shape()
  const x = w / 2
  const y = h / 2
  const b = Math.min(bevel, x * 0.35, y * 0.35)
  shape.moveTo(-x + b, -y)
  shape.lineTo(x - b, -y)
  shape.lineTo(x, -y + b)
  shape.lineTo(x, y - b)
  shape.lineTo(x - b, y)
  shape.lineTo(-x + b, y)
  shape.lineTo(-x, y - b)
  shape.lineTo(-x, -y + b)
  shape.closePath()
  const geo = new THREE.ExtrudeGeometry(shape, {
    depth: d,
    bevelEnabled: true,
    bevelThickness: Math.min(b * 0.55, 0.008),
    bevelSize: Math.min(b * 0.55, 0.008),
    bevelSegments: 2,
  })
  geo.translate(0, 0, -d / 2)
  geo.computeVertexNormals()
  return geo
}

function hexNut(radius: number, height: number, material: THREE.Material): THREE.Mesh {
  const mesh = new THREE.Mesh(new THREE.CylinderGeometry(radius, radius, height, 6), material)
  mesh.castShadow = true
  return mesh
}

function bolt(material: THREE.Material, scale = 1): THREE.Group {
  const g = new THREE.Group()
  const head = new THREE.Mesh(new THREE.CylinderGeometry(0.011 * scale, 0.011 * scale, 0.007 * scale, 6), material)
  const washer = new THREE.Mesh(new THREE.CylinderGeometry(0.014 * scale, 0.014 * scale, 0.002 * scale, 16), material)
  washer.position.y = -0.004 * scale
  g.add(head, washer)
  return g
}

function canvasTexture(canvas: HTMLCanvasElement, repeat = false): THREE.CanvasTexture {
  const tex = new THREE.CanvasTexture(canvas)
  tex.colorSpace = THREE.SRGBColorSpace
  tex.anisotropy = 8
  if (repeat) {
    tex.wrapS = THREE.RepeatWrapping
    tex.wrapT = THREE.RepeatWrapping
  }
  return tex
}

function makeConcreteMaps(seed: number): { map: THREE.CanvasTexture; bump: THREE.CanvasTexture } {
  const size = 512
  const canvas = document.createElement('canvas')
  const bumpCanvas = document.createElement('canvas')
  canvas.width = bumpCanvas.width = size
  canvas.height = bumpCanvas.height = size
  const ctx = canvas.getContext('2d')!
  const bump = bumpCanvas.getContext('2d')!
  const image = ctx.createImageData(size, size)
  const bumpImage = bump.createImageData(size, size)
  let s = seed >>> 0
  const rnd = () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0
    return s / 4294967296
  }
  const hash = (x: number, y: number) => {
    const n = Math.sin(x * 127.1 + y * 311.7 + seed * 0.0001) * 43758.5453
    return n - Math.floor(n)
  }
  const noise = (x: number, y: number) => {
    const x0 = Math.floor(x)
    const y0 = Math.floor(y)
    const fx = x - x0
    const fy = y - y0
    const u = fx * fx * (3 - 2 * fx)
    const v = fy * fy * (3 - 2 * fy)
    const a = hash(x0, y0)
    const b = hash(x0 + 1, y0)
    const c = hash(x0, y0 + 1)
    const d = hash(x0 + 1, y0 + 1)
    return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v
  }
  const fbm = (x: number, y: number) =>
    noise(x, y) * 0.5 + noise(x * 2.1, y * 2.1) * 0.28 + noise(x * 4.3, y * 4.3) * 0.14 + noise(x * 9.0, y * 9.0) * 0.08
  for (let y = 0; y < size; y += 1) {
    for (let x = 0; x < size; x += 1) {
      const i = (y * size + x) * 4
      const n = fbm(x * 0.018, y * 0.018)
      // Matte Portland cement mortar — cool grey, low contrast.
      const mortar = 152 + n * 18
      image.data[i] = mortar
      image.data[i + 1] = mortar - 1
      image.data[i + 2] = mortar - 4
      image.data[i + 3] = 255
      const h = 128 + n * 36
      bumpImage.data[i] = h
      bumpImage.data[i + 1] = h
      bumpImage.data[i + 2] = h
      bumpImage.data[i + 3] = 255
    }
  }
  ctx.putImageData(image, 0, 0)
  bump.putImageData(bumpImage, 0, 0)
  // Fine sand grain speckles — subtle, not terrazzo polka-dots.
  for (let i = 0; i < 900; i += 1) {
    const x = rnd() * size
    const y = rnd() * size
    const r = 0.6 + rnd() * 2.2
    const shade = 120 + rnd() * 50
    ctx.fillStyle = `rgba(${shade},${shade - 2},${shade - 6},${0.12 + rnd() * 0.18})`
    ctx.beginPath()
    ctx.arc(x, y, r, 0, Math.PI * 2)
    ctx.fill()
  }
  // Tiny irregular air voids.
  for (let i = 0; i < 180; i += 1) {
    const x = rnd() * size
    const y = rnd() * size
    const r = 0.5 + rnd() * 1.8
    ctx.fillStyle = `rgba(48,46,44,${0.25 + rnd() * 0.35})`
    ctx.beginPath()
    ctx.ellipse(x, y, r, r * (0.6 + rnd() * 0.5), rnd() * Math.PI, 0, Math.PI * 2)
    ctx.fill()
    bump.fillStyle = '#303030'
    bump.beginPath()
    bump.arc(x, y, r, 0, Math.PI * 2)
    bump.fill()
  }
  // Soft formwork sheen bands.
  ctx.fillStyle = 'rgba(255,255,255,0.035)'
  for (let i = 0; i < 6; i += 1) {
    ctx.fillRect(0, (i / 6) * size + rnd() * 8, size, 3 + rnd() * 4)
  }
  const map = canvasTexture(canvas, true)
  const bumpMap = new THREE.CanvasTexture(bumpCanvas)
  bumpMap.wrapS = THREE.RepeatWrapping
  bumpMap.wrapT = THREE.RepeatWrapping
  bumpMap.anisotropy = 4
  return { map, bump: bumpMap }
}

function nameplateTexture(frameId: string = 'yaw3000'): THREE.CanvasTexture {
  const labels: Record<string, { title: string; sub: string }> = {
    yaw2000: { title: 'YAW-2000D  SERVO', sub: 'COMPRESSION  2000 kN    GB/T 50081' },
    yaw3000: { title: 'YAW-3000D  SERVO', sub: 'COMPRESSION  3000 kN    GB/T 50081' },
    utm300: { title: 'UTM-300T  SERVO', sub: 'DIRECT TENSION  300 kN    CMOD' },
  }
  const label = labels[frameId] ?? labels.yaw3000
  const canvas = document.createElement('canvas')
  canvas.width = 1024
  canvas.height = 280
  const ctx = canvas.getContext('2d')!
  const grad = ctx.createLinearGradient(0, 0, 0, 280)
  grad.addColorStop(0, '#e7edf2')
  grad.addColorStop(0.5, '#c5ced6')
  grad.addColorStop(1, '#9aa6b0')
  ctx.fillStyle = grad
  ctx.fillRect(0, 0, 1024, 280)
  ctx.strokeStyle = '#5c6770'
  ctx.lineWidth = 10
  ctx.strokeRect(12, 12, 1000, 256)
  ctx.fillStyle = '#1a222a'
  ctx.font = 'bold 78px sans-serif'
  ctx.fillText(label.title, 48, 128)
  ctx.font = '36px sans-serif'
  ctx.fillStyle = '#2c3944'
  ctx.fillText(label.sub, 48, 196)
  ctx.fillStyle = '#8a1f1f'
  ctx.fillRect(48, 214, 220, 10)
  return canvasTexture(canvas)
}

function hazardTexture(): THREE.CanvasTexture {
  const canvas = document.createElement('canvas')
  canvas.width = 512
  canvas.height = 64
  const ctx = canvas.getContext('2d')!
  for (let x = -64; x < 640; x += 36) {
    ctx.fillStyle = '#f0c400'
    ctx.beginPath()
    ctx.moveTo(x, 64)
    ctx.lineTo(x + 36, 0)
    ctx.lineTo(x + 72, 0)
    ctx.lineTo(x + 36, 64)
    ctx.fill()
    ctx.fillStyle = '#141414'
    ctx.beginPath()
    ctx.moveTo(x + 36, 64)
    ctx.lineTo(x + 72, 0)
    ctx.lineTo(x + 108, 0)
    ctx.lineTo(x + 72, 64)
    ctx.fill()
  }
  const tex = canvasTexture(canvas)
  tex.wrapS = THREE.RepeatWrapping
  tex.repeat.set(4, 1)
  return tex
}

function platenTexture(): THREE.CanvasTexture {
  const size = 1024
  const canvas = document.createElement('canvas')
  canvas.width = size
  canvas.height = size
  const ctx = canvas.getContext('2d')!
  // Flat brushed-steel fill with purely horizontal machining marks (no diagonals).
  const g = ctx.createLinearGradient(0, 0, 0, size)
  g.addColorStop(0, '#d8dee4')
  g.addColorStop(0.5, '#c2ccd4')
  g.addColorStop(1, '#aeb8c0')
  ctx.fillStyle = g
  ctx.fillRect(0, 0, size, size)
  ctx.strokeStyle = 'rgba(255,255,255,0.22)'
  ctx.lineWidth = 1
  for (let i = 0; i < 180; i += 1) {
    const y = (i / 180) * size
    ctx.beginPath()
    ctx.moveTo(0, y)
    ctx.lineTo(size, y)
    ctx.stroke()
  }
  const cx = size / 2
  const cy = size / 2
  const mm = size / 370
  // Size labels only in the texture — physical grooves are 3D axis-aligned bars.
  for (const side of [100, 150, 200]) {
    const h = (side * mm) / 2
    ctx.fillStyle = '#1a222a'
    ctx.font = 'bold 28px sans-serif'
    ctx.textAlign = 'left'
    ctx.fillText(String(side), cx + h + 8, cy - h + 22)
  }
  return canvasTexture(canvas)
}

function gaugeTexture(pressure: number): THREE.CanvasTexture {
  const canvas = document.createElement('canvas')
  canvas.width = 256
  canvas.height = 256
  const ctx = canvas.getContext('2d')!
  ctx.fillStyle = '#f4f7f8'
  ctx.beginPath()
  ctx.arc(128, 128, 118, 0, Math.PI * 2)
  ctx.fill()
  ctx.strokeStyle = '#1c242c'
  ctx.lineWidth = 8
  ctx.stroke()
  ctx.strokeStyle = '#44505a'
  ctx.lineWidth = 2
  for (let i = 0; i <= 8; i += 1) {
    const a = -Math.PI * 0.75 + (i / 8) * Math.PI * 1.5
    ctx.beginPath()
    ctx.moveTo(128 + Math.cos(a) * 78, 128 + Math.sin(a) * 78)
    ctx.lineTo(128 + Math.cos(a) * 98, 128 + Math.sin(a) * 98)
    ctx.stroke()
  }
  ctx.fillStyle = '#1b242c'
  ctx.font = '16px sans-serif'
  ctx.textAlign = 'center'
  ctx.fillText('MPa', 128, 156)
  ctx.font = 'bold 26px sans-serif'
  ctx.fillText(pressure.toFixed(1), 128, 188)
  ctx.font = '13px sans-serif'
  ctx.fillText('0 – 40', 128, 78)
  const ang = -Math.PI * 0.75 + Math.min(1, pressure / 40) * Math.PI * 1.5
  ctx.strokeStyle = '#c0392b'
  ctx.lineWidth = 3
  ctx.beginPath()
  ctx.moveTo(128, 128)
  ctx.lineTo(128 + Math.cos(ang) * 74, 128 + Math.sin(ang) * 74)
  ctx.stroke()
  ctx.fillStyle = '#1b242c'
  ctx.beginPath()
  ctx.arc(128, 128, 5, 0, Math.PI * 2)
  ctx.fill()
  return canvasTexture(canvas)
}

function bevelCube(geo: THREE.BoxGeometry, bevel = 0.018): void {
  const pos = geo.getAttribute('position')
  for (let i = 0; i < pos.count; i += 1) {
    let x = pos.getX(i)
    let y = pos.getY(i)
    let z = pos.getZ(i)
    const ax = Math.abs(x)
    const ay = Math.abs(y)
    const az = Math.abs(z)
    const edge = (ax > 0.5 - bevel ? 1 : 0) + (ay > 0.5 - bevel ? 1 : 0) + (az > 0.5 - bevel ? 1 : 0)
    if (edge >= 2) {
      const pull = bevel * 0.85
      if (ax > 0.5 - bevel) x -= Math.sign(x) * pull
      if (ay > 0.5 - bevel) y -= Math.sign(y) * pull
      if (az > 0.5 - bevel) z -= Math.sign(z) * pull
      pos.setXYZ(i, x, y, z)
    }
  }
  pos.needsUpdate = true
  geo.computeVertexNormals()
}

export class MachineScene {
  readonly renderer: THREE.WebGLRenderer
  readonly scene = new THREE.Scene()
  readonly camera: THREE.PerspectiveCamera
  readonly controls: OrbitControls
  private readonly root = new THREE.Group()
  private readonly lowerStack = new THREE.Group()
  private readonly upperSeat = new THREE.Group()
  /** Shared flanged spoke load cell + mode-specific upper fixture. */
  private readonly loadCell = new THREE.Group()
  private readonly pistonShaft: THREE.Mesh
  private readonly upperTensionClevis = new THREE.Group()
  private readonly door = new THREE.Group()
  private readonly cube: THREE.Mesh
  private readonly cubeGeo: THREE.BoxGeometry
  private readonly crackLines: THREE.LineSegments
  private readonly crackRibbons: THREE.Group
  private readonly debris: DebrisBit[] = []
  private readonly lvdtPlungers: THREE.Mesh[] = []
  private gaugeMesh: THREE.Mesh
  private gaugeMap: THREE.CanvasTexture
  private concreteMap: THREE.CanvasTexture
  private concreteBump: THREE.CanvasTexture
  private heatmap: HeatmapMode = 'texture'
  private doorAngle = 0
  private doorTarget = 0
  private disposed = false
  private sizeMm = 150
  private crackKey = ''
  private readonly cubeRest: Float32Array
  private gaugeClock = 0
  private readonly canvasHost: HTMLElement
  private upperBottom = 0.72
  private readonly strainGauge = new THREE.Group()
  private readonly tensionStation = new THREE.Group()
  private readonly cmodClip = new THREE.Group()
  private readonly endPlates = new THREE.Group()
  private readonly lvdtTargets = new THREE.Group()
  private lastKind: SpecimenKind = 'cube'
  private lastTestMode: 'compression' | 'tension' = 'compression'
  private studioWhite = false
  private lastFrameId = 'yaw3000'
  private readonly nameplateMats: THREE.MeshStandardMaterial[] = []
  private readonly floorMesh: THREE.Mesh
  private readonly benchMesh: THREE.Mesh
  private readonly contactShadow: THREE.Mesh
  private readonly hemiLight: THREE.HemisphereLight
  private readonly keyLight: THREE.DirectionalLight
  private readonly fillLight: THREE.DirectionalLight
  private readonly rimLight: THREE.DirectionalLight
  private readonly defaultBg = 0xc5ced6

  constructor(canvasHost: HTMLElement) {
    this.canvasHost = canvasHost
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, preserveDrawingBuffer: true })
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
    this.renderer.shadowMap.enabled = true
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping
    this.renderer.toneMappingExposure = 1.08
    this.renderer.outputColorSpace = THREE.SRGBColorSpace
    canvasHost.appendChild(this.renderer.domElement)

    this.camera = new THREE.PerspectiveCamera(36, 1, 0.02, 40)
    this.controls = new OrbitControls(this.camera, this.renderer.domElement)
    this.controls.enableDamping = true
    this.controls.dampingFactor = 0.08
    this.controls.target.set(0.28, 0.82, 0)
    this.controls.maxPolarAngle = Math.PI * 0.49
    this.controls.minDistance = 0.35
    this.controls.maxDistance = 8
    this.setCamera('iso')

    const pmrem = new THREE.PMREMGenerator(this.renderer)
    this.scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture
    this.scene.background = new THREE.Color(this.defaultBg)
    this.scene.fog = null
    pmrem.dispose()

    this.hemiLight = new THREE.HemisphereLight(0xf2f6fa, 0x6d6458, 0.85)
    this.keyLight = new THREE.DirectionalLight(0xfff6ea, 2.35)
    this.keyLight.position.set(2.4, 4.2, 2.8)
    this.keyLight.castShadow = true
    this.keyLight.shadow.mapSize.set(1024, 1024)
    this.keyLight.shadow.camera.near = 0.4
    this.keyLight.shadow.camera.far = 12
    this.keyLight.shadow.camera.left = -3.2
    this.keyLight.shadow.camera.right = 3.2
    this.keyLight.shadow.camera.top = 3.4
    this.keyLight.shadow.camera.bottom = -1.2
    this.keyLight.shadow.bias = -0.00025
    this.fillLight = new THREE.DirectionalLight(0xd5e4f5, 0.7)
    this.fillLight.position.set(-2.6, 1.8, -1.4)
    this.rimLight = new THREE.DirectionalLight(0xffffff, 0.35)
    this.rimLight.position.set(0.2, 2.2, -2.8)
    this.scene.add(this.hemiLight, this.keyLight, this.fillLight, this.rimLight)

    this.floorMesh = new THREE.Mesh(
      new THREE.CircleGeometry(6, 72),
      new THREE.MeshStandardMaterial({ color: 0x8d949b, roughness: 0.88, metalness: 0.06 }),
    )
    this.floorMesh.rotation.x = -Math.PI / 2
    this.floorMesh.receiveShadow = true
    this.scene.add(this.floorMesh)
    this.benchMesh = new THREE.Mesh(
      chamferBox(3.4, 0.06, 2.2, 0.01),
      lacquer(0x6f767c, 0.7, 0.08),
    )
    this.benchMesh.position.set(0.35, 0.03, 0)
    this.benchMesh.receiveShadow = true
    this.scene.add(this.benchMesh)
    // Soft contact shadow disc (subtle under machine; used in studio-white mode).
    this.contactShadow = new THREE.Mesh(
      new THREE.CircleGeometry(1.35, 64),
      new THREE.MeshBasicMaterial({
        color: 0x000000,
        transparent: true,
        opacity: 0.0,
        depthWrite: false,
      }),
    )
    this.contactShadow.rotation.x = -Math.PI / 2
    this.contactShadow.position.set(0.05, 0.004, 0)
    this.contactShadow.renderOrder = -1
    this.scene.add(this.contactShadow)

    const maps = makeConcreteMaps(15031)
    this.concreteMap = maps.map
    this.concreteBump = maps.bump
    this.cubeGeo = new THREE.BoxGeometry(1, 1, 1, 22, 22, 22)
    bevelCube(this.cubeGeo)
    const cubeMat = new THREE.MeshStandardMaterial({
      map: this.concreteMap,
      bumpMap: this.concreteBump,
      bumpScale: 0.012,
      roughness: 0.9,
      metalness: 0.02,
      vertexColors: true,
    })
    this.cube = new THREE.Mesh(this.cubeGeo, cubeMat)
    this.cube.castShadow = true
    this.cube.receiveShadow = true
    this.ensureColorAttribute()
    this.cubeRest = new Float32Array(this.cubeGeo.getAttribute('position').array)

    this.crackLines = new THREE.LineSegments(
      new THREE.BufferGeometry(),
      new THREE.LineBasicMaterial({ color: 0x1a100c }),
    )
    this.crackRibbons = new THREE.Group()

    this.gaugeMap = gaugeTexture(0)
    this.gaugeMesh = new THREE.Mesh(
      new THREE.CircleGeometry(0.055, 40),
      new THREE.MeshStandardMaterial({ map: this.gaugeMap, roughness: 0.28, metalness: 0.15 }),
    )
    this.pistonShaft = new THREE.Mesh(
      new THREE.CylinderGeometry(PISTON_RADIUS, PISTON_RADIUS, PISTON_UNIT, 40),
      steel(0xeef3f6, 0.08, 0.98),
    )
    this.pistonShaft.castShadow = true
    this.pistonShaft.receiveShadow = true

    this.buildMachine()
    this.scene.add(this.root)
    this.resize()
  }

  setHeatmap(mode: HeatmapMode): void {
    this.heatmap = mode
  }

  /** Pure `#FFFFFF` publication / journal capture background. */
  setStudioWhite(enabled: boolean): void {
    this.studioWhite = enabled
    const floorMat = this.floorMesh.material as THREE.MeshStandardMaterial
    const benchMat = this.benchMesh.material as THREE.MeshStandardMaterial
    const shadowMat = this.contactShadow.material as THREE.MeshBasicMaterial
    if (enabled) {
      this.scene.background = new THREE.Color(0xffffff)
      this.scene.fog = null
      // Hide large floor/bench so the canvas reads as pure #FFFFFF (journal plate).
      this.floorMesh.visible = false
      this.benchMesh.visible = false
      floorMat.color.set(0xffffff)
      benchMat.color.set(0xffffff)
      shadowMat.opacity = 0.12
      this.contactShadow.visible = true
      this.hemiLight.color.set(0xffffff)
      this.hemiLight.groundColor.set(0xffffff)
      this.hemiLight.intensity = 1.15
      this.keyLight.intensity = 1.45
      this.fillLight.intensity = 0.95
      this.rimLight.intensity = 0.65
      this.renderer.toneMappingExposure = 1.0
      this.renderer.setClearColor(0xffffff, 1)
    } else {
      this.scene.background = new THREE.Color(this.defaultBg)
      this.floorMesh.visible = true
      this.benchMesh.visible = true
      floorMat.color.set(0x8d949b)
      floorMat.roughness = 0.88
      floorMat.metalness = 0.06
      benchMat.color.set(0x6f767c)
      benchMat.roughness = 0.7
      benchMat.metalness = 0.08
      shadowMat.opacity = 0.0
      this.contactShadow.visible = false
      this.hemiLight.color.set(0xf2f6fa)
      this.hemiLight.groundColor.set(0x6d6458)
      this.hemiLight.intensity = 0.85
      this.keyLight.intensity = 2.35
      this.fillLight.intensity = 0.7
      this.rimLight.intensity = 0.35
      this.renderer.toneMappingExposure = 1.08
      this.renderer.setClearColor(this.defaultBg, 1)
    }
  }

  isStudioWhite(): boolean {
    return this.studioWhite
  }

  setCamera(preset: CameraPreset): void {
    const positions: Record<CameraPreset, THREE.Vector3> = {
      // Backed off for pure-white fig0 headroom above the top actuator barrel.
      iso: new THREE.Vector3(2.40, 1.35, 2.65),
      front: new THREE.Vector3(0.05, 1.05, 2.85),
      side: new THREE.Vector3(3.05, 1.15, 0.15),
      top: new THREE.Vector3(0.2, 3.5, 0.2),
      platen: new THREE.Vector3(0.18, 0.78, 0.42),
      // ~30% farther than the original tension preset — full actuator in frame.
      tension: new THREE.Vector3(2.35, 1.35, 2.65),
    }
    const targets: Record<CameraPreset, THREE.Vector3> = {
      iso: new THREE.Vector3(0.0, 0.85, 0),
      front: new THREE.Vector3(0.0, 0.95, 0),
      side: new THREE.Vector3(0.0, 0.95, 0),
      top: new THREE.Vector3(0.0, 0.7, 0),
      platen: new THREE.Vector3(0.0, 0.56, 0.02),
      // Lower look-at keeps headroom above the actuator barrel.
      tension: new THREE.Vector3(0.0, 0.62, 0),
    }
    this.camera.position.copy(positions[preset])
    this.controls.target.copy(targets[preset])
    this.controls.update()
  }

  private syncNameplate(frameId: string): void {
    if (frameId === this.lastFrameId && this.nameplateMats.length) return
    this.lastFrameId = frameId
    const map = nameplateTexture(frameId)
    for (const mat of this.nameplateMats) {
      mat.map?.dispose()
      mat.map = map
      mat.needsUpdate = true
    }
  }

  resize(): void {
    const w = this.canvasHost.clientWidth || 640
    const h = this.canvasHost.clientHeight || 480
    this.camera.aspect = w / h
    this.camera.updateProjectionMatrix()
    this.renderer.setSize(w, h, false)
  }

  render(snapshot: MachineSnapshot, dt: number): void {
    if (this.disposed) return
    this.doorTarget = snapshot.doorClosed ? 0 : 1.25
    this.doorAngle += (this.doorTarget - this.doorAngle) * Math.min(1, dt * 6)
    this.door.rotation.y = -this.doorAngle
    this.door.visible = !snapshot.doorHidden

    const travel = snapshot.platenMm * M
    this.lowerStack.position.y = travel
    const sizeM = snapshot.config.sizeMm * M
    const aspect =
      snapshot.config.specimenKind === 'cylinder' ||
      snapshot.config.specimenKind === 'prism' ||
      snapshot.config.specimenKind === 'glued_prism' ||
      snapshot.config.specimenKind === 'dogbone' ||
      snapshot.config.specimenKind === 'rilem_notched'
        ? 2
        : 1
    const specimenH = sizeM * (snapshot.config.testMode === 'tension' ? Math.max(aspect, 1.6) : aspect === 2 ? 2 : 1)
    const lowerTop = LOWER_TOP_REST + travel
    this.upperBottom = LOWER_TOP_REST + CONTACT_GAP_M + specimenH
    const tension = snapshot.config.testMode === 'tension'
    this.upperSeat.visible = !tension
    this.lvdtTargets.visible = !tension
    this.upperTensionClevis.visible = tension
    this.tensionStation.visible = tension
    this.strainGauge.visible = !tension
    this.endPlates.visible = tension
    this.syncNameplate(snapshot.config.frameId)
    this.syncFixtures(snapshot)
    this.updateLoadPath(this.upperBottom)

    this.updateCube(snapshot, lowerTop)
    this.updateCracks(snapshot)
    this.updateDebris(snapshot, dt)
    this.gaugeClock += dt
    if (this.gaugeClock > 0.25) {
      this.gaugeClock = 0
      this.updateGauge(snapshot)
    }
    const plunger = Math.min(0.012, travel * 0.35)
    for (const tip of this.lvdtPlungers) tip.position.y = LOWER_TOP_REST + 0.255 - plunger

    this.controls.update()
    this.renderer.render(this.scene, this.camera)
  }

  dispose(): void {
    this.disposed = true
    this.renderer.dispose()
    this.renderer.domElement.remove()
  }

  private buildMachine(): void {
    const navy = lacquer(0x1c3348, 0.4, 0.22)
    const navyDark = lacquer(0x152838, 0.46, 0.24)
    const blackPaint = lacquer(0x1a1d20, 0.42, 0.28)
    const chrome = steel(0xe4ebf0, 0.12, 0.96)
    const hardSteel = steel(0xb7c0c7, 0.2, 0.94)
    const darkSteel = steel(0x4e575f, 0.32, 0.82)
    const rubber = new THREE.MeshStandardMaterial({ color: 0x141618, roughness: 0.86, metalness: 0.04 })
    const hoseMat = new THREE.MeshStandardMaterial({ color: 0x1a1c1e, roughness: 0.55, metalness: 0.22 })
    const braid = new THREE.MeshStandardMaterial({ color: 0x8d969e, roughness: 0.38, metalness: 0.7 })
    const yellow = lacquer(0xe0b000, 0.48, 0.08)

    const base = new THREE.Mesh(chamferBox(0.98, 0.2, 0.78, 0.016), navyDark)
    base.position.y = 0.16
    base.castShadow = true
    base.receiveShadow = true
    this.root.add(base)
    const plinth = new THREE.Mesh(chamferBox(0.86, 0.05, 0.66, 0.01), navy)
    plinth.position.y = 0.285
    plinth.castShadow = true
    this.root.add(plinth)

    for (const [x, z] of [
      [-0.4, -0.3],
      [0.4, -0.3],
      [-0.4, 0.3],
      [0.4, 0.3],
    ] as const) {
      const foot = new THREE.Mesh(new THREE.CylinderGeometry(0.045, 0.05, 0.055, 20), rubber)
      foot.position.set(x, 0.028, z)
      foot.castShadow = true
      this.root.add(foot)
      const flange = new THREE.Mesh(new THREE.CylinderGeometry(0.058, 0.058, 0.012, 20), darkSteel)
      flange.position.set(x, 0.058, z)
      this.root.add(flange)
      const b = bolt(darkSteel, 1.1)
      b.position.set(x, 0.07, z)
      this.root.add(b)
    }

    // Rigid machined reaction pedestal / T-slot worktable (top-actuator UTM — no lower ram).
    this.buildReactionPedestal(navy, navyDark, hardSteel, darkSteel)
    const lowerPlaten = this.makePlaten(hardSteel, true)
    lowerPlaten.position.y = LOWER_TOP_REST - 0.022
    this.lowerStack.add(lowerPlaten)
    this.root.add(this.lowerStack)

    this.cube.position.y = LOWER_TOP_REST + 0.075
    this.lowerStack.add(this.cube)
    this.crackLines.position.copy(this.cube.position)
    this.lowerStack.add(this.crackLines)
    this.crackRibbons.position.copy(this.cube.position)
    this.lowerStack.add(this.crackRibbons)

    const gaugePatch = new THREE.Mesh(
      new THREE.PlaneGeometry(0.022, 0.008),
      new THREE.MeshStandardMaterial({ color: 0xc9b56a, roughness: 0.55, metalness: 0.08 }),
    )
    gaugePatch.position.set(0, 0, 0.0002)
    const foil = new THREE.Mesh(
      new THREE.PlaneGeometry(0.016, 0.004),
      new THREE.MeshStandardMaterial({ color: 0xb8a050, roughness: 0.35, metalness: 0.35 }),
    )
    foil.position.set(0, 0, 0.00035)
    // Foil-gauge lead routes left/rear to a platen-edge terminal (never across specimen front).
    const lead = new THREE.Mesh(
      new THREE.TubeGeometry(
        new THREE.CatmullRomCurve3([
          new THREE.Vector3(-0.011, 0, 0.0004),
          new THREE.Vector3(-0.028, -0.02, -0.01),
          new THREE.Vector3(-0.05, -0.055, -0.04),
          new THREE.Vector3(-0.08, -0.1, -0.02),
          new THREE.Vector3(-0.11, -0.14, 0.04),
        ]),
        24,
        0.0007,
        5,
        false,
      ),
      rubber,
    )
    const terminal = new THREE.Mesh(new THREE.BoxGeometry(0.018, 0.008, 0.012), darkSteel)
    terminal.position.set(-0.11, -0.145, 0.04)
    this.strainGauge.add(gaugePatch, foil, lead, terminal)
    this.strainGauge.position.set(0, LOWER_TOP_REST + 0.075, 0.0756)
    this.lowerStack.add(this.strainGauge)

    // Bonded steel end-plates for tension specimens (shown only in tension mode).
    const plateMat = steel(0x9aa3ab, 0.3, 0.85)
    for (const name of ['endPlateTop', 'endPlateBot'] as const) {
      const plate = new THREE.Mesh(new THREE.BoxGeometry(1.05, 0.08, 1.05), plateMat)
      plate.name = name
      plate.castShadow = true
      this.endPlates.add(plate)
    }
    this.endPlates.visible = false
    this.lowerStack.add(this.endPlates)

    const columnX = [-0.3, 0.3]
    const columnZ = [-0.24, 0.24]
    for (const x of columnX) {
      for (const z of columnZ) {
        const column = new THREE.Mesh(new THREE.CylinderGeometry(COLUMN_RADIUS, COLUMN_RADIUS, 1.18, 32), chrome)
        column.position.set(x, 0.9, z)
        column.castShadow = true
        this.root.add(column)
        const thread = new THREE.Mesh(new THREE.CylinderGeometry(0.038, 0.038, 0.16, 20), darkSteel)
        thread.position.set(x, 1.42, z)
        this.root.add(thread)
        for (let k = 0; k < 7; k += 1) {
          const ring = new THREE.Mesh(new THREE.TorusGeometry(0.039, 0.0022, 6, 18), darkSteel)
          ring.rotation.x = Math.PI / 2
          ring.position.set(x, 1.36 + k * 0.018, z)
          this.root.add(ring)
        }
        const nutLo = hexNut(0.052, 0.038, blackPaint)
        nutLo.position.set(x, 0.325, z)
        this.root.add(nutLo)
        const nutHi = hexNut(0.052, 0.042, blackPaint)
        nutHi.position.set(x, 1.5, z)
        this.root.add(nutHi)
        const cap = new THREE.Mesh(new THREE.CylinderGeometry(0.046, 0.046, 0.07, 24), blackPaint)
        cap.position.set(x, 1.62, z)
        cap.castShadow = true
        this.root.add(cap)
        const bush = new THREE.Mesh(new THREE.CylinderGeometry(0.048, 0.048, 0.05, 24), darkSteel)
        bush.position.set(x, 1.28, z)
        this.root.add(bush)
      }
    }

    const crosshead = new THREE.Mesh(chamferBox(0.82, CROSSHEAD_H, 0.62, 0.014), navy)
    crosshead.position.y = CROSSHEAD_Y
    crosshead.castShadow = true
    crosshead.receiveShadow = true
    this.root.add(crosshead)
    for (const z of [-0.18, 0, 0.18]) {
      const rib = new THREE.Mesh(chamferBox(0.7, 0.035, 0.04, 0.006), navyDark)
      rib.position.set(0, CROSSHEAD_Y + 0.09, z)
      rib.castShadow = true
      this.root.add(rib)
    }
    const nameMat = new THREE.MeshStandardMaterial({
      map: nameplateTexture('yaw3000'),
      roughness: 0.35,
      metalness: 0.62,
    })
    this.nameplateMats.push(nameMat)
    const namePlate = new THREE.Mesh(new THREE.PlaneGeometry(0.28, 0.076), nameMat)
    namePlate.position.set(0.16, 1.5, 0.318)
    this.root.add(namePlate)
    const nameBackMat = nameMat.clone()
    this.nameplateMats.push(nameBackMat)
    const namePlateBack = new THREE.Mesh(new THREE.PlaneGeometry(0.28, 0.076), nameBackMat)
    namePlateBack.position.set(0.16, 1.5, -0.318)
    namePlateBack.rotation.y = Math.PI
    this.root.add(namePlateBack)

    this.buildTopActuator(darkSteel, hardSteel, chrome, rubber)

    const motor = new THREE.Mesh(chamferBox(0.12, 0.16, 0.1, 0.01), lacquer(0x1f5f9a, 0.4, 0.25))
    motor.position.set(-0.48, 1.42, 0)
    motor.castShadow = true
    this.root.add(motor)
    const motorShaft = new THREE.Mesh(new THREE.CylinderGeometry(0.016, 0.016, 0.08, 12), darkSteel)
    motorShaft.rotation.z = Math.PI / 2
    motorShaft.position.set(-0.4, 1.42, 0)
    this.root.add(motorShaft)

    this.buildLoadPath(chrome, hardSteel, darkSteel, rubber)
    this.root.add(this.pistonShaft, this.loadCell)
    this.loadCell.add(this.upperSeat)
    this.loadCell.add(this.upperTensionClevis)
    this.upperTensionClevis.visible = false
    this.buildTensionStation(hardSteel, darkSteel, chrome, rubber)
    this.lowerStack.add(this.tensionStation)
    this.tensionStation.visible = false
    // Seed load-path geometry for the default 150 mm cube so the shaft is continuous at rest.
    this.updateLoadPath(LOWER_TOP_REST + CONTACT_GAP_M + 0.15)

    this.addLvdt(-0.155, hardSteel, darkSteel, rubber)
    this.addLvdt(0.155, hardSteel, darkSteel, rubber)
    this.buildDoor(blackPaint, darkSteel, yellow)
    this.buildLimitBoxConduit(lacquer(0x1f5f9a, 0.4, 0.25), darkSteel)
    this.buildPowerPack(navy, navyDark, darkSteel, hoseMat, braid, chrome)
    this.buildDebris()
  }

  /** Heavy top-mounted servo-hydraulic actuator barrel on the upper crosshead. */
  private buildTopActuator(
    dark: THREE.Material,
    hardSteel: THREE.Material,
    chrome: THREE.Material,
    rubber: THREE.Material,
  ): void {
    const crossTop = CROSSHEAD_Y + CROSSHEAD_H / 2
    const barrelR = Math.max(PISTON_RADIUS + 0.018, 0.07)
    const barrelH = 0.22
    const flange = new THREE.Mesh(new THREE.CylinderGeometry(barrelR + 0.03, barrelR + 0.034, 0.028, 40), dark)
    flange.position.y = crossTop + 0.014
    flange.castShadow = true
    this.root.add(flange)
    for (let i = 0; i < 12; i += 1) {
      const a = (i / 12) * Math.PI * 2
      const b = bolt(dark, 0.85)
      b.position.set(Math.cos(a) * (barrelR + 0.018), crossTop + 0.03, Math.sin(a) * (barrelR + 0.018))
      this.root.add(b)
    }
    const barrel = new THREE.Mesh(new THREE.CylinderGeometry(barrelR, barrelR + 0.004, barrelH, 40), steel(0x3a4046, 0.42, 0.78))
    barrel.position.y = crossTop + 0.028 + barrelH / 2
    barrel.castShadow = true
    this.root.add(barrel)
    const band = new THREE.Mesh(new THREE.CylinderGeometry(barrelR + 0.006, barrelR + 0.006, 0.028, 32), hardSteel)
    band.position.y = crossTop + 0.1
    this.root.add(band)
    // Electro-hydraulic servo-valve manifold on the barrel side.
    const alum = steel(0xc4ccd2, 0.32, 0.55)
    const manifold = new THREE.Mesh(chamferBox(0.09, 0.07, 0.055, 0.006), alum)
    manifold.position.set(barrelR + 0.04, crossTop + 0.12, 0.02)
    manifold.castShadow = true
    this.root.add(manifold)
    for (const dy of [-0.018, 0.018]) {
      const port = new THREE.Mesh(new THREE.CylinderGeometry(0.008, 0.01, 0.018, 10), dark)
      port.rotation.z = Math.PI / 2
      port.position.set(barrelR + 0.072, crossTop + 0.12 + dy, 0.02)
      this.root.add(port)
    }
    const valve = new THREE.Mesh(new THREE.CylinderGeometry(0.016, 0.016, 0.032, 14), dark)
    valve.rotation.x = Math.PI / 2
    valve.position.set(barrelR + 0.04, crossTop + 0.145, 0.045)
    this.root.add(valve)
    const coil = new THREE.Mesh(new THREE.BoxGeometry(0.028, 0.022, 0.022), lacquer(0x1a1c1e, 0.5, 0.2))
    coil.position.set(barrelR + 0.04, crossTop + 0.145, 0.068)
    this.root.add(coil)
    // Internal stroke-transducer (LVDT) protective cap on top.
    const capBase = new THREE.Mesh(new THREE.CylinderGeometry(0.032, 0.038, 0.016, 24), hardSteel)
    capBase.position.y = crossTop + 0.028 + barrelH + 0.008
    this.root.add(capBase)
    const cap = new THREE.Mesh(new THREE.CylinderGeometry(0.026, 0.028, 0.04, 24), dark)
    cap.position.y = crossTop + 0.028 + barrelH + 0.034
    cap.castShadow = true
    this.root.add(cap)
    const nipple = new THREE.Mesh(new THREE.CylinderGeometry(0.008, 0.01, 0.014, 10), chrome)
    nipple.position.y = crossTop + 0.028 + barrelH + 0.058
    this.root.add(nipple)
    const grommet = new THREE.Mesh(new THREE.TorusGeometry(0.012, 0.004, 8, 16), rubber)
    grommet.rotation.x = Math.PI / 2
    grommet.position.y = crossTop + 0.028 + barrelH + 0.052
    this.root.add(grommet)
  }

  /** Rigid T-slot reaction pedestal under the lower platen (no competing hydraulic ram). */
  private buildReactionPedestal(
    navy: THREE.Material,
    navyDark: THREE.Material,
    hardSteel: THREE.Material,
    dark: THREE.Material,
  ): void {
    const body = new THREE.Mesh(chamferBox(0.4, 0.2, 0.4, 0.012), navy)
    body.position.y = LOWER_TOP_REST - 0.13
    body.castShadow = true
    body.receiveShadow = true
    this.lowerStack.add(body)
    const table = new THREE.Mesh(chamferBox(0.44, 0.028, 0.44, 0.006), hardSteel)
    table.position.y = LOWER_TOP_REST - 0.028
    table.castShadow = true
    table.receiveShadow = true
    this.lowerStack.add(table)
    // T-slots on the worktable.
    const slotMat = dark
    for (const x of [-0.12, 0, 0.12]) {
      const slot = new THREE.Mesh(new THREE.BoxGeometry(0.014, 0.01, 0.36), slotMat)
      slot.position.set(x, LOWER_TOP_REST - 0.015, 0)
      this.lowerStack.add(slot)
    }
    for (const z of [-0.12, 0.12]) {
      const slot = new THREE.Mesh(new THREE.BoxGeometry(0.36, 0.01, 0.014), slotMat)
      slot.position.set(0, LOWER_TOP_REST - 0.015, z)
      this.lowerStack.add(slot)
    }
    // Hold-down flange ring bolted to the plinth.
    const skirt = new THREE.Mesh(chamferBox(0.46, 0.03, 0.46, 0.006), navyDark)
    skirt.position.y = LOWER_TOP_REST - 0.235
    this.lowerStack.add(skirt)
    for (let i = 0; i < 8; i += 1) {
      const a = (i / 8) * Math.PI * 2 + Math.PI / 8
      const b = bolt(dark, 0.95)
      b.position.set(Math.cos(a) * 0.2, LOWER_TOP_REST - 0.218, Math.sin(a) * 0.2)
      this.lowerStack.add(b)
    }
  }

  /**
   * Continuous vertical load path under the fixed top crosshead:
   * actuator gland → chrome piston rod → flanged spoke load cell →
   * (compression spherical seat / tension upper clevis).
   */
  private buildLoadPath(
    chrome: THREE.Material,
    hardSteel: THREE.Material,
    dark: THREE.Material,
    rubber: THREE.Material,
  ): void {
    // Beefy top actuator barrel / gland proportional to the thickened piston.
    const glandCollar = new THREE.Mesh(new THREE.CylinderGeometry(0.12, 0.13, 0.026, 40), steel(0xc5ced6, 0.28, 0.88))
    glandCollar.position.y = CROSSHEAD_BOTTOM - 0.012
    glandCollar.castShadow = true
    this.root.add(glandCollar)
    const glandBody = new THREE.Mesh(new THREE.CylinderGeometry(0.105, 0.115, 0.048, 40), dark)
    glandBody.position.y = CROSSHEAD_BOTTOM - 0.045
    glandBody.castShadow = true
    this.root.add(glandBody)
    const glandFlange = new THREE.Mesh(new THREE.CylinderGeometry(0.145, 0.145, 0.02, 40), steel(0xb7c0c7, 0.24, 0.9))
    glandFlange.position.y = GLAND_BOTTOM - 0.008
    glandFlange.castShadow = true
    this.root.add(glandFlange)
    for (let i = 0; i < 12; i += 1) {
      const a = (i / 12) * Math.PI * 2
      const b = bolt(dark, 0.9)
      b.position.set(Math.cos(a) * 0.125, GLAND_BOTTOM + 0.004, Math.sin(a) * 0.125)
      this.root.add(b)
    }
    const packing = new THREE.Mesh(new THREE.TorusGeometry(PISTON_RADIUS + 0.006, 0.008, 8, 28), rubber)
    packing.rotation.x = Math.PI / 2
    packing.position.y = GLAND_BOTTOM - 0.016
    this.root.add(packing)

    // Flanged spoke / pancake load cell sized to the actuator.
    const cellMat = steel(0x7e8892, 0.36, 0.72)
    const cellBody = new THREE.Mesh(new THREE.CylinderGeometry(0.092, 0.092, LOAD_CELL_H * 0.7, 48), cellMat)
    cellBody.position.y = LOAD_CELL_H * 0.5
    cellBody.castShadow = true
    this.loadCell.add(cellBody)
    for (let i = 0; i < 8; i += 1) {
      const a = (i / 8) * Math.PI * 2 + Math.PI / 8
      const spoke = new THREE.Mesh(new THREE.BoxGeometry(0.055, LOAD_CELL_H * 0.42, 0.018), dark)
      spoke.position.set(Math.cos(a) * 0.045, LOAD_CELL_H * 0.5, Math.sin(a) * 0.045)
      spoke.rotation.y = -a
      this.loadCell.add(spoke)
    }
    const topFlange = new THREE.Mesh(new THREE.CylinderGeometry(0.118, 0.118, 0.014, 48), hardSteel)
    topFlange.position.y = LOAD_CELL_H - 0.004
    topFlange.castShadow = true
    this.loadCell.add(topFlange)
    const botFlange = new THREE.Mesh(new THREE.CylinderGeometry(0.118, 0.118, 0.014, 48), hardSteel)
    botFlange.position.y = 0.007
    botFlange.castShadow = true
    this.loadCell.add(botFlange)
    for (let i = 0; i < 12; i += 1) {
      const a = (i / 12) * Math.PI * 2
      const topBolt = bolt(dark, 0.75)
      topBolt.position.set(Math.cos(a) * 0.1, LOAD_CELL_H + 0.006, Math.sin(a) * 0.1)
      this.loadCell.add(topBolt)
      const botBolt = bolt(dark, 0.75)
      botBolt.position.set(Math.cos(a) * 0.1, -0.002, Math.sin(a) * 0.1)
      botBolt.rotation.x = Math.PI
      this.loadCell.add(botBolt)
    }
    const hub = new THREE.Mesh(new THREE.CylinderGeometry(PISTON_RADIUS + 0.005, PISTON_RADIUS + 0.005, 0.016, 24), chrome)
    hub.position.y = LOAD_CELL_H + 0.006
    this.loadCell.add(hub)
    // Load-cell instrumentation lead routed rear-left (never across specimen front).
    const lead = new THREE.Mesh(
      new THREE.TubeGeometry(
        new THREE.CatmullRomCurve3([
          new THREE.Vector3(-0.08, LOAD_CELL_H * 0.55, -0.04),
          new THREE.Vector3(-0.14, LOAD_CELL_H * 0.7, -0.1),
          new THREE.Vector3(-0.2, LOAD_CELL_H + 0.08, -0.14),
        ]),
        12,
        0.0016,
        5,
        false,
      ),
      rubber,
    )
    this.loadCell.add(lead)

    // Compression: GB/T 50081 self-aligning spherical seat + upper platen.
    // Upper platen has no centering grooves (avoids perspective "diamond" when viewed from below).
    const upperPlaten = this.makePlaten(hardSteel, false)
    upperPlaten.rotation.x = Math.PI
    upperPlaten.position.y = -0.022
    this.upperSeat.add(upperPlaten)
    // Taller hemispherical ball with crisp silhouette.
    const dome = new THREE.Mesh(
      new THREE.SphereGeometry(0.078, 48, 28, 0, Math.PI * 2, 0, Math.PI * 0.62),
      chrome,
    )
    dome.position.y = -0.072
    dome.castShadow = true
    this.upperSeat.add(dome)
    // Bevelled mating socket ring with a visible gap line under the load-cell flange.
    const socket = new THREE.Mesh(new THREE.CylinderGeometry(0.068, 0.088, 0.032, 40), hardSteel)
    socket.position.y = -0.018
    socket.castShadow = true
    this.upperSeat.add(socket)
    const gapRing = new THREE.Mesh(new THREE.TorusGeometry(0.07, 0.0035, 10, 40), dark)
    gapRing.rotation.x = Math.PI / 2
    gapRing.position.y = -0.036
    this.upperSeat.add(gapRing)
    const retainer = new THREE.Mesh(new THREE.TorusGeometry(0.082, 0.008, 12, 40), dark)
    retainer.rotation.x = Math.PI / 2
    retainer.position.y = -0.042
    this.upperSeat.add(retainer)
    const seatFlange = new THREE.Mesh(new THREE.CylinderGeometry(0.098, 0.098, 0.012, 40), dark)
    seatFlange.position.y = -0.002
    this.upperSeat.add(seatFlange)
    for (let i = 0; i < 6; i += 1) {
      const screw = bolt(dark, 0.75)
      const a = (i / 6) * Math.PI * 2
      screw.position.set(Math.cos(a) * 0.078, 0.008, Math.sin(a) * 0.078)
      this.upperSeat.add(screw)
    }
    // upperSeat local y=0 mates flush to load-cell bottom flange.
    this.upperSeat.position.y = 0
    // LVDT target tabs on the rear of the upper platen (matched to rear-mounted probes).
    for (const x of [-0.055, 0.055]) {
      const tab = new THREE.Mesh(new THREE.BoxGeometry(0.02, 0.004, 0.014), dark)
      tab.position.set(x, -0.048, -0.12)
      this.lvdtTargets.add(tab)
    }
    this.upperSeat.add(this.lvdtTargets)

    // Tension: upper clevis / spherical-joint pull rod flush under load cell.
    const clevis = new THREE.Mesh(new THREE.CylinderGeometry(0.03, 0.034, 0.028, 20), hardSteel)
    clevis.position.y = -0.014
    this.upperTensionClevis.add(clevis)
    const clevisFork = new THREE.Mesh(new THREE.BoxGeometry(0.055, 0.04, 0.028), dark)
    clevisFork.position.y = -0.042
    this.upperTensionClevis.add(clevisFork)
    const pin = new THREE.Mesh(new THREE.CylinderGeometry(0.008, 0.008, 0.05, 12), chrome)
    pin.rotation.z = Math.PI / 2
    pin.position.y = -0.048
    this.upperTensionClevis.add(pin)
    const ball = new THREE.Mesh(new THREE.SphereGeometry(0.02, 20, 16), hardSteel)
    ball.position.y = -0.072
    this.upperTensionClevis.add(ball)
    const pullRod = new THREE.Mesh(new THREE.CylinderGeometry(0.014, 0.014, 0.06, 16), chrome)
    pullRod.position.y = -0.11
    this.upperTensionClevis.add(pullRod)
  }

  private updateLoadPath(specimenTopY: number): void {
    // Contact plane under upper platen ≈ specimen top; load-cell bottom flange sits
    // STACK above that plane (platen + seat / clevis + grip).
    const compressionStack = 0.12
    const tensionStack = 0.15
    const stack = this.upperSeat.visible ? compressionStack : tensionStack
    const loadCellBottom = specimenTopY + stack
    this.loadCell.position.y = loadCellBottom

    // Shaft telescopes from gland packing down to load-cell top hub — zero gap.
    const shaftTop = GLAND_BOTTOM - 0.002
    const shaftBottom = loadCellBottom + LOAD_CELL_H - 0.002
    const len = Math.max(0.05, shaftTop - shaftBottom)
    this.pistonShaft.scale.set(1, len / PISTON_UNIT, 1)
    this.pistonShaft.position.set(0, (shaftTop + shaftBottom) / 2, 0)
  }

  private makePlaten(material: THREE.Material, withGrooves = false): THREE.Group {
    const g = new THREE.Group()
    const block = new THREE.Mesh(chamferBox(0.37, 0.044, 0.37, 0.006), material)
    block.castShadow = true
    block.receiveShadow = true
    g.add(block)
    const face = new THREE.Mesh(
      new THREE.PlaneGeometry(0.358, 0.358),
      new THREE.MeshStandardMaterial({
        map: withGrooves ? platenTexture() : undefined,
        color: withGrooves ? 0xffffff : 0xb7c0c7,
        roughness: 0.5,
        metalness: 0.5,
        envMapIntensity: 0.2,
      }),
    )
    face.rotation.x = -Math.PI / 2
    face.position.y = 0.0232
    face.receiveShadow = true
    g.add(face)
    if (!withGrooves) return g
    // Raised axis-aligned groove bars only (no circles, no diamonds).
    const grooveMat = new THREE.MeshStandardMaterial({
      color: 0x0e141a,
      roughness: 0.7,
      metalness: 0.25,
      envMapIntensity: 0.1,
    })
    for (const side of [0.1, 0.15, 0.2]) {
      const half = side / 2
      const t = 0.0022
      const y = 0.0246
      const parts: Array<[number, number, number, number]> = [
        [side - t, t, 0, -half],
        [side - t, t, 0, half],
        [t, side - t, -half, 0],
        [t, side - t, half, 0],
      ]
      for (const [w, d, x, z] of parts) {
        const bar = new THREE.Mesh(new THREE.BoxGeometry(w, 0.0014, d), grooveMat)
        bar.position.set(x, y, z)
        g.add(bar)
      }
    }
    const tick = 0.018
    const tw = 0.0014
    for (const [w, d, x, z] of [
      [tick, tw, -0.028, 0],
      [tick, tw, 0.028, 0],
      [tw, tick, 0, -0.028],
      [tw, tick, 0, 0.028],
    ] as const) {
      const bar = new THREE.Mesh(new THREE.BoxGeometry(w, 0.0015, d), grooveMat)
      bar.position.set(x, 0.0247, z)
      g.add(bar)
    }
    return g
  }

  private addLvdt(x: number, bodyMat: THREE.Material, dark: THREE.Material, rubber: THREE.Material): void {
    // Mount LVDTs on the rear/side of the platen so cables never cross the specimen front.
    const z = -0.175
    const base = new THREE.Mesh(new THREE.CylinderGeometry(0.028, 0.032, 0.014, 20), dark)
    base.position.set(x, LOWER_TOP_REST + 0.01, z)
    base.castShadow = true
    this.lowerStack.add(base)
    const clamp = new THREE.Mesh(new THREE.BoxGeometry(0.04, 0.012, 0.022), bodyMat)
    clamp.position.set(x, LOWER_TOP_REST + 0.022, z)
    this.lowerStack.add(clamp)
    const post = new THREE.Mesh(new THREE.CylinderGeometry(0.007, 0.008, 0.16, 12), bodyMat)
    post.position.set(x, LOWER_TOP_REST + 0.1, z)
    post.castShadow = true
    this.lowerStack.add(post)
    const arm = new THREE.Mesh(new THREE.BoxGeometry(0.05, 0.01, 0.012), dark)
    arm.position.set(x * 0.55, LOWER_TOP_REST + 0.175, z + 0.02)
    this.lowerStack.add(arm)
    const body = new THREE.Mesh(new THREE.CylinderGeometry(0.014, 0.014, 0.085, 18), steel(0xd5dee6, 0.22, 0.86))
    body.position.set(x * 0.35, LOWER_TOP_REST + 0.2, z + 0.04)
    this.lowerStack.add(body)
    const plunger = new THREE.Mesh(new THREE.CylinderGeometry(0.0032, 0.0032, 0.055, 8), steel(0xdfe6eb, 0.16, 0.92))
    plunger.position.set(x * 0.35, LOWER_TOP_REST + 0.25, z + 0.04)
    this.lowerStack.add(plunger)
    this.lvdtPlungers.push(plunger)
    // Cable along the rear face into a side-column junction box.
    const jx = x > 0 ? 0.3 : -0.3
    const cable = new THREE.Mesh(
      new THREE.TubeGeometry(
        new THREE.CatmullRomCurve3([
          new THREE.Vector3(x * 0.35, LOWER_TOP_REST + 0.2, z + 0.02),
          new THREE.Vector3(x * 0.7, LOWER_TOP_REST + 0.06, z - 0.04),
          new THREE.Vector3(jx * 0.9, LOWER_TOP_REST - 0.08, -0.22),
          new THREE.Vector3(jx, 0.4, -0.24),
          new THREE.Vector3(jx, 0.55, -0.22),
        ]),
        28,
        0.0022,
        6,
        false,
      ),
      rubber,
    )
    this.root.add(cable)
    const jbox = new THREE.Mesh(new THREE.BoxGeometry(0.04, 0.05, 0.028), dark)
    jbox.position.set(jx, 0.58, -0.22)
    this.root.add(jbox)
  }

  private buildDoor(frameMat: THREE.Material, dark: THREE.Material, yellow: THREE.Material): void {
    // Full-width clear polycarbonate front safety door: hinges on front-left, latches on front-right.
    const w = DOOR_SPAN
    const h = 0.84
    const bar = 0.018
    const mk = (bw: number, bh: number, bd: number, x: number, y: number) => {
      const mesh = new THREE.Mesh(chamferBox(bw, bh, bd, 0.003), frameMat)
      mesh.position.set(x, y, 0)
      mesh.castShadow = true
      this.door.add(mesh)
    }
    mk(bar, h, bar, bar / 2, h / 2)
    mk(bar, h, bar, w - bar / 2, h / 2)
    mk(w, bar, bar, w / 2, bar / 2)
    mk(w, bar, bar, w / 2, h - bar / 2)
    mk(w - bar * 2, 0.012, 0.01, w / 2, h * 0.52)

    // Clear / lightly tinted shatterproof polycarbonate pane (specimen cracks stay visible).
    const glass = new THREE.Mesh(
      new THREE.PlaneGeometry(w - 0.036, h - 0.036),
      new THREE.MeshPhysicalMaterial({
        color: 0xcfe4f2,
        transparent: true,
        opacity: 0.18,
        roughness: 0.06,
        metalness: 0.02,
        transmission: 0.72,
        thickness: 0.012,
        ior: 1.5,
        side: THREE.DoubleSide,
        depthWrite: false,
      }),
    )
    glass.position.set(w / 2, h / 2, 0.002)
    this.door.add(glass)
    // Subtle specular rim so the pane reads as glass, not empty space.
    const rim = new THREE.Mesh(
      new THREE.PlaneGeometry(w - 0.034, h - 0.034),
      new THREE.MeshStandardMaterial({
        color: 0xe8f2f8,
        transparent: true,
        opacity: 0.06,
        roughness: 0.05,
        metalness: 0.35,
        side: THREE.DoubleSide,
        depthWrite: false,
      }),
    )
    rim.position.set(w / 2, h / 2, 0.004)
    this.door.add(rim)

    const stripe = new THREE.Mesh(
      new THREE.PlaneGeometry(w - 0.04, 0.028),
      new THREE.MeshStandardMaterial({ map: hazardTexture(), roughness: 0.55 }),
    )
    stripe.position.set(w / 2, 0.042, 0.01)
    this.door.add(stripe)

    const handle = new THREE.Mesh(new THREE.TorusGeometry(0.024, 0.005, 8, 16, Math.PI), dark)
    handle.position.set(w - 0.04, h * 0.52, 0.018)
    handle.rotation.y = Math.PI / 2
    this.door.add(handle)

    for (const y of [0.14, h - 0.14]) {
      const hinge = new THREE.Mesh(new THREE.CylinderGeometry(0.01, 0.01, 0.045, 12), dark)
      hinge.position.set(0, y, 0)
      this.door.add(hinge)
    }

    // Pivot flush to front-left column face.
    this.door.position.set(FRONT_LEFT_COL.x + COLUMN_RADIUS, 0.46, FRONT_LEFT_COL.z + COLUMN_RADIUS + 0.01)
    this.root.add(this.door)

    // Latch striker + yellow/black safety interlock on the front-right column.
    const latch = new THREE.Mesh(chamferBox(0.028, 0.06, 0.022, 0.003), dark)
    latch.position.set(FRONT_RIGHT_COL.x - COLUMN_RADIUS - 0.01, 0.46 + h * 0.52, FRONT_RIGHT_COL.z + COLUMN_RADIUS + 0.01)
    this.root.add(latch)
    const interlock = new THREE.Mesh(chamferBox(0.032, 0.04, 0.024, 0.003), yellow)
    interlock.position.set(FRONT_RIGHT_COL.x - COLUMN_RADIUS - 0.01, 0.46 + h * 0.42, FRONT_RIGHT_COL.z + COLUMN_RADIUS + 0.01)
    this.root.add(interlock)
    const interlockStripe = new THREE.Mesh(
      new THREE.PlaneGeometry(0.028, 0.01),
      new THREE.MeshStandardMaterial({ color: 0x111111, roughness: 0.6 }),
    )
    interlockStripe.position.set(
      FRONT_RIGHT_COL.x - COLUMN_RADIUS - 0.01,
      0.46 + h * 0.42,
      FRONT_RIGHT_COL.z + COLUMN_RADIUS + 0.023,
    )
    this.root.add(interlockStripe)
  }

  private buildLimitBoxConduit(boxMat: THREE.Material, dark: THREE.Material): void {
    // Conduit from the blue limit/junction box under the left crosshead down the rear-left column.
    const conduit = new THREE.Mesh(
      new THREE.TubeGeometry(
        new THREE.CatmullRomCurve3([
          new THREE.Vector3(-0.48, 1.34, 0),
          new THREE.Vector3(-0.4, 1.2, -0.12),
          new THREE.Vector3(-0.32, 0.9, -0.22),
          new THREE.Vector3(-0.3, 0.55, -0.24),
          new THREE.Vector3(-0.3, 0.32, -0.22),
        ]),
        32,
        0.008,
        8,
        false,
      ),
      dark,
    )
    this.root.add(conduit)
    const clampLo = new THREE.Mesh(new THREE.BoxGeometry(0.03, 0.018, 0.022), boxMat)
    clampLo.position.set(-0.3, 0.55, -0.24)
    this.root.add(clampLo)
    const clampHi = clampLo.clone()
    clampHi.position.set(-0.34, 1.15, -0.14)
    this.root.add(clampHi)
  }

  private buildPowerPack(
    navy: THREE.Material,
    navyDark: THREE.Material,
    dark: THREE.Material,
    hoseMat: THREE.Material,
    braid: THREE.Material,
    chrome: THREE.Material,
  ): void {
    const cabinet = new THREE.Mesh(chamferBox(0.92, 0.98, 0.58, 0.014), lacquer(0xd8dde2, 0.48, 0.12))
    cabinet.position.set(1.28, 0.52, 0)
    cabinet.castShadow = true
    cabinet.receiveShadow = true
    this.root.add(cabinet)
    const doorL = new THREE.Mesh(chamferBox(0.4, 0.62, 0.02, 0.006), navyDark)
    doorL.position.set(1.08, 0.42, 0.3)
    this.root.add(doorL)
    const doorR = doorL.clone()
    doorR.position.x = 1.48
    this.root.add(doorR)
    const handle = new THREE.Mesh(new THREE.BoxGeometry(0.012, 0.08, 0.016), chrome)
    handle.position.set(1.26, 0.42, 0.32)
    this.root.add(handle)
    const fascia = new THREE.Mesh(chamferBox(0.84, 0.16, 0.03, 0.006), navy)
    fascia.position.set(1.28, 0.86, 0.3)
    this.root.add(fascia)
    const display = new THREE.Mesh(
      new THREE.PlaneGeometry(0.22, 0.08),
      new THREE.MeshStandardMaterial({ color: 0x102018, roughness: 0.3, metalness: 0.2, emissive: 0x143322, emissiveIntensity: 0.4 }),
    )
    display.position.set(1.12, 0.86, 0.318)
    this.root.add(display)
    for (let i = 0; i < 4; i += 1) {
      const btn = new THREE.Mesh(
        new THREE.CylinderGeometry(0.012, 0.012, 0.01, 16),
        lacquer(i === 3 ? 0xb4232c : i === 0 ? 0x1f8f4c : 0xd8a017, 0.4, 0.1),
      )
      btn.rotation.x = Math.PI / 2
      btn.position.set(1.34 + i * 0.04, 0.86, 0.32)
      this.root.add(btn)
    }
    this.gaugeMesh.position.set(1.5, 0.7, 0.3)
    this.root.add(this.gaugeMesh)
    const rim = new THREE.Mesh(new THREE.TorusGeometry(0.058, 0.006, 8, 28), dark)
    rim.position.copy(this.gaugeMesh.position)
    this.root.add(rim)

    const tank = new THREE.Mesh(new THREE.CylinderGeometry(0.09, 0.09, 0.34, 24), steel(0x8e979f, 0.34, 0.72))
    tank.rotation.z = Math.PI / 2
    tank.position.set(1.28, 1.12, -0.02)
    tank.castShadow = true
    this.root.add(tank)
    const saddle = new THREE.Mesh(chamferBox(0.28, 0.04, 0.16, 0.006), navyDark)
    saddle.position.set(1.28, 1.02, -0.02)
    this.root.add(saddle)
    const motor = new THREE.Mesh(new THREE.CylinderGeometry(0.055, 0.055, 0.16, 20), lacquer(0x1f4f86, 0.4, 0.3))
    motor.rotation.z = Math.PI / 2
    motor.position.set(1.02, 1.12, -0.02)
    this.root.add(motor)

    // Two HP hydraulic hoses + one sensor umbilical from HPU cabinet → frame base manifold.
    const hoseA = new THREE.CatmullRomCurve3([
      new THREE.Vector3(0.86, 0.28, 0.18),
      new THREE.Vector3(0.55, 0.1, 0.32),
      new THREE.Vector3(0.28, 0.06, 0.28),
      new THREE.Vector3(0.12, 0.1, 0.12),
      new THREE.Vector3(0.08, 0.22, 0.02),
    ])
    const hoseB = new THREE.CatmullRomCurve3([
      new THREE.Vector3(0.86, 0.26, 0.08),
      new THREE.Vector3(0.58, 0.08, 0.22),
      new THREE.Vector3(0.3, 0.05, 0.18),
      new THREE.Vector3(0.14, 0.08, 0.0),
      new THREE.Vector3(0.08, 0.2, -0.06),
    ])
    const umbilical = new THREE.CatmullRomCurve3([
      new THREE.Vector3(0.86, 0.4, 0.12),
      new THREE.Vector3(0.6, 0.18, 0.28),
      new THREE.Vector3(0.35, 0.1, 0.3),
      new THREE.Vector3(0.22, 0.16, 0.22),
      new THREE.Vector3(0.18, 0.3, 0.14),
    ])
    for (const [curve, mat, r] of [
      [hoseA, hoseMat, 0.016],
      [hoseB, hoseMat, 0.016],
      [umbilical, braid, 0.01],
    ] as const) {
      const mesh = new THREE.Mesh(new THREE.TubeGeometry(curve, 56, r, 10, false), mat)
      mesh.castShadow = true
      this.root.add(mesh)
    }
    const manifold = new THREE.Mesh(chamferBox(0.1, 0.06, 0.08, 0.006), dark)
    manifold.position.set(0.1, 0.24, 0)
    manifold.castShadow = true
    this.root.add(manifold)
    for (const z of [-0.04, 0.04]) {
      const fitting = new THREE.Mesh(new THREE.CylinderGeometry(0.014, 0.014, 0.028, 12), chrome)
      fitting.rotation.z = Math.PI / 2
      fitting.position.set(0.14, 0.24, z)
      this.root.add(fitting)
    }
  }

  private buildTensionStation(
    hardSteel: THREE.Material,
    darkSteel: THREE.Material,
    chrome: THREE.Material,
    rubber: THREE.Material,
  ): void {
    const gripMat = steel(0x9aa4ad, 0.28, 0.88)
    const makeWedgeGrip = (flip: number) => {
      const g = new THREE.Group()
      const body = new THREE.Mesh(new THREE.BoxGeometry(0.09, 0.07, 0.09), gripMat)
      body.castShadow = true
      g.add(body)
      for (const side of [-1, 1]) {
        const jaw = new THREE.Mesh(new THREE.BoxGeometry(0.028, 0.055, 0.07), darkSteel)
        jaw.position.set(side * 0.028, 0, 0)
        jaw.rotation.z = side * flip * 0.08
        g.add(jaw)
        for (let i = 0; i < 5; i += 1) {
          const tooth = new THREE.Mesh(new THREE.BoxGeometry(0.002, 0.048, 0.01), hardSteel)
          tooth.position.set(side * 0.015, 0, -0.025 + i * 0.012)
          g.add(tooth)
        }
      }
      return g
    }

    // Upper grip hangs from the upper clevis / pull rod (zero gap under load cell).
    const upperGrip = makeWedgeGrip(1)
    upperGrip.name = 'upperGrip'
    upperGrip.position.y = -0.145
    this.upperTensionClevis.add(upperGrip)

    // Lower clevis + machined anchor flange bolted to the reaction table.
    const lowerClevis = new THREE.Group()
    lowerClevis.name = 'lowerClevis'
    const anchorFlange = new THREE.Mesh(new THREE.CylinderGeometry(0.085, 0.095, 0.022, 28), hardSteel)
    anchorFlange.position.y = 0.01
    anchorFlange.castShadow = true
    lowerClevis.add(anchorFlange)
    for (let i = 0; i < 6; i += 1) {
      const a = (i / 6) * Math.PI * 2
      const b = bolt(darkSteel, 0.95)
      b.position.set(Math.cos(a) * 0.072, 0.024, Math.sin(a) * 0.072)
      lowerClevis.add(b)
      // T-slot hold-down clamp blocks.
      if (i % 2 === 0) {
        const clamp = new THREE.Mesh(new THREE.BoxGeometry(0.032, 0.014, 0.022), darkSteel)
        clamp.position.set(Math.cos(a) * 0.055, 0.004, Math.sin(a) * 0.055)
        clamp.rotation.y = -a
        lowerClevis.add(clamp)
      }
    }
    const baseAnchor = new THREE.Mesh(new THREE.CylinderGeometry(0.038, 0.044, 0.022, 20), hardSteel)
    baseAnchor.position.y = 0.032
    lowerClevis.add(baseAnchor)
    const fork = new THREE.Mesh(new THREE.BoxGeometry(0.055, 0.036, 0.028), darkSteel)
    fork.position.y = 0.058
    lowerClevis.add(fork)
    const pin = new THREE.Mesh(new THREE.CylinderGeometry(0.008, 0.008, 0.05, 12), chrome)
    pin.rotation.z = Math.PI / 2
    pin.position.y = 0.062
    lowerClevis.add(pin)
    const ball = new THREE.Mesh(new THREE.SphereGeometry(0.02, 20, 16), hardSteel)
    ball.position.y = 0.085
    lowerClevis.add(ball)
    const rod = new THREE.Mesh(new THREE.CylinderGeometry(0.014, 0.014, 0.04, 16), chrome)
    rod.position.y = 0.115
    lowerClevis.add(rod)
    const lowerGrip = makeWedgeGrip(-1)
    lowerGrip.name = 'lowerGrip'
    lowerGrip.position.y = 0.16
    lowerClevis.add(lowerGrip)
    this.tensionStation.add(lowerClevis)

    // CMOD clip-on extensometer; lead exits from the outer-rear of the left arm only.
    const armMat = new THREE.MeshStandardMaterial({ color: 0x2a3036, roughness: 0.45, metalness: 0.55 })
    const armL = new THREE.Mesh(new THREE.BoxGeometry(0.006, 0.055, 0.018), armMat)
    armL.position.set(-0.014, 0.006, -0.001)
    const armR = armL.clone()
    armR.position.x = 0.014
    const bridge = new THREE.Mesh(new THREE.BoxGeometry(0.036, 0.008, 0.014), armMat)
    bridge.position.set(0, 0.03, -0.001)
    const sensor = new THREE.Mesh(new THREE.CylinderGeometry(0.007, 0.007, 0.018, 12), rubber)
    sensor.rotation.z = Math.PI / 2
    sensor.position.set(0, 0.002, 0.002)
    // Boot on the outer-left rear face so nothing peeks through the H-gap on the front.
    const cableBoot = new THREE.Mesh(new THREE.CylinderGeometry(0.002, 0.0024, 0.007, 8), rubber)
    cableBoot.rotation.x = Math.PI / 2
    cableBoot.position.set(-0.015, 0.002, -0.012)
    const cmodLead = new THREE.Mesh(
      new THREE.TubeGeometry(
        new THREE.CatmullRomCurve3([
          new THREE.Vector3(-0.015, 0.002, -0.016),
          new THREE.Vector3(-0.03, -0.01, -0.038),
          new THREE.Vector3(-0.055, -0.045, -0.052),
          new THREE.Vector3(-0.09, -0.1, -0.035),
          new THREE.Vector3(-0.125, -0.16, 0.01),
          new THREE.Vector3(-0.145, -0.19, 0.04),
        ]),
        24,
        0.0008,
        5,
        false,
      ),
      rubber,
    )
    const cmodTerm = new THREE.Mesh(new THREE.BoxGeometry(0.016, 0.008, 0.012), darkSteel)
    cmodTerm.position.set(-0.145, -0.195, 0.04)
    this.cmodClip.add(armL, armR, bridge, sensor, cableBoot, cmodLead, cmodTerm)
    this.tensionStation.add(this.cmodClip)
  }

  private syncFixtures(snapshot: MachineSnapshot): void {
    const kind = snapshot.config.specimenKind
    const mode = snapshot.config.testMode
    if (kind === this.lastKind && mode === this.lastTestMode) {
      this.cmodClip.visible = mode === 'tension' && (kind === 'rilem_notched' || kind === 'dogbone')
      return
    }
    this.lastKind = kind
    this.lastTestMode = mode
    this.cmodClip.visible = mode === 'tension' && (kind === 'rilem_notched' || kind === 'dogbone')
  }

  private buildDebris(): void {
    for (let i = 0; i < 36; i += 1) {
      const shade = 0.55 + (i % 5) * 0.04
      const mat = new THREE.MeshStandardMaterial({
        color: new THREE.Color(shade, shade * 0.96, shade * 0.9),
        roughness: 0.92,
        metalness: 0.02,
      })
      const geo = i % 2 === 0 ? new THREE.DodecahedronGeometry(0.012 + (i % 4) * 0.004, 0) : new THREE.TetrahedronGeometry(0.014 + (i % 3) * 0.004, 0)
      const mesh = new THREE.Mesh(geo, mat)
      mesh.visible = false
      mesh.castShadow = true
      this.lowerStack.add(mesh)
      this.debris.push({
        mesh,
        velocity: new THREE.Vector3(),
        spin: new THREE.Vector3(),
        active: false,
      })
    }
  }

  private ensureColorAttribute(): void {
    const count = this.cubeGeo.getAttribute('position').count
    const colors = new Float32Array(count * 3)
    colors.fill(1)
    this.cubeGeo.setAttribute('color', new THREE.BufferAttribute(colors, 3))
  }

  private updateCube(snapshot: MachineSnapshot, lowerTop: number): void {
    const size = snapshot.config.sizeMm
    if (size !== this.sizeMm) {
      this.sizeMm = size
      this.concreteMap.dispose()
      this.concreteBump.dispose()
      const maps = makeConcreteMaps(snapshot.config.seed)
      this.concreteMap = maps.map
      this.concreteBump = maps.bump
      const mat = this.cube.material as THREE.MeshStandardMaterial
      mat.map = this.concreteMap
      mat.bumpMap = this.concreteBump
      mat.needsUpdate = true
    }
    const kind = snapshot.config.specimenKind
    const tension = snapshot.config.testMode === 'tension'
    const s = size * M
    const tall =
      kind === 'cylinder' ||
      kind === 'prism' ||
      kind === 'glued_prism' ||
      kind === 'dogbone' ||
      kind === 'rilem_notched' ||
      tension
    const hScale = tall ? (kind === 'dogbone' ? 1.8 : 2) : 1
    const wScale = kind === 'dogbone' ? 0.55 : kind === 'rilem_notched' ? 1 : 1
    const eps = Math.abs(snapshot.epsA)
    const lateral = snapshot.epsT
    const friction = snapshot.config.friction
    const ecc = tension ? snapshot.config.eccentricityMm * M : 0
    const pos = this.cubeGeo.getAttribute('position')
    const col = this.cubeGeo.getAttribute('color')
    let maxD = 1e-6
    let maxS = 1e-6
    let maxL = 1e-6
    const field = snapshot.field
    for (let i = 0; i < field.damage.length; i += 1) {
      maxD = Math.max(maxD, field.damage[i])
      maxS = Math.max(maxS, field.stress[i])
      maxL = Math.max(maxL, field.lateral[i])
    }

    for (let i = 0; i < pos.count; i += 1) {
      const x0 = this.cubeRest[i * 3]
      const y0 = this.cubeRest[i * 3 + 1]
      const z0 = this.cubeRest[i * 3 + 2]
      const yN = y0 + 0.5
      let x = x0
      let z = z0
      // Dog-bone waist: wider ends, narrower gauge section.
      if (kind === 'dogbone') {
        const waist = 0.55 + 0.45 * Math.min(1, Math.abs(y0) * 2.2)
        x *= waist
        z *= waist
      }
      // RILEM double notch at mid-height on ±Z faces (deeper for journal readability).
      if (kind === 'rilem_notched' && Math.abs(y0) < 0.1) {
        const notchDepth = 0.28
        if (Math.abs(z0) > 0.5 - notchDepth) {
          z *= 1 - notchDepth * 1.25
        }
      }
      const end = Math.min(yN, 1 - yN)
      const barrel = tension ? 1 : friction < 0.12 ? 1 : 0.16 + 0.84 * Math.min(1, end / 0.28)
      const bulge = 1 + (tension ? -lateral * 0.35 : lateral) * barrel * (1 + snapshot.damage * 1.1)
      const edge = Math.max(Math.abs(x0), Math.abs(z0))
      const spall =
        !tension && snapshot.damage > 0.5 && Math.abs(y0) < 0.34 && edge > 0.4
          ? snapshot.damage * 0.12 * (friction < 0.12 ? 0.3 : 1)
          : 0
      // Asymmetric crack opening under eccentricity: shift mid-height toward +X.
      const crackOpen =
        tension && snapshot.damage > 0.15 && Math.abs(y0) < 0.12
          ? snapshot.damage * 0.08 * (1 + Math.sign(x0 || 1) * Math.min(1, ecc / 0.01))
          : 0
      pos.setXYZ(
        i,
        x * s * wScale * bulge * (1 - spall) + (tension ? ecc * 0.35 : 0) + crackOpen * x0,
        y0 * s * hScale * (1 - Math.min(eps, 0.02) * (tension ? -1 : 1) * 0.5),
        z * s * wScale * bulge * (1 - spall),
      )

      const fx = Math.min(FIELD_N - 1, Math.max(0, Math.floor((x0 + 0.5) * FIELD_N)))
      const fy = Math.min(FIELD_N - 1, Math.max(0, Math.floor((z0 + 0.5) * FIELD_N)))
      const fz = Math.min(FIELD_N - 1, Math.max(0, Math.floor(yN * FIELD_N)))
      const fi = fx + FIELD_N * (fy + FIELD_N * fz)
      const rgb = this.colorFor(
        snapshot,
        field.damage[fi] / maxD,
        field.stress[fi] / maxS,
        field.lateral[fi] / maxL,
        field.crack[fi],
      )
      col.setXYZ(i, rgb[0], rgb[1], rgb[2])
    }
    pos.needsUpdate = true
    col.needsUpdate = true
    if (snapshot.damage > 0.2) this.cubeGeo.computeVertexNormals()
    const half = 0.5 * s * hScale * (1 - Math.min(eps, 0.02) * 0.25)
    this.cube.position.y = lowerTop - this.lowerStack.position.y + half
    this.crackLines.position.y = this.cube.position.y
    this.crackRibbons.position.y = this.cube.position.y
    this.strainGauge.position.y = this.cube.position.y
    this.strainGauge.position.z = 0.5 * s * wScale + 0.0008
    if (tension) {
      const cy = this.cube.position.y
      // Bonded steel end-plates at specimen ends.
      const topPlate = this.endPlates.getObjectByName('endPlateTop') as THREE.Mesh | undefined
      const botPlate = this.endPlates.getObjectByName('endPlateBot') as THREE.Mesh | undefined
      const plateScale = s * wScale
      if (topPlate) {
        topPlate.scale.set(plateScale, s * 0.06, plateScale)
        topPlate.position.set(ecc * 0.35, cy + half + s * 0.03, 0)
      }
      if (botPlate) {
        botPlate.scale.set(plateScale, s * 0.06, plateScale)
        botPlate.position.set(ecc * 0.35, cy - half - s * 0.03, 0)
      }
      // Lower anchor flange bolted to the reaction table; grip meets specimen bottom.
      const lowerClevis = this.tensionStation.getObjectByName('lowerClevis')
      if (lowerClevis) {
        lowerClevis.position.set(ecc * 0.5, LOWER_TOP_REST + 0.002, 0)
      }
      const hi = this.upperTensionClevis.getObjectByName('upperGrip')
      if (hi) hi.position.set(ecc * 0.5, -0.145, 0)
      this.cmodClip.position.set(0, cy, 0.5 * s * wScale + 0.012)
    }
  }

  private colorFor(
    snapshot: MachineSnapshot,
    d: number,
    stress: number,
    lateral: number,
    crack: number,
  ): [number, number, number] {
    if (this.heatmap === 'texture') {
      const shade = 1 - crack * 0.62 - snapshot.damage * 0.1
      return [shade, shade * 0.98, shade * 0.94]
    }
    const t = this.heatmap === 'damage' ? d : this.heatmap === 'stress' ? stress : lateral
    return turbo(t)
  }

  private updateCracks(snapshot: MachineSnapshot): void {
    const s = snapshot.config.sizeMm * M
    const positions: number[] = []
    const mode = snapshot.failureMode
    const grow = Math.max(0, snapshot.damage - 0.22)
    if (grow <= 0) {
      this.crackLines.geometry.setAttribute('position', new THREE.Float32BufferAttribute([], 3))
      this.syncCrackRibbons([])
      return
    }
    const add = (a: THREE.Vector3, b: THREE.Vector3) => {
      positions.push(a.x, a.y, a.z, b.x, b.y, b.z)
    }
    const faces = [0.505, -0.505]
    if (mode === 'tensile_crack' || snapshot.config.testMode === 'tension') {
      const open = Math.min(0.35, grow * 0.55)
      const ecc = Math.min(0.2, snapshot.config.eccentricityMm / snapshot.config.sizeMm)
      for (const face of faces) {
        add(
          new THREE.Vector3((-0.42 + ecc) * s, open * s, face * s),
          new THREE.Vector3((0.42 + ecc) * s, -open * 0.2 * s, face * s),
        )
        add(
          new THREE.Vector3((-0.35 + ecc) * s, -open * 0.15 * s, face * s),
          new THREE.Vector3((0.4 + ecc) * s, open * 0.85 * s, face * s),
        )
      }
      add(new THREE.Vector3((-0.48 + ecc) * s, 0, 0.48 * s), new THREE.Vector3((0.48 + ecc) * s, 0, -0.48 * s))
    } else if (mode === 'splitting' || snapshot.config.friction < 0.12) {
      for (const face of faces) {
        for (let i = 0; i < 6; i += 1) {
          const x = -0.32 * s + (i / 5) * 0.64 * s
          const h = grow * s * 0.92
          add(new THREE.Vector3(x, -h * 0.5, face * s), new THREE.Vector3(x + 0.015 * s, h * 0.5, face * s))
          add(new THREE.Vector3(face * s, -h * 0.5, x), new THREE.Vector3(face * s, h * 0.5, x + 0.01 * s))
        }
      }
    } else {
      for (let i = 0; i < 10; i += 1) {
        const a = (i / 10) * Math.PI * 2
        const r0 = 0.16 * s
        const r1 = (0.16 + grow * 0.4) * s
        add(
          new THREE.Vector3(Math.cos(a) * r0, 0.42 * s, Math.sin(a) * r0),
          new THREE.Vector3(Math.cos(a) * r1, 0.02 * s, Math.sin(a) * r1),
        )
        add(
          new THREE.Vector3(Math.cos(a) * r0, -0.42 * s, Math.sin(a) * r0),
          new THREE.Vector3(Math.cos(a) * r1, -0.02 * s, Math.sin(a) * r1),
        )
      }
      const reach = Math.min(0.42, 0.16 + grow * 0.45)
      for (const face of faces) {
        for (let k = 0; k < 3; k += 1) {
          const x0 = (-0.22 + k * 0.18) * s
          const kink = (k - 1) * 0.03 * s
          add(
            new THREE.Vector3(x0, 0.42 * s, face * s),
            new THREE.Vector3(x0 + kink, (0.42 - reach) * s, face * s),
          )
          add(
            new THREE.Vector3(x0 * 0.7, -0.42 * s, face * s),
            new THREE.Vector3(x0 * 0.7 - kink, (-0.42 + reach) * s, face * s),
          )
          add(
            new THREE.Vector3(face * s, 0.38 * s, x0),
            new THREE.Vector3(face * s, (0.38 - reach) * s, x0 - kink),
          )
          add(
            new THREE.Vector3(face * s, -0.38 * s, x0 * 0.8),
            new THREE.Vector3(face * s, (-0.38 + reach) * s, x0 * 0.8 + kink),
          )
        }
      }
    }
    this.crackLines.geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3))
    const key = `${mode}:${grow.toFixed(2)}:${snapshot.config.sizeMm}`
    if (key !== this.crackKey) {
      this.crackKey = key
      this.syncCrackRibbons(positions)
    }
  }

  private syncCrackRibbons(positions: number[]): void {
    for (const child of [...this.crackRibbons.children]) {
      this.crackRibbons.remove(child)
      const mesh = child as THREE.Mesh
      mesh.geometry.dispose()
    }
    const mat = new THREE.MeshStandardMaterial({ color: 0x1a120e, roughness: 0.95, metalness: 0 })
    for (let i = 0; i + 5 < positions.length; i += 6) {
      const ax = positions[i]
      const ay = positions[i + 1]
      const az = positions[i + 2]
      const bx = positions[i + 3]
      const by = positions[i + 4]
      const bz = positions[i + 5]
      const dx = bx - ax
      const dy = by - ay
      const dz = bz - az
      const len = Math.hypot(dx, dy, dz)
      if (len < 1e-4) continue
      const ribbon = new THREE.Mesh(new THREE.BoxGeometry(0.0011, len, 0.0007), mat)
      ribbon.position.set((ax + bx) / 2, (ay + by) / 2, (az + bz) / 2)
      ribbon.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), new THREE.Vector3(dx, dy, dz).normalize())
      this.crackRibbons.add(ribbon)
    }
  }

  private updateDebris(snapshot: MachineSnapshot, dt: number): void {
    const s = snapshot.config.sizeMm * M
    const spawn = snapshot.damage > 0.58 && snapshot.config.friction >= 0.12
    const platenLocal = LOWER_TOP_REST
    this.debris.forEach((bit, i) => {
      if (spawn && !bit.active && snapshot.time > 0 && i < Math.floor(snapshot.damage * 36)) {
        bit.active = true
        bit.mesh.visible = true
        const side = i % 2 === 0 ? 1 : -1
        bit.mesh.position.set(side * 0.52 * s, platenLocal + 0.04, ((i % 7) - 3) * 0.012)
        bit.velocity.set(side * (0.18 + (i % 5) * 0.03), 0.22, ((i % 3) - 1) * 0.08)
        bit.spin.set(3, 2, 1)
      }
      if (!bit.active) return
      bit.velocity.y -= 2.4 * dt
      bit.mesh.position.addScaledVector(bit.velocity, dt)
      bit.mesh.rotation.x += bit.spin.x * dt
      bit.mesh.rotation.y += bit.spin.y * dt
      if (bit.mesh.position.y < platenLocal + 0.008) {
        bit.mesh.position.y = platenLocal + 0.008
        bit.velocity.y *= -0.12
        bit.velocity.x *= 0.55
        bit.velocity.z *= 0.55
      }
    })
  }

  clearDebris(): void {
    for (const bit of this.debris) {
      bit.active = false
      bit.mesh.visible = false
    }
  }

  private updateGauge(snapshot: MachineSnapshot): void {
    const pressure = Math.min(40, (snapshot.loadKN / Math.max(1, snapshot.config.capacityKN)) * 32)
    this.gaugeMap.dispose()
    this.gaugeMap = gaugeTexture(pressure)
    const mat = this.gaugeMesh.material as THREE.MeshStandardMaterial
    mat.map = this.gaugeMap
    mat.needsUpdate = true
  }
}

function turbo(t: number): [number, number, number] {
  const x = Math.min(1, Math.max(0, t))
  const r = Math.min(1, Math.max(0, 1.5 - Math.abs(4 * x - 3)))
  const g = Math.min(1, Math.max(0, 1.5 - Math.abs(4 * x - 2)))
  const b = Math.min(1, Math.max(0, 1.5 - Math.abs(4 * x - 1)))
  return [r, g, b]
}
