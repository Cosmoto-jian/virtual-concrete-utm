/**
 * Specimen geometry presets for the refined virtual UTM.
 * Cube sizes follow GB/T 50081; cylinder sizes include Vu (2020) diameters.
 */

export type GeometryPresetId =
  | 'cube_100'
  | 'cube_150'
  | 'cube_200'
  | 'cyl_40x80'
  | 'cyl_70x140'
  | 'cyl_110x220'
  | 'cyl_150x300'
  | 'cyl_160x320'

export interface GeometryPreset {
  id: GeometryPresetId
  kind: 'cube' | 'cylinder'
  /** Characteristic size: cube edge or cylinder diameter [mm]. */
  sizeMm: number
  heightMm: number
  labelZh: string
  labelEn: string
  /** Vu 2020 open dataset size class when applicable. */
  vu2020?: boolean
}

export const GEOMETRY_PRESETS: Record<GeometryPresetId, GeometryPreset> = {
  cube_100: {
    id: 'cube_100',
    kind: 'cube',
    sizeMm: 100,
    heightMm: 100,
    labelZh: '立方体 100×100×100 mm',
    labelEn: 'Cube 100 mm',
  },
  cube_150: {
    id: 'cube_150',
    kind: 'cube',
    sizeMm: 150,
    heightMm: 150,
    labelZh: '立方体 150×150×150 mm',
    labelEn: 'Cube 150 mm',
  },
  cube_200: {
    id: 'cube_200',
    kind: 'cube',
    sizeMm: 200,
    heightMm: 200,
    labelZh: '立方体 200×200×200 mm',
    labelEn: 'Cube 200 mm',
  },
  cyl_40x80: {
    id: 'cyl_40x80',
    kind: 'cylinder',
    sizeMm: 40,
    heightMm: 80,
    labelZh: '圆柱 Ø40×80 mm（Vu 2020）',
    labelEn: 'Cylinder Ø40×80 mm (Vu 2020)',
    vu2020: true,
  },
  cyl_70x140: {
    id: 'cyl_70x140',
    kind: 'cylinder',
    sizeMm: 70,
    heightMm: 140,
    labelZh: '圆柱 Ø70×140 mm（Vu 2020）',
    labelEn: 'Cylinder Ø70×140 mm (Vu 2020)',
    vu2020: true,
  },
  cyl_110x220: {
    id: 'cyl_110x220',
    kind: 'cylinder',
    sizeMm: 110,
    heightMm: 220,
    labelZh: '圆柱 Ø110×220 mm（Vu 2020）',
    labelEn: 'Cylinder Ø110×220 mm (Vu 2020)',
    vu2020: true,
  },
  cyl_150x300: {
    id: 'cyl_150x300',
    kind: 'cylinder',
    sizeMm: 150,
    heightMm: 300,
    labelZh: '圆柱 Ø150×300 mm',
    labelEn: 'Cylinder Ø150×300 mm',
  },
  cyl_160x320: {
    id: 'cyl_160x320',
    kind: 'cylinder',
    sizeMm: 160,
    heightMm: 320,
    labelZh: '圆柱 Ø160×320 mm（Vu 2020）',
    labelEn: 'Cylinder Ø160×320 mm (Vu 2020)',
    vu2020: true,
  },
}

export const GEOMETRY_PRESET_IDS = Object.keys(GEOMETRY_PRESETS) as GeometryPresetId[]

export function geometryFromPreset(id: GeometryPresetId): GeometryPreset {
  return GEOMETRY_PRESETS[id]
}

/** Aspect ratio H/D (cylinder) or H/B (cube). */
export function aspectFromPreset(id: GeometryPresetId): number {
  const g = GEOMETRY_PRESETS[id]
  return g.heightMm / g.sizeMm
}
