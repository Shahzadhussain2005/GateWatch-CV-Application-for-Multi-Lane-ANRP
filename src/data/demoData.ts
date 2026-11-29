import {
  LANE_COUNT,
  VEHICLE_CLASSES,
  type LaneSummary,
  type VehicleClass,
  type VehiclePassage,
} from '../types'

const PLATES = [
  'MH12AB4821',
  'KA03CD1190',
  'DL8CAF3344',
  'TN09EF7721',
  'GJ01HG5502',
  'RJ14JK9088',
  'UP32LM4412',
  'WB20NP6677',
  'TS08QR2255',
  'AP16ST8890',
  'HR26UV3341',
  'PB10WX7012',
  'CH01YZ4488',
  'MP09AA2156',
  'KL07BB9033',
  'OR02CC1188',
  'AS01DD5566',
  'BR06EE7722',
  'CG04FF3399',
  'JH05GG6611',
]

/** Deterministic pseudo-random for stable demo numbers */
function seeded(n: number) {
  const x = Math.sin(n * 12.9898) * 43758.5453
  return x - Math.floor(x)
}

function pickClass(seed: number): VehicleClass {
  const weights = [22, 18, 14, 8, 12, 9, 7, 6, 4]
  const total = weights.reduce((a, b) => a + b, 0)
  let r = seeded(seed) * total
  for (let i = 0; i < weights.length; i++) {
    r -= weights[i]
    if (r <= 0) return VEHICLE_CLASSES[i]
  }
  return 'Sedan'
}

function formatISO(base: Date, offsetMin: number) {
  const d = new Date(base.getTime() + offsetMin * 60_000)
  return d.toISOString()
}

function buildPassages(): VehiclePassage[] {
  const today = new Date()
  today.setHours(6, 0, 0, 0)
  const passages: VehiclePassage[] = []
  let id = 1

  for (let lane = 1; lane <= LANE_COUNT; lane++) {
    const count = 28 + Math.floor(seeded(lane * 7) * 22)
    for (let i = 0; i < count; i++) {
      const seed = lane * 100 + i
      const enterOffset = Math.floor(seeded(seed) * 700)
      const dwell = 12 + Math.floor(seeded(seed + 1) * 180)
      const enteredAt = formatISO(today, enterOffset)
      const stillOnSite = seeded(seed + 2) > 0.82
      const exitedAt = stillOnSite ? null : formatISO(today, enterOffset + dwell)
      const plateIdx = Math.floor(seeded(seed + 3) * PLATES.length)

      passages.push({
        id: `P-${String(id).padStart(4, '0')}`,
        plate: PLATES[plateIdx].replace(
          /\d{2}$/,
          String(10 + Math.floor(seeded(seed + 4) * 89)),
        ),
        vehicleClass: pickClass(seed + 5 + lane),
        lane,
        enteredAt,
        exitedAt,
        status: stillOnSite ? 'on-site' : 'exited',
        confidence: 0.82 + seeded(seed + 6) * 0.17,
      })
      id++
    }
  }

  return passages.sort(
    (a, b) => new Date(b.enteredAt).getTime() - new Date(a.enteredAt).getTime(),
  )
}

export const passages: VehiclePassage[] = buildPassages()

export const CLASS_COLORS: Record<VehicleClass, string> = {
  Sedan: '#c2a378',
  SUV: '#1e4d3a',
  Hatchback: '#6b8574',
  'Three Wheeler': '#9a7a4f',
  'Two Wheeler': '#5a6e62',
  Truck: '#8b3a3a',
  Van: '#3d5c4a',
  'Pickup Truck': '#b8956a',
  Bus: '#2a4034',
}

/** Map YOLO / API class strings onto dashboard VehicleClass labels. */
export function normalizeVehicleClass(raw: string | null | undefined): VehicleClass {
  const key = (raw ?? '').trim().toLowerCase().replace(/[_-]+/g, ' ')
  const aliases: Record<string, VehicleClass> = {
    sedan: 'Sedan',
    car: 'Sedan',
    suv: 'SUV',
    hatchback: 'Hatchback',
    hatch: 'Hatchback',
    'three wheeler': 'Three Wheeler',
    threewheeler: 'Three Wheeler',
    auto: 'Three Wheeler',
    rickshaw: 'Three Wheeler',
    'two wheeler': 'Two Wheeler',
    twowheeler: 'Two Wheeler',
    motorcycle: 'Two Wheeler',
    motorbike: 'Two Wheeler',
    bike: 'Two Wheeler',
    bicycle: 'Two Wheeler',
    truck: 'Truck',
    lorry: 'Truck',
    van: 'Van',
    pickup: 'Pickup Truck',
    'pickup truck': 'Pickup Truck',
    bus: 'Bus',
  }
  if (aliases[key]) return aliases[key]
  const exact = VEHICLE_CLASSES.find((c) => c.toLowerCase() === key)
  return exact ?? 'Sedan'
}

export function getLaneSummaries(data: VehiclePassage[]): LaneSummary[] {
  const hours = Array.from({ length: 14 }, (_, i) => 6 + i)

  return Array.from({ length: LANE_COUNT }, (_, idx) => {
    const lane = idx + 1
    const laneData = data.filter((p) => p.lane === lane)
    const byClass = Object.fromEntries(
      VEHICLE_CLASSES.map((c) => [c, 0]),
    ) as Record<VehicleClass, number>

    for (const p of laneData) byClass[normalizeVehicleClass(p.vehicleClass)]++

    let dominantClass: VehicleClass = 'Sedan'
    let dominantCount = 0
    for (const c of VEHICLE_CLASSES) {
      if (byClass[c] > dominantCount) {
        dominantCount = byClass[c]
        dominantClass = c
      }
    }

    const hourlyFlow = hours.map((h) => {
      const count = laneData.filter((p) => {
        const hour = new Date(p.enteredAt).getHours()
        return hour === h
      }).length
      return { hour: `${String(h).padStart(2, '0')}:00`, count }
    })

    const activeHours = Math.max(
      1,
      hourlyFlow.filter((h) => h.count > 0).length,
    )

    const onSite = laneData.filter((p) => p.status === 'on-site')
    const left = laneData.filter((p) => p.status === 'exited' && p.exitedAt)
    const avgDwellMin =
      left.length === 0
        ? 0
        : Math.round(
            left.reduce((sum, p) => {
              const ms =
                new Date(p.exitedAt!).getTime() - new Date(p.enteredAt).getTime()
              return sum + ms / 60_000
            }, 0) / left.length,
          )

    return {
      lane,
      totalToday: laneData.length,
      currentlyOnSite: onSite.length,
      carsLeft: left.length,
      avgDwellMin,
      avgPerHour: Math.round((laneData.length / activeHours) * 10) / 10,
      dominantClass,
      dominantShare:
        laneData.length === 0
          ? 0
          : Math.round((dominantCount / laneData.length) * 100),
      byClass,
      hourlyFlow,
    }
  })
}

export function getClassTotals(data: VehiclePassage[]) {
  const totals = Object.fromEntries(
    VEHICLE_CLASSES.map((c) => [c, 0]),
  ) as Record<VehicleClass, number>
  for (const p of data) {
    const cls = normalizeVehicleClass(p.vehicleClass)
    totals[cls]++
  }
  const total = data.length || 1
  return VEHICLE_CLASSES.map((name) => ({
    name,
    count: totals[name],
    share: Math.round((totals[name] / total) * 100),
    fill: CLASS_COLORS[name],
  }))
}

export function getLaneComparison(data: VehiclePassage[]) {
  return Array.from({ length: LANE_COUNT }, (_, i) => {
    const lane = i + 1
    const laneData = data.filter((p) => p.lane === lane)
    const onSite = laneData.filter((p) => p.status === 'on-site').length
    const left = laneData.filter((p) => p.status === 'exited').length
    return {
      lane: `L${lane}`,
      laneNum: lane,
      total: laneData.length,
      onSite,
      left,
    }
  })
}

export function getClassByLaneMatrix(data: VehiclePassage[]) {
  return VEHICLE_CLASSES.map((cls) => {
    const row: Record<string, string | number> = { class: cls }
    for (let lane = 1; lane <= LANE_COUNT; lane++) {
      row[`L${lane}`] = data.filter(
        (p) => p.lane === lane && normalizeVehicleClass(p.vehicleClass) === cls,
      ).length
    }
    row.total = data.filter(
      (p) => normalizeVehicleClass(p.vehicleClass) === cls,
    ).length
    return row
  })
}
