export type VehicleClass =
  | 'Sedan'
  | 'SUV'
  | 'Hatchback'
  | 'Three Wheeler'
  | 'Two Wheeler'
  | 'Truck'
  | 'Van'
  | 'Pickup Truck'
  | 'Bus'

export type PassageStatus = 'on-site' | 'exited'

export interface VehiclePassage {
  id: string
  plate: string
  vehicleClass: VehicleClass
  lane: number
  enteredAt: string
  exitedAt: string | null
  status: PassageStatus
  confidence: number
}

export interface LaneSummary {
  lane: number
  totalToday: number
  currentlyOnSite: number
  carsLeft: number
  avgDwellMin: number
  avgPerHour: number
  dominantClass: VehicleClass
  dominantShare: number
  byClass: Record<VehicleClass, number>
  hourlyFlow: { hour: string; count: number }[]
}

export type ViewId = 'overview' | 'lane' | 'passages'

export const VEHICLE_CLASSES: VehicleClass[] = [
  'Sedan',
  'SUV',
  'Hatchback',
  'Three Wheeler',
  'Two Wheeler',
  'Truck',
  'Van',
  'Pickup Truck',
  'Bus',
]

export const LANE_COUNT = 5
