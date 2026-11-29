import { CLASS_COLORS } from '../data/demoData'
import { pct } from '../utils/format'
import type { VehicleClass } from '../types'
import { VEHICLE_CLASSES } from '../types'

interface Props {
  byClass: Record<VehicleClass, number>
  total: number
}

export function ClassBreakdown({ byClass, total }: Props) {
  const sorted = [...VEHICLE_CLASSES].sort(
    (a, b) => byClass[b] - byClass[a],
  )

  return (
    <div className="class-list">
      {sorted.map((name) => {
        const count = byClass[name]
        const share = pct(count, total)
        return (
          <div key={name} className="class-row">
            <span className="name">{name}</span>
            <div className="class-track">
              <div
                className="class-fill"
                style={{
                  width: `${share}%`,
                  background: CLASS_COLORS[name],
                }}
              />
            </div>
            <span className="count">{count}</span>
          </div>
        )
      })}
    </div>
  )
}
