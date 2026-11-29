import { useEffect, useMemo, useState } from 'react'
import { Sidebar } from './components/Sidebar'
import { Overview } from './components/Overview'
import { LaneDetail } from './components/LaneDetail'
import { PassageLog } from './components/PassageLog'
import { getLaneSummaries } from './data/demoData'
import { API_BASE, getLivePassages } from './services/inference'
import type { VehiclePassage, ViewId } from './types'
import './App.css'

export default function App() {
  const [view, setView] = useState<ViewId>('overview')
  const [selectedLane, setSelectedLane] = useState<number | null>(null)
  const [passages, setPassages] = useState<VehiclePassage[]>([])
  const [streamKey, setStreamKey] = useState(0)

  useEffect(() => {
    let alive = true
    const tick = async () => {
      try {
        const live = await getLivePassages()
        if (alive) setPassages(live)
      } catch {
        /* API may still be warming */
      }
    }
    tick()
    const id = window.setInterval(tick, 2000)
    return () => {
      alive = false
      window.clearInterval(id)
    }
  }, [])

  useEffect(() => {
    let cancelled = false
    ;(async () => {
      try {
        const statusRes = await fetch(`${API_BASE}/lanes/4/status`)
        const status = statusRes.ok ? await statusRes.json() : null
        if (status?.running) {
          if (!cancelled) setStreamKey((k) => k + 1)
          return
        }
        const res = await fetch(
          `${API_BASE}/lanes/4/start?show_window=false&playback_speed=2&clear_passages=false`,
          { method: 'POST' },
        )
        if (!cancelled && res.ok) setStreamKey((k) => k + 1)
      } catch {
        /* stream starts when API is up */
      }
    })()
    return () => {
      cancelled = true
    }
  }, [])

  const lanes = useMemo(() => getLaneSummaries(passages), [passages])

  function onNavigate(next: ViewId, lane?: number) {
    setView(next)
    if (next === 'lane' && lane) {
      setSelectedLane(lane)
      return
    }
    if (next === 'overview') {
      setSelectedLane(null)
    }
  }

  const activeLane =
    selectedLane != null
      ? lanes.find((l) => l.lane === selectedLane) ?? {
          lane: selectedLane,
          totalToday: 0,
          currentlyOnSite: 0,
          carsLeft: 0,
          avgDwellMin: 0,
          avgPerHour: 0,
          dominantClass: 'Sedan' as const,
          dominantShare: 0,
          byClass: Object.fromEntries(
            [
              'Sedan',
              'SUV',
              'Hatchback',
              'Three Wheeler',
              'Two Wheeler',
              'Truck',
              'Van',
              'Pickup Truck',
              'Bus',
            ].map((c) => [c, 0]),
          ) as import('./types').LaneSummary['byClass'],
          hourlyFlow: [],
        }
      : null

  return (
    <div className="app-shell">
      <a className="skip-link" href="#main-content">
        Skip to content
      </a>
      <Sidebar view={view} selectedLane={selectedLane} onNavigate={onNavigate} />
      <main className="main" id="main-content" tabIndex={-1}>
        {view === 'overview' && (
          <Overview
            passages={passages}
            lanes={lanes}
            streamKey={streamKey}
            onSelectLane={(lane) => onNavigate('lane', lane)}
          />
        )}
        {view === 'lane' && activeLane && (
          <LaneDetail
            lane={activeLane}
            passages={passages}
            streamKey={streamKey}
          />
        )}
        {view === 'passages' && (
          <PassageLog passages={passages} initialLane={selectedLane} />
        )}
      </main>
    </div>
  )
}
