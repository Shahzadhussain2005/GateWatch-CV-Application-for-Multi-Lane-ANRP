import { Car, LayoutDashboard, List } from 'lucide-react'
import { LANE_COUNT, type ViewId } from '../types'

interface Props {
  view: ViewId
  selectedLane: number | null
  onNavigate: (view: ViewId, lane?: number) => void
}

export function Sidebar({ view, selectedLane, onNavigate }: Props) {
  return (
    <aside className="sidebar" aria-label="Primary">
      <div className="brand">
        <div className="brand-mark">
          <div className="brand-icon" aria-hidden="true">
            <Car size={18} />
          </div>
          <div className="brand-text" translate="no">
            <p className="brand-title">GateWatch</p>
            <span>ANPR</span>
          </div>
        </div>
      </div>

      <nav className="nav" aria-label="Operations & lanes">
        <div className="nav-label" id="nav-ops">
          Operations
        </div>
        <button
          type="button"
          className={`nav-btn ${view === 'overview' ? 'active' : ''}`}
          aria-current={view === 'overview' ? 'page' : undefined}
          onClick={() => onNavigate('overview')}
        >
          <LayoutDashboard size={16} aria-hidden="true" />
          Overview
        </button>
        <button
          type="button"
          className={`nav-btn ${view === 'passages' ? 'active' : ''}`}
          aria-current={view === 'passages' ? 'page' : undefined}
          onClick={() => onNavigate('passages')}
        >
          <List size={16} aria-hidden="true" />
          Passage Log
        </button>

        <div className="nav-label" id="nav-lanes">
          Entry Lanes
        </div>
        {Array.from({ length: LANE_COUNT }, (_, i) => i + 1).map((lane) => {
          const active = view === 'lane' && selectedLane === lane
          return (
            <button
              key={lane}
              type="button"
              className={`nav-btn ${active ? 'active' : ''}`}
              aria-current={active ? 'page' : undefined}
              onClick={() => onNavigate('lane', lane)}
            >
              <Car size={16} aria-hidden="true" />
              Lane {lane}
              <span className="lane-num">L{lane}</span>
            </button>
          )
        })}
      </nav>

      <div className="sidebar-foot">
        <span className="live-dot" aria-hidden="true" />
        <span translate="no">GateWatch ANPR</span>
        <span aria-hidden="true"> · </span>
        5 lanes
      </div>
    </aside>
  )
}
