import { useMemo, useState } from 'react'
import { LANE_COUNT, VEHICLE_CLASSES, type VehiclePassage } from '../types'
import { formatDateTime, formatDwell, formatTime } from '../utils/format'

interface Props {
  passages: VehiclePassage[]
  initialLane?: number | null
}

export function PassageLog({ passages, initialLane }: Props) {
  const [query, setQuery] = useState('')
  const [laneFilter, setLaneFilter] = useState<string>(
    initialLane ? String(initialLane) : 'all',
  )
  const [classFilter, setClassFilter] = useState('all')
  const [statusFilter, setStatusFilter] = useState('all')
  const [expanded, setExpanded] = useState<string | null>(null)

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase()
    return passages.filter((p) => {
      if (laneFilter !== 'all' && p.lane !== Number(laneFilter)) return false
      if (classFilter !== 'all' && p.vehicleClass !== classFilter) return false
      if (statusFilter !== 'all' && p.status !== statusFilter) return false
      if (
        q &&
        !p.plate.toLowerCase().includes(q) &&
        !p.id.toLowerCase().includes(q)
      ) {
        return false
      }
      return true
    })
  }, [passages, query, laneFilter, classFilter, statusFilter])

  return (
    <div className="fade-in">
      <header className="page-header">
        <div>
          <h2>Passage Log</h2>
          <p>Live registry — empty until a plate is confirmed from the camera</p>
        </div>
        <div className="header-meta">
          <span className="chip">{filtered.length} shown</span>
          <span className="chip">{passages.length} total</span>
        </div>
      </header>

      <div className="toolbar" role="search">
        <label className="field">
          <span className="field-label">Search</span>
          <input
            className="search"
            type="search"
            name="passage-query"
            autoComplete="off"
            spellCheck={false}
            placeholder="Plate or ID…"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
        </label>
        <label className="field">
          <span className="field-label">Lane</span>
          <select
            className="select"
            name="lane-filter"
            value={laneFilter}
            onChange={(e) => setLaneFilter(e.target.value)}
          >
            <option value="all">All lanes</option>
            {Array.from({ length: LANE_COUNT }, (_, i) => (
              <option key={i + 1} value={String(i + 1)}>
                Lane {i + 1}
              </option>
            ))}
          </select>
        </label>
        <label className="field">
          <span className="field-label">Class</span>
          <select
            className="select"
            name="class-filter"
            value={classFilter}
            onChange={(e) => setClassFilter(e.target.value)}
          >
            <option value="all">All classes</option>
            {VEHICLE_CLASSES.map((c) => (
              <option key={c} value={c}>
                {c}
              </option>
            ))}
          </select>
        </label>
        <label className="field">
          <span className="field-label">Status</span>
          <select
            className="select"
            name="status-filter"
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value)}
          >
            <option value="all">All statuses</option>
            <option value="on-site">On site</option>
            <option value="exited">Exited</option>
          </select>
        </label>
      </div>

      <section className="panel">
        <div className="table-wrap" style={{ maxHeight: '62vh', overflowY: 'auto' }}>
          <table className="passages">
            <thead>
              <tr>
                <th>ID</th>
                <th>Plate</th>
                <th>Class</th>
                <th>Lane</th>
                <th>Entered</th>
                <th>Exited</th>
                <th>Dwell</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {filtered.length === 0 ? (
                <tr>
                  <td colSpan={8}>
                    <div className="empty">No passages match these filters</div>
                  </td>
                </tr>
              ) : (
                filtered.map((p) => (
                  <PassageRows
                    key={p.id}
                    passage={p}
                    open={expanded === p.id}
                    onToggle={() =>
                      setExpanded((cur) => (cur === p.id ? null : p.id))
                    }
                  />
                ))
              )}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  )
}

function PassageRows({
  passage: p,
  open,
  onToggle,
}: {
  passage: VehiclePassage
  open: boolean
  onToggle: () => void
}) {
  return (
    <>
      <tr className={open ? 'expanded' : ''} onClick={onToggle}>
        <td className="time-cell">{p.id}</td>
        <td>
          <span className="plate">{p.plate}</span>
        </td>
        <td>
          <span className="badge class">{p.vehicleClass}</span>
        </td>
        <td>L{p.lane}</td>
        <td className="time-cell">{formatTime(p.enteredAt)}</td>
        <td className="time-cell">
          {p.exitedAt ? formatTime(p.exitedAt) : '—'}
        </td>
        <td className="dwell">{formatDwell(p.enteredAt, p.exitedAt)}</td>
        <td>
          <span className={`badge ${p.status}`}>
            {p.status === 'on-site' ? 'On site' : 'Exited'}
          </span>
        </td>
      </tr>
      {open ? (
        <tr className="detail-row">
          <td colSpan={8}>
            <div className="detail-panel">
              <div className="detail-block">
                <h4>Timeline</h4>
                <div className="timeline">
                  <span className="timeline-dot" title="Entered" />
                  <span className="timeline-line" />
                  <span
                    className={`timeline-dot ${p.exitedAt ? 'end' : 'pending'}`}
                    title={p.exitedAt ? 'Exited' : 'Still on site'}
                  />
                </div>
                <p style={{ marginTop: '0.55rem' }}>
                  In: {formatDateTime(p.enteredAt)}
                  <br />
                  Out: {formatDateTime(p.exitedAt)}
                </p>
              </div>
              <div className="detail-block">
                <h4>Classification</h4>
                <p>
                  Type: <strong style={{ color: 'var(--text)' }}>{p.vehicleClass}</strong>
                  <br />
                  Confidence: {(p.confidence * 100).toFixed(1)}%
                  <br />
                  Source: demo classifier (replace with model)
                </p>
              </div>
              <div className="detail-block">
                <h4>ANPR Plate</h4>
                <p>
                  Read: <span className="plate">{p.plate}</span>
                  <br />
                  Hook: <code style={{ color: 'var(--signal)' }}>extractPlate()</code>
                  <br />
                  Placeholder — wire OCR model here
                </p>
              </div>
            </div>
          </td>
        </tr>
      ) : null}
    </>
  )
}
