import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import {
  CLASS_COLORS,
  getClassByLaneMatrix,
  getClassTotals,
  getLaneComparison,
} from '../data/demoData'
import type { LaneSummary, VehiclePassage } from '../types'
import { VEHICLE_CLASSES } from '../types'
import { formatTime } from '../utils/format'
import { StatCard } from './StatCard'
import { LaneMjpegFeed } from './LaneMjpegFeed'
import { useLane4Preview } from '../hooks/useLane4Preview'

interface Props {
  passages: VehiclePassage[]
  lanes: LaneSummary[]
  streamKey?: number
  onSelectLane: (lane: number) => void
}

const tooltipStyle = {
  background: '#ffffff',
  border: '1px solid #c9d0cb',
  borderRadius: 2,
  fontSize: 12,
  color: '#14201a',
  boxShadow: '0 8px 20px rgba(20,32,26,0.1)',
}

export function Overview({ passages, lanes, streamKey = 0, onSelectLane }: Props) {
  const previewUrl = useLane4Preview(streamKey, 300)
  const total = passages.length
  const onSite = passages.filter((p) => p.status === 'on-site').length
  const left = passages.filter((p) => p.status === 'exited').length
  const avgDwell =
    left === 0
      ? 0
      : Math.round(
          passages
            .filter((p) => p.exitedAt)
            .reduce((sum, p) => {
              const ms =
                new Date(p.exitedAt!).getTime() - new Date(p.enteredAt).getTime()
              return sum + ms / 60_000
            }, 0) / left,
        )
  const topLane = [...lanes].sort((a, b) => b.totalToday - a.totalToday)[0]
  const maxLane = Math.max(...lanes.map((l) => l.totalToday), 1)
  const classTotals = getClassTotals(passages)
  const mixData = classTotals.filter((c) => c.count > 0)
  const laneCompare = getLaneComparison(passages)
  const matrix = getClassByLaneMatrix(passages)
  const recent = passages.slice(0, 8)
  const maxCell = Math.max(
    1,
    ...matrix.flatMap((row) =>
      VEHICLE_CLASSES.map((_, i) => Number(row[`L${i + 1}`] ?? 0)),
    ),
  )

  return (
    <div className="fade-in">
      <header className="page-header">
        <div>
          <h2>Site Overview</h2>
          <p>Click any lane card to open its full live feed and analysis</p>
        </div>
        <div className="header-meta">
          <span className="chip accent">
            <span className="live-dot" />
            LIVE
          </span>
          <span className="chip">{total} confirmed</span>
        </div>
      </header>

      <div className="stats-row stagger">
        <StatCard
          label="Total Passages"
          value={total}
          sub="Confirmed plates site-wide"
          accent="#c2a378"
        />
        <StatCard
          label="Cars in System"
          value={onSite}
          sub="On site now"
          accent="#1e4d3a"
        />
        <StatCard
          label="Cars Left"
          value={left}
          sub="Exited (MVP)"
          accent="#3d5c4a"
        />
        <StatCard
          label="Avg Dwell"
          value={`${avgDwell}m`}
          sub={`Busiest: Lane ${topLane?.lane ?? '—'}`}
          accent="#9a7a4f"
        />
      </div>

      <div className="grid-lanes stagger">
        {lanes.map((lane) => (
          <button
            key={lane.lane}
            type="button"
            className="lane-card fade-in"
            onClick={() => onSelectLane(lane.lane)}
            title={`Open Lane ${lane.lane} full feed`}
          >
            <div className="lane-card-top">
              <span className="lane-id">Lane {lane.lane}</span>
              <span className="lane-status">Open feed →</span>
            </div>
            <LaneMjpegFeed
              laneLabel={lane.lane}
              height={120}
              streamKey={streamKey}
              compact
              previewUrl={previewUrl}
            />
            <div className="lane-metric">
              <span>Today</span>
              <strong>{lane.totalToday}</strong>
            </div>
            <div className="lane-metric">
              <span>In system</span>
              <strong>{lane.currentlyOnSite}</strong>
            </div>
            <div className="lane-metric">
              <span>Left</span>
              <strong>{lane.carsLeft}</strong>
            </div>
            <div className="lane-metric">
              <span>Avg dwell</span>
              <strong>{lane.avgDwellMin}m</strong>
            </div>
            <div className="lane-bar">
              <span style={{ width: `${(lane.totalToday / maxLane) * 100}%` }} />
            </div>
          </button>
        ))}
      </div>

      <div className="grid-2">
        <section className="panel">
          <div className="panel-head">
            <h3>Lane Throughput</h3>
            <span className="hint">Total · on site · left</span>
          </div>
          <div className="panel-body">
            <div className="chart-wrap tall">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={laneCompare} barGap={2} barCategoryGap="28%">
                  <CartesianGrid stroke="#d5d2c8" strokeDasharray="3 3" vertical={false} />
                  <XAxis
                    dataKey="lane"
                    tick={{ fill: '#5c6356', fontSize: 12 }}
                    axisLine={{ stroke: '#d5d2c8' }}
                    tickLine={false}
                  />
                  <YAxis
                    tick={{ fill: '#5c6356', fontSize: 12 }}
                    axisLine={false}
                    tickLine={false}
                    allowDecimals={false}
                  />
                  <Tooltip contentStyle={tooltipStyle} cursor={{ fill: 'rgba(184,120,32,0.08)' }} />
                  <Legend wrapperStyle={{ fontSize: 12 }} />
                  <Bar dataKey="total" name="Total" fill="#c2a378" radius={[2, 2, 0, 0]} />
                  <Bar dataKey="onSite" name="In system" fill="#1e4d3a" radius={[2, 2, 0, 0]} />
                  <Bar dataKey="left" name="Left" fill="#6b8574" radius={[2, 2, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </section>

        <section className="panel">
          <div className="panel-head">
            <h3>Vehicle Mix</h3>
            <span className="hint">
              {mixData.length
                ? `${passages.length} confirmed · class share`
                : 'Class share from confirmed plates'}
            </span>
          </div>
          <div className="panel-body">
            <div className="chart-wrap tall">
              {mixData.length === 0 ? (
                <div className="empty" style={{ minHeight: 220 }}>
                  Waiting for detections…
                </div>
              ) : (
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={mixData}
                    layout="vertical"
                    margin={{ left: 8, right: 16, top: 4, bottom: 4 }}
                  >
                    <CartesianGrid
                      stroke="#d5d2c8"
                      strokeDasharray="3 3"
                      horizontal={false}
                    />
                    <XAxis
                      type="number"
                      allowDecimals={false}
                      tick={{ fill: '#5c6356', fontSize: 12 }}
                      axisLine={false}
                      tickLine={false}
                    />
                    <YAxis
                      type="category"
                      dataKey="name"
                      width={108}
                      tick={{ fill: '#5c6356', fontSize: 11 }}
                      axisLine={false}
                      tickLine={false}
                    />
                    <Tooltip
                      contentStyle={tooltipStyle}
                      formatter={(value, _name, item) => {
                        const share = Number(item?.payload?.share ?? 0)
                        return [`${value} (${share}%)`, 'Count']
                      }}
                    />
                    <Bar dataKey="count" name="Count" radius={[0, 3, 3, 0]}>
                      {mixData.map((entry) => (
                        <Cell
                          key={entry.name}
                          fill={entry.fill ?? CLASS_COLORS[entry.name]}
                        />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              )}
            </div>
            <div className="legend-row">
              {mixData.map((c) => (
                <div key={c.name} className="legend-item">
                  <span
                    className="legend-swatch"
                    style={{ background: c.fill ?? CLASS_COLORS[c.name] }}
                  />
                  {c.name} · {c.count} · {c.share}%
                </div>
              ))}
            </div>
          </div>
        </section>
      </div>

      <section className="panel" style={{ marginTop: '1rem' }}>
        <div className="panel-head">
          <h3>Class × Lane Matrix</h3>
          <span className="hint">Count of every class on each lane</span>
        </div>
        <div className="table-wrap">
          <table className="passages heat-table">
            <thead>
              <tr>
                <th>Class</th>
                {[1, 2, 3, 4, 5].map((n) => (
                  <th key={n}>L{n}</th>
                ))}
                <th>Total</th>
              </tr>
            </thead>
            <tbody>
              {matrix.map((row) => (
                <tr key={String(row.class)}>
                  <td>
                    <span className="badge class">{row.class}</span>
                  </td>
                  {[1, 2, 3, 4, 5].map((n) => {
                    const v = Number(row[`L${n}`] ?? 0)
                    const intensity = v / maxCell
                    return (
                      <td key={n}>
                        <button
                          type="button"
                          className="heat-cell"
                          style={{
                            background:
                              v === 0
                                ? 'transparent'
                                : `rgba(194, 163, 120, ${0.14 + intensity * 0.55})`,
                          }}
                          onClick={() => onSelectLane(n)}
                        >
                          {v}
                        </button>
                      </td>
                    )
                  })}
                  <td className="dwell">
                    <strong>{row.total}</strong>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="panel" style={{ marginTop: '1rem' }}>
        <div className="panel-head">
          <h3>Latest Confirmed Cars</h3>
          <span className="hint">Click lane chip to open that feed</span>
        </div>
        <div className="table-wrap">
          <table className="passages">
            <thead>
              <tr>
                <th>Plate</th>
                <th>Class</th>
                <th>Lane</th>
                <th>Time</th>
                <th>Status</th>
                <th>Conf</th>
              </tr>
            </thead>
            <tbody>
              {recent.length === 0 ? (
                <tr>
                  <td colSpan={6}>
                    <div className="empty">No confirmed plates yet</div>
                  </td>
                </tr>
              ) : (
                recent.map((p) => (
                  <tr key={p.id}>
                    <td>
                      <span className="plate">{p.plate}</span>
                    </td>
                    <td>
                      <span className="badge class">{p.vehicleClass}</span>
                    </td>
                    <td>
                      <button
                        type="button"
                        className="chip accent"
                        style={{ cursor: 'pointer' }}
                        onClick={() => onSelectLane(p.lane)}
                      >
                        Lane {p.lane}
                      </button>
                    </td>
                    <td className="time-cell">{formatTime(p.enteredAt)}</td>
                    <td>
                      <span className={`badge ${p.status}`}>
                        {p.status === 'on-site' ? 'On site' : 'Exited'}
                      </span>
                    </td>
                    <td className="dwell">{(p.confidence * 100).toFixed(0)}%</td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  )
}
