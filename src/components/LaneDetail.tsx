import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import type { LaneSummary, VehiclePassage } from '../types'
import { VEHICLE_CLASSES } from '../types'
import { formatDateTime, formatDwell, formatTime } from '../utils/format'
import { StatCard } from './StatCard'
import { LaneMjpegFeed } from './LaneMjpegFeed'
import { CLASS_COLORS } from '../data/demoData'

interface Props {
  lane: LaneSummary
  passages: VehiclePassage[]
  streamKey?: number
}

const tooltipStyle = {
  background: '#ffffff',
  border: '1px solid #c9d0cb',
  borderRadius: 2,
  fontSize: 12,
  color: '#14201a',
  boxShadow: '0 8px 20px rgba(20,32,26,0.1)',
}

export function LaneDetail({ lane, passages, streamKey = 0 }: Props) {
  const lanePassages = passages.filter((p) => p.lane === lane.lane)
  const recent = lanePassages.slice(0, 14)
  const classBars = VEHICLE_CLASSES.map((name) => ({
    name,
    count: lane.byClass[name],
    fill: CLASS_COLORS[name],
  })).filter((c) => c.count > 0)

  return (
    <div className="fade-in">
      <header className="page-header">
        <div>
          <h2>Lane {lane.lane} · Live Feed</h2>
          <p>Full camera view · confirmed plates and class counts for this lane</p>
        </div>
        <div className="header-meta">
          <span className="chip accent">
            <span className="live-dot" />
            Lane {lane.lane}
          </span>
          <span className="chip">{lane.totalToday} cars today</span>
          <span className="chip">
            {lane.totalToday === 0
              ? 'Waiting…'
              : `${lane.dominantClass} lead`}
          </span>
        </div>
      </header>

      <section className="panel lane-feed-hero">
        <div className="panel-head">
          <h3>Annotated Feed</h3>
          <span className="hint">Lane {lane.lane} · source L4 (MVP)</span>
        </div>
        <div className="panel-body lane-feed-hero-body">
          <LaneMjpegFeed laneLabel={lane.lane} height={480} streamKey={streamKey} />
        </div>
      </section>

      <div className="stats-row stagger">
        <StatCard
          label="Passages Today"
          value={lane.totalToday}
          sub="Confirmed plates"
          accent="#c2a378"
        />
        <StatCard
          label="Cars in System"
          value={lane.currentlyOnSite}
          sub="On site now"
          accent="#1e4d3a"
        />
        <StatCard
          label="Cars Left"
          value={lane.carsLeft}
          sub="Exited (MVP)"
          accent="#3d5c4a"
        />
        <StatCard
          label="Avg Dwell"
          value={`${lane.avgDwellMin}m`}
          sub="Entry → exit"
          accent="#9a7a4f"
        />
      </div>

      <section className="panel" style={{ marginBottom: '1rem' }}>
        <div className="panel-head">
          <h3>Class Count · Lane {lane.lane}</h3>
          <span className="hint">Every class</span>
        </div>
        <div className="panel-body">
          <div className="class-count-grid">
            {VEHICLE_CLASSES.map((name) => (
              <div key={name} className="class-count-tile">
                <span
                  className="class-count-dot"
                  style={{ background: CLASS_COLORS[name] }}
                />
                <span className="class-count-name">{name}</span>
                <strong className="class-count-num">{lane.byClass[name]}</strong>
              </div>
            ))}
          </div>
        </div>
      </section>

      <div className="grid-2">
        <section className="panel">
          <div className="panel-head">
            <h3>Hourly Flow</h3>
            <span className="hint">Entries by hour</span>
          </div>
          <div className="panel-body">
            <div className="chart-wrap tall">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={lane.hourlyFlow}>
                  <defs>
                    <linearGradient id={`flowFill-${lane.lane}`} x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor="#c2a378" stopOpacity={0.45} />
                      <stop offset="100%" stopColor="#c2a378" stopOpacity={0} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid stroke="#d5d2c8" strokeDasharray="3 3" vertical={false} />
                  <XAxis
                    dataKey="hour"
                    tick={{ fill: '#5c6356', fontSize: 11 }}
                    axisLine={{ stroke: '#d5d2c8' }}
                    tickLine={false}
                  />
                  <YAxis
                    tick={{ fill: '#5c6356', fontSize: 12 }}
                    axisLine={false}
                    tickLine={false}
                    allowDecimals={false}
                  />
                  <Tooltip contentStyle={tooltipStyle} />
                  <Area
                    type="monotone"
                    dataKey="count"
                    name="Entries"
                    stroke="#c2a378"
                    fill={`url(#flowFill-${lane.lane})`}
                    strokeWidth={2}
                  />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          </div>
        </section>

        <section className="panel">
          <div className="panel-head">
            <h3>Class Breakdown</h3>
            <span className="hint">Detected types on this lane</span>
          </div>
          <div className="panel-body">
            <div className="chart-wrap tall">
              {classBars.length === 0 ? (
                <div className="empty" style={{ minHeight: 220 }}>
                  No classes yet
                </div>
              ) : (
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={classBars} layout="vertical" margin={{ left: 16 }}>
                    <CartesianGrid stroke="#d5d2c8" strokeDasharray="3 3" horizontal={false} />
                    <XAxis type="number" allowDecimals={false} tick={{ fill: '#5c6356', fontSize: 12 }} />
                    <YAxis
                      type="category"
                      dataKey="name"
                      width={100}
                      tick={{ fill: '#5c6356', fontSize: 11 }}
                    />
                    <Tooltip contentStyle={tooltipStyle} />
                    <Bar dataKey="count" name="Count" radius={[0, 3, 3, 0]}>
                      {classBars.map((entry) => (
                        <Cell key={entry.name} fill={entry.fill} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              )}
            </div>
          </div>
        </section>
      </div>

      <section className="panel">
        <div className="panel-head">
          <h3>Cars on Lane {lane.lane}</h3>
          <span className="hint">Confirmed plates only</span>
        </div>
        <div className="table-wrap">
          <table className="passages">
            <thead>
              <tr>
                <th>Plate</th>
                <th>Class</th>
                <th>Entered</th>
                <th>Exited</th>
                <th>Dwell</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {recent.length === 0 ? (
                <tr>
                  <td colSpan={6}>
                    <div className="empty">No cars yet — waiting for a confirmed plate</div>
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
                    <td className="time-cell">{formatTime(p.enteredAt)}</td>
                    <td className="time-cell">
                      {p.exitedAt ? formatTime(p.exitedAt) : '—'}
                    </td>
                    <td className="dwell">
                      {formatDwell(p.enteredAt, p.exitedAt)}
                    </td>
                    <td>
                      <span className={`badge ${p.status}`}>
                        {p.status === 'on-site' ? 'On site' : 'Exited'}
                      </span>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
        {recent[0] ? (
          <div className="panel-body" style={{ borderTop: '1px solid var(--border)' }}>
            <p style={{ fontSize: '0.8rem', color: 'var(--text-dim)' }}>
              Latest {formatDateTime(recent[0].enteredAt)} · Confidence{' '}
              {(recent[0].confidence * 100).toFixed(1)}%
            </p>
          </div>
        ) : null}
      </section>
    </div>
  )
}
