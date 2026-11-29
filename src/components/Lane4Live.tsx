import { useEffect, useState } from 'react'
import { Play, Square, RefreshCw } from 'lucide-react'
import { API_BASE, getLivePassages } from '../services/inference'
import type { VehiclePassage } from '../types'
import { formatTime } from '../utils/format'

interface Lane4Status {
  running: boolean
  lane: number
  videoPath: string | null
  frameIndex: number
  processed: number
  fps: number
  displayFps?: number
  playFps?: number
  playbackSpeed?: number
  lastVehicle: string | null
  lastPlate: string | null
  detections: number
  skipped?: number
  startedAt: string | null
  error: string | null
  recent: Array<{
    plate: string
    vehicleClass: string
    confidence: number
    enteredAt: string
  }>
  hasFrame: boolean
  backend?: string | null
  cpuThreads?: number | null
}

async function fetchStatus(): Promise<Lane4Status> {
  const res = await fetch(`${API_BASE}/lanes/4/status`)
  if (!res.ok) throw new Error(`Status ${res.status}`)
  return res.json()
}

export function Lane4Live() {
  const [status, setStatus] = useState<Lane4Status | null>(null)
  const [passages, setPassages] = useState<VehiclePassage[]>([])
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [streamKey, setStreamKey] = useState(0)

  useEffect(() => {
    let alive = true
    const tick = async () => {
      try {
        const [s, live] = await Promise.all([
          fetchStatus(),
          getLivePassages().catch(() => [] as VehiclePassage[]),
        ])
        if (!alive) return
        setStatus(s)
        // Show all confirmed detections (MVP assigns lanes 1–5 round-robin)
        setPassages(live.slice(0, 20))
        setError(null)
      } catch (err) {
        if (!alive) return
        setError(err instanceof Error ? err.message : String(err))
      }
    }
    tick()
    const id = window.setInterval(tick, 1500)
    return () => {
      alive = false
      window.clearInterval(id)
    }
  }, [])

  async function start() {
    setBusy(true)
    setError(null)
    try {
      const res = await fetch(
        `${API_BASE}/lanes/4/start?show_window=false&playback_speed=2&clear_passages=false`,
        { method: 'POST' },
      )
      if (!res.ok) throw new Error(await res.text())
      setStatus(await res.json())
      setStreamKey((k) => k + 1)
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setBusy(false)
    }
  }

  async function stop() {
    setBusy(true)
    try {
      const res = await fetch(`${API_BASE}/lanes/4/stop`, { method: 'POST' })
      if (!res.ok) throw new Error(await res.text())
      setStatus(await res.json())
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setBusy(false)
    }
  }

  const running = !!status?.running
  const streamUrl = `${API_BASE}/lanes/4/stream?t=${streamKey}`
  const speed = status?.playbackSpeed ?? 2

  return (
    <div className="fade-in">
      <header className="page-header">
        <div>
          <h2>Lane 4 · Live Window</h2>
          <p>
            vehicle1 pipeline · band OCR · {speed}× playback · passages empty until plate confirm
          </p>
        </div>
        <div className="header-meta">
          <span className={`chip ${running ? 'accent' : ''}`}>
            <span className="live-dot" />
            {running ? 'STREAMING' : 'IDLE'}
          </span>
          <span className="chip">{status?.fps ?? 0} fps</span>
          <span className="chip accent">{speed}× · target {status?.playFps?.toFixed?.(0) ?? '—'} fps</span>
          <span className="chip">
            {status?.backend ?? 'vehicle1'} · {status?.cpuThreads ?? '?'} threads
          </span>
        </div>
      </header>

      <div className="stats-row">
        <div className="stat" style={{ ['--accent' as string]: '#b87820' }}>
          <div className="stat-label">Processed</div>
          <div className="stat-value">{status?.processed ?? 0}</div>
          <div className="stat-sub">
            frame {status?.frameIndex ?? 0}
            {status?.skipped != null ? ` · skipped ${status.skipped}` : ''}
          </div>
        </div>
        <div className="stat" style={{ ['--accent' as string]: '#2f7a48' }}>
          <div className="stat-label">Detections logged</div>
          <div className="stat-value">{status?.detections ?? 0}</div>
          <div className="stat-sub">confirmed plates</div>
        </div>
        <div className="stat" style={{ ['--accent' as string]: '#5a6e4a' }}>
          <div className="stat-label">Last class</div>
          <div className="stat-value" style={{ fontSize: '1.35rem' }}>
            {status?.lastVehicle ?? '—'}
          </div>
          <div className="stat-sub">from best.pt</div>
        </div>
        <div className="stat" style={{ ['--accent' as string]: '#a65d3a' }}>
          <div className="stat-label">Last plate</div>
          <div className="stat-value" style={{ fontSize: '1.2rem' }}>
            {status?.lastPlate ?? '—'}
          </div>
          <div className="stat-sub">OCR on vehicle lower band</div>
        </div>
      </div>

      <div className="toolbar">
        <button
          type="button"
          className="chip accent"
          style={{ cursor: 'pointer', gap: '0.4rem' }}
          disabled={busy || running}
          onClick={start}
        >
          <Play size={14} />
          Start Lane 4
        </button>
        <button
          type="button"
          className="chip"
          style={{ cursor: 'pointer', gap: '0.4rem' }}
          disabled={busy || !running}
          onClick={stop}
        >
          <Square size={14} />
          Stop
        </button>
        <button
          type="button"
          className="chip"
          style={{ cursor: 'pointer', gap: '0.4rem' }}
          onClick={() => setStreamKey((k) => k + 1)}
        >
          <RefreshCw size={14} />
          Refresh feed
        </button>
        <span className="chip" style={{ maxWidth: '42ch', overflow: 'hidden', textOverflow: 'ellipsis' }}>
          {status?.videoPath?.split(/[/\\]/).pop() ?? 'videos/entry_lane_4.dav'}
        </span>
      </div>

      {error ? (
        <p style={{ color: 'var(--alert)', marginBottom: '0.85rem', fontSize: '0.85rem' }}>
          {error}
        </p>
      ) : null}
      {status?.error ? (
        <p style={{ color: 'var(--text-muted)', marginBottom: '0.85rem', fontSize: '0.82rem' }}>
          Worker: {status.error}
        </p>
      ) : null}

      <div className="grid-2">
        <section className="panel">
          <div className="panel-head">
            <h3>Annotated Feed</h3>
            <span className="hint">MJPEG · headless (faster) · 2× timeline</span>
          </div>
          <div className="panel-body" style={{ padding: 0, background: '#1a1f18' }}>
            {running || status?.hasFrame ? (
              <img
                key={streamKey}
                src={streamUrl}
                alt="Lane 4 live"
                style={{
                  display: 'block',
                  width: '100%',
                  maxHeight: 520,
                  objectFit: 'contain',
                  background: '#111',
                }}
              />
            ) : (
              <div className="empty" style={{ color: '#8a9182', minHeight: 280 }}>
                Press Start Lane 4 to open the window and run vehicle1 inference
              </div>
            )}
          </div>
        </section>

        <section className="panel">
          <div className="panel-head">
            <h3>Confirmed Passages</h3>
            <span className="hint">Real plates only · spread across lanes 1–5</span>
          </div>
          <div className="table-wrap" style={{ maxHeight: 480, overflowY: 'auto' }}>
            <table className="passages">
              <thead>
                <tr>
                  <th>Plate</th>
                  <th>Class</th>
                  <th>Lane</th>
                  <th>Time</th>
                  <th>Conf</th>
                </tr>
              </thead>
              <tbody>
                {passages.length === 0 ? (
                  <tr>
                    <td colSpan={5}>
                      <div className="empty">Empty until a plate is confirmed</div>
                    </td>
                  </tr>
                ) : (
                  passages.map((p) => (
                    <tr key={p.id}>
                      <td>
                        <span className="plate">{p.plate}</span>
                      </td>
                      <td>
                        <span className="badge class">{p.vehicleClass}</span>
                      </td>
                      <td className="time-cell">{p.lane}</td>
                      <td className="time-cell">{formatTime(p.enteredAt)}</td>
                      <td className="dwell">{(p.confidence * 100).toFixed(0)}%</td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </section>
      </div>
    </div>
  )
}
