import { useEffect, useRef, useState } from 'react'
import { Upload, Zap } from 'lucide-react'
import {
  getModelStatus,
  runInference,
  type InferResponse,
  type ModelStatus,
} from '../services/inference'
import { LANE_COUNT } from '../types'

export function LiveInfer() {
  const [status, setStatus] = useState<ModelStatus | null>(null)
  const [lane, setLane] = useState(1)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [preview, setPreview] = useState<string | null>(null)
  const [result, setResult] = useState<InferResponse | null>(null)
  const inputRef = useRef<HTMLInputElement>(null)

  useEffect(() => {
    getModelStatus()
      .then(setStatus)
      .catch(() =>
        setStatus({
          vehicle_loaded: false,
          plate_loaded: false,
          ocr_loaded: false,
          vehicle_path: null,
          plate_path: null,
          vehicle_classes: [],
          error: 'Backend offline — start: cd backend && uvicorn main:app --reload --port 8000',
        }),
      )
  }, [])

  async function onFile(file: File | null) {
    if (!file) return
    setError(null)
    setBusy(true)
    setPreview(URL.createObjectURL(file))
    try {
      const out = await runInference(file, lane, true)
      setResult(out)
      setStatus((s) =>
        s
          ? { ...s, vehicle_loaded: true, plate_loaded: true, error: null }
          : s,
      )
    } catch (err) {
      setResult(null)
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setBusy(false)
    }
  }

  const ready = status?.vehicle_loaded && status?.plate_loaded

  return (
    <div className="fade-in">
      <header className="page-header">
        <div>
          <h2>Live Inference</h2>
          <p>
            Run <code style={{ color: 'var(--signal)' }}>best.pt</code> +{' '}
            <code style={{ color: 'var(--signal)' }}>number-plate-yolo26s.pt</code> on a frame
          </p>
        </div>
        <div className="header-meta">
          <span className={`chip ${ready ? 'accent' : ''}`}>
            <span className="live-dot" />
            {ready ? 'Models loaded' : 'Waiting for API'}
          </span>
        </div>
      </header>

      <div className="stats-row">
        <div className="stat" style={{ ['--accent' as string]: '#b87820' }}>
          <div className="stat-label">Vehicle model</div>
          <div className="stat-value" style={{ fontSize: '1.1rem' }}>
            {status?.vehicle_loaded ? 'best.pt' : '—'}
          </div>
          <div className="stat-sub">
            {(status?.vehicle_classes ?? []).slice(0, 4).join(', ') || 'not loaded'}
          </div>
        </div>
        <div className="stat" style={{ ['--accent' as string]: '#2f7a48' }}>
          <div className="stat-label">Plate model</div>
          <div className="stat-value" style={{ fontSize: '1.1rem' }}>
            {status?.plate_loaded ? 'yolo26s' : '—'}
          </div>
          <div className="stat-sub">{status?.ocr_loaded ? 'OCR ready' : 'OCR pending'}</div>
        </div>
        <div className="stat" style={{ ['--accent' as string]: '#5a6e4a' }}>
          <div className="stat-label">Entry lane</div>
          <div className="stat-value">
            <select
              className="select"
              value={lane}
              onChange={(e) => setLane(Number(e.target.value))}
              style={{ fontFamily: 'var(--font-display)', fontSize: '1.4rem' }}
            >
              {Array.from({ length: LANE_COUNT }, (_, i) => (
                <option key={i + 1} value={i + 1}>
                  Lane {i + 1}
                </option>
              ))}
            </select>
          </div>
          <div className="stat-sub">Assigned on record</div>
        </div>
        <div className="stat" style={{ ['--accent' as string]: '#a65d3a' }}>
          <div className="stat-label">Last plate</div>
          <div className="stat-value" style={{ fontSize: '1.25rem' }}>
            {result?.result.plate?.plate ?? '—'}
          </div>
          <div className="stat-sub">
            {result?.result.vehicle?.vehicleClass ?? 'No run yet'}
          </div>
        </div>
      </div>

      <div className="grid-2">
        <section className="panel">
          <div className="panel-head">
            <h3>Upload Frame</h3>
            <span className="hint">JPG / PNG / WEBP from any lane camera</span>
          </div>
          <div className="panel-body">
            <input
              ref={inputRef}
              type="file"
              accept="image/*"
              hidden
              onChange={(e) => onFile(e.target.files?.[0] ?? null)}
            />
            <button
              type="button"
              className="lane-card"
              style={{ minHeight: 180, display: 'grid', placeItems: 'center', gap: '0.5rem' }}
              onClick={() => inputRef.current?.click()}
              disabled={busy}
            >
              {preview ? (
                <img
                  src={preview}
                  alt="Preview"
                  style={{ maxWidth: '100%', maxHeight: 280, borderRadius: 4 }}
                />
              ) : (
                <>
                  <Upload size={28} color="var(--signal)" />
                  <strong>Drop or choose image</strong>
                  <span style={{ color: 'var(--text-muted)', fontSize: '0.85rem' }}>
                    {busy ? 'Running models…' : 'Click to browse'}
                  </span>
                </>
              )}
            </button>
            <div className="toolbar" style={{ marginTop: '0.85rem', marginBottom: 0 }}>
              <button
                type="button"
                className="chip accent"
                style={{ cursor: 'pointer', gap: '0.45rem' }}
                disabled={busy}
                onClick={() => inputRef.current?.click()}
              >
                <Zap size={14} />
                {busy ? 'Inferring…' : 'Run inference'}
              </button>
            </div>
            {error ? (
              <p style={{ marginTop: '0.75rem', color: 'var(--alert)', fontSize: '0.85rem' }}>
                {error}
              </p>
            ) : null}
            {status?.error ? (
              <p style={{ marginTop: '0.75rem', color: 'var(--text-muted)', fontSize: '0.82rem' }}>
                {status.error}
              </p>
            ) : null}
          </div>
        </section>

        <section className="panel">
          <div className="panel-head">
            <h3>Detections</h3>
            <span className="hint">Top vehicle + plate from this frame</span>
          </div>
          <div className="panel-body">
            {!result ? (
              <div className="empty">Upload a frame to see model output</div>
            ) : (
              <div className="class-list">
                <div className="class-row" style={{ gridTemplateColumns: '100px 1fr' }}>
                  <span className="name">Class</span>
                  <strong>
                    {result.result.vehicle?.vehicleClass ?? '—'}{' '}
                    <span style={{ color: 'var(--text-dim)', fontWeight: 400 }}>
                      ({result.result.vehicle?.rawLabel ?? 'n/a'})
                    </span>
                  </strong>
                </div>
                <div className="class-row" style={{ gridTemplateColumns: '100px 1fr' }}>
                  <span className="name">Conf</span>
                  <strong>
                    {result.result.vehicle
                      ? `${(result.result.vehicle.confidence * 100).toFixed(1)}%`
                      : '—'}
                  </strong>
                </div>
                <div className="class-row" style={{ gridTemplateColumns: '100px 1fr' }}>
                  <span className="name">Plate</span>
                  <span className="plate">{result.result.plate?.plate ?? '—'}</span>
                </div>
                <div className="class-row" style={{ gridTemplateColumns: '100px 1fr' }}>
                  <span className="name">Det / OCR</span>
                  <strong>
                    {result.result.plate
                      ? `${(result.result.plate.confidence * 100).toFixed(0)}% / ${((result.result.plate.ocrConfidence ?? 0) * 100).toFixed(0)}%`
                      : '—'}
                  </strong>
                </div>
                <div className="class-row" style={{ gridTemplateColumns: '100px 1fr' }}>
                  <span className="name">Logged</span>
                  <strong>{result.passage?.id ?? 'not recorded'}</strong>
                </div>
                <div className="class-row" style={{ gridTemplateColumns: '100px 1fr' }}>
                  <span className="name">Vehicles</span>
                  <span style={{ color: 'var(--text-muted)', fontSize: '0.82rem' }}>
                    {result.result.vehicles.length} · plates {result.result.plates.length}
                  </span>
                </div>
              </div>
            )}
          </div>
        </section>
      </div>
    </div>
  )
}
