import { useEffect, useState } from 'react'
import { ScanLine, Shapes, ArrowRightLeft, Webcam } from 'lucide-react'
import { getModelStatus, type ModelStatus } from '../services/inference'

export function ModelPlaceholders() {
  const [status, setStatus] = useState<ModelStatus | null>(null)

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
          error: 'API offline',
        }),
      )
  }, [])

  const slots = [
    {
      icon: Shapes,
      title: 'Vehicle Classifier',
      body: status?.vehicle_loaded
        ? `Loaded models/best.pt · classes: ${(status.vehicle_classes ?? []).join(', ') || 'custom'}`
        : 'Wire-up target: models/best.pt (YOLO detect). Start the FastAPI backend to load weights.',
      tags: [
        'classifyVehicle()',
        status?.vehicle_loaded ? 'LOADED' : 'best.pt',
        'models/best.pt',
      ],
      live: !!status?.vehicle_loaded,
    },
    {
      icon: ScanLine,
      title: 'ANPR / Plate OCR',
      body: status?.plate_loaded
        ? `Loaded number-plate-yolo26s.pt · OCR ${status.ocr_loaded ? 'ready' : 'pending'}`
        : 'Wire-up target: models/number-plate-yolo26s.pt + RapidOCR for plate text.',
      tags: [
        'extractPlate()',
        status?.plate_loaded ? 'LOADED' : 'yolo26s',
        status?.ocr_loaded ? 'OCR on' : 'OCR',
      ],
      live: !!status?.plate_loaded,
    },
    {
      icon: Webcam,
      title: 'Lane Camera Feeds',
      body: 'Per-lane RTSP / file upload. Use Live Inference to push a frame through both models for lanes 1–5.',
      tags: ['laneStreams[1..5]', 'upload frame', 'optional'],
      live: false,
    },
    {
      icon: ArrowRightLeft,
      title: 'Entry / Exit Matcher',
      body: 'Match plate sightings between entry and exit events to compute dwell time. Still synthetic for demo rows.',
      tags: ['matchPassage()', 'enteredAt / exitedAt', 'tracker'],
      live: false,
    },
  ]

  return (
    <div className="fade-in">
      <header className="page-header">
        <div>
          <h2>Model Integration</h2>
          <p>
            {status?.vehicle_loaded && status?.plate_loaded
              ? 'best.pt and number-plate YOLO are connected via the inference API'
              : 'Start the backend to load best.pt + number-plate-yolo26s.pt'}
          </p>
        </div>
        <div className="header-meta">
          <span className={`chip ${status?.vehicle_loaded ? 'accent' : ''}`}>
            Vehicle {status?.vehicle_loaded ? 'ON' : 'OFF'}
          </span>
          <span className={`chip ${status?.plate_loaded ? 'accent' : ''}`}>
            Plate {status?.plate_loaded ? 'ON' : 'OFF'}
          </span>
        </div>
      </header>

      <div className="model-grid">
        {slots.map((slot) => {
          const Icon = slot.icon
          return (
            <article
              key={slot.title}
              className="model-slot"
              style={
                slot.live
                  ? { borderStyle: 'solid', borderColor: 'rgba(47, 122, 72, 0.45)' }
                  : undefined
              }
            >
              <div className="model-slot-icon">
                <Icon size={20} />
              </div>
              <h3>{slot.title}</h3>
              <p>{slot.body}</p>
              <div className="model-meta">
                {slot.tags.map((tag, i) => (
                  <span
                    key={tag}
                    className={`tag ${i === 0 || tag === 'LOADED' ? 'ready' : ''}`}
                  >
                    {tag}
                  </span>
                ))}
              </div>
            </article>
          )
        })}
      </div>

      <div className="hook-note">
        Weights live in <code>models/best.pt</code> and{' '}
        <code>models/number-plate-yolo26s.pt</code>. Backend:{' '}
        <code>backend/main.py</code> → <code>POST /infer</code>. Frontend client:{' '}
        <code>src/services/inference.ts</code>.
        {status?.error ? (
          <>
            {' '}
            Status: <code>{status.error}</code>
          </>
        ) : null}
      </div>
    </div>
  )
}
