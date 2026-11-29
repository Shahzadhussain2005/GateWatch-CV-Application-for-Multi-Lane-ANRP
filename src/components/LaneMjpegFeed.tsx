import { API_BASE } from '../services/inference'

interface Props {
  laneLabel?: number | string
  height?: number
  streamKey?: number
  /** compact = use shared previewUrl; full = MJPEG stream */
  compact?: boolean
  /** Shared JPEG URL from useLane4Preview (required for compact) */
  previewUrl?: string | null
}

/** Shared MVP feed — all lanes preview the Lane 4 source video. */
export function LaneMjpegFeed({
  laneLabel,
  height = 180,
  streamKey = 0,
  compact = false,
  previewUrl = null,
}: Props) {
  const src = compact
    ? previewUrl
    : `${API_BASE}/lanes/4/stream?t=${streamKey}`

  return (
    <div
      className={compact ? 'lane-feed lane-feed-compact' : 'lane-feed'}
      onClick={(e) => e.stopPropagation()}
      onKeyDown={(e) => e.stopPropagation()}
      role="group"
      aria-label={
        laneLabel != null ? `Lane ${laneLabel} camera feed` : 'Camera feed'
      }
    >
      {src ? (
        <img
          key={compact ? undefined : streamKey}
          src={src}
          alt={laneLabel != null ? `Lane ${laneLabel} live view` : 'Lane live view'}
          width={960}
          height={height}
          loading={compact ? 'lazy' : 'eager'}
          decoding="async"
          style={{
            display: 'block',
            width: '100%',
            height,
            objectFit: compact ? 'cover' : 'contain',
            background: '#0f1411',
          }}
        />
      ) : (
        <div
          className="lane-feed-waiting"
          style={{ height }}
          aria-live="polite"
        >
          Waiting for camera…
        </div>
      )}
      {laneLabel != null ? (
        <span className="lane-feed-badge" aria-hidden="true">
          Lane {laneLabel} · source L4
        </span>
      ) : null}
    </div>
  )
}
