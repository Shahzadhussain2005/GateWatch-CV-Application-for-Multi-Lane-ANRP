import { useEffect, useState } from 'react'
import { API_BASE } from '../services/inference'

/** One shared JPEG poll for all lane cards (avoids 5× API load). */
export function useLane4Preview(streamKey = 0, intervalMs = 280) {
  const [url, setUrl] = useState<string | null>(null)

  useEffect(() => {
    let alive = true
    let n = 0
    const tick = () => {
      if (!alive) return
      n += 1
      setUrl(`${API_BASE}/lanes/4/frame.jpg?t=${streamKey}-${n}`)
    }
    tick()
    const id = window.setInterval(tick, intervalMs)
    return () => {
      alive = false
      window.clearInterval(id)
    }
  }, [streamKey, intervalMs])

  return url
}
