import { useEffect, useRef } from 'react'
import './VideoFeed.css'

const GESTURE_EMOJI = {
  '1': '☝️', '2': '✌️', '3': '🤟', '4': '🖖', '5': '🖐️',
  Fist: '✊', Love: '🤙', Ok: '👌', 'Rock on': '🤘',
  'Thumb Up': '👍', 'Thumb down': '👎',
}

// Send at most this many frames per second regardless of server speed.
// The server will process them as fast as it can; extras are silently dropped
// by the WebSocket send queue if it gets too large (it won't at 10fps).
const SEND_FPS = 10
const SEND_INTERVAL_MS = 1000 / SEND_FPS

export function VideoFeed({ videoRef, ready, result, threshold, sendFrame }) {
  const overlayRef = useRef(null)
  const captureCanvasRef = useRef(null)
  const lastSendRef = useRef(0)

  // Frame capture loop — fixed rate, no ping-pong blocking.
  useEffect(() => {
    if (!ready || !sendFrame) return
    let rafId
    let active = true

    const loop = timestamp => {
      if (!active) return
      rafId = requestAnimationFrame(loop)

      if (timestamp - lastSendRef.current < SEND_INTERVAL_MS) return

      const video = videoRef.current
      if (!video || video.readyState < 2 || video.videoWidth === 0) return

      // Reuse the off-screen canvas to avoid GC pressure.
      let canvas = captureCanvasRef.current
      if (!canvas) {
        canvas = document.createElement('canvas')
        captureCanvasRef.current = canvas
      }
      canvas.width  = video.videoWidth
      canvas.height = video.videoHeight
      canvas.getContext('2d').drawImage(video, 0, 0)

      lastSendRef.current = timestamp

      canvas.toBlob(blob => {
        if (blob && active) sendFrame(blob)
      }, 'image/jpeg', 0.85)
    }

    rafId = requestAnimationFrame(loop)
    return () => { active = false; cancelAnimationFrame(rafId) }
  }, [ready, sendFrame, videoRef])

  // Draw bounding box overlay whenever result changes.
  useEffect(() => {
    const canvas = overlayRef.current
    const video  = videoRef.current
    if (!canvas || !video) return

    canvas.width  = video.videoWidth  || canvas.offsetWidth
    canvas.height = video.videoHeight || canvas.offsetHeight
    const ctx = canvas.getContext('2d')
    ctx.clearRect(0, 0, canvas.width, canvas.height)

    if (!result?.bbox) return

    const [x1, y1, x2, y2] = result.bbox
    const confident = result.confidence >= threshold
    const color = confident ? '#50c878' : '#f5a623'

    ctx.strokeStyle = color
    ctx.lineWidth = 3
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1)

    const emoji = GESTURE_EMOJI[result.label] ?? ''
    ctx.font = 'bold 18px system-ui'
    ctx.fillStyle = color
    ctx.fillText(confident ? `${emoji} ${result.label}` : '?', x1 + 4, y1 - 8)
  }, [result, threshold, videoRef])

  return (
    <div className="video-feed">
      <video ref={videoRef} className="video-el" muted playsInline />
      <canvas ref={overlayRef} className="overlay" />
      {!ready && (
        <div className="video-placeholder">
          <span>Starting camera…</span>
        </div>
      )}
    </div>
  )
}
