import { useCallback, useEffect, useRef, useState } from 'react'

const RECONNECT_DELAY_MS = 2000

export function useGestureWS(model, active) {
  const wsRef = useRef(null)
  const [result, setResult] = useState(null)
  const [connected, setConnected] = useState(false)
  const [saveStatus, setSaveStatus] = useState(null)

  // Increment to trigger reconnect inside the effect.
  const [retryCount, setRetryCount] = useState(0)

  useEffect(() => {
    if (!active) return

    let ws
    let reconnectTimer
    let cancelled = false

    const connect = () => {
      ws = new WebSocket(`ws://localhost:8000/ws/predict?model=${model}`)
      ws.binaryType = 'arraybuffer'

      ws.onopen = () => {
        if (!cancelled) setConnected(true)
      }

      ws.onclose = () => {
        if (cancelled) return
        setConnected(false)
        setResult(null)
        // Auto-reconnect after a short delay.
        reconnectTimer = setTimeout(() => {
          if (!cancelled) setRetryCount(n => n + 1)
        }, RECONNECT_DELAY_MS)
      }

      ws.onerror = () => {
        // onclose fires right after onerror — reconnect handled there.
        setConnected(false)
      }

      ws.onmessage = e => {
        if (cancelled) return
        const msg = JSON.parse(e.data)
        if (msg.type === 'save_result') {
          setSaveStatus(msg.status === 'ok' ? `Saved: ${msg.path}` : `Error: ${msg.message}`)
          setTimeout(() => setSaveStatus(null), 3000)
        } else {
          setResult(msg)
        }
      }

      wsRef.current = ws
    }

    connect()

    return () => {
      cancelled = true
      clearTimeout(reconnectTimer)
      ws?.close()
      wsRef.current = null
    }
  }, [model, active, retryCount])

  const sendFrame = useCallback(blob => {
    if (wsRef.current?.readyState === WebSocket.OPEN) wsRef.current.send(blob)
  }, [])

  const saveFrame = useCallback(label => {
    if (wsRef.current?.readyState === WebSocket.OPEN)
      wsRef.current.send(JSON.stringify({ type: 'save_frame', label }))
  }, [])

  return { result, connected, sendFrame, saveFrame, saveStatus }
}
