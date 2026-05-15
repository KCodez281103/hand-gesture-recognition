import { useEffect, useRef, useState } from 'react'

const RESOLUTIONS = {
  '1280x720':  { width: { ideal: 1280 }, height: { ideal: 720 } },
  '1920x1080': { width: { ideal: 1920 }, height: { ideal: 1080 } },
  '640x480':   { width: { ideal: 640 },  height: { ideal: 480 } },
}

export function useWebcam(resolutionKey) {
  const videoRef = useRef(null)
  const [ready, setReady] = useState(false)
  const [actualSize, setActualSize] = useState(null)
  const [error, setError] = useState(null)

  useEffect(() => {
    let stream = null
    setReady(false)
    setError(null)

    const constraints = {
      video: { facingMode: 'user', ...(RESOLUTIONS[resolutionKey] ?? {}) },
      audio: false,
    }

    navigator.mediaDevices.getUserMedia(constraints)
      .then(s => {
        stream = s
        if (!videoRef.current) return
        videoRef.current.srcObject = s
        videoRef.current.onloadedmetadata = () => {
          videoRef.current.play()
          const track = s.getVideoTracks()[0]
          const { width, height } = track.getSettings()
          setActualSize({ width, height })
          setReady(true)
        }
      })
      .catch(err => setError(err.message))

    return () => {
      if (stream) stream.getTracks().forEach(t => t.stop())
      setReady(false)
    }
  }, [resolutionKey])

  return { videoRef, ready, actualSize, error }
}
