import { useState } from 'react'
import { useWebcam } from './hooks/useWebcam'
import { useGestureWS } from './hooks/useGestureWS'
import { VideoFeed } from './components/VideoFeed'
import { PredictionPanel } from './components/PredictionPanel'
import { Controls } from './components/Controls'
import './App.css'

export default function App() {
  const [model, setModel]           = useState('resnet18')
  const [threshold, setThreshold]   = useState(0.60)
  const [resolution, setResolution] = useState('1280x720')
  const [saveLabel, setSaveLabel]   = useState('Fist')

  const { videoRef, ready, actualSize, error } = useWebcam(resolution)
  const { result, connected, sendFrame, saveFrame, saveStatus } = useGestureWS(model, ready)

  return (
    <div className="app">
      <header className="app-header">
        <h1 className="app-title">Gesture Recognition</h1>
        {actualSize && (
          <span className="app-meta">
            Camera: {actualSize.width}×{actualSize.height}
          </span>
        )}
        {error && <span className="app-error">Camera error: {error}</span>}
      </header>

      <Controls
        model={model}         onModel={setModel}
        threshold={threshold} onThreshold={setThreshold}
        resolution={resolution} onResolution={setResolution}
        connected={connected}
        saveLabel={saveLabel} onSaveLabel={setSaveLabel}
        onSave={() => saveFrame(saveLabel)}
        saveStatus={saveStatus}
      />

      <main className="app-main">
        <VideoFeed
          videoRef={videoRef}
          ready={ready}
          result={result}
          threshold={threshold}
          sendFrame={sendFrame}
        />
      </main>

      <aside className="app-side">
        <PredictionPanel result={result} threshold={threshold} />
      </aside>
    </div>
  )
}
