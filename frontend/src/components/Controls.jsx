import './Controls.css'

const MODELS = [
  { value: 'resnet18',           label: 'ResNet-18 (98.15% test) ✓ retrained' },
  { value: 'efficientnet_b0',    label: 'EfficientNet-B0 (98.08% test)' },
  { value: 'mobilenet_v3_small', label: 'MobileNet-V3 (95.81% test)' },
  { value: 'alexnet',            label: 'AlexNet (73.33% test)' },
]

const CLASS_NAMES = ['1', '2', '3', '4', '5', 'Fist', 'Love', 'Ok', 'Rock on', 'Thumb Up', 'Thumb down']

export function Controls({
  model, onModel,
  threshold, onThreshold,
  resolution, onResolution,
  connected,
  saveLabel, onSaveLabel,
  onSave, saveStatus,
}) {
  return (
    <aside className="controls">
      <div className="ctrl-section">
        <div className={`conn-dot ${connected ? 'on' : 'off'}`} />
        <span className="conn-label">{connected ? 'Connected' : 'Disconnected'}</span>
      </div>

      <div className="ctrl-section">
        <label>Model</label>
        <select value={model} onChange={e => onModel(e.target.value)}>
          {MODELS.map(m => <option key={m.value} value={m.value}>{m.label}</option>)}
        </select>
      </div>

      <div className="ctrl-section">
        <label>Confidence threshold: {(threshold * 100).toFixed(0)}%</label>
        <input
          type="range"
          min="0.30" max="0.95" step="0.05"
          value={threshold}
          onChange={e => onThreshold(parseFloat(e.target.value))}
        />
      </div>

      <div className="ctrl-section">
        <label>Camera resolution</label>
        <select value={resolution} onChange={e => onResolution(e.target.value)}>
          <option value="1280x720">1280 × 720 (HD)</option>
          <option value="1920x1080">1920 × 1080 (Full HD)</option>
          <option value="640x480">640 × 480</option>
        </select>
      </div>

      <div className="ctrl-divider" />

      <div className="ctrl-section">
        <label>Save frame as</label>
        <select value={saveLabel} onChange={e => onSaveLabel(e.target.value)}>
          {CLASS_NAMES.map(c => <option key={c} value={c}>{c}</option>)}
          <option value="No gesture">No gesture</option>
        </select>
        <button
          className="btn-save"
          onClick={onSave}
          disabled={!connected}
        >
          Save frame
        </button>
        {saveStatus && <p className="save-status">{saveStatus}</p>}
      </div>
    </aside>
  )
}
