import './PredictionPanel.css'

const GESTURE_EMOJI = {
  '1': '☝️', '2': '✌️', '3': '🤟', '4': '🖖', '5': '🖐️',
  Fist: '✊', Love: '🤙', Ok: '👌', 'Rock on': '🤘',
  'Thumb Up': '👍', 'Thumb down': '👎',
}

export function PredictionPanel({ result, threshold }) {
  if (!result) {
    return (
      <div className="pred-panel pred-empty">
        <span>Waiting for stream…</span>
      </div>
    )
  }

  const { label, confidence, hand_detected, frame_size, crop_size, probs, class_names } = result
  const confident = confidence >= threshold
  const emoji = GESTURE_EMOJI[label] ?? ''

  return (
    <div className="pred-panel">
      <div className={`pred-badge ${confident ? 'confident' : hand_detected ? 'uncertain' : 'no-hand'}`}>
        <span className="pred-emoji">{confident ? emoji : hand_detected ? '❓' : '🚫'}</span>
        <span className="pred-label">
          {confident ? label : hand_detected ? 'Uncertain' : 'No hand'}
        </span>
      </div>

      <div className="pred-conf">
        <div className="conf-bar-bg">
          <div
            className="conf-bar-fill"
            style={{
              width: `${confidence * 100}%`,
              background: confident ? 'var(--green)' : hand_detected ? 'var(--orange)' : 'var(--red)',
            }}
          />
        </div>
        <span className="conf-pct">{(confidence * 100).toFixed(1)}%</span>
      </div>

      <div className="pred-meta">
        {frame_size && <span>Frame: {frame_size[0]}×{frame_size[1]}</span>}
        {crop_size && (
          <span>
            Input: {crop_size[0]}×{crop_size[1]}
            {hand_detected ? ' (hand)' : ' (center)'}
          </span>
        )}
      </div>

      <div className="chart-title">Class probabilities</div>
      <div className="chart">
        {(class_names ?? []).map((name, i) => {
          const p = probs?.[i] ?? 0
          const isTop = name === label && p >= threshold
          const isAbove = p >= threshold
          const color = isTop ? 'var(--green)' : isAbove ? 'var(--blue)' : 'var(--border)'
          return (
            <div key={name} className="bar-row">
              <span className="bar-name">{name}</span>
              <div className="bar-track">
                <div className="bar-fill" style={{ width: `${p * 100}%`, background: color }} />
              </div>
              <span className="bar-pct">{(p * 100).toFixed(1)}%</span>
            </div>
          )
        })}
      </div>
    </div>
  )
}
