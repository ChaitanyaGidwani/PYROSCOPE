import { fmtTime } from '../constants'

const SPEEDS = [100, 500, 2000, 10000, 50000]

export default function PlaybackBar({
  window: win, cursor, setCursor, playing, onPlay, onPause, speed, setSpeed,
  bookmarks, activeBookmark, onBookmark, phase, seekProgress,
}) {
  const t0 = Date.parse(win.start)
  const t1 = Date.parse(win.end)
  const cur = cursor ? Date.parse(cursor) : t1
  const pct = Math.max(0, Math.min(1, (cur - t0) / (t1 - t0)))

  const seeking = phase === 'seeking'
  const label = seeking && seekProgress
    ? `Warming baselines… ${seekProgress.done}/${seekProgress.total}`
    : fmtTime(new Date(cur).toISOString())

  return (
    <div className="playbar area-play">
      <div className="transport">
        <button className={`icon-btn ${playing ? '' : 'play'}`}
                onClick={playing ? onPause : onPlay}
                title={playing ? 'Pause replay' : 'Play replay'}>
          {playing ? <PauseIcon /> : <PlayIcon />}
        </button>
        <select className="speed-sel" value={speed}
                onChange={(e) => setSpeed(Number(e.target.value))} title="Replay speed">
          {SPEEDS.map((s) => <option key={s} value={s}>{s.toLocaleString()}×</option>)}
        </select>
      </div>

      <div className="scrub">
        <div className="scrub-track">
          <div className="scrub-rail">
            <div className="scrub-fill" style={{ width: `${pct * 100}%` }} />
          </div>
          {bookmarks.filter((b) => b.onset).map((b) => {
            const p = (Date.parse(b.onset) - t0) / (t1 - t0)
            return <span key={b.name} className="scrub-mark"
                         style={{ left: `${p * 100}%`, background: 'var(--sev-high)' }}
                         title={b.label} />
          })}
          <input className="scrub-input" type="range" min={t0} max={t1} step={3600000}
                 value={cur} disabled={seeking}
                 onChange={(e) => setCursor(new Date(Number(e.target.value)).toISOString())} />
        </div>
        <div className="scrub-labels">
          <span>{fmtTime(win.start)}</span>
          <span style={{ color: seeking ? 'var(--sev-elevated)' : 'var(--accent)', fontWeight: 600 }}>
            {label}
          </span>
          <span>{fmtTime(win.end)}</span>
        </div>
      </div>

      <div className="bookmarks">
        {bookmarks.filter((b) => b.incident_id).map((b) => (
          <button key={b.name}
                  className={`bm-btn ${activeBookmark === b.name ? 'on' : ''}`}
                  onClick={() => onBookmark(b)}
                  title={b.description}>
            <span className="bm-dot" style={{ background: 'var(--sev-high)' }} />
            {b.label}
          </button>
        ))}
      </div>
    </div>
  )
}

const PlayIcon = () => (
  <svg width="13" height="13" viewBox="0 0 12 12" fill="currentColor"><path d="M3 1.5v9l7-4.5z" /></svg>
)
const PauseIcon = () => (
  <svg width="13" height="13" viewBox="0 0 12 12" fill="currentColor">
    <rect x="2.5" y="1.5" width="2.8" height="9" rx="0.7" />
    <rect x="6.7" y="1.5" width="2.8" height="9" rx="0.7" />
  </svg>
)
