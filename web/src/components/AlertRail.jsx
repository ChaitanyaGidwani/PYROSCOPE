import { CLASS_HEX, CLASS_LABEL, fmtNum, fmtTime } from '../constants'

export default function AlertRail({
  alerts, total, selected, onSelect, onAck, onInvestigate, filter, setFilter,
}) {
  return (
    <div className="rail area-rail">
      <div className="rail-head">
        <div>
          <div className="section-title">Alert queue</div>
          <div style={{ fontSize: 10, color: 'var(--ink-ghost)' }}>newest first · analyst triage</div>
        </div>
        <div className="num" style={{ fontSize: 19, fontWeight: 650,
                                      color: alerts.length ? 'var(--sev-critical)' : 'var(--ink-ghost)' }}>
          {alerts.length}
          {alerts.length !== total && <span style={{ fontSize: 11, color: 'var(--ink-ghost)' }}> /{total}</span>}
        </div>
      </div>

      <div className="rail-filter">
        {['all', 'open', 'critical', 'acknowledged'].map((f) => (
          <button key={f} className={filter === f ? 'on' : ''} onClick={() => setFilter(f)}>
            {f[0].toUpperCase() + f.slice(1)}
          </button>
        ))}
      </div>

      <div className="panel-scroll">
        {alerts.map((a) => (
          <AlertCard key={a.alert_id} a={a} selected={selected === a.alert_id}
                     onSelect={onSelect} onAck={onAck} onInvestigate={onInvestigate} />
        ))}
        {!alerts.length && (
          <div className="empty-hint" style={{ padding: '18px 15px' }}>
            No alerts match this filter. Widen the engine or severity filter.
          </div>
        )}
      </div>
    </div>
  )
}

function AlertCard({ a, selected, onSelect, onAck, onInvestigate }) {
  const acked = a.ack?.acknowledged
  const t = a.thresholds_applied || {}
  const engines = new Set((a.engines || []))

  return (
    <div className={`alert-card sev-${a.severity} ${selected ? 'selected' : ''} ${acked ? 'acked' : ''}`}
         onClick={() => onSelect(a.alert_id)}>
      <div className="ac-top">
        <span className={`sev-chip ${a.severity}`}>{a.severity}</span>
        <div className="ebadges">
          {['A', 'B', 'C'].map((e) => (
            <span key={e}
                  className={`ebadge ${engines.has(e) ? (e === 'B' ? 'fired' : 'on') : ''}`}
                  title={engines.has(e) ? `Engine ${e} ran` : `Engine ${e} not called`}>{e}</span>
          ))}
        </div>
        <span className="ac-time">{fmtTime(a.timestamp)}</span>
      </div>

      <div className="ac-site">{a.site_id || 'Unregistered source'}</div>
      <div className="ac-class" style={{ color: CLASS_HEX[a.site_class] }}>
        {CLASS_LABEL[a.site_class] || a.site_class || '—'} · {a.severity_basis}
      </div>

      <div className="ac-reason">{a.reason}</div>

      <div className="ac-metrics">
        <Metric label="FRP" val={`${fmtNum(a.frp_mw)} MW`} />
        {a.z_score !== null && a.z_score !== undefined && (
          <Metric label="z-score" val={fmtNum(a.z_score, 1)} thr={`/ ${t.z_score}`}
                  over={a.z_score >= t.z_score} />
        )}
        {a.drift_m !== null && a.drift_m !== undefined && (
          <Metric label="Drift" val={`${fmtNum(a.drift_m, 0)} m`} thr={`/ ${t.drift_m}`}
                  over={a.drift_m > t.drift_m} />
        )}
        <Metric label="P(accident)" val={fmtNum(a.classifier_probability, 2)} />
      </div>

      {acked ? (
        <div className="ack-note">
          Acknowledged by {a.ack.analyst} · {fmtTime(a.ack.acknowledged_at)}
          {a.ack.note ? ` — ${a.ack.note}` : ''}
        </div>
      ) : (
        <div className="ac-actions">
          <button className="btn primary"
                  onClick={(e) => { e.stopPropagation(); onAck(a.alert_id) }}>
            Acknowledge
          </button>
          <button className="btn ghost"
                  onClick={(e) => { e.stopPropagation(); onInvestigate(a) }}>
            Investigate
          </button>
        </div>
      )}
    </div>
  )
}

function Metric({ label, val, thr, over }) {
  return (
    <div className="metric">
      <span className="metric-label">{label}</span>
      <span className={`metric-val ${over ? 'over' : ''}`}>
        {val}{thr && <span className="thr"> {thr}</span>}
      </span>
    </div>
  )
}
