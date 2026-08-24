import { fmtInt, fmtNum } from '../constants'

/** Top strip. Every figure is read from /api/stats — nothing is computed here. */
export default function KpiStrip({ stats, live }) {
  const s = stats
  const cls = s.classifier
  const tta = s.time_to_alert
  const processed = live?.detections_processed ?? s.detections_processed
  const alerts = live?.alerts ?? s.alerts.total

  return (
    <div className="kpi-strip">
      <div className="brand">
        <div className="brand-mark" />
        <div>
          <div className="brand-name">PYROSCOPE</div>
          <div className="brand-sub">Decision GIS · Ethos Engineers</div>
        </div>
      </div>

      <div className="kpis">
        <Kpi label="Sites monitored" value={fmtInt(s.sites.total)}
             sub={`${s.sites.known} known · ${s.sites.discovered_by_engine_a} found by Engine A`} />
        <Kpi label="Detections" value={fmtInt(processed)}
             sub={`${s.window.days} days · ${s.window.start.slice(0, 10)} → ${s.window.end.slice(0, 10)}`} />
        <Kpi label="Alerts · 24 h" value={fmtInt(s.alerts.last_24h_of_window)}
             tone="alarm" sub={`${fmtInt(alerts)} in window · ${fmtInt(s.alerts.open)} open`} />
        <Kpi label="Mean time to alert" value={fmtNum(tta.mean_minutes, 0)} unit="min"
             sub={`from onset, incl. revisit · n=${tta.n_incidents}`} />
        <Kpi label="Classifier precision" value={fmtNum(cls.precision * 100, 1)} unit="%"
             tone="accent" sub={`recall ${fmtNum(cls.recall * 100, 1)}% · out-of-fold`} />
        <Kpi label="False alerts" value={fmtInt(s.false_alerts_on_routine.false_alerts)}
             tone="good"
             sub={`on ${fmtInt(s.false_alerts_on_routine.routine_detections)} routine detections`} />
      </div>

      <div className="synthetic-badge"><span>SYNTHETIC DATA</span></div>
    </div>
  )
}

function Kpi({ label, value, unit, sub, tone }) {
  return (
    <div className={`kpi ${tone || ''}`}>
      <div className="micro">{label}</div>
      <div className="kpi-val num">{value}{unit && <small>{unit}</small>}</div>
      <div className="kpi-sub">{sub}</div>
    </div>
  )
}
