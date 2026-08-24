import { useEffect, useState } from 'react'
import { getSiteSeries } from '../api'
import { CLASS_HEX, CLASS_LABEL, fmtNum, fmtTime } from '../constants'
import { FeatureBars, FrpChart, SparkChart } from './Charts'

/** Turn a router audit `path` token into a human step for the stepper. */
function describeStep(token, alert) {
  const v = alert.values_observed || {}
  const t = alert.thresholds_applied || {}
  const [head, arg] = token.split(':')
  switch (head) {
    case 'hotspot_ingested':
      return { label: 'FIRMS hotspot ingested',
               detail: `${fmtNum(v.frp_mw)} MW · TI4 ${fmtNum(v.brightness_ti4, 1)} K · ${v.confidence}` }
    case 'site_match':
      return { label: `Within ${t.site_radius_m} m of known site ${arg}`,
               detail: `distance ${fmtNum(v.dist_to_site_m, 0)} m`, hit: true }
    case 'inherit_class':
      return { label: `Inherited site class · ${CLASS_LABEL[arg] || arg}`, detail: arg }
    case 'engine_c_trigger':
      return { label: `Engine C — ${arg === 'both' ? 'z-score and centroid drift' : arg.replace('_', ' ')} exceeded`,
               detail: `z ${fmtNum(v.z_score, 1)} / ${t.z_score} · drift ${fmtNum(v.drift_m, 0)} m / ${t.drift_m} m`,
               hit: true }
    case 'engine_c_within_baseline':
      return { label: 'Engine C — within baseline',
               detail: `z ${fmtNum(v.z_score, 1)} below ${t.z_score}` }
    case 'engine_c_baseline_warmup':
      return { label: 'Engine C — verdict withheld', detail: `only ${v.baseline_n} baseline observations` }
    case 'engine_b_accident':
      return { label: 'Engine B — classified industrial accident',
               detail: `probability ${fmtNum(v.classifier_probability, 2)}`, terminal: true }
    case 'engine_b_routine':
      return { label: 'Engine B — classified routine',
               detail: `probability ${fmtNum(v.classifier_probability, 2)}` }
    case 'engine_a_cluster_formed':
      return { label: 'Engine A — ST-DBSCAN cluster formed',
               detail: `${v.cluster_size} detections ≥ minPts ${t.min_pts}`, hit: true }
    case 'engine_a_below_minpts':
      return { label: 'Engine A — below minPts',
               detail: `${v.cluster_size} detection(s) < ${t.min_pts}` }
    case 'registry_add':
      return { label: `Registered new site ${arg}`,
               detail: `class ${v.new_site_class} · baseline ${fmtNum(v.baseline_median_frp)} MW`, terminal: true }
    case 'registry_reclassified':
      return { label: 'Registry reclassified', detail: arg }
    default:
      if (head.startsWith('no_site_within'))
        return { label: `No known site within ${t.site_radius_m} m`,
                 detail: `nearest ${fmtNum(v.dist_nearest_site_m, 0)} m away` }
      return { label: token.replace(/_/g, ' '), detail: '' }
  }
}

export default function DetailPanel({ alert, onClose, onAck }) {
  const [detail, setDetail] = useState(null)
  const [err, setErr] = useState(null)

  useEffect(() => {
    let live = true
    setDetail(null); setErr(null)
    const sid = alert.site_id
    if (!sid) { setErr('This detection was not attributed to a site.'); return undefined }
    getSiteSeries(sid).then((d) => live && setDetail(d)).catch((e) => live && setErr(String(e)))
    return () => { live = false }
  }, [alert.alert_id, alert.site_id])

  const steps = (alert.path || []).map((p) => ({ token: p, ...describeStep(p, alert) }))
  const engineB = (alert.engine_calls || []).find((c) => c.engine === 'B')?.result
  const so2Peak = detail?.so2?.length ? Math.max(...detail.so2.map((d) => d.z_score)) : null
  const acked = alert.ack?.acknowledged

  return (
    <div className="detail">
      <div className="detail-head">
        <span className={`sev-chip ${alert.severity}`} style={{ marginTop: 3 }}>{alert.severity}</span>
        <div style={{ flex: 1, minWidth: 0 }}>
          <div style={{ fontSize: 17, fontWeight: 680, marginBottom: 2 }}>
            {detail?.site?.name || alert.site_id || 'Unregistered thermal source'}
          </div>
          <div style={{ fontSize: 11, color: 'var(--ink-faint)' }}>
            <span style={{ color: CLASS_HEX[alert.site_class] }}>
              {CLASS_LABEL[alert.site_class] || alert.site_class}
            </span>
            {' · '}{alert.alert_id}{' · '}{fmtTime(alert.timestamp)}
            {' · '}{alert.severity_basis}
          </div>
        </div>
        <div style={{ display: 'flex', gap: 7 }}>
          <button className={`btn ${acked ? 'acked' : 'primary'}`}
                  disabled={acked} onClick={() => onAck(alert.alert_id)}>
            {acked ? `Acknowledged · ${alert.ack.analyst}` : 'Acknowledge'}
          </button>
          <button className="btn" onClick={onClose}>Close</button>
        </div>
      </div>

      <div className="detail-body">
        <div className="detail-grid">
          <div>
            <div className="card">
              <div className="card-title">FRP history · {alert.site_id}</div>
              <div className="card-sub">
                Baseline band is median ± MAD over {detail?.baseline?.n ?? '—'} observations.
                Dashed red is the FRP at which the z-score reaches its threshold.
                Yellow marks this alert.
              </div>
              {detail
                ? <FrpChart series={detail.series} baseline={detail.baseline}
                            thresholds={alert.thresholds_applied} markAt={alert.timestamp} />
                : <div className="empty-hint">{err || 'Loading site history…'}</div>}
              {detail && (
                <div style={{ display: 'flex', gap: 18, marginTop: 10, flexWrap: 'wrap' }}>
                  <Legend color="#35d6f2" label={`median ${fmtNum(detail.baseline.median)} MW`} />
                  <Legend color="#35d6f2" label={`MAD ${fmtNum(detail.baseline.mad, 2)} MW`} faded />
                  <Legend color="#ff3b5c" label={`${detail.alerts.length} alerts at this site`} />
                  <Legend color="#8fa6c4" label={`${detail.series.length} detections`} faded />
                </div>
              )}
            </div>

            <div className="card">
              <div className="card-title">Classifier attribution · Engine B</div>
              <div className="card-sub">
                P(accident) = {fmtNum(alert.classifier_probability, 3)} against a decision
                threshold of {fmtNum(engineB?.threshold, 2)}.
              </div>
              <FeatureBars features={alert.top_features} />
            </div>
          </div>

          <div>
            <div className="card">
              <div className="card-title">Audit trail</div>
              <div className="card-sub">The exact path this detection took through the flowchart.</div>
              <div className="stepper">
                {steps.map((s, i) => (
                  <div key={i} className={`step ${s.hit ? 'hit' : ''} ${s.terminal ? 'terminal' : ''}`}>
                    <span className="step-dot">{i + 1}</span>
                    <div className="step-label">{s.label}</div>
                    {s.detail && <div className="step-detail">{s.detail}</div>}
                  </div>
                ))}
                <div className="step terminal">
                  <span className="step-dot">✓</span>
                  <div className="step-label" style={{ color: 'var(--sev-critical)' }}>
                    {alert.outcome === 'ALERT' ? 'ALERT DISPATCHED' : alert.outcome}
                  </div>
                  <div className="step-detail">analyst queue · audit recorded</div>
                </div>
              </div>
            </div>

            <div className="card">
              <div className="card-title">Co-signals</div>
              <div className="card-sub">Independent sensors over the same ground.</div>
              <div className="cosig">
                <div>
                  <div className="micro" style={{ marginBottom: 4 }}>
                    Sentinel-5P · SO₂ column anomaly (z)
                    {so2Peak !== null && <span className="tag" style={{ marginLeft: 8 }}>
                      peak {fmtNum(so2Peak, 1)}</span>}
                  </div>
                  {detail
                    ? <SparkChart points={detail.so2} valueKey="z_score" color="#ff9838"
                                  threshold={3} markAt={alert.timestamp.slice(0, 10)} />
                    : <div className="empty-hint">Loading…</div>}
                </div>
                <div>
                  <div className="micro" style={{ marginBottom: 4 }}>
                    Sentinel-2 · SWIR hotspot index (NHI)
                  </div>
                  {detail
                    ? <SparkChart points={detail.swir} valueKey="nhi_swir" color="#b57bff"
                                  invalidKey="valid" markAt={alert.timestamp.slice(0, 10)} />
                    : <div className="empty-hint">Loading…</div>}
                  <div style={{ fontSize: 10, color: 'var(--ink-ghost)', marginTop: 4 }}>
                    Hollow points are cloud-masked scenes — absence of imagery, not absence of heat.
                  </div>
                </div>
              </div>
            </div>

            <div className="card">
              <div className="card-title">Observed values</div>
              <dl style={{ margin: 0 }}>
                {Object.entries(alert.values_observed || {})
                  .filter(([, v]) => v !== null && v !== undefined && v !== '')
                  .map(([k, v]) => (
                    <div className="kv" key={k}>
                      <dt>{k.replace(/_/g, ' ')}</dt>
                      <dd>{typeof v === 'number' ? fmtNum(v, Math.abs(v) < 10 ? 2 : 1) : String(v)}</dd>
                    </div>
                  ))}
              </dl>
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}

function Legend({ color, label, faded }) {
  return (
    <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontSize: 10.5,
                   color: 'var(--ink-faint)' }}>
      <span style={{ width: 9, height: 9, borderRadius: 2, background: color,
                     opacity: faded ? 0.35 : 1 }} />
      {label}
    </span>
  )
}
