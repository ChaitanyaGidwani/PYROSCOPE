import { fmtDate, fmtNum, SEVERITY_HEX } from '../constants'

const W = 720, H = 268, PAD = { l: 52, r: 16, t: 20, b: 28 }

/**
 * FRP history for one site, with the baseline band Engine C scored against.
 *
 * The dashed line is the FRP at which z would equal the threshold —
 *   frp(z=5) = median + 5 * MAD / 0.6745
 * — so the chart shows the decision boundary in the same units as the data
 * rather than making the reader convert.
 */
export function FrpChart({ series, baseline, thresholds, markAt }) {
  if (!series?.length) return <div className="empty-hint">No detections attributed to this site.</div>

  const ts = series.map((d) => Date.parse(d.t))
  const t0 = Math.min(...ts), t1 = Math.max(...ts)
  const med = baseline.median ?? 0
  const mad = baseline.mad ?? 0
  const zLine = mad > 0 ? med + (thresholds?.z_score ?? 5) * mad / 0.6745 : null

  const maxFrp = Math.max(...series.map((d) => d.frp_mw), zLine ?? 0) * 1.08
  const x = (t) => PAD.l + ((t - t0) / Math.max(t1 - t0, 1)) * (W - PAD.l - PAD.r)
  const y = (v) => H - PAD.b - (v / maxFrp) * (H - PAD.t - PAD.b)

  const line = series.map((d, i) => `${i ? 'L' : 'M'}${x(ts[i]).toFixed(1)},${y(d.frp_mw).toFixed(1)}`).join('')
  const yTicks = [0, maxFrp * 0.25, maxFrp * 0.5, maxFrp * 0.75, maxFrp]
  const nTicks = 5
  const xTicks = Array.from({ length: nTicks }, (_, i) => t0 + (i * (t1 - t0)) / (nTicks - 1))

  return (
    <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ display: 'block' }}>
      {yTicks.map((v, i) => (
        <g key={i}>
          <line x1={PAD.l} x2={W - PAD.r} y1={y(v)} y2={y(v)} stroke="#16202e" strokeWidth="1" />
          <text x={PAD.l - 7} y={y(v) + 3.5} textAnchor="end" fill="#63768f"
                fontSize="9.5" fontFamily="ui-monospace, Menlo, monospace">{fmtNum(v, 0)}</text>
        </g>
      ))}

      {/* baseline median ± MAD */}
      {mad > 0 && (
        <rect x={PAD.l} y={y(med + mad)} width={W - PAD.l - PAD.r}
              height={Math.max(y(med - mad) - y(med + mad), 1)}
              fill="#35d6f2" opacity="0.11" />
      )}
      <line x1={PAD.l} x2={W - PAD.r} y1={y(med)} y2={y(med)}
            stroke="#35d6f2" strokeWidth="1.2" strokeDasharray="1 0" opacity="0.65" />

      {zLine !== null && zLine < maxFrp && (
        <>
          <line x1={PAD.l} x2={W - PAD.r} y1={y(zLine)} y2={y(zLine)}
                stroke="#ff3b5c" strokeWidth="1.1" strokeDasharray="5 3" opacity="0.8" />
          <text x={W - PAD.r} y={y(zLine) - 5} textAnchor="end" fill="#ff3b5c" fontSize="9.5"
                fontFamily="ui-monospace, Menlo, monospace">
            z = {thresholds?.z_score ?? 5} at {fmtNum(zLine, 0)} MW
          </text>
        </>
      )}

      <path d={line} fill="none" stroke="#6f8db8" strokeWidth="1.1" opacity="0.75" />

      {series.map((d, i) => {
        const isAlert = d.outcome === 'ALERT'
        return <circle key={d.detection_id} cx={x(ts[i])} cy={y(d.frp_mw)}
                       r={isAlert ? 3.1 : 1.7}
                       fill={isAlert ? SEVERITY_HEX.critical : '#8fa6c4'}
                       opacity={isAlert ? 1 : 0.62} />
      })}

      {markAt && (
        <g>
          <line x1={x(Date.parse(markAt))} x2={x(Date.parse(markAt))} y1={PAD.t} y2={H - PAD.b}
                stroke="#ffd45e" strokeWidth="1.4" strokeDasharray="3 2" />
          <circle cx={x(Date.parse(markAt))} cy={PAD.t} r="3" fill="#ffd45e" />
        </g>
      )}

      <line x1={PAD.l} x2={W - PAD.r} y1={H - PAD.b} y2={H - PAD.b} stroke="#1d2a3c" />
      {xTicks.map((t, i) => (
        <text key={i} x={x(t)} y={H - PAD.b + 14}
              textAnchor={i === 0 ? 'start' : i === nTicks - 1 ? 'end' : 'middle'}
              fill="#63768f" fontSize="9.5" fontFamily="ui-monospace, Menlo, monospace">
          {fmtDate(new Date(t).toISOString())}
        </text>
      ))}
    </svg>
  )
}

/** Compact co-signal sparkline with an optional threshold rule. */
export function SparkChart({ points, valueKey, color = '#35d6f2', threshold, unit = '',
                             invalidKey, markAt, height = 104 }) {
  if (!points?.length) return <div className="empty-hint">No data for this location.</div>
  const w = 340, pad = { l: 40, r: 10, t: 10, b: 16 }
  const ts = points.map((p) => Date.parse(p.date))
  const t0 = Math.min(...ts), t1 = Math.max(...ts)
  const vals = points.map((p) => p[valueKey])
  const vmax = Math.max(...vals, threshold ?? -Infinity) * 1.12 || 1
  const vmin = Math.min(...vals, 0)
  const x = (t) => pad.l + ((t - t0) / Math.max(t1 - t0, 1)) * (w - pad.l - pad.r)
  const y = (v) => height - pad.b - ((v - vmin) / (vmax - vmin || 1)) * (height - pad.t - pad.b)

  const valid = points.map((p, i) => ({ p, i, ok: invalidKey ? p[invalidKey] : true }))
  const path = points.map((p, i) => `${i ? 'L' : 'M'}${x(ts[i]).toFixed(1)},${y(p[valueKey]).toFixed(1)}`).join('')

  return (
    <svg viewBox={`0 0 ${w} ${height}`} width="100%" style={{ display: 'block' }}>
      <line x1={pad.l} x2={w - pad.r} y1={y(vmin)} y2={y(vmin)} stroke="#16202e" />
      <text x={pad.l - 6} y={y(vmax) + 4} textAnchor="end" fill="#63768f" fontSize="9"
            fontFamily="ui-monospace, Menlo, monospace">{fmtNum(vmax, vmax < 1 ? 3 : 1)}{unit}</text>
      <text x={pad.l - 6} y={y(vmin) + 3} textAnchor="end" fill="#63768f" fontSize="9"
            fontFamily="ui-monospace, Menlo, monospace">{fmtNum(vmin, vmin < 1 ? 3 : 1)}</text>

      {threshold !== undefined && threshold !== null && (
        <line x1={pad.l} x2={w - pad.r} y1={y(threshold)} y2={y(threshold)}
              stroke="#ff3b5c" strokeWidth="1" strokeDasharray="4 3" opacity="0.75" />
      )}
      <path d={path} fill="none" stroke={color} strokeWidth="1.4" opacity="0.9" />
      {valid.map(({ p, i, ok }) => (
        <circle key={i} cx={x(ts[i])} cy={y(p[valueKey])} r={ok ? 2.3 : 1.6}
                fill={ok ? color : 'transparent'} stroke={ok ? 'none' : '#3f5068'} strokeWidth="1" />
      ))}
      {markAt && (
        <line x1={x(Date.parse(markAt))} x2={x(Date.parse(markAt))} y1={pad.t} y2={height - pad.b}
              stroke="#ffd45e" strokeWidth="1.2" strokeDasharray="3 2" />
      )}
    </svg>
  )
}

/** Per-prediction TreeSHAP contributions. Signed: red pushes toward accident. */
export function FeatureBars({ features }) {
  if (!features?.length) return <div className="empty-hint">No attribution recorded.</div>
  const max = Math.max(...features.map((f) => Math.abs(f.contribution))) || 1
  return (
    <div>
      {features.map((f) => {
        const w = (Math.abs(f.contribution) / max) * 100
        const pos = f.contribution >= 0
        return (
          <div className="bar-row" key={f.feature}>
            <span className="bar-name" title={f.feature}>{f.feature}</span>
            <span className="bar-track">
              <span className="bar-fill" style={{
                width: `${w}%`, left: 0,
                background: pos
                  ? 'linear-gradient(90deg, rgba(255,59,92,0.45), #ff3b5c)'
                  : 'linear-gradient(90deg, rgba(53,214,242,0.45), #35d6f2)',
              }} />
            </span>
            <span className="bar-val" style={{ color: pos ? '#ff8a9c' : '#7fd8ea' }}>
              {pos ? '+' : ''}{fmtNum(f.contribution, 2)}
            </span>
          </div>
        )
      })}
      <div style={{ fontSize: 10, color: 'var(--ink-ghost)', marginTop: 8, lineHeight: 1.5 }}>
        Exact TreeSHAP contributions for this prediction. Red pushes toward
        <em> accident</em>, cyan toward <em>routine</em>.
      </div>
    </div>
  )
}
