import { CLASS_HEX, CLASS_LABEL, ENGINES, fmtInt, fmtNum } from '../constants'

const LAYER_DEFS = [
  { id: 'detections', label: 'Detections', hint: 'scatter · r ∝ FRP' },
  { id: 'hexagon',    label: '3-D density', hint: 'hex · h ∝ Σ FRP' },
  { id: 'sites',      label: 'Site registry', hint: 'polygons' },
  { id: 'alerts',     label: 'Active alerts', hint: 'pulsing' },
  { id: 'places',     label: 'Place labels', hint: 'Natural Earth' },
]

export default function Sidebar({
  layers, setLayers, classFilter, toggleClass, engineFilter, toggleEngine,
  stats, counts, minFrp, setMinFrp, sites,
}) {
  const classes = Object.keys(CLASS_LABEL).filter(
    (c) => c !== 'unknown' && sites.some((s) => s.properties.site_class === c))

  return (
    <div className="sidebar area-side">
      <div className="panel-scroll">
        <section className="section">
          <div className="section-head">
            <span className="section-title">Map layers</span>
          </div>
          {LAYER_DEFS.map((l) => (
            <div key={l.id}
                 className={`toggle-row ${layers[l.id] ? 'active' : ''}`}
                 onClick={() => setLayers((s) => ({ ...s, [l.id]: !s[l.id] }))}>
              <span className={`switch ${layers[l.id] ? 'on' : ''}`} />
              <span className="toggle-label">{l.label}</span>
              <span className="toggle-hint">{l.hint}</span>
            </div>
          ))}
        </section>

        <section className="section">
          <div className="section-head">
            <span className="section-title">Engines</span>
            <span className="section-count">filter alerts</span>
          </div>
          <div className="engine-badges">
            {ENGINES.map((e) => (
              <button key={e.id}
                      className={`engine-toggle ${engineFilter.has(e.id) ? 'on' : ''}`}
                      onClick={() => toggleEngine(e.id)}
                      title={`Engine ${e.id} — ${e.name} (${e.hint})`}>
                <div className="e-letter">{e.id}</div>
                <div className="e-name">{e.name}</div>
              </button>
            ))}
          </div>
        </section>

        <section className="section">
          <div className="section-head">
            <span className="section-title">Site class</span>
            <span className="section-count">{classFilter.size}/{classes.length}</span>
          </div>
          <div className="chip-grid">
            {classes.map((c) => (
              <button key={c}
                      className={`chip ${classFilter.has(c) ? 'on' : ''}`}
                      style={classFilter.has(c) ? { color: CLASS_HEX[c] } : undefined}
                      onClick={() => toggleClass(c)}>
                <span className="dot" style={{ background: CLASS_HEX[c] }} />
                {CLASS_LABEL[c]}
              </button>
            ))}
          </div>
        </section>

        <section className="section">
          <div className="section-head">
            <span className="section-title">Minimum FRP</span>
            <span className="section-count num">{fmtNum(minFrp)} MW</span>
          </div>
          <input className="slider" type="range" min="0" max="60" step="1"
                 value={minFrp} onChange={(e) => setMinFrp(Number(e.target.value))} />
          <div className="kv" style={{ marginTop: 6 }}>
            <dt>Shown</dt><dd>{fmtInt(counts.shown)} / {fmtInt(counts.total)}</dd>
          </div>
        </section>

        <section className="section">
          <div className="section-head"><span className="section-title">Active thresholds</span></div>
          <dl style={{ margin: 0 }}>
            <div className="kv"><dt>Site radius</dt><dd>{stats.thresholds.site_radius_m} m</dd></div>
            <div className="kv"><dt>Anomaly z-score</dt><dd>≥ {stats.thresholds.z_score}</dd></div>
            <div className="kv"><dt>Centroid drift</dt><dd>&gt; {stats.thresholds.drift_m} m</dd></div>
            <div className="kv"><dt>ST-DBSCAN minPts</dt><dd>{stats.thresholds.min_pts}</dd></div>
            <div className="kv"><dt>Temporal eps</dt><dd>{stats.thresholds.eps_temporal_s / 3600} h</dd></div>
          </dl>
        </section>

        <section className="section">
          <div className="section-head"><span className="section-title">Engine B — measured</span></div>
          <dl style={{ margin: 0 }}>
            <div className="kv"><dt>Precision</dt><dd>{fmtNum(stats.classifier.precision, 3)}</dd></div>
            <div className="kv"><dt>Recall</dt><dd>{fmtNum(stats.classifier.recall, 3)}</dd></div>
            <div className="kv"><dt>F1</dt><dd>{fmtNum(stats.classifier.f1, 3)}</dd></div>
            <div className="kv"><dt>ROC-AUC</dt><dd>{fmtNum(stats.classifier.roc_auc, 3)}</dd></div>
          </dl>
          <p style={{ fontSize: 10, color: 'var(--ink-ghost)', lineHeight: 1.5, marginTop: 8 }}>
            Out-of-fold, leave-one-incident-out CV on synthetic replayed data.
            The shipped model saw all four incidents.
          </p>
        </section>
      </div>
    </div>
  )
}
