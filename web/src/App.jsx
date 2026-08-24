import { useCallback, useEffect, useMemo, useState } from 'react'
import * as api from './api'
import { colorFor } from './constants'
import { useLiveStream } from './hooks/useLiveStream'
import AlertRail from './components/AlertRail'
import DetailPanel from './components/DetailPanel'
import KpiStrip from './components/KpiStrip'
import MapView from './components/MapView'
import PlaybackBar from './components/PlaybackBar'
import Sidebar from './components/Sidebar'

const ANALYST = 'Duty Analyst'

/** GeoJSON detection feature -> the flat shape the deck.gl accessors want. */
const toPoint = (f) => ({
  id: f.id,
  position: f.geometry.coordinates,
  frp: f.properties.frp_mw,
  time: f.properties.acq_datetime,
  t: Date.parse(f.properties.acq_datetime),
  confidence: f.properties.confidence,
  satellite: f.properties.satellite,
  siteClass: f.properties.site_class || 'unknown',
  color: colorFor(f.properties.site_class || 'unknown'),
  recent: false,
})

export default function App() {
  const [boot, setBoot] = useState({ status: 'loading', error: null })
  const [stats, setStats] = useState(null)
  const [sites, setSites] = useState(null)
  const [detections, setDetections] = useState([])
  const [alerts, setAlerts] = useState([])
  const [bookmarks, setBookmarks] = useState([])

  const [layers, setLayers] = useState({
    detections: true, hexagon: false, sites: true, alerts: true, places: true,
  })
  const [classFilter, setClassFilter] = useState(new Set())
  const [engineFilter, setEngineFilter] = useState(new Set(['A', 'B', 'C']))
  const [minFrp, setMinFrp] = useState(0)
  const [railFilter, setRailFilter] = useState('all')

  const [selected, setSelected] = useState(null)
  const [detailOpen, setDetailOpen] = useState(false)
  const [focus, setFocus] = useState(null)

  const [cursor, setCursor] = useState(null)
  const [speed, setSpeed] = useState(500)
  const [playing, setPlaying] = useState(false)
  const [activeBookmark, setActiveBookmark] = useState(null)

  // ---- live stream ----------------------------------------------------
  const onAlert = useCallback((a) => {
    setAlerts((prev) => (prev.some((p) => p.alert_id === a.alert_id)
      ? prev : [a, ...prev]))
  }, [])
  const onSite = useCallback((feature) => {
    setSites((prev) => {
      if (!prev) return prev
      const rest = prev.features.filter((f) => f.id !== feature.id)
      return { ...prev, features: [...rest, feature] }
    })
  }, [])
  const onDetection = useCallback((m) => {
    const d = m.detection
    setDetections((prev) => {
      if (prev.some((p) => p.id === d.id)) return prev
      return [...prev, {
        id: d.id, position: [d.lon, d.lat], frp: d.frp_mw, time: d.acq_datetime,
        t: Date.parse(d.acq_datetime), confidence: d.confidence, satellite: d.satellite,
        siteClass: m.site_class || m.alert?.site_class || 'unknown',
        color: colorFor(m.site_class || m.alert?.site_class || 'unknown'),
        recent: true,
      }]
    })
  }, [])

  const live = useLiveStream({ onAlert, onSite, onDetection })

  // ---- boot -----------------------------------------------------------
  useEffect(() => {
    let alive = true
    Promise.all([
      api.getStats(), api.getSites(), api.getDetections(), api.getAlerts(), api.getBookmarks(),
    ]).then(([st, si, de, al, bm]) => {
      if (!alive) return
      setStats(st); setSites(si); setBookmarks(bm)
      setDetections(de.features.map(toPoint))
      setAlerts(al.alerts)
      setCursor(st.window.end)
      setBoot({ status: 'ready', error: null })
    }).catch((e) => alive && setBoot({ status: 'error', error: String(e) }))
    return () => { alive = false }
  }, [])

  // The stream drives the time cursor while it is running.
  useEffect(() => { if (live.simTime && playing) setCursor(live.simTime) }, [live.simTime, playing])
  useEffect(() => { if (live.phase === 'ended') setPlaying(false) }, [live.phase])

  // ---- derived --------------------------------------------------------
  const cursorT = cursor ? Date.parse(cursor) : Infinity
  const visibleDetections = useMemo(() => detections.filter(
    (d) => d.t <= cursorT && d.frp >= minFrp
      && (classFilter.size === 0 || classFilter.has(d.siteClass))
  ), [detections, cursorT, minFrp, classFilter])

  const visibleSites = useMemo(() => {
    if (!sites) return null
    if (classFilter.size === 0) return sites
    return { ...sites, features: sites.features.filter((f) => classFilter.has(f.properties.site_class)) }
  }, [sites, classFilter])

  const filteredAlerts = useMemo(() => alerts.filter((a) => {
    if (Date.parse(a.timestamp) > cursorT) return false
    if (railFilter === 'open' && a.ack?.acknowledged) return false
    if (railFilter === 'acknowledged' && !a.ack?.acknowledged) return false
    if (railFilter === 'critical' && a.severity !== 'critical') return false
    if (classFilter.size && a.site_class && !classFilter.has(a.site_class)) return false
    const eng = new Set(a.engines || [])
    if (![...eng].some((e) => engineFilter.has(e))) return false
    return true
  }), [alerts, cursorT, railFilter, classFilter, engineFilter])

  const mapAlerts = useMemo(() => filteredAlerts
    .filter((a) => a.lat != null && a.lon != null)
    .map((a) => ({ ...a, position: [a.lon, a.lat] })), [filteredAlerts])

  const selectedAlert = useMemo(
    () => alerts.find((a) => a.alert_id === selected) || null, [alerts, selected])

  // ---- actions --------------------------------------------------------
  const toggleClass = (c) => setClassFilter((prev) => {
    const n = new Set(prev); n.has(c) ? n.delete(c) : n.add(c); return n
  })
  const toggleEngine = (e) => setEngineFilter((prev) => {
    const n = new Set(prev)
    n.has(e) ? n.delete(e) : n.add(e)
    return n.size ? n : new Set(['A', 'B', 'C'])   // never filter everything away
  })

  const handleAck = useCallback(async (id) => {
    const res = await api.ackAlert(id, ANALYST, 'Triaged from Decision GIS console')
    setAlerts((prev) => prev.map((a) => (a.alert_id === id ? { ...a, ack: res.ack } : a)))
    setStats((s) => (s ? {
      ...s,
      alerts: { ...s.alerts, acknowledged: s.alerts.acknowledged + 1, open: Math.max(s.alerts.open - 1, 0) },
    } : s))
  }, [])

  const handleSelect = useCallback((id) => {
    setSelected(id)
    const a = alerts.find((x) => x.alert_id === id)
    if (a?.lon != null) setFocus({ center: [a.lon, a.lat], zoom: 11.6, k: id })
  }, [alerts])

  const handleInvestigate = useCallback((a) => {
    setSelected(a.alert_id); setDetailOpen(true)
    if (a.lon != null) setFocus({ center: [a.lon, a.lat], zoom: 12, k: a.alert_id })
  }, [])

  const handlePlay = useCallback(() => {
    setPlaying(true)
    live.start({ speed, seek: cursor, seekIso: cursor })
  }, [live, speed, cursor])

  const handlePause = useCallback(() => { setPlaying(false); live.stop() }, [live])

  const handleBookmark = useCallback((b) => {
    setActiveBookmark(b.name)
    setDetailOpen(false)
    setCursor(b.seek)
    setPlaying(true)
    live.start({ speed, bookmark: b.name, seekIso: b.seek })
    if (b.centroid) setFocus({ center: b.centroid, zoom: 11.6, k: b.name })
  }, [live, speed])

  useEffect(() => { if (playing) live.send({ action: 'speed', value: speed }) }, [speed])

  // ---- render ---------------------------------------------------------
  if (boot.status !== 'ready') {
    return (
      <div className="loading">
        <div className="loading-inner">
          <div className="brand-mark" style={{ margin: '0 auto 14px' }} />
          <div style={{ fontSize: 15, fontWeight: 700, letterSpacing: '.18em' }}>PYROSCOPE</div>
          <div style={{ fontSize: 11, color: 'var(--ink-faint)', marginTop: 5 }}>
            {boot.status === 'error'
              ? `Cannot reach the API — ${boot.error}`
              : 'Replaying 90 days through Engines A · B · C'}
          </div>
          {boot.status === 'loading' && <div className="loading-bar"><i /></div>}
          {boot.status === 'error' && (
            <div style={{ fontSize: 11, color: 'var(--ink-ghost)', marginTop: 12 }}>
              Start it with <code>make api</code>
            </div>
          )}
        </div>
      </div>
    )
  }

  return (
    <div className="app">
      <div className="area-kpi"><KpiStrip stats={stats} live={live.liveStats} /></div>

      <Sidebar
        layers={layers} setLayers={setLayers}
        classFilter={classFilter} toggleClass={toggleClass}
        engineFilter={engineFilter} toggleEngine={toggleEngine}
        stats={stats} sites={sites.features}
        minFrp={minFrp} setMinFrp={setMinFrp}
        counts={{ shown: visibleDetections.length, total: detections.length }}
      />

      <div className="area-map">
        <MapView
          detections={layers.detections || layers.hexagon ? visibleDetections : []}
          sites={visibleSites} alerts={mapAlerts} layers={layers}
          selectedAlert={selected} onSelectAlert={handleSelect} focus={focus}
        />

        <div className="map-overlay map-status">
          <div className="status-pill">
            <span className={`live-dot ${playing ? 'on' : ''}`} />
            {playing ? (live.phase === 'seeking' ? 'SEEKING' : `LIVE · ${speed.toLocaleString()}×`) : 'STATIC'}
          </div>
          <div className="status-pill">
            {visibleDetections.length.toLocaleString()} detections · {mapAlerts.length} alerts
          </div>
        </div>

        <div className="map-overlay map-legend">
          <div className="micro" style={{ marginBottom: 6 }}>Detection class</div>
          {['flare', 'kiln', 'mine', 'smelter', 'emergent_fire', 'unknown'].map((c) => (
            <div className="legend-row" key={c}>
              <span className="legend-swatch" style={{ background: `rgb(${colorFor(c).join(',')})` }} />
              {({ flare: 'Gas flare', kiln: 'Brick kiln', mine: 'Open-cast mine',
                  smelter: 'Steel / smelter', emergent_fire: 'Emergent fire',
                  unknown: 'Unregistered' })[c]}
            </div>
          ))}
          <div className="legend-scale">
            <span className="micro">FRP</span>
            {[3, 12, 40, 120].map((v) => (
              <span key={v} style={{
                width: 4 + Math.sqrt(v) * 1.5, height: 4 + Math.sqrt(v) * 1.5,
                borderRadius: '50%', background: '#8fa6c4', opacity: 0.75,
              }} />
            ))}
            <span className="micro">120 MW</span>
          </div>
        </div>

        {detailOpen && selectedAlert && (
          <DetailPanel alert={selectedAlert} onAck={handleAck}
                       onClose={() => setDetailOpen(false)} />
        )}
      </div>

      <AlertRail
        alerts={filteredAlerts} total={alerts.length} selected={selected}
        onSelect={handleSelect} onAck={handleAck} onInvestigate={handleInvestigate}
        filter={railFilter} setFilter={setRailFilter}
      />

      <PlaybackBar
        window={stats.window} cursor={cursor} setCursor={setCursor}
        playing={playing} onPlay={handlePlay} onPause={handlePause}
        speed={speed} setSpeed={setSpeed}
        bookmarks={bookmarks} activeBookmark={activeBookmark} onBookmark={handleBookmark}
        phase={live.phase} seekProgress={live.seekProgress}
      />
    </div>
  )
}
