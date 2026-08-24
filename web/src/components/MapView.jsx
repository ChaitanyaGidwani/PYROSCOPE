import { useEffect, useMemo, useRef, useState } from 'react'
import maplibregl from 'maplibre-gl'
import 'maplibre-gl/dist/maplibre-gl.css'
import { MapboxOverlay } from '@deck.gl/mapbox'
import { GeoJsonLayer, ScatterplotLayer, TextLayer } from '@deck.gl/layers'
import { HexagonLayer } from '@deck.gl/aggregation-layers'
import { darkBasemapStyle } from '../basemapStyle'
import { CLASS_HEX, CLASS_LABEL, colorFor, fmtNum, fmtTime, SEVERITY_COLORS } from '../constants'

const INITIAL_VIEW = { center: [85.78, 22.56], zoom: 8.45, pitch: 0, bearing: 0 }

export default function MapView({
  detections, sites, alerts, layers, selectedAlert, onSelectAlert, focus,
}) {
  const container = useRef(null)
  const mapRef = useRef(null)
  const overlayRef = useRef(null)
  const [tooltip, setTooltip] = useState(null)
  const [pulse, setPulse] = useState(0)
  const [ready, setReady] = useState(false)

  // ---- map init (once) ------------------------------------------------
  useEffect(() => {
    const map = new maplibregl.Map({
      container: container.current,
      style: darkBasemapStyle,
      ...INITIAL_VIEW,
      attributionControl: { compact: true, customAttribution: 'Natural Earth (public domain) · SYNTHETIC data' },
      maxZoom: 14, minZoom: 5,
    })
    map.addControl(new maplibregl.NavigationControl({ showCompass: true }), 'top-left')
    map.addControl(new maplibregl.ScaleControl({ maxWidth: 110, unit: 'metric' }), 'bottom-right')
    const overlay = new MapboxOverlay({ interleaved: false, layers: [] })
    map.addControl(overlay)
    mapRef.current = map
    overlayRef.current = overlay
    map.on('load', () => setReady(true))
    return () => { map.remove(); mapRef.current = null; overlayRef.current = null }
  }, [])

  // ---- alert pulse ----------------------------------------------------
  useEffect(() => {
    if (!layers.alerts) return undefined
    let raf
    const tick = () => { setPulse(performance.now() / 1000); raf = requestAnimationFrame(tick) }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [layers.alerts])

  // ---- fly to a focus target -----------------------------------------
  useEffect(() => {
    if (!focus || !mapRef.current) return
    mapRef.current.flyTo({
      center: focus.center, zoom: focus.zoom ?? 11.4, duration: 1400, essential: true,
    })
  }, [focus])

  // ---- pitch follows the 3-D density layer ---------------------------
  useEffect(() => {
    if (!mapRef.current || !ready) return
    mapRef.current.easeTo({ pitch: layers.hexagon ? 48 : 0, duration: 900 })
  }, [layers.hexagon, ready])

  // ---- deck layers ----------------------------------------------------
  const deckLayers = useMemo(() => {
    const out = []

    if (layers.sites && sites?.features?.length) {
      out.push(new GeoJsonLayer({
        id: 'sites',
        data: sites,
        stroked: true, filled: true, extruded: false,
        pointType: 'circle',
        getFillColor: (f) => [...colorFor(f.properties.site_class), 26],
        getLineColor: (f) => [...colorFor(f.properties.site_class), 235],
        getLineWidth: 2.2, lineWidthUnits: 'pixels',
        getPointRadius: 520, pointRadiusUnits: 'meters',
        pointRadiusMinPixels: 5,
        pickable: true,
        onHover: ({ object, x, y }) => setTooltip(object ? {
          x, y, kind: 'site', p: object.properties } : null),
      }))
      out.push(new TextLayer({
        id: 'site-labels',
        data: sites.features,
        getPosition: (f) => f.properties.centroid,
        getText: (f) => f.properties.site_id,
        getSize: 11, sizeUnits: 'pixels',
        getColor: (f) => [...colorFor(f.properties.site_class), 245],
        getPixelOffset: [0, -16],
        fontFamily: 'ui-monospace, SFMono-Regular, Menlo, monospace',
        fontWeight: 700,
        outlineWidth: 3, outlineColor: [5, 8, 14, 235],
        fontSettings: { sdf: true, buffer: 6 },
        characterSet: 'auto',
        background: false,
      }))
    }

    if (layers.hexagon && detections.length) {
      out.push(new HexagonLayer({
        id: 'density',
        data: detections,
        getPosition: (d) => d.position,
        getElevationWeight: (d) => d.frp,
        elevationAggregation: 'SUM',
        getColorWeight: (d) => d.frp,
        colorAggregation: 'SUM',
        radius: 1100, coverage: 0.86,
        elevationScale: 26,
        extruded: true,
        opacity: 0.5,
        colorRange: [
          [24, 52, 84], [30, 96, 128], [60, 160, 160],
          [214, 176, 84], [246, 124, 56], [255, 52, 84],
        ],
        material: { ambient: 0.55, diffuse: 0.6, shininess: 24, specularColor: [80, 110, 150] },
        pickable: false,
      }))
    }

    if (layers.detections && detections.length) {
      out.push(new ScatterplotLayer({
        id: 'detections',
        data: detections,
        getPosition: (d) => d.position,
        // sqrt keeps a 140 MW blowout visible without swallowing the map;
        // the floor is what makes a 2 MW ag fire readable at corridor zoom.
        getRadius: (d) => 240 + Math.sqrt(Math.max(d.frp, 0.3)) * 210,
        radiusUnits: 'meters',
        radiusMinPixels: 2.8, radiusMaxPixels: 40,
        getFillColor: (d) => [...d.color, d.recent ? 245 : 186],
        stroked: false,
        pickable: true,
        onHover: ({ object, x, y }) => setTooltip(object ? {
          x, y, kind: 'detection', d: object } : null),
      }))
    }

    if (layers.alerts && alerts.length) {
      const wave = 0.5 + 0.5 * Math.sin(pulse * 2.1)
      out.push(new ScatterplotLayer({
        id: 'alert-pulse',
        data: alerts,
        getPosition: (a) => a.position,
        getRadius: 900,
        radiusUnits: 'meters',
        radiusScale: 1 + wave * 1.5,
        getFillColor: (a) => [...(SEVERITY_COLORS[a.severity] || SEVERITY_COLORS.elevated),
                              Math.round(52 * (1 - wave))],
        stroked: true,
        getLineColor: (a) => [...(SEVERITY_COLORS[a.severity] || SEVERITY_COLORS.elevated),
                              Math.round(200 * (1 - wave * 0.75))],
        getLineWidth: 1.6, lineWidthUnits: 'pixels',
        radiusMaxPixels: 62,
        pickable: false,
        updateTriggers: { getFillColor: wave, getLineColor: wave },
      }))
      out.push(new ScatterplotLayer({
        id: 'alert-core',
        data: alerts,
        getPosition: (a) => a.position,
        getRadius: (a) => (a.alert_id === selectedAlert ? 520 : 330),
        radiusUnits: 'meters',
        radiusMinPixels: 4, radiusMaxPixels: 16,
        getFillColor: (a) => SEVERITY_COLORS[a.severity] || SEVERITY_COLORS.elevated,
        stroked: true,
        getLineColor: (a) => (a.alert_id === selectedAlert ? [255, 255, 255, 255] : [8, 12, 20, 220]),
        getLineWidth: 2, lineWidthUnits: 'pixels',
        pickable: true,
        onClick: ({ object }) => object && onSelectAlert(object.alert_id),
        onHover: ({ object, x, y }) => setTooltip(object ? { x, y, kind: 'alert', a: object } : null),
        updateTriggers: { getRadius: selectedAlert, getLineColor: selectedAlert },
      }))
    }

    if (layers.places && layers.sites) {
      out.push(new TextLayer({
        id: 'places',
        data: PLACES,
        getPosition: (d) => d.c,
        getText: (d) => d.n.toUpperCase(),
        getSize: 10.5, sizeUnits: 'pixels',
        getColor: [128, 152, 182, 210],
        fontFamily: '-apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif',
        fontWeight: 600,
        outlineWidth: 3, outlineColor: [5, 8, 14, 210],
        fontSettings: { sdf: true, buffer: 6 },
        characterSet: 'auto',
      }))
    }
    return out
  }, [detections, sites, alerts, layers, pulse, selectedAlert, onSelectAlert])

  useEffect(() => { overlayRef.current?.setProps({ layers: deckLayers }) }, [deckLayers])

  return (
    <div className="map-root">
      <div ref={container} style={{ position: 'absolute', inset: 0 }} />
      {tooltip && <MapTooltip {...tooltip} />}
    </div>
  )
}

// Place labels come from the clipped Natural Earth `places` layer; hard-coding
// the five that survive the clip avoids a second fetch for 1 KB of data.
const PLACES = [
  { n: 'Jamshedpur', c: [86.1833, 22.8] },
  { n: 'Ranchi', c: [85.3333, 23.35] },
  { n: 'Raurkela', c: [84.8833, 22.2333] },
  { n: 'Chaibasa', c: [85.8, 22.55] },
]

function MapTooltip({ x, y, kind, d, p, a }) {
  const style = { left: x + 14, top: y + 12 }
  if (kind === 'site') return (
    <div className="map-tooltip" style={style}>
      <div style={{ fontWeight: 700, marginBottom: 3 }}>{p.name || p.site_id}</div>
      <div style={{ color: CLASS_HEX[p.site_class], fontSize: 10, letterSpacing: '.06em',
                    textTransform: 'uppercase', marginBottom: 5 }}>
        {CLASS_LABEL[p.site_class] || p.site_class} · {p.source}
      </div>
      <div className="num" style={{ fontSize: 10.5, color: '#9db0c8' }}>
        baseline {fmtNum(p.baseline_frp_median)} ± {fmtNum(p.baseline_frp_mad, 2)} MW<br />
        {p.detection_count} detections
      </div>
    </div>
  )
  if (kind === 'alert') return (
    <div className="map-tooltip" style={style}>
      <div style={{ fontWeight: 700, marginBottom: 3 }}>{a.site_id} · {a.severity}</div>
      <div className="num" style={{ fontSize: 10.5, color: '#9db0c8' }}>
        {fmtTime(a.timestamp)} · {fmtNum(a.frp_mw)} MW
      </div>
    </div>
  )
  return (
    <div className="map-tooltip" style={style}>
      <div className="num" style={{ fontWeight: 700 }}>{fmtNum(d.frp)} MW</div>
      <div className="num" style={{ fontSize: 10.5, color: '#9db0c8' }}>
        {fmtTime(d.time)} · {d.confidence} · {d.satellite}
      </div>
    </div>
  )
}
