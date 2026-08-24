// Offline dark basemap.
//
// No tile server is contacted: the sources are the Natural Earth layers
// clipped by scripts/fetch_basemap.py and served from the bundle. There are no
// symbol layers, because text in MapLibre needs a glyph (PBF) endpoint we
// cannot ship offline — all labels are drawn by deck.gl TextLayer instead.

const B = import.meta.env.BASE_URL

/** 0.25 degree graticule over the study area. Generated, not fetched. */
function graticule(west = 84.2, south = 21.2, east = 87.3, north = 24.0, step = 0.25) {
  const features = []
  for (let lon = Math.ceil(west / step) * step; lon <= east; lon += step) {
    features.push({ type: 'Feature', properties: { major: Math.abs(lon % 1) < 1e-6 },
      geometry: { type: 'LineString', coordinates: [[lon, south], [lon, north]] } })
  }
  for (let lat = Math.ceil(south / step) * step; lat <= north; lat += step) {
    features.push({ type: 'Feature', properties: { major: Math.abs(lat % 1) < 1e-6 },
      geometry: { type: 'LineString', coordinates: [[west, lat], [east, lat]] } })
  }
  return { type: 'FeatureCollection', features }
}

const src = (name) => ({ type: 'geojson', data: `${B}basemap/${name}.geojson` })

export const darkBasemapStyle = {
  version: 8,
  name: 'PYROSCOPE Dark',
  sources: {
    graticule: { type: 'geojson', data: graticule() },
    urban: src('urban'),
    lakes: src('lakes'),
    rivers: src('rivers'),
    roads: src('roads'),
    admin1: src('admin1_lines'),
    admin0: src('admin0_lines'),
  },
  layers: [
    { id: 'bg', type: 'background',
      paint: { 'background-color': '#070b12' } },

    { id: 'urban', type: 'fill', source: 'urban',
      paint: { 'fill-color': '#101a27', 'fill-opacity': 0.85 } },
    { id: 'urban-edge', type: 'line', source: 'urban',
      paint: { 'line-color': '#1a2838', 'line-width': 0.7 } },

    { id: 'lakes', type: 'fill', source: 'lakes',
      paint: { 'fill-color': '#0a1b28', 'fill-opacity': 0.9 } },

    { id: 'graticule', type: 'line', source: 'graticule',
      paint: {
        'line-color': '#111c29',
        'line-width': ['case', ['get', 'major'], 0.9, 0.45],
        'line-opacity': ['interpolate', ['linear'], ['zoom'], 6, 0.35, 11, 0.75],
      } },

    { id: 'roads', type: 'line', source: 'roads',
      paint: {
        'line-color': '#1b2735',
        'line-width': ['interpolate', ['linear'], ['zoom'], 6, 0.4, 12, 1.8],
      } },

    { id: 'rivers', type: 'line', source: 'rivers',
      paint: {
        'line-color': '#12384f',
        'line-width': ['interpolate', ['linear'], ['zoom'], 6, 0.7, 12, 2.6],
        'line-opacity': 0.9,
      } },

    { id: 'admin1', type: 'line', source: 'admin1',
      paint: {
        'line-color': '#2b4059', 'line-width': 1.1, 'line-dasharray': [3, 2.2],
        'line-opacity': 0.95,
      } },
    { id: 'admin0', type: 'line', source: 'admin0',
      paint: { 'line-color': '#3b5673', 'line-width': 1.6 } },
  ],
}
