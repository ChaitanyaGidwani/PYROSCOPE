// API client. Same origin in production (FastAPI serves the bundle); in dev
// Vite proxies /api and /ws through to :8000.

const j = async (url) => {
  const r = await fetch(url)
  if (!r.ok) {
    let detail = r.statusText
    try { detail = (await r.json()).detail ?? detail } catch { /* non-JSON body */ }
    throw new Error(`${r.status} ${detail}`)
  }
  return r.json()
}

export const getStats       = () => j('/api/stats')
export const getSites       = () => j('/api/sites')
export const getBookmarks   = () => j('/api/bookmarks')
export const getSpatialSql  = () => j('/api/spatial/sql')
export const getDetections  = (limit = 20000) =>
  j(`/api/detections?limit=${limit}&annotate=true`)
export const getAlerts      = (limit = 500) => j(`/api/alerts?limit=${limit}&full=true`)
export const getAlert       = (id) => j(`/api/alerts/${encodeURIComponent(id)}`)
export const getSiteSeries  = (id) => j(`/api/sites/${encodeURIComponent(id)}/series`)

export async function ackAlert(id, analyst, note = '') {
  const r = await fetch(`/api/alerts/${encodeURIComponent(id)}/ack`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ analyst, note }),
  })
  if (!r.ok) throw new Error(`${r.status} ${(await r.json()).detail ?? r.statusText}`)
  return r.json()
}

export function liveUrl({ speed, bookmark, seek, maxGap = 0.35, normal = true }) {
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:'
  const p = new URLSearchParams({ speed: String(speed), max_gap: String(maxGap),
                                  normal: String(normal) })
  if (bookmark) p.set('bookmark', bookmark)
  else if (seek) p.set('seek', seek)
  return `${proto}//${location.host}/ws/live?${p}`
}
