// Shared palette and formatters. Colours are duplicated from theme.css as RGB
// triples because deck.gl accessors need arrays, not CSS strings.

export const CLASS_COLORS = {
  flare:         [255, 138, 61],
  kiln:          [181, 123, 255],
  mine:          [255, 212, 94],
  smelter:       [255, 77, 109],
  emergent_fire: [255, 46, 99],
  unclassified:  [111, 141, 184],
  unknown:       [111, 141, 184],
}
export const CLASS_HEX = {
  flare: '#ff8a3d', kiln: '#b57bff', mine: '#ffd45e', smelter: '#ff4d6d',
  emergent_fire: '#ff2e63', unclassified: '#6f8db8', unknown: '#6f8db8',
}
export const CLASS_LABEL = {
  flare: 'Gas flare', kiln: 'Brick kiln', mine: 'Open-cast mine',
  smelter: 'Steel / smelter', emergent_fire: 'Emergent fire',
  unclassified: 'Unclassified', unknown: 'Unregistered',
}
export const SEVERITY_COLORS = {
  critical: [255, 59, 92], high: [255, 152, 56], elevated: [255, 212, 94],
}
export const SEVERITY_HEX = { critical: '#ff3b5c', high: '#ff9838', elevated: '#ffd45e' }

export const ENGINES = [
  { id: 'A', name: 'Registry', hint: 'ST-DBSCAN' },
  { id: 'B', name: 'Classifier', hint: 'LightGBM' },
  { id: 'C', name: 'Anomaly', hint: 'MAD z-score' },
]

export const colorFor = (cls) => CLASS_COLORS[cls] || CLASS_COLORS.unknown

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

export function fmtTime(iso) {
  if (!iso) return '—'
  const d = new Date(iso)
  return `${String(d.getUTCDate()).padStart(2, '0')} ${MONTHS[d.getUTCMonth()]} ` +
         `${String(d.getUTCHours()).padStart(2, '0')}:${String(d.getUTCMinutes()).padStart(2, '0')}Z`
}
export function fmtDate(iso) {
  if (!iso) return '—'
  const d = new Date(iso)
  return `${String(d.getUTCDate()).padStart(2, '0')} ${MONTHS[d.getUTCMonth()]}`
}
export function fmtNum(v, dp = 1) {
  if (v === null || v === undefined || Number.isNaN(v)) return '—'
  return Number(v).toLocaleString('en-US', {
    minimumFractionDigits: dp, maximumFractionDigits: dp })
}
export function fmtInt(v) {
  if (v === null || v === undefined) return '—'
  return Number(v).toLocaleString('en-US')
}
