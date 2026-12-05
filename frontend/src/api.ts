export const post = async (url: string, body: any = {}) => {
  const r = await fetch(url, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) })
  if (!r.ok) throw new Error(`${r.status} ${await r.text()}`)
  return r.json()
}
export const get = async (url: string) => {
  const r = await fetch(url)
  if (!r.ok) throw new Error(`${r.status} ${(await r.text()).slice(0, 200)}`)
  return r.json()
}
export const pct = (v: any, d = 1) => (v == null || isNaN(v) ? '–' : (v >= 0 ? '+' : '') + (v * 100).toFixed(d) + '%')
export const pctp = (v: any, d = 0) => (v == null || isNaN(v) ? '–' : (v * 100).toFixed(d) + '%')
export const num = (v: any, d = 2) => (v == null || isNaN(v) ? '–' : Number(v).toLocaleString(undefined, { maximumFractionDigits: d, minimumFractionDigits: d }))
export const cls = (v: any) => (v == null ? '' : v > 0 ? 'up' : v < 0 ? 'dn' : '')
export const SERIES = ['var(--c1)', 'var(--c2)', 'var(--c3)', 'var(--c4)', 'var(--c5)', 'var(--c6)', 'var(--c7)', 'var(--c8)']
export const HCOL = '#338ced'
