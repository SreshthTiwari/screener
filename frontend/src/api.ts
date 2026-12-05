export const STATIC = !!import.meta.env.VITE_STATIC
export const safeName = (s: string) => s.replace(/[^A-Za-z0-9._-]/g, '_')   // matches scripts/export_static.py
const cache: Record<string, Promise<any>> = {}
const file = (path: string) => (cache[path] ??= fetch(import.meta.env.BASE_URL + 'data/' + path).then(r => { if (!r.ok) throw new Error(`${r.status} ${path}`); return r.json() }))

/** Static (GitHub Pages) mode: map each API route to its exported JSON file. */
async function staticRoute(url: string, body: any): Promise<any> {
  const [path, qs] = url.split('?'); const parts = path.replace(/^\/api\//, '').split('/')
  const q = new URLSearchParams(qs || '')
  switch (parts[0]) {
    case 'meta': return file('meta.json')
    case 'screen': return file(`${body.market}/screen.json`)
    case 'sectors': case 'backtest': case 'optimization': case 'model': case 'monthly': return file(`${parts[1]}/${parts[0]}.json`)
    case 'stock': return file(`${parts[1]}/stock/${safeName(decodeURIComponent(parts[2]))}.json`)
    case 'curves': { const d = await file(`${parts[1]}/curves/${safeName(q.get('key')!)}.json`); return { benchmark: d.benchmark, series: d.variants[q.get('variant')!] } }
  }
  throw new Error('not available in the static build: ' + url)
}

export const post = async (url: string, body: any = {}) => {
  if (STATIC) return staticRoute(url, body)
  const r = await fetch(url, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) })
  if (!r.ok) throw new Error(`${r.status} ${await r.text()}`)
  return r.json()
}
export const get = async (url: string) => {
  if (STATIC) return staticRoute(url, {})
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
