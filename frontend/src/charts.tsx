import { useEffect, useRef, useState } from 'react'
import { createChart, IChartApi, LineStyle, CrosshairMode } from 'lightweight-charts'
import { pct } from './api'

const theme = { layout: { background: { color: '#191b20' }, textColor: '#9aa1ad' }, grid: { vertLines: { color: '#23262d' }, horzLines: { color: '#23262d' } },
  rightPriceScale: { borderColor: '#2c3039' }, timeScale: { borderColor: '#2c3039' } }

/** Candlestick + volume + overlays + S/R + pivots (TradingView Lightweight Charts) */
export function CandleChart({ d, lines }: { d: any; lines: { price: number; color: string; title: string; dash?: boolean }[] }) {
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (!ref.current) return
    const chart = createChart(ref.current, { ...theme, height: 430, width: ref.current.clientWidth, crosshair: { mode: CrosshairMode.Normal } })
    const cs = chart.addCandlestickSeries({ upColor: '#0aac23', downColor: '#eb6263', borderVisible: false, wickUpColor: '#0aac23', wickDownColor: '#eb6263' })
    cs.setData(d.candles)
    const vol = chart.addHistogramSeries({ priceFormat: { type: 'volume' }, priceScaleId: 'vol' })
    chart.priceScale('vol').applyOptions({ scaleMargins: { top: 0.82, bottom: 0 } })
    vol.setData(d.candles.filter((c: any) => c.volume != null).map((c: any) => ({ time: c.time, value: c.volume, color: c.close >= c.open ? '#0aac2355' : '#eb626355' })))
    const cols: any = { EMA20: '#d28e05', SMA50: '#338ced', SMA200: '#e24d8b', 'BB upper': '#6c7380', 'BB lower': '#6c7380' }
    Object.entries(d.overlays).forEach(([k, v]: any) => {
      const s = chart.addLineSeries({ color: cols[k], lineWidth: 1, lineStyle: k.startsWith('BB') ? LineStyle.Dotted : LineStyle.Solid, priceLineVisible: false, lastValueVisible: false, title: k.startsWith('BB') ? '' : k })
      s.setData(v)
    })
    const mk = d.pivots.map((p: any) => ({ time: p.time, position: p.type === 'high' ? 'aboveBar' : 'belowBar', shape: p.type === 'high' ? 'arrowDown' : 'arrowUp', color: '#9aa1ad', text: '' }))
      .sort((a: any, b: any) => (a.time < b.time ? -1 : 1))
    cs.setMarkers(mk)
    lines.filter(l => l.price != null).forEach(l => cs.createPriceLine({ price: l.price, color: l.color, lineWidth: 1, lineStyle: l.dash ? LineStyle.Dashed : LineStyle.Solid, axisLabelVisible: true, title: l.title }))
    chart.timeScale().fitContent()
    const ro = new ResizeObserver(() => ref.current && chart.applyOptions({ width: ref.current.clientWidth }))
    ro.observe(ref.current)
    return () => { ro.disconnect(); chart.remove() }
  }, [d, lines])
  return <div ref={ref} />
}

/** Generic multi-series line chart with crosshair tooltip. */
export function LineChart({ series, height = 240, area = false, fmt = (v: number) => v.toFixed(2) }:
  { series: { name: string; color: string; data: { time: string; value: number }[] }[]; height?: number; area?: boolean; fmt?: (v: number) => string }) {
  const ref = useRef<HTMLDivElement>(null)
  const [tip, setTip] = useState<any>(null)
  useEffect(() => {
    if (!ref.current) return
    const chart: IChartApi = createChart(ref.current, { ...theme, height, width: ref.current.clientWidth })
    const ss = series.map(s => {
      const l: any = area ? chart.addAreaSeries({ lineColor: s.color, topColor: s.color + '55', bottomColor: s.color + '05', lineWidth: 2, priceLineVisible: false, priceFormat: { type: 'custom', formatter: fmt } })
        : chart.addLineSeries({ color: s.color, lineWidth: 2, priceLineVisible: false, priceFormat: { type: 'custom', formatter: fmt } })
      l.setData(s.data)
      return l
    })
    chart.timeScale().fitContent()
    chart.subscribeCrosshairMove(p => {
      if (!p.time || !p.point) return setTip(null)
      setTip({ x: p.point.x, y: p.point.y, t: String(p.time), v: ss.map((s, i) => [series[i].name, series[i].color, (p.seriesData.get(s) as any)?.value]) })
    })
    const ro = new ResizeObserver(() => ref.current && chart.applyOptions({ width: ref.current.clientWidth }))
    ro.observe(ref.current)
    return () => { ro.disconnect(); chart.remove() }
  }, [series, height, area])
  return <div style={{ position: 'relative' }}><div ref={ref} />
    {tip && <div className="tip" style={{ left: Math.min(tip.x + 14, (ref.current?.clientWidth || 400) - 170), top: 6 }}>
      <div className="mut">{tip.t}</div>{tip.v.map((r: any) => <div key={r[0]}><i style={{ background: r[1], display: 'inline-block', width: 8, height: 8, borderRadius: 2, marginRight: 5 }} />{r[0]}: {r[2] == null ? '–' : fmt(r[2])}</div>)}</div>}
  </div>
}

export const Legend = ({ items }: { items: [string, string][] }) =>
  <div className="legend">{items.map(([n, c]) => <span key={n}><i style={{ background: c }} />{n}</span>)}</div>

/** Histogram of returns (SVG) with hover tooltip; vertical marker at zero and at the mean. */
export function Hist({ values, bins = 30, w = 230, h = 90, mean, range = [-0.4, 0.6] }: { values: number[]; bins?: number; w?: number; h?: number; mean?: number; range?: [number, number] }) {
  const [hov, setHov] = useState<number | null>(null)
  if (!values || values.length < 5) return <div className="mut small">insufficient sample</div>
  const [lo, hi] = range, bw = (hi - lo) / bins
  const c = new Array(bins).fill(0)
  values.forEach(v => { const i = Math.min(bins - 1, Math.max(0, Math.floor((v - lo) / bw))); c[i]++ })
  const mx = Math.max(...c), x = (v: number) => ((v - lo) / (hi - lo)) * w
  return <div style={{ position: 'relative' }}><svg width={w} height={h + 14}>
    {c.map((n, i) => <rect key={i} x={i * (w / bins) + 1} width={w / bins - 2} y={h - (n / mx) * h} height={(n / mx) * h} rx={2}
      fill={lo + (i + 0.5) * bw >= 0 ? '#0aac23' : '#eb6263'} opacity={hov === i ? 1 : 0.75} onMouseEnter={() => setHov(i)} onMouseLeave={() => setHov(null)} />)}
    <line x1={x(0)} x2={x(0)} y1={0} y2={h} stroke="#9aa1ad" strokeDasharray="3 3" />
    {mean != null && <line x1={x(mean)} x2={x(mean)} y1={0} y2={h} stroke="#fff" strokeWidth={2} />}
    <text x={0} y={h + 11} fontSize={9} fill="#6c7380">{(lo * 100).toFixed(0)}%</text><text x={w} y={h + 11} fontSize={9} fill="#6c7380" textAnchor="end">{(hi * 100).toFixed(0)}%</text>
  </svg>{hov != null && <div className="tip" style={{ left: 8, top: 0 }}>{pct(lo + hov * bw, 0)} to {pct(lo + (hov + 1) * bw, 0)}: {c[hov]} setups ({((c[hov] / values.length) * 100).toFixed(1)}%)</div>}</div>
}

/** Diverging heat-map: blue(+) / orange(−) around a gray midpoint. */
export function Heat({ xs, ys, z, fmt = (v: number) => (v * 100).toFixed(1), xl, yl, cw = 46 }: { xs: string[]; ys: string[]; z: (number | null)[][]; fmt?: (v: number) => string; xl?: string; yl?: string; cw?: number }) {
  const [hov, setHov] = useState<string>('')
  const vals = z.flat().filter(v => v != null) as number[]
  const m = Math.max(1e-9, ...vals.map(Math.abs))
  const col = (v: number | null) => { if (v == null) return '#20232a'; const a = Math.min(1, Math.abs(v) / m); return v >= 0 ? `rgba(51,140,237,${0.12 + 0.8 * a})` : `rgba(231,102,36,${0.12 + 0.8 * a})` }
  return <div style={{ overflowX: 'auto' }}><div className="mut small">{yl} ↓ / {xl} →  <span title={hov}>{hov}</span></div>
    <table style={{ width: 'auto' }}><thead><tr><th className="l" style={{ position: 'static' }} />{xs.map(x => <th key={x} style={{ position: 'static', fontSize: 10, padding: '2px 4px' }}>{x}</th>)}</tr></thead>
      <tbody>{ys.map((y, i) => <tr key={y}><td className="l small mut" style={{ padding: '2px 6px' }}>{y}</td>{xs.map((x, j) => <td key={x} className="num"
        onMouseEnter={() => setHov(`${yl}=${y}, ${xl}=${x}: ${z[i][j] == null ? 'n/a' : fmt(z[i][j] as number)}`)}
        style={{ background: col(z[i][j]), minWidth: cw, textAlign: 'center', fontSize: 10, padding: '3px 2px', border: '2px solid var(--s1)' }}>{z[i][j] == null ? '' : fmt(z[i][j] as number)}</td>)}</tr>)}</tbody></table></div>
}

export function Bars({ rows, fmt = (v: number) => (v * 100).toFixed(1) + '%' }: { rows: { label: string; value: number | null; n?: number }[]; fmt?: (v: number) => string }) {
  const m = Math.max(1e-9, ...rows.map(r => Math.abs(r.value ?? 0)))
  return <div>{rows.map(r => <div key={r.label} style={{ display: 'flex', alignItems: 'center', gap: 8, margin: '2px 0' }} title={`n=${r.n ?? '?'}`}>
    <span className="small mut" style={{ width: 70, textAlign: 'right' }}>{r.label}</span>
    <div style={{ flex: 1, position: 'relative', height: 12 }}><div style={{ position: 'absolute', left: '50%', width: `${(Math.abs(r.value ?? 0) / m) * 50}%`, height: 12, borderRadius: 3,
      transform: (r.value ?? 0) < 0 ? 'translateX(-100%)' : 'none', background: (r.value ?? 0) >= 0 ? '#338ced' : '#e76624' }} /></div>
    <span className="small num" style={{ width: 58 }}>{r.value == null ? '–' : fmt(r.value)}</span></div>)}</div>
}
