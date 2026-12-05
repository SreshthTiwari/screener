import { useEffect, useMemo, useState } from 'react'
import { post, pct, pctp, num, cls } from './api'
import { CandleChart, Hist, Legend } from './charts'

const H = ['5', '10', '15', '20', '25']

function Criteria({ ex, sid }: { ex: any; sid: string }) {
  const row = (r: any, i: number) => <tr key={i}><td className="l">{r.label}{r.lag ? <span className="mut small"> (bar t−{r.lag})</span> : null}</td>
    <td className="num">{typeof r.value === 'number' ? (Math.abs(r.value) < 5 ? r.value.toFixed(3) : r.value.toFixed(1)) : r.pass != null && r.value == null ? '' : '–'}</td>
    <td className="num mut">{Array.isArray(r.threshold) ? r.threshold.map((x: number) => +x.toFixed(3)).join(' … ') : r.threshold != null ? (+Number(r.threshold).toFixed(3)) : ''}</td>
    <td className={r.pass ? 'pass' : 'fail'}>{r.pass ? '✓ pass' : '✗ fail'}</td></tr>
  return <>{Object.entries(ex.conditions).map(([name, c]: any) => <details key={name} open={!c.pass || true}>
    <summary>Condition “{name}”: <b className={c.pass ? 'pass' : 'fail'}>{c.pass ? 'ALL PASS' : 'NOT MET'}</b> ({c.rules.filter((r: any) => r.pass).length}/{c.rules.length})</summary>
    <table><thead><tr><th className="l">Criterion</th><th>Value</th><th>Threshold</th><th>Result</th></tr></thead><tbody>{c.rules.map(row)}</tbody></table></details>)}
    <details><summary>State logic (evaluated top-down; first match wins)</summary>
      {Object.entries(ex.states).map(([n, s]: any) => <div key={n} style={{ margin: '6px 0' }}><span className={`st ${n}`}>{n}</span> <span className={s.pass ? 'pass' : 'fail'}>{s.pass ? 'matched' : 'no'}</span>
        <table><tbody>{s.groups.map((g: any, gi: number) => g.items.map((r: any, i: number) => <tr key={gi + '-' + i}><td className="l small">{r.label}</td><td className="num small">{typeof r.value === 'number' ? r.value.toFixed(3) : ''}</td>
          <td className={'small ' + (r.pass ? 'pass' : 'fail')}>{r.pass ? '✓' : '✗'}</td></tr>))}</tbody></table></div>)}</details></>
}

function Estimates({ it, cur }: { it: any; cur: string }) {
  const e = it.estimate
  if (!e) return <div className="mut">No historical sample for this signal state.</div>
  return <>
    <div className="small mut">Estimates from {e.n.toLocaleString()} historical setups (effective independent sample ≈ {e.n_eff}; {e.k ? `${e.k} nearest comparables blended` : 'group average'}). Net of costs{' '}
      & taxes, fixed-duration hold, no stops. <b>Estimates — not guarantees.</b></div>
    <div className="tblwrap" style={{ maxHeight: 'none', margin: '6px 0' }}><table><thead><tr><th className="l">Hold</th><th>Est. return</th><th>95% CI</th><th>Win prob.</th><th>P(≥10%) end/touch</th><th>P(≥20%) end/touch</th><th>P(≥30%) end/touch</th><th>P(≤−10%)</th><th>Exp. downside (ES10)</th><th>Return ÷ downside</th></tr></thead>
      <tbody>{H.map(h => { const v = e.by_h[h]; if (!v) return null; return <tr key={h} style={{ background: String(e.best_h) === h ? '#338ced18' : undefined }}>
        <td className="l">{v.week}W ({h}d){String(e.best_h) === h && <span className="chip on" style={{ marginLeft: 6 }}>preferred</span>}</td>
        <td className={'num ' + cls(v.mean)}>{pct(v.mean)}</td><td className="num mut">{pct(v.lo)} … {pct(v.hi)}</td><td className="num">{pctp(v.win)}</td>
        <td className="num">{pctp(v.p_end.up10)} / {pctp(v.p_touch.up10)}</td><td className="num">{pctp(v.p_end.up20)} / {pctp(v.p_touch.up20)}</td><td className="num">{pctp(v.p_end.up30, 1)} / {pctp(v.p_touch.up30, 1)}</td>
        <td className="num">{pctp(v.p_loss.dn10)}</td><td className="num dn">{pct(v.es10)}</td><td className="num">{e.scores[h]?.toFixed(2)}</td></tr> })}</tbody></table></div>
    <div className="small mut">“end” = return at the end of the holding period; “touch” = the level was reached at some point during the trade (always ≥ end).</div>
    <div style={{ display: 'flex', gap: 14, flexWrap: 'wrap', marginTop: 8 }}>{H.map(h => <div key={h}><div className="small mut">Comparable outcomes, {e.by_h[h]?.week}W (white = est. mean)</div><Hist values={e.hist[h] || []} mean={e.by_h[h]?.mean} /></div>)}</div></>
}

export default function Detail({ market, symbol, overrides, onClose }: { market: string; symbol: string; overrides: any; onClose: () => void }) {
  const [d, setD] = useState<any>(null); const [err, setErr] = useState('')
  useEffect(() => { setD(null); setErr(''); post(`/api/stock/${market}/${encodeURIComponent(symbol)}`, overrides).then(setD).catch(e => setErr(String(e))) }, [market, symbol])
  const active = d?.strategies.filter((s: any) => s.state) ?? []
  const [sel, setSel] = useState(0)
  const cur = d?.currency ?? ''
  const lines = useMemo(() => {
    if (!d) return []
    const L: any[] = [], s = active[sel]
    const id = s?.id
    if (d.levels.resistance && (!id || id === 'vcp')) L.push({ price: d.levels.resistance, color: '#e24d8b', title: 'Resistance', dash: true })
    if (d.levels.swing_low && (!id || id === 'vcp' || id === 'meanrev')) L.push({ price: d.levels.swing_low, color: '#00a888', title: 'Support (swing low)', dash: true })
    if (d.levels.pullback_support && (!id || id === 'pullback')) L.push({ price: d.levels.pullback_support, color: '#00a888', title: 'Pullback support', dash: true })
    if (d.levels.high_52w && id === 'momentum') L.push({ price: d.levels.high_52w, color: '#e24d8b', title: '52w high', dash: true })
    if (s?.levels) { L.push({ price: s.levels.entry, color: '#fff', title: 'Entry ref' }); if (s.levels.stop) L.push({ price: s.levels.stop, color: '#eb6263', title: 'Stop' }); if (s.levels.target) L.push({ price: s.levels.target, color: '#0aac23', title: 'Target' }) }
    return L
  }, [d, sel])
  return <div className="drawer">
    <div className="bar"><button className="btn" onClick={onClose}>✕ Close</button><h2 style={{ margin: 0 }}>{symbol} <span className="mut" style={{ fontWeight: 400, fontSize: 14 }}>{d?.name}</span></h2><span className="chip">{d?.sector}</span>
      {d && <span className={'chip ' + (d.eligible ? 'on' : '')}>{d.eligible ? 'passes eligibility filters' : 'fails eligibility filters'}</span>}</div>
    {err && <div className="warn">{err}</div>}{!d && !err && <div className="mut">Loading…</div>}
    {d && <>
      <div className="panel"><Legend items={[['Candles + volume', '#9aa1ad'], ['EMA20', '#d28e05'], ['SMA50', '#338ced'], ['SMA200', '#e24d8b'], ['Bollinger(20,2)', '#6c7380']]} />
        <CandleChart d={d} lines={lines} />
        <div className="small mut">Arrows = confirmed swing pivots (3 bars each side, confirmed 3 bars late). Dashed lines = detected support/resistance; solid = entry/stop/target of the selected strategy. Prices shown unadjusted.
          {d.patterns.base_start && <> VCP base start ≈ {d.patterns.base_start}, {d.patterns.contractions} progressive contraction(s).</>}
          {d.patterns.pullback_days != null && <> Pullback: {d.patterns.pullback_days}d since 20-day high ({num(d.patterns.pullback_high)}), pullback low {num(d.patterns.pullback_low)}.</>}</div></div>
      <div className="bar">{d.strategies.map((s: any, i: number) => <button key={s.id} className={'btn ' + (active[sel]?.id === s.id ? 'pri' : '')} onClick={() => setSel(Math.max(0, active.findIndex((a: any) => a.id === s.id)))} disabled={!s.state}>{s.name} {s.state && <span className={`st ${s.state}`}>{s.state}</span>}</button>)}
        {!active.length && <span className="mut">Not currently in any strategy state — criteria below show how close it is.</span>}</div>
      {(active.length ? [active[sel] ?? active[0]] : d.strategies).map((s: any) => <div key={s.id} className="panel"><h3>{s.name} {s.state ? <span className={`st ${s.state}`}>{s.state}</span> : <span className="chip">no signal</span>}</h3>
        {s.state && s.levels && <div className="cards">
          <div className="card"><div className="k">Reference entry (next open)</div><div className="v">{cur}{num(s.levels.entry)}</div></div>
          <div className="card"><div className="k">Stop (technical)</div><div className="v dn">{s.levels.stop ? cur + num(s.levels.stop) : '–'}</div><div className="small mut">{s.levels.stop ? pct(s.levels.stop / s.levels.entry - 1) : ''}</div></div>
          <div className="card"><div className="k">Target (technical)</div><div className="v up">{s.levels.target ? cur + num(s.levels.target) : 'n/a'}</div><div className="small mut">{s.levels.target ? pct(s.levels.target / s.levels.entry - 1) : s.estimate ? `historical median MFE ${pct(s.estimate.by_h[s.estimate.best_h].median_mfe)}` : ''}</div></div>
          <div className="card"><div className="k">Preferred hold</div><div className="v">{s.estimate ? `${s.estimate.by_h[s.estimate.best_h].week}W` : '–'}</div></div></div>}
        <div className="small" style={{ margin: '4px 0 8px' }}><b>Invalidation:</b> {s.invalidation}</div>
        {s.state && s.state !== 'INVALIDATED' && <Estimates it={s} cur={cur} />}
        <h3 style={{ marginTop: 12 }}>Passed / failed criteria</h3><Criteria ex={s.explain} sid={s.id} /></div>)}
      <div className="panel"><h3>Eligibility filters</h3><table><tbody>{d.eligibility_checks.map((c: any) => <tr key={c.label}><td className="l">{c.label}</td><td className="num">{typeof c.value === 'number' && c.value > 1000 ? c.value.toExponential(2) : num(c.value, 3)}</td><td className="num mut">{typeof c.threshold === 'number' && c.threshold > 1000 ? c.threshold.toExponential(1) : c.threshold}</td><td className={c.pass ? 'pass' : 'fail'}>{c.pass ? '✓' : '✗'}</td></tr>)}</tbody></table></div>
    </>}
  </div>
}
