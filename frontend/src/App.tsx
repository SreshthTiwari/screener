import { useEffect, useMemo, useState } from 'react'
import { STATIC, get, post, pct, pctp, num, cls } from './api'
import Detail from './Detail'
import Settings from './Settings'
import Backtest from './Backtest'
import Optimize from './Optimize'
import Monthly from './Monthly'
import { Heat } from './charts'

const TABS: [string, string, string | null][] = [['all', 'All Opportunities', null], ['momentum', 'Relative Strength Momentum', 'momentum'], ['vcp', 'VCP Breakouts', 'vcp'],
  ['pullback', 'Pullback Continuation', 'pullback'], ['sector', 'Sector Rotation', 'sector'], ['meanrev', 'Mean Reversion', 'meanrev'], ['mrUS', 'NASDAQ/NYSE Monthly Replay', null], ['mrIN', 'NSE Monthly Replay', null], ['bt', 'Backtesting', null], ['opt', 'Strategy Optimization', null]]

function SectorPanel({ market }: { market: string }) {
  const [d, setD] = useState<any>(null)
  useEffect(() => { setD(null); get(`/api/sectors/${market}`).then(setD) }, [market])
  if (!d) return <div className="mut">Loading sectors…</div>
  const rows = [...d.rows].sort((a: any, b: any) => (b.rank20 ?? -1) - (a.rank20 ?? -1))
  return <div className="grid2"><div className="panel"><h3>Sector momentum (benchmark-adjusted) — as of {d.date}</h3>
    <div className="tblwrap" style={{ maxHeight: 360 }}><table><thead><tr><th className="l">Sector</th><th>#</th><th>5d</th><th>10d</th><th>20d</th><th>60d</th><th>20d rank pct</th><th>Accel.</th><th>Breadth</th></tr></thead>
      <tbody>{rows.map((r: any) => <tr key={r.sector}><td className="l">{r.sector}</td><td className="num mut">{r.n}</td>{[r.r5, r.r10, r.r20, r.r60].map((v, i) => <td key={i} className={'num ' + cls(v)}>{pct(v)}</td>)}
        <td className="num">{r.rank20 == null ? '–' : r.rank20.toFixed(0)}{r.rank20 >= 80 ? ' ★' : ''}</td><td className={'num ' + cls(r.accel)}>{r.accel == null ? '–' : r.accel > 0 ? '▲ yes' : '▼ no'}</td><td className="num">{pctp(r.breadth)}{r.breadth > 0.6 ? ' ✓' : ''}</td></tr>)}</tbody></table></div>
    <div className="small mut">Equal-weight composite of constituents, return minus benchmark. ★ = top-quintile · ✓ breadth &gt; 60%.</div></div>
    <div className="panel"><h3>Sector heat-map: 20-day benchmark-adjusted return, last 12 months</h3>
      <Heat xs={d.heatmap.dates.filter((_: any, i: number) => i % 4 === 0).map((x: string) => x.slice(2, 7))} ys={d.heatmap.sectors} z={d.heatmap.z.map((r: any) => r.filter((_: any, i: number) => i % 4 === 0))} xl="month" yl="sector" cw={34} /></div></div>
}

const NOSCREEN = ['bt', 'opt', 'mrUS', 'mrIN']

export default function App() {
  const [meta, setMeta] = useState<any>(null); const [market, setMarket] = useState('US'); const [tab, setTab] = useState('all')
  const [data, setData] = useState<any>(null); const [err, setErr] = useState(''); const [loading, setLoading] = useState(false)
  const [ov, setOv] = useState<any>({ eligibility: {}, strategies: {} }); const [showSet, setShowSet] = useState(false)
  const [q, setQ] = useState(''); const [actOnly, setAct] = useState(true); const [hideInv, setHideInv] = useState(true); const [minWin, setMinWin] = useState(''); const [states, setStates] = useState<string[]>([])
  const [sort, setSort] = useState<[string, number]>(['score', -1]); const [open, setOpen] = useState<string | null>(null)
  useEffect(() => { get('/api/meta').then(setMeta).catch(e => setErr(String(e))) }, [])
  useEffect(() => { setOv({ eligibility: {}, strategies: {} }) }, [market])
  useEffect(() => {
    if (NOSCREEN.includes(tab)) return
    setLoading(true); setErr('')
    post('/api/screen', { market, ...ov }).then(d => { setData(d); setLoading(false) }).catch(e => { setErr(String(e)); setLoading(false) })
  }, [market, ov, NOSCREEN.includes(tab)])
  useEffect(() => setStates([]), [tab])
  const sid = TABS.find(t => t[0] === tab)?.[2] ?? null
  const rows = useMemo(() => {
    if (!data) return []
    let r = data.rows.filter((x: any) => (!sid || x.strategy === sid) && (!hideInv || !x.invalidated) && (!(actOnly && !sid) || x.actionable))
    if (states.length) r = r.filter((x: any) => states.includes(x.state))
    if (q) r = r.filter((x: any) => (x.symbol + ' ' + x.name + ' ' + x.sector).toLowerCase().includes(q.toLowerCase()))
    if (minWin) r = r.filter((x: any) => (x.win_rate ?? 0) >= +minWin / 100)
    return [...r].sort((a: any, b: any) => {
      const av = a[sort[0]], bv = b[sort[0]]
      if (typeof av === 'string' || typeof bv === 'string') return String(av ?? '').localeCompare(String(bv ?? '')) * sort[1]
      return ((av ?? -9e9) - (bv ?? -9e9)) * sort[1]
    })
  }, [data, sid, hideInv, actOnly, states, q, minWin, sort])
  if (!meta) return <div style={{ padding: 20 }}>{err || 'Loading…'}</div>
  const cur = meta.markets[market].currency
  const th = (k: string, l: string, left = false, tip = '') => <th title={tip} className={left ? 'l' : ''} onClick={() => setSort([k, sort[0] === k ? -sort[1] : -1])}>{l}{sort[0] === k ? (sort[1] < 0 ? ' ↓' : ' ↑') : ''}</th>
  const stateList = sid ? meta.strategies[sid].states : []
  return <div>
    <header><h1>Swing Screener</h1>
      <div className="seg">{Object.entries(meta.markets).map(([k, v]: any) => <button key={k} className={market === k ? 'on' : ''} onClick={() => setMarket(k)}>{v.label}</button>)}</div>
      {data && !NOSCREEN.includes(tab) && <span className="mut">Data as of <b style={{ color: 'var(--tx)' }}>{data.date}</b> · {data.eligible}/{data.universe} pass eligibility</span>}
      <span style={{ flex: 1 }} />{STATIC && meta.static && <span className="mut small">static snapshot · exported {meta.static.exported}</span>}{!STATIC && <button className="btn" onClick={() => setShowSet(!showSet)}>⚙ Thresholds{(Object.keys(ov.eligibility).length || Object.keys(ov.strategies).length) ? ' •' : ''}</button>}</header>
    <nav>{TABS.map(([k, l]) => <button key={k} className={tab === k ? 'on' : ''} onClick={() => setTab(k)}>{l}</button>)}</nav>
    <main>
      {showSet && !NOSCREEN.includes(tab) && <Settings key={market} meta={meta} market={market} applied={ov} onApply={o => { setOv(o) }} />}
      {(tab === 'mrUS' || tab === 'mrIN') && <Monthly market={tab === 'mrUS' ? 'US' : 'IN'} meta={meta} onOpen={s => { setMarket(tab === 'mrUS' ? 'US' : 'IN'); setOpen(s) }} />}
      {tab === 'bt' && <Backtest market={market} meta={meta} />}
      {tab === 'opt' && <Optimize market={market} meta={meta} />}
      {!NOSCREEN.includes(tab) && <>
        {tab === 'sector' && <SectorPanel market={market} />}
        <div className="bar"><input type="text" placeholder="Search symbol / name / sector" value={q} onChange={e => setQ(e.target.value)} style={{ width: 240 }} />
          {sid && stateList.map((s: string) => <span key={s} className={'chip ' + (states.includes(s) ? 'on' : '')} style={{ cursor: 'pointer' }} onClick={() => setStates(states.includes(s) ? states.filter(x => x !== s) : [...states, s])}>{s}</span>)}
          {!sid && <label><input type="checkbox" checked={actOnly} onChange={e => setAct(e.target.checked)} /> actionable states only</label>}
          <label><input type="checkbox" checked={hideInv} onChange={e => setHideInv(e.target.checked)} /> hide invalidated</label>
          <label>min win % <input type="number" value={minWin} onChange={e => setMinWin(e.target.value)} style={{ width: 60 }} /></label>
          <span className="mut">{rows.length} signals</span>{loading && <span className="mut">updating…</span>}</div>
        {err && <div className="warn">{err}</div>}
        {data?.custom_params && <div className="warn small">Custom thresholds active — live signals use them; estimates reference default-threshold history.</div>}
        <div className="small mut" style={{ marginBottom: 6 }}>{data?.note} Ranked by expected return per unit of historical downside at the preferred holding period. Overlapping strategies (“+”) are correlated, not independent evidence.</div>
        <div className="tblwrap"><table><thead><tr>{th('symbol', 'Symbol', true)}{th('price', 'Price')}{th('ret1w', '1W Return')}{th('ret1m', '1M Return')}{th('rs_rank', 'RS Rank')}{th('rvol', 'RVOL')}{th('atr_pct', 'ATR%')}{th('strategy_name', 'Strategy', true)}{th('state', 'Signal', true)}
          {th('est_1w', 'Est. 1W', false, 'Estimated 1-week net return (historical comparables)')}{th('est_3w', 'Est. 3W')}{th('est_5w', 'Est. 5W')}{th('win_rate', 'Win Rate', false, 'Historical win probability at preferred hold')}{th('rr', 'Risk/Reward', false, '(target−entry)/(entry−stop), technical levels')}{th('best_h', 'Best Hold')}{th('n_hist', 'n')}</tr></thead>
          <tbody>{rows.map((r: any) => <tr key={r.symbol + r.strategy + r.state} onClick={() => setOpen(r.symbol)}>
            <td className="l"><b>{r.symbol}</b> <span className="mut small">{r.name?.slice(0, 22)}</span></td><td className="num">{cur}{num(r.price)}</td><td className={'num ' + cls(r.ret1w)}>{pct(r.ret1w)}</td><td className={'num ' + cls(r.ret1m)}>{pct(r.ret1m)}</td>
            <td className="num">{r.rs_rank?.toFixed(0)}</td><td className="num">{num(r.rvol)}×</td><td className="num">{pctp(r.atr_pct, 1)}</td>
            <td className="l">{r.strategy_name}{r.confluence.length > 0 && <span className="chip" title={'Also: ' + r.confluence.join(', ')} style={{ marginLeft: 5 }}>+{r.confluence.length}</span>}</td><td className="l"><span className={'st ' + r.state}>{r.state}</span></td>
            <td className={'num ' + cls(r.est_1w)}>{pct(r.est_1w)}</td><td className={'num ' + cls(r.est_3w)}>{pct(r.est_3w)}</td><td className={'num ' + cls(r.est_5w)}>{pct(r.est_5w)}</td>
            <td className="num">{pctp(r.win_rate)}</td><td className="num">{r.rr == null ? '–' : r.rr.toFixed(2)}</td><td className="num">{r.best_h ? r.best_h / 5 + 'W' : '–'}</td><td className="num mut">{r.n_hist ?? '–'}</td></tr>)}
            {!rows.length && !loading && <tr><td colSpan={16} className="l mut" style={{ padding: 16 }}>No stocks currently satisfy this screen. That is a legitimate result — thresholds are strict; relax them via ⚙ Thresholds.</td></tr>}</tbody></table></div></>}
    </main>
    {open && <Detail market={market} symbol={open} overrides={ov} onClose={() => setOpen(null)} />}
  </div>
}
