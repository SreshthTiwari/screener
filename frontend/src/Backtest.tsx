import { useEffect, useMemo, useState } from 'react'
import { get, pct, pctp, num, cls } from './api'
import { LineChart, Legend, Hist } from './charts'
import { setName, isBaseline } from './names'

const HS = [5, 10, 15, 20, 25]
const EXITS: Record<string, string> = { fixed: 'Fixed duration', pct: '−8% stop / +15% target', atr: '2×ATR stop / 4×ATR target', trail: '3×ATR trailing stop', struct: 'Technical invalidation / technical target' }

export default function Backtest({ market, meta }: { market: string; meta: any }) {
  const [bt, setBt] = useState<any>(null); const [err, setErr] = useState('')
  const [exit, setExit] = useState('fixed'); const [H, setH] = useState(10); const [win, setWin] = useState('all'); const [sel, setSel] = useState('')
  const [sort, setSort] = useState<[string, number]>(['ev_mean', -1]); const [cv, setCv] = useState<any>(null)
  useEffect(() => { setBt(null); setErr(''); get(`/api/backtest/${market}`).then(d => { setBt(d); }).catch(e => setErr(String(e))) }, [market])
  const rows = useMemo(() => (bt?.rows ?? []).filter((r: any) => r.exit === exit && r.H === H && r.window === win), [bt, exit, H, win])
  const sorted = useMemo(() => [...rows].sort((a: any, b: any) => ((a.n_signals < 30 ? 1 : 0) - (b.n_signals < 30 ? 1 : 0)) || ((a[sort[0]] ?? -9e9) - (b[sort[0]] ?? -9e9)) * sort[1]), [rows, sort])  // tiny samples always last
  useEffect(() => { if (!sel) { const f = sorted.find((r: any) => !isBaseline(r.strategy) && !r.strategy.includes('+') && r.strategy !== 'confluence2' && r.n_signals >= 100); if (f) setSel(f.strategy + '__' + f.state) } }, [sorted])
  useEffect(() => { if (!sel) return; setCv(null); get(`/api/curves/${market}?key=${encodeURIComponent(sel)}&variant=${exit}|${H}`).then(setCv).catch(() => setCv({ series: null })) }, [sel, exit, H, market])
  if (err) return <div className="warn">{err}</div>
  if (!bt) return <div className="mut">Loading backtest results…</div>
  const [ss, st] = sel.split('__')
  const th = (k: string, l: string) => <th onClick={() => setSort([k, sort[0] === k ? -sort[1] : -1])}>{l}{sort[0] === k ? (sort[1] < 0 ? ' ↓' : ' ↑') : ''}</th>
  const bench = bt.benchmark[win]
  const byH = (bt.rows as any[]).filter(r => r.strategy === ss && r.state === st && r.exit === exit && r.window === win).sort((a, b) => a.H - b.H)
  const sdat = cv?.series
  const ser = (k: string, name: string, color: string, src: any) => ({ name, color, data: src.dates.map((d: string, i: number) => ({ time: d, value: src[k][i] })).filter((x: any) => x.value != null) })
  return <div>
    <div className="warn small"><b>Read with caution.</b> {bt.meta.limitations.map((l: string, i: number) => <div key={i}>• {l}</div>)}
      <div>Window: {bt.meta.first_date} → {bt.meta.last_date}; final hold-out (never used for tuning) starts {bt.meta.holdout_start}. Costs: {JSON.stringify(bt.meta.cfg.costs)}.</div></div>
    <div className="bar"><span className="mut">Exit rule</span><select value={exit} onChange={e => setExit(e.target.value)}>{Object.entries(EXITS).map(([k, v]) => <option key={k} value={k}>{v}</option>)}</select>
      <span className="mut">Max hold</span><div className="seg">{HS.map(h => <button key={h} className={H === h ? 'on' : ''} onClick={() => setH(h)}>{h / 5}W</button>)}</div>
      <span className="mut">Period</span><div className="seg">{[['all', 'Full history'], ['holdout', 'Final hold-out']].map(([k, l]) => <button key={k} className={win === k ? 'on' : ''} onClick={() => setWin(k)}>{l}</button>)}</div></div>
    <div className="panel"><h3>Strategy comparison — {EXITS[exit]}, ≤{H} sessions, {win === 'all' ? 'full history' : 'hold-out'} <span className="mut small">(click a row for charts)</span></h3>
      <div className="tblwrap" style={{ maxHeight: 420 }}><table><thead><tr><th className="l">Signal set</th>{th('n_signals', 'Signals')}{th('ev_mean', 'Mean net')}{th('ev_median', 'Median')}{th('ev_win_rate', 'Win rate')}{th('ev_excess_mean', 'vs bench')}{th('ev_profit_factor', 'Profit factor')}{th('ev_avg_mfe', 'Avg MFE')}{th('ev_avg_mae', 'Avg MAE')}{th('pf_cagr', 'Portfolio CAGR')}{th('pf_sharpe', 'Sharpe')}{th('pf_sortino', 'Sortino')}{th('pf_max_drawdown', 'Max DD')}{th('n_trades', 'Trades')}</tr></thead>
        <tbody><tr style={{ background: '#d28e0510' }}><td className="l"><b>Buy &amp; hold benchmark</b></td><td /><td /><td /><td /><td /><td /><td /><td /><td className="num">{pct(bench.cagr)}</td><td className="num">{num(bench.sharpe)}</td><td className="num">{num(bench.sortino)}</td><td className="num dn">{pct(bench.max_drawdown)}</td><td /></tr>
          {sorted.map((r: any) => { const k = r.strategy + '__' + r.state; return <tr key={k} onClick={() => setSel(k)} style={{ background: sel === k ? '#338ced20' : undefined, opacity: r.n_signals < 30 ? 0.55 : 1 }}>
            <td className="l">{setName(r.strategy, r.state, meta)}{r.n_signals < 30 && <span className="chip" style={{ marginLeft: 6 }}>n&lt;30</span>}</td><td className="num">{r.n_signals}</td>
            <td className={'num ' + cls(r.ev_mean)}>{pct(r.ev_mean, 2)}</td><td className={'num ' + cls(r.ev_median)}>{pct(r.ev_median, 2)}</td><td className="num">{pctp(r.ev_win_rate)}</td><td className={'num ' + cls(r.ev_excess_mean)}>{pct(r.ev_excess_mean, 2)}</td>
            <td className="num">{num(r.ev_profit_factor)}</td><td className="num up">{pct(r.ev_avg_mfe)}</td><td className="num dn">{pct(r.ev_avg_mae)}</td><td className={'num ' + cls(r.pf_cagr)}>{pct(r.pf_cagr)}</td><td className="num">{num(r.pf_sharpe)}</td><td className="num">{num(r.pf_sortino)}</td><td className="num dn">{pct(r.pf_max_drawdown)}</td><td className="num">{r.n_trades}</td></tr> })}</tbody></table></div>
      <div className="small mut">Portfolio: max {bt.meta.cfg.backtest.max_positions} concurrent positions, equal weight, idle cash earns 0, signals ranked by RS when slots are scarce. “Mean net” is per signal after costs{market === 'IN' ? ' and 20% STCG on gains' : ''}. MFE/MAE = max favourable/adverse excursion during the trade.</div></div>
    {sel && <><h3>{setName(ss, st, meta)}</h3>
      <div className="panel"><h3>Horizon table (exit: {EXITS[exit]})</h3><div className="tblwrap" style={{ maxHeight: 'none' }}><table><thead><tr><th className="l">Max hold</th><th>Signals</th><th>Mean</th><th>Median</th><th>Win</th><th>Exp. shortfall (worst 10%)</th><th>P(end ≥5%)</th><th>≥10%</th><th>≥20%</th><th>≥30%</th><th>P(touch ≥5%)</th><th>≥10%</th><th>≥20%</th><th>≥30%</th><th>P(end ≤−5%)</th><th>≤−10%</th><th>≤−20%</th><th>P(touch ≤−5%)</th><th>≤−10%</th><th>≤−20%</th></tr></thead>
        <tbody>{byH.map(r => <tr key={r.H} style={{ background: r.H === H ? '#338ced18' : undefined }}><td className="l">{r.H / 5}W</td><td className="num">{r.n_signals}</td><td className={'num ' + cls(r.ev_mean)}>{pct(r.ev_mean, 2)}</td><td className="num">{pct(r.ev_median, 2)}</td><td className="num">{pctp(r.ev_win_rate)}</td><td className="num dn">{pct(r.ev_es10)}</td>
          {[5, 10, 20, 30].map(t => <td key={'e' + t} className="num">{pctp(r['ev_p_end_up' + t], 1)}</td>)}{[5, 10, 20, 30].map(t => <td key={'t' + t} className="num">{pctp(r['ev_p_touch_up' + t], 1)}</td>)}
          {[5, 10, 20].map(t => <td key={'de' + t} className="num">{pctp(r['ev_p_end_dn' + t], 1)}</td>)}{[5, 10, 20].map(t => <td key={'dt' + t} className="num">{pctp(r['ev_p_touch_dn' + t], 1)}</td>)}</tr>)}</tbody></table></div>
        <div className="small mut">“end” = achieved at the end of the holding period; “touch” = reached at any point during the trade (a target hit is not the same as holding to the end).{exit !== 'fixed' && ' With stops/targets, “end” is the exit return.'}</div></div>
      {sdat ? <div className="grid2">
        <div className="panel"><h3>Equity curve (portfolio, net)</h3><Legend items={[['Strategy', '#338ced'], ['Buy & hold', '#d28e05']]} /><LineChart series={[ser('equity', 'Strategy', '#338ced', sdat), ser('equity', 'Buy & hold', '#d28e05', cv.benchmark)]} fmt={v => v.toFixed(2) + '×'} /></div>
        <div className="panel"><h3>Drawdown</h3><Legend items={[['Strategy', '#e76624'], ['Buy & hold', '#9aa1ad']]} /><LineChart area series={[ser('drawdown', 'Strategy', '#e76624', sdat), ser('drawdown', 'Buy & hold', '#9aa1ad', cv.benchmark)]} fmt={v => (v * 100).toFixed(1) + '%'} /></div>
        <div className="panel"><h3>Rolling 1-year Sharpe</h3><Legend items={[['Strategy', '#338ced'], ['Buy & hold', '#d28e05']]} /><LineChart series={[ser('roll_sharpe_1y', 'Strategy', '#338ced', sdat), ser('roll_sharpe_1y', 'Buy & hold', '#d28e05', cv.benchmark)]} /></div>
        <div className="panel"><h3>Rolling 1-year return</h3><Legend items={[['Strategy', '#338ced'], ['Buy & hold', '#d28e05']]} /><LineChart series={[ser('roll_ret_1y', 'Strategy', '#338ced', sdat), ser('roll_ret_1y', 'Buy & hold', '#d28e05', cv.benchmark)]} fmt={v => (v * 100).toFixed(0) + '%'} /></div>
        <div className="panel"><h3>Distribution of net trade returns</h3><Hist w={420} h={130} bins={40} range={[-0.5, 1]} values={(sdat.hist || []).flatMap((n: number, i: number) => Array(n).fill(-0.5 + (i + 0.5) * (1.5 / 40)))} /><div className="small mut">Clipped to −50%…+100%.</div></div></div>
        : <div className="mut">{cv ? 'Equity curves are stored for fixed-duration, trailing-stop and technical exits (full history). Select one of those, or a different signal set.' : 'Loading curves…'}</div>}</>}
  </div>
}
