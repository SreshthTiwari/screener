import { useEffect, useState } from 'react'
import { post, pct, pctp, num, cls } from './api'

const SN: Record<string, string> = { momentum: 'RS Momentum', vcp: 'VCP', pullback: 'Pullback', sector: 'Sector Rotation', meanrev: 'Mean Reversion' }

function Bars({ months }: { months: any[] }) {
  const W = 760, H = 220, pl = 44, pb = 26, pt = 10
  const vals = months.flatMap(m => [m.all.net ?? 0, m.bench ?? 0])
  const mx = Math.max(0.05, ...vals.map(Math.abs)) * 1.1
  const y = (v: number) => pt + (H - pt - pb) * (1 - (v + mx) / (2 * mx))
  const bw = (W - pl) / months.length
  const [hv, setHv] = useState<number | null>(null)
  return <div style={{ position: 'relative' }}>
    <svg width="100%" viewBox={`0 0 ${W} ${H}`} style={{ maxWidth: W }}>
      {[-mx, -mx / 2, 0, mx / 2, mx].map((t, i) => <g key={i}><line x1={pl} x2={W} y1={y(t)} y2={y(t)} stroke="var(--bd)" strokeWidth={t === 0 ? 1.5 : 0.5} /><text x={pl - 6} y={y(t) + 4} textAnchor="end" fontSize="10" fill="var(--mu)">{(t * 100).toFixed(0)}%</text></g>)}
      {months.map((m, i) => {
        const x0 = pl + i * bw + bw * 0.14, w = bw * 0.34
        const bar = (v: number | null, x: number, c: string) => v == null ? null : <rect x={x} y={Math.min(y(v), y(0))} width={w} height={Math.max(1, Math.abs(y(v) - y(0)))} fill={c} rx={2} />
        return <g key={m.month} onMouseEnter={() => setHv(i)} onMouseLeave={() => setHv(null)}>
          <rect x={pl + i * bw} y={pt} width={bw} height={H - pt - pb} fill="transparent" />
          {m.all.n ? bar(m.all.net, x0, 'var(--c1)') : null}{bar(m.bench, x0 + w + 2, 'var(--c2)')}
          <text x={pl + i * bw + bw / 2} y={H - 8} textAnchor="middle" fontSize="10" fill="var(--mu)">{m.month.slice(5)}{m.partial ? '*' : ''}</text></g>
      })}
    </svg>
    <div className="small" style={{ display: 'flex', gap: 16 }}><span><i style={{ background: 'var(--c1)', display: 'inline-block', width: 10, height: 10, borderRadius: 2 }} /> Filtered basket (net, equal-weight)</span><span><i style={{ background: 'var(--c2)', display: 'inline-block', width: 10, height: 10, borderRadius: 2 }} /> Benchmark</span>
      {hv != null && <span className="mut">{months[hv].month}: basket {pct(months[hv].all.net)} · benchmark {pct(months[hv].bench)} · n={months[hv].all.n}</span>}</div></div>
}

export default function Monthly({ market, meta, onOpen }: { market: string; meta: any; onOpen: (s: string) => void }) {
  const [d, setD] = useState<any>(null); const [err, setErr] = useState(''); const [sel, setSel] = useState<string | null>(null); const [strat, setStrat] = useState<string>('all')
  useEffect(() => { setD(null); setErr(''); setSel(null); post(`/api/monthly/${market}`).then(x => { setD(x); setSel((x.months.filter((m: any) => m.all.n).slice(-1)[0] || x.months[0])?.month) }).catch(e => setErr(String(e))) }, [market])
  if (err) return <div className="warn">{err}</div>
  if (!d) return <div className="mut">Replaying {market === 'US' ? 'NASDAQ/NYSE' : 'NSE'} month by month… (first run ≈ 15 s)</div>
  const cur = d.currency, s = d.summary
  const m = d.months.find((x: any) => x.month === sel)
  const picks = m ? m.picks.filter((p: any) => strat === 'all' || p.signals.some((g: any) => g.strategy === strat)) : []
  return <div>
    <div className="small mut" style={{ marginBottom: 8 }}>On each month's first session, take every stock that passed the eligibility filters and an actionable signal state <b>using only data through the prior close</b>, buy at that open, sell at the month's last close. {d.year}, benchmark {d.benchmark}.</div>
    {s && <div className="bar" style={{ gap: 18 }}>
      <span>Avg monthly net <b className={cls(s.avg_net)}>{pct(s.avg_net)}</b></span><span>Compounded <b className={cls(s.compound)}>{pct(s.compound)}</b> vs benchmark <b className={cls(s.bench_compound)}>{pct(s.bench_compound)}</b></span>
      <span>Profitable months <b>{pctp(s.hit_months)}</b></span><span>Beat benchmark <b>{s.beat_bench_months}/{s.months}</b></span><span>Picks <b>{s.picks}</b>, win rate <b>{pctp(s.pick_win)}</b></span></div>}
    <div className="panel"><h3>Monthly return: filtered basket vs benchmark</h3><Bars months={d.months} /></div>
    <div className="panel"><h3>By month (click a row for its picks)</h3>
      <div className="tblwrap"><table><thead><tr><th className="l">Month</th><th className="l">Signal → entry → exit</th><th>Picks</th><th>Avg net</th><th>Median</th><th>Win %</th><th>Best</th><th>Worst</th><th>Benchmark</th><th>Excess</th>{Object.keys(SN).map(k => <th key={k} title={SN[k]}>{SN[k]}</th>)}</tr></thead>
        <tbody>{d.months.map((x: any) => <tr key={x.month} onClick={() => setSel(x.month)} style={{ background: x.month === sel ? 'var(--bg3, rgba(120,120,255,.12))' : undefined }}>
          <td className="l"><b>{x.month}</b>{x.partial && <span className="chip" style={{ marginLeft: 4 }}>in progress</span>}</td><td className="l mut small">{x.signal_date} → {x.entry_date} → {x.exit_date}</td>
          <td className="num">{x.all.n}</td><td className={'num ' + cls(x.all.net)}>{pct(x.all.net)}</td><td className={'num ' + cls(x.all.median)}>{pct(x.all.median)}</td><td className="num">{pctp(x.all.win)}</td><td className="num up">{pct(x.all.best)}</td><td className="num dn">{pct(x.all.worst)}</td>
          <td className={'num ' + cls(x.bench)}>{pct(x.bench)}</td><td className={'num ' + cls(x.all.n ? x.all.net - (x.bench ?? 0) : null)}>{x.all.n ? pct(x.all.net - (x.bench ?? 0)) : '–'}</td>
          {Object.keys(SN).map(k => <td key={k} className={'num ' + cls(x.by_strategy[k].net)} title={x.by_strategy[k].n ? `${x.by_strategy[k].n} picks` : 'no picks'}>{x.by_strategy[k].n ? `${pct(x.by_strategy[k].net)} (${x.by_strategy[k].n})` : '–'}</td>)}</tr>)}</tbody></table></div></div>
    {m && <div className="panel"><h3>{m.month} picks — bought {m.entry_date} open, sold {m.exit_date} close ({m.sessions} sessions) · {m.eligible} eligible stocks</h3>
      <div className="bar"><span className={'chip ' + (strat === 'all' ? 'on' : '')} style={{ cursor: 'pointer' }} onClick={() => setStrat('all')}>All</span>{Object.keys(SN).map(k => <span key={k} className={'chip ' + (strat === k ? 'on' : '')} style={{ cursor: 'pointer' }} onClick={() => setStrat(k)}>{SN[k]}</span>)}<span className="mut">{picks.length} stocks</span></div>
      <div className="tblwrap" style={{ maxHeight: 420 }}><table><thead><tr><th className="l">Symbol</th><th className="l">Sector</th><th className="l">Signals at prior close</th><th>RS rank</th><th>Entry</th><th>Gross</th><th>Net</th><th title="Worst intramonth low vs entry">Max drawdown</th><th title="Best intramonth high vs entry">Max run-up</th></tr></thead>
        <tbody>{picks.map((p: any) => <tr key={p.symbol} onClick={() => onOpen(p.symbol)}><td className="l"><b>{p.symbol}</b> <span className="mut small">{p.name?.slice(0, 22)}</span></td><td className="l mut small">{p.sector}</td>
          <td className="l">{p.signals.map((g: any) => <span key={g.strategy + g.state} className={'st ' + g.state} style={{ marginRight: 4 }} title={SN[g.strategy]}>{SN[g.strategy]}: {g.state}</span>)}</td>
          <td className="num">{p.rs_rank?.toFixed(0)}</td><td className="num">{cur}{num(p.entry)}</td><td className={'num ' + cls(p.gross)}>{pct(p.gross)}</td><td className={'num ' + cls(p.net)}><b>{pct(p.net)}</b></td><td className="num dn">{pct(p.mae)}</td><td className="num up">{pct(p.mfe)}</td></tr>)}
          {!picks.length && <tr><td colSpan={9} className="l mut" style={{ padding: 16 }}>No stock qualified that month for this selection.</td></tr>}</tbody></table></div></div>}
    <div className="small mut">{d.notes.map((n: string, i: number) => <div key={i}>• {n}</div>)}</div>
  </div>
}
