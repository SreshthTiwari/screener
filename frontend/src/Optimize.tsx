import { useEffect, useState } from 'react'
import { STATIC, get, post, pct, pctp, num, cls } from './api'
import { Heat, Bars } from './charts'

const STRAT = (meta: any, k: string) => meta.strategies[k]?.name ?? k
const cfgStr = (c: any) => c ? `${Object.entries(c.sig).map(([k, v]) => `${k}=${v}`).join(', ')} · hold ${c.H}d · exit ${c.exit}` : '–'

// order axes numerically when values are numbers (backend keys are strings)
const ordered = (h: any) => {
  const ord = (a: string[]) => a.map((v, i) => i).sort((i, j) => (isNaN(+a[i]) || isNaN(+a[j]) ? a[i].localeCompare(a[j]) : +a[i] - +a[j]))
  const xo = ord(h.xs), yo = ord(h.ys)
  return { xs: xo.map(i => h.xs[i]), ys: yo.map(i => h.ys[i]), z: yo.map(i => xo.map(j => h.z[i][j])) }
}
export default function Optimize({ market, meta }: { market: string; meta: any }) {
  const [o, setO] = useState<any>(null); const [m, setM] = useState<any>(null); const [err, setErr] = useState(''); const [sid, setSid] = useState('momentum'); const [job, setJob] = useState<any>(null)
  const load = () => { get(`/api/optimization/${market}`).then(setO).catch(e => setErr(String(e))); get(`/api/model/${market}`).then(setM).catch(() => setM(null)) }
  useEffect(() => { setO(null); setErr(''); load() }, [market])
  useEffect(() => { if (!job || job.status !== 'running') return; const t = setInterval(() => get(`/api/jobs/${job.id}`).then(j => { setJob(j); if (j.status !== 'running') load() }), 2500); return () => clearInterval(t) }, [job])
  const run = () => post('/api/jobs', { kind: 'optimize', market, strategies: [sid], n_random: 120 }).then(setJob)
  const r = o?.results?.[sid]
  const t = r?.test
  const tr = (label: string, x: any) => x && x.n_signals ? <tr><td className="l">{label}</td><td className="num">{x.n_signals}</td><td className={'num ' + cls(x.ev_mean)}>{pct(x.ev_mean, 2)}</td><td className="num">{pctp(x.ev_win_rate)}</td><td className={'num ' + cls(x.pf_cagr)}>{pct(x.pf_cagr)}</td><td className="num">{num(x.pf_sharpe)}</td><td className="num dn">{pct(x.pf_max_drawdown)}</td><td className="num">{num(x.pf_profit_factor)}</td></tr> : null
  return <div>
    <div className="warn small">Protocol: chronological split — final {o ? '20%' : ''} of history is an <b>untouched test set</b> evaluated once; rolling walk-forward folds (3y train / 1y validation / 25-day embargo, trades overlapping the boundary purged);
      objective = annualised net return on deployed capital, subject to min trades, max drawdown and liquidity; the chosen configuration maximises mean(val) − λ·std(val) blended with a smooth additive surrogate to avoid narrow peaks.</div>
    <div className="bar"><div className="seg">{Object.keys(meta.strategies).map(k => <button key={k} className={sid === k ? 'on' : ''} onClick={() => setSid(k)}>{meta.strategies[k].short}</button>)}</div>
      {!STATIC && <><button className="btn" onClick={run} disabled={job?.status === 'running'}>{job?.status === 'running' ? 'Optimising…' : `Re-run optimisation (${meta.strategies[sid].short})`}</button>{job && job.status !== 'running' && <span className="chip">{job.status}</span>}</>}</div>
    {err && <div className="warn">{err}</div>}{!o && !err && <div className="mut">Loading…</div>}
    {r?.error && <div className="warn">{r.error}</div>}
    {r && !r.error && <>
      <div className="cards"><div className="card"><div className="k">Trials / feasible</div><div className="v">{r.n_trials} / {r.n_feasible}</div></div>
        <div className="card"><div className="k">Walk-forward OOS objective (mean)</div><div className={'v ' + cls(r.wf_mean_val)}>{pct(r.wf_mean_val)}</div><div className="small mut">select on train → score on next validation year</div></div>
        <div className="card"><div className="k">Chosen: validation mean ± sd</div><div className="v">{pct(r.best?.val_mean)} ± {pctp(r.best?.val_std)}</div></div>
        <div className="card"><div className="k">Plateau fraction</div><div className="v">{pctp(r.stability?.plateau_fraction)}</div><div className="small mut">trials within 80% of chosen score (breadth)</div></div></div>
      <div className="grid2"><div className="panel"><h3>Final untouched test ({r.test_start} →)</h3>
        <table><thead><tr><th className="l">Configuration</th><th>Signals</th><th>Mean net</th><th>Win</th><th>CAGR</th><th>Sharpe</th><th>Max DD</th><th>PF</th></tr></thead><tbody>
          {tr('Optimised', t?.optimized)}{tr('Default thresholds (best exit)', t?.default)}{tr('Random, same dates', t?.random_same_dates)}
          {t?.benchmark && <tr><td className="l">Buy &amp; hold</td><td /><td /><td /><td className="num">{pct(t.benchmark.cagr)}</td><td className="num">{num(t.benchmark.sharpe)}</td><td className="num dn">{pct(t.benchmark.max_drawdown)}</td><td /></tr>}</tbody></table>
        <div className="small" style={{ marginTop: 6 }}><b>Optimised:</b> {cfgStr(t?.optimized_config)}<br /><b>Default:</b> {cfgStr(t?.default_config)}</div>
        <div className="small mut">If the optimised line does not beat default/random on the test set, the “improvement” was overfitting — judge by this table, not by the in-sample numbers.</div></div>
        <div className="panel"><h3>Walk-forward folds</h3><div className="tblwrap" style={{ maxHeight: 300 }}><table><thead><tr><th className="l">Validation window</th><th>Picked (H, exit)</th><th>Train obj.</th><th>Val obj.</th><th>Val trades</th></tr></thead>
          <tbody>{r.walk_forward.map((w: any) => <tr key={w.fold}><td className="l">{w.val[0]} → {w.val[1]}</td><td className="num">{w.selected_H}d · {w.selected_exit}</td><td className={'num ' + cls(w.train_obj)}>{pct(w.train_obj)}</td><td className={'num ' + cls(w.val_obj)}>{pct(w.val_obj)}</td><td className="num">{w.val_n}</td></tr>)}</tbody></table></div>
          <div className="small mut">Train objective is in-sample (optimistic); validation objective is the honest out-of-sample figure.</div></div></div>
      <div className="grid2"><div className="panel"><h3>Parameter sensitivity heat-map ({r.heatmap ? `${r.heatmap.y} × ${r.heatmap.x}` : 'n/a'})</h3>
        {r.heatmap ? <Heat {...ordered(r.heatmap)} xl={r.heatmap.x} yl={r.heatmap.y} /> : <span className="mut">Too few feasible trials.</span>}
        <div className="small mut">Mean robust OOS score (mean − λ·sd of validation objective, %) averaged over all other parameters. A flat region = stable; an isolated bright cell = fragile.</div></div>
        <div className="panel"><h3>Marginal sensitivity by parameter</h3>
          {Object.entries(r.param_spread).sort((a: any, b: any) => b[1] - a[1]).slice(0, 5).map(([k, sp]: any) => <details key={k} open={false}><summary>{k} <span className="mut small">(spread {(sp * 100).toFixed(1)} pts)</span></summary>
            <Bars rows={r.sensitivity[k].map((x: any) => ({ label: x.value, value: x.mean, n: x.n }))} /></details>)}</div></div>
      <div className="panel"><h3>Top configurations (smoothed robust score)</h3><div className="tblwrap" style={{ maxHeight: 260 }}><table><thead><tr><th className="l">Config</th><th>Val mean</th><th>Val sd</th><th>Val max DD</th><th>Val trades</th><th>Robust</th></tr></thead>
        <tbody>{r.top_trials.map((c: any, i: number) => <tr key={i}><td className="l small">{cfgStr(c)}</td><td className={'num ' + cls(c.val_mean)}>{pct(c.val_mean)}</td><td className="num">{pctp(c.val_std)}</td><td className="num dn">{pct(c.val_dd)}</td><td className="num">{c.val_trades}</td><td className="num">{pct(c.robust)}</td></tr>)}</tbody></table></div></div></>}
    {m && <div className="panel"><h3>Expected-return estimator evaluation (unseen data from {m.holdout_start})</h3>
      <div className="small">Group average vs shrunk nearest-comparables vs LightGBM, per holding period. IC = rank correlation between predicted and realised net return (≈0 means no predictive skill beyond the group average).
        <b> LightGBM {m.lightgbm_retained ? 'RETAINED' : 'NOT retained'}</b>: mean IC gain {num(m.lightgbm_ic_gain_vs_best_baseline, 3)}, mean RMSE gain {pct(m.lightgbm_rmse_gain_vs_best_baseline, 2)} ({m.rule}). Live estimates use {m.use_knn ? 'shrunk nearest-comparables' : 'group averages'}.</div>
      <table><thead><tr><th className="l">Hold</th><th>Group IC</th><th>kNN IC</th><th>LightGBM IC</th><th>Group RMSE</th><th>kNN RMSE</th><th>LGBM RMSE</th></tr></thead>
        <tbody>{Object.entries(m.by_h).map(([h, v]: any) => <tr key={h}><td className="l">{+h / 5}W</td><td className="num">{num(v.baseline_group.ic, 3)}</td><td className="num">{num(v.shrunk_knn.ic, 3)}</td><td className="num">{num(v.lightgbm?.ic, 3)}</td><td className="num">{num(v.baseline_group.rmse, 4)}</td><td className="num">{num(v.shrunk_knn.rmse, 4)}</td><td className="num">{num(v.lightgbm?.rmse, 4)}</td></tr>)}</tbody></table></div>}
  </div>
}
