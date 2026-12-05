import { useState } from 'react'

const ELIG: [string, string][] = [['min_mcap', 'Min market cap'], ['min_price', 'Min price'], ['min_adv_value', '20d avg traded value'], ['atr_pct_min', 'ATR% min'], ['atr_pct_max', 'ATR% max'], ['min_history', 'Min history (days)']]

export default function Settings({ meta, market, onApply, applied }: { meta: any; market: string; onApply: (o: any) => void; applied: any }) {
  const defE = meta.markets[market].eligibility
  const [e, setE] = useState<any>({ ...defE, ...(applied.eligibility || {}) })
  const [s, setS] = useState<any>(applied.strategies || {})
  const apply = () => {
    const eo: any = {}; Object.keys(defE).forEach(k => { if (+e[k] !== defE[k]) eo[k] = +e[k] })
    const so: any = {}
    Object.entries(s).forEach(([sid, p]: any) => { const d = meta.strategies[sid].params; Object.entries(p).forEach(([k, v]: any) => { if (v !== '' && +v !== d[k]) (so[sid] ||= {})[k] = +v }) })
    onApply({ eligibility: eo, strategies: so })
  }
  return <div className="panel">
    <h3>Eligibility filters ({market}) <span className="mut small">— all thresholds are configurable; edit and press Apply</span></h3>
    <div className="settings">{ELIG.map(([k, l]) => <label key={k}>{l}<input type="number" step="any" value={e[k]} onChange={x => setE({ ...e, [k]: x.target.value })} /></label>)}</div>
    {Object.entries(meta.strategies).map(([sid, st]: any) => <details key={sid}><summary>{st.name} thresholds</summary>
      <div className="settings">{Object.entries(st.params).map(([k, v]: any) => <label key={k}>{k}<input type="number" step="any" value={s[sid]?.[k] ?? v} onChange={x => setS({ ...s, [sid]: { ...(s[sid] || {}), [k]: x.target.value } })} /></label>)}</div></details>)}
    <div className="bar" style={{ marginTop: 8 }}><button className="btn pri" onClick={apply}>Apply &amp; re-screen</button>
      <button className="btn" onClick={() => { setE({ ...defE }); setS({}); onApply({ eligibility: {}, strategies: {} }) }}>Reset to defaults</button>
      <span className="small mut">Custom strategy thresholds re-evaluate live signals; the historical statistics shown still refer to the default thresholds (run the optimizer to evaluate alternatives).</span></div></div>
}
