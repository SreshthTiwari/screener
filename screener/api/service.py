"""Application service layer: live screening, stock detail and result retrieval."""
from __future__ import annotations
import json, pickle, threading, time
import numpy as np, pandas as pd

from ..config import HORIZONS, RESULTS_DIR, META_DIR, load_config, deep_merge
from ..indicators.panel import Panel
from ..strategies import make, SPECS
from ..backtest.events import EVENT_FEATURES, FEATURE_NAMES
from ..backtest.runner import ACTIVE, LIMITATIONS, _clean
from ..predict.estimator import Estimator

ACTIONABLE = {k: v for k, v in ACTIVE.items()}
COMPUTE = threading.RLock()   # Numba's default threading layer is not thread-safe: serialise every compute path


def serialised(fn):
    import functools
    @functools.wraps(fn)
    def w(*a, **k):
        with COMPUTE:
            return fn(*a, **k)
    return w


class Service:
    def __init__(self):
        self.cfg = load_config()
        self._panels: dict = {}
        self._est: dict = {}
        self._lock = threading.Lock()
        self.jobs: dict = {}
        self._monthly: dict = {}

    # ------------------------------------------------------------------ resources
    def panel(self, market: str) -> Panel:
        with self._lock:
            if market not in self._panels:
                self._panels[market] = Panel.load(market, self.cfg, last_bars=self.cfg["data"]["live_bars"])
            return self._panels[market]

    def reload(self):
        with self._lock:
            self._panels.clear(); self._est.clear(); self._monthly.clear()

    def estimator(self, market: str) -> Estimator | None:
        with self._lock:
            if market not in self._est:
                f = RESULTS_DIR / market / "events.parquet"
                if not f.exists():
                    self._est[market] = None
                else:
                    ev = pd.read_parquet(f)
                    rp = RESULTS_DIR / market / "model_report.json"
                    use_knn = json.loads(rp.read_text()).get("use_knn", True) if rp.exists() else True
                    self._est[market] = Estimator(ev, use_knn=use_knn)
            return self._est[market]

    def model(self, market: str):
        f = RESULTS_DIR / market / "model.pkl"
        return pickle.loads(f.read_bytes()) if f.exists() else None

    def read_json(self, market: str, name: str):
        f = RESULTS_DIR / market / name
        return json.loads(f.read_text()) if f.exists() else None

    # ------------------------------------------------------------------ meta
    def meta(self) -> dict:
        out = {"markets": {}, "strategies": {}, "limitations": LIMITATIONS, "horizons": HORIZONS}
        for m, mc in self.cfg["markets"].items():
            upd = META_DIR / f"{m}_update.json"
            out["markets"][m] = {"label": mc["label"], "currency": mc["currency"], "eligibility": mc["eligibility"],
                                 "costs": mc["costs"], "update": json.loads(upd.read_text()) if upd.exists() else None}
        for sid, s in SPECS.items():
            out["strategies"][sid] = {"name": s["name"], "short": s["short"], "params": s["params"], "states": [x["name"] for x in s["states"]],
                                      "invalidation": s["invalidation"], "active": ACTIVE[sid],
                                      "rules": {c: [r["label"] for r in rs] for c, rs in s["conditions"].items()}}
        return out

    # ------------------------------------------------------------------ screening
    @serialised
    def screen(self, market: str, overrides: dict | None = None) -> dict:
        overrides = overrides or {}
        cfg = load_config({"markets": {market: {"eligibility": overrides.get("eligibility", {})}}})
        mc = cfg["markets"][market]
        p = self.panel(market)
        est = self.estimator(market)
        elig = p.eligibility(mc["eligibility"])
        t = p.T - 1
        rows = []
        strategies = {}
        custom = bool(overrides.get("strategies"))
        for sid, spec in SPECS.items():
            s = make(sid, (overrides.get("strategies") or {}).get(sid))
            strategies[sid] = s
            codes = s.evaluate(p, elig).iloc[t].to_numpy()
            lv = spec["levels"]
            stop = p.get(lv["stop"]).iloc[t].to_numpy() if lv.get("stop") else np.full(p.N, np.nan)
            tgt = p.get(lv["target"]).iloc[t].to_numpy() if lv.get("target") else np.full(p.N, np.nan)
            for j in np.nonzero(codes)[0]:
                st = s.state_names[codes[j] - 1]
                rows.append(self._row(p, est, sid, st, int(j), t, float(stop[j]), float(tgt[j]), mc))
        # confluence: tickers with >1 actionable strategy (reported, not double counted)
        by = {}
        for r in rows:
            if r["state"] in ACTIONABLE[r["strategy"]]:
                by.setdefault(r["symbol"], []).append(r["strategy"])
        for r in rows:
            others = [x for x in by.get(r["symbol"], []) if x != r["strategy"]]
            r["confluence"] = others
        return {"market": market, "date": str(p.dates[t].date()), "universe": int(p.N), "eligible": int(elig.iloc[t].sum()),
                "custom_params": custom, "rows": rows, "currency": mc["currency"],
                "note": "Estimates come from historical comparable setups under DEFAULT strategy parameters; they are estimates, not guarantees." +
                        (" Custom thresholds are active: history shown is for the default thresholds." if custom else "")}

    def _fvec(self, p: Panel, t: int, j: int) -> dict:
        return {n: float(p.get(f, **a).iat[t, j]) for n, f, a in EVENT_FEATURES}

    def _row(self, p, est, sid, st, j, t, stop, tgt, mc) -> dict:
        x = self._fvec(p, t, j)
        close = float(p.close.iat[t, j])
        raw = float(p.raw_close.iat[t, j])
        r = {"symbol": p.tickers[j], "name": str(p.names.iat[j]), "sector": p.sector.iat[j], "price": raw,
             "ret1w": x["ret5"], "ret1m": x["ret20"], "rs_rank": x["rs_pct"], "rvol": x["rvol"], "atr_pct": x["atr_pct"],
             "strategy": sid, "strategy_name": SPECS[sid]["short"], "state": st, "actionable": st in ACTIONABLE[sid],
             "invalidated": st == "INVALIDATED"}
        e = est.estimate(sid, st, x) if (est and st != "INVALIDATED") else None
        r["est"] = None
        if e:
            bh = e["best_h"]; b = e["by_h"][bh]
            r["est"] = {str(H): {"mean": v["mean"], "lo": v["lo"], "hi": v["hi"]} for H, v in e["by_h"].items()}
            r.update(est_1w=e["by_h"].get(5, {}).get("mean"), est_3w=e["by_h"].get(15, {}).get("mean"), est_5w=e["by_h"].get(25, {}).get("mean"),
                     win_rate=b["win"], best_h=bh, score=e["score"], n_hist=e["n"], n_eff=e["n_eff"], es10=b["es10"])
            # target: technical level if available else historically evaluated median favourable excursion
            tg, src = (tgt, "technical level") if np.isfinite(tgt) and tgt > close else (close * (1 + max(b["median_mfe"], 0.0)), f"median MFE of comparable setups ({bh}d)")
        else:
            tg, src = (tgt, "technical level") if np.isfinite(tgt) and tgt > close else (np.nan, None)
        sp = stop if np.isfinite(stop) else np.nan
        # levels are on the adjusted-price scale; rescale to the displayed (unadjusted) price
        f = raw / close if close else 1.0
        r.update(entry=raw, stop=sp * f if np.isfinite(sp) else None, target=tg * f if np.isfinite(tg) else None, target_source=src)
        r["rr"] = ((r["target"] - raw) / (raw - r["stop"])) if (r["target"] and r["stop"] and raw > r["stop"]) else None
        return r

    # ------------------------------------------------------------------ detail
    @serialised
    def detail(self, market: str, symbol: str, overrides: dict | None = None, bars: int = 320) -> dict:
        p = self.panel(market)
        est = self.estimator(market)
        if symbol not in p.tickers:
            raise KeyError(symbol)
        j = int(p.tickers.get_loc(symbol)); t = p.T - 1
        cfg = load_config({"markets": {market: {"eligibility": (overrides or {}).get("eligibility", {})}}})
        mc = cfg["markets"][market]
        elig = bool(p.eligibility(mc["eligibility"]).iat[t, j])
        s0 = max(0, p.T - bars)
        f = (p.raw_close / p.close).iloc[s0:, j].to_numpy()          # show unadjusted price scale
        d = [x.strftime("%Y-%m-%d") for x in p.dates[s0:]]
        col = lambda df: df.iloc[s0:, j].to_numpy()
        candles = [{"time": d[i], "open": r(o), "high": r(h), "low": r(l), "close": r(c), "volume": float(v) if v == v else None}
                   for i, (o, h, l, c, v) in enumerate(zip(col(p.open) * f, col(p.high) * f, col(p.low) * f, col(p.close) * f, col(p.volume)))
                   if o == o]
        def line(name, **a):
            arr = col(p.get(name, **a)) * f
            return [{"time": d[i], "value": r(v)} for i, v in enumerate(arr) if v == v]
        out = {"symbol": symbol, "name": str(p.names.iat[j]), "sector": p.sector.iat[j], "market": market, "eligible": elig,
               "currency": mc["currency"], "date": d[-1], "candles": candles,
               "overlays": {"EMA20": line("ema", n=20), "SMA50": line("sma", n=50), "SMA200": line("sma", n=200),
                            "BB upper": line("bb_upper"), "BB lower": line("bb_lower")}}
        # eligibility checklist
        e = mc["eligibility"]
        mcap = p.get("mcap").iat[t, j]
        chk = [("Market cap", mcap, e["min_mcap"], mcap >= e["min_mcap"]), ("Price", p.raw_close.iat[t, j], e["min_price"], p.raw_close.iat[t, j] >= e["min_price"]),
               ("20d avg traded value", p.get("adv_value").iat[t, j], e["min_adv_value"], p.get("adv_value").iat[t, j] >= e["min_adv_value"]),
               ("ATR(14)/price", p.get("atr_pct").iat[t, j], f"{e['atr_pct_min']:.0%}–{e['atr_pct_max']:.0%}", e["atr_pct_min"] <= p.get("atr_pct").iat[t, j] <= e["atr_pct_max"]),
               ("Trading history (bars)", p.get("bars").iat[t, j], e["min_history"], p.get("bars").iat[t, j] >= e["min_history"])]
        out["eligibility_checks"] = [{"label": a, "value": r(b), "threshold": c if isinstance(c, str) else float(c), "pass": bool(dd)} for a, b, c, dd in chk]
        # structure: pivots, resistance/support
        k = 3
        hi_, lo_ = p.high.iloc[:, j].to_numpy(), p.low.iloc[:, j].to_numpy()
        piv = []
        for i in range(max(k, s0), p.T - k):
            if all(hi_[i] > hi_[i - m] and hi_[i] >= hi_[i + m] for m in range(1, k + 1)):
                piv.append({"time": p.dates[i].strftime("%Y-%m-%d"), "price": r(hi_[i] * p.raw_close.iat[i, j] / p.close.iat[i, j]), "type": "high"})
            if all(lo_[i] < lo_[i - m] and lo_[i] <= lo_[i + m] for m in range(1, k + 1)):
                piv.append({"time": p.dates[i].strftime("%Y-%m-%d"), "price": r(lo_[i] * p.raw_close.iat[i, j] / p.close.iat[i, j]), "type": "low"})
        out["pivots"] = piv
        fl = float(f[-1])
        lv = lambda name, **a: (lambda v: None if v != v else float(v) * fl)(p.get(name, **a).iat[t, j])
        out["levels"] = {"resistance": lv("vcp_res"), "swing_low": lv("swing_low", k=3), "swing_high": lv("swing_high", k=3),
                         "pullback_support": lv("pb_support"), "high_20d": lv("high_n", n=20), "high_52w": lv("high_n", n=252)}
        bl = p.get("vcp_base_len").iat[t, j]
        dsh = p.get("days_since_high").iat[t, j]
        out["patterns"] = {"base_start": d[-1 - int(bl)] if bl == bl and int(bl) < len(d) else None,
                           "base_low": lv("vcp_base_low"), "contractions": None if p.get("vcp_n").iat[t, j] != p.get("vcp_n").iat[t, j] else int(p.get("vcp_n").iat[t, j]),
                           "pullback_high_time": d[-1 - int(dsh)] if dsh == dsh and int(dsh) < len(d) else None,
                           "pullback_high": lv("high_n", n=20), "pullback_low": lv("pb_low"), "pullback_days": None if dsh != dsh else int(dsh)}
        out["indicators"] = {n: (None if (v := p.get(fn, **a).iat[t, j]) != v else float(v)) for n, fn, a in EVENT_FEATURES}
        # strategies: explanation, status, estimates, levels, distributions
        strat = []
        for sid, spec in SPECS.items():
            s = make(sid, (overrides or {}).get("strategies", {}).get(sid) if overrides else None)
            codes = s.evaluate(p, p.eligibility(mc["eligibility"])).iat[t, j]
            st = s.state_names[codes - 1] if codes else None
            ex = s.explain(p, t, j)
            item = {"id": sid, "name": spec["name"], "state": st, "explain": ex, "invalidation": spec["invalidation"]}
            if st and st != "INVALIDATED" and est:
                x = self._fvec(p, t, j)
                en = est.estimate(sid, st, x)
                if en:
                    item["estimate"] = {"n": en["n"], "n_eff": en["n_eff"], "k": en["k"], "best_h": en["best_h"], "scores": en["scores_by_h"],
                                        "by_h": en["by_h"], "hist": {str(H): est.distribution(sid, st, H, x) for H in HORIZONS}}
                lvl = spec["levels"]
                stp = p.get(lvl["stop"]).iat[t, j] if lvl.get("stop") else np.nan
                tg = p.get(lvl["target"]).iat[t, j] if lvl.get("target") else np.nan
                item["levels"] = {"entry": float(p.raw_close.iat[t, j]), "stop": None if stp != stp else float(stp) * fl,
                                  "target": None if tg != tg else float(tg) * fl}
            strat.append(item)
        out["strategies"] = strat
        return _clean(out)

    # ------------------------------------------------------------------ monthly replay
    def monthly(self, market: str, year: int | None = None, overrides: dict | None = None) -> dict:
        key = (market, year, json.dumps(overrides or {}, sort_keys=True))
        if key not in self._monthly:
            self._monthly[key] = self._monthly_calc(market, year, overrides)
        return self._monthly[key]

    @serialised
    def _monthly_calc(self, market: str, year: int | None = None, overrides: dict | None = None) -> dict:
        """Calendar-month walk: at each month's first session, which stocks passed the filters (computed from data
        through the PRIOR close only), and what a buy-at-open / sell-at-last-close hold of that month returned."""
        from ..backtest.costs import cost_params, net_return
        overrides = overrides or {}
        cfg = load_config({"markets": {market: {"eligibility": overrides.get("eligibility", {})}}})
        mc = cfg["markets"][market]; cp = cost_params(mc)
        p = self.panel(market)
        year = year or int(p.dates[-1].year)
        elig = p.eligibility(mc["eligibility"])
        codes = {}
        for sid in SPECS:
            s = make(sid, (overrides.get("strategies") or {}).get(sid))
            codes[sid] = (s, s.evaluate(p, elig).to_numpy())
        O, H, L, C = (x.to_numpy() for x in (p.open, p.high, p.low, p.close))
        rs = p.get("rs_pct").to_numpy(); bench = p.bench.to_numpy()
        months = []
        for m in range(1, 13):
            idx = np.nonzero((p.dates.year == year) & (p.dates.month == m))[0]
            if len(idx) == 0:
                continue
            i0, i1 = int(idx[0]), int(idx[-1])
            if i0 == 0:
                continue
            sig = i0 - 1
            partial = i1 == p.T - 1 and (p.dates[i1] + pd.offsets.BDay(1)).month == m   # month still in progress
            picks = {}
            for sid, (s, cv) in codes.items():
                for j in np.nonzero(cv[sig])[0]:
                    st = s.state_names[cv[sig, j] - 1]
                    if st not in ACTIVE[sid]:
                        continue
                    e0, x0 = O[i0, j], C[i1, j]
                    if not (np.isfinite(e0) and np.isfinite(x0)) or e0 <= 0:
                        continue            # no tradable open / no exit price (halted or delisted)
                    ent = e0 * (1 + cp["slip"]); ex = x0 * (1 - cp["slip"])
                    pk = picks.setdefault(int(j), {"symbol": p.tickers[j], "name": str(p.names.iat[j]), "sector": p.sector.iat[j],
                        "entry": float(p.raw_close.iat[i0, j] / C[i0, j] * e0), "signals": [], "rs_rank": r(rs[sig, j]),
                        "gross": float(x0 / e0 - 1), "net": float(net_return(float(ent), float(ex), cp)),
                        "mae": r(np.nanmin(L[i0:i1 + 1, j]) / e0 - 1), "mfe": r(np.nanmax(H[i0:i1 + 1, j]) / e0 - 1)})
                    pk["signals"].append({"strategy": sid, "state": st})
            ps = sorted(picks.values(), key=lambda x: -x["net"])
            def agg(rows):
                if not rows:
                    return {"n": 0}
                n = np.array([x["net"] for x in rows]); g = np.array([x["gross"] for x in rows])
                return {"n": len(rows), "net": float(n.mean()), "gross": float(g.mean()), "median": float(np.median(n)),
                        "win": float((n > 0).mean()), "best": float(n.max()), "worst": float(n.min())}
            by = {sid: agg([x for x in ps if any(g["strategy"] == sid for g in x["signals"])]) for sid in SPECS}
            b0, b1 = bench[sig], bench[i1]
            months.append({"month": f"{year}-{m:02d}", "signal_date": str(p.dates[sig].date()), "entry_date": str(p.dates[i0].date()),
                           "exit_date": str(p.dates[i1].date()), "sessions": i1 - i0 + 1, "partial": bool(partial),
                           "eligible": int(elig.iloc[sig].sum()), "bench": r(b1 / b0 - 1) if np.isfinite(b0) and np.isfinite(b1) else None,
                           "all": agg(ps), "by_strategy": by, "picks": ps})
        done = [x for x in months if x["all"]["n"]]
        summ = None
        if done:
            nets = np.array([x["all"]["net"] for x in done])
            bm = np.array([x["bench"] if x["bench"] is not None else np.nan for x in done])
            summ = {"months": len(done), "avg_net": float(nets.mean()), "hit_months": float((nets > 0).mean()),
                    "compound": float(np.prod(1 + nets) - 1), "bench_compound": float(np.nanprod(1 + bm) - 1),
                    "beat_bench_months": int(np.nansum(nets > bm)), "picks": int(sum(x["all"]["n"] for x in done)),
                    "pick_win": float(np.mean([y["net"] > 0 for x in done for y in x["picks"]]))}
        return _clean({"market": market, "year": year, "currency": mc["currency"], "benchmark": mc["benchmark"], "months": months, "summary": summ,
                       "notes": ["Filters = eligibility + the ACTIVE signal states of every strategy (" + "; ".join(f"{k}: {'/'.join(v)}" for k, v in ACTIVE.items()) + "), evaluated on the close BEFORE the month's first session — no later data used.",
                                 "Entry = first session's open + slippage; exit = last session's close − slippage; costs and (India) 20% STCG tax applied. No stops or targets — a pure buy-and-hold of the month.",
                                 "Basket = equal-weight of unique tickers (a stock flagged by several strategies counts once). Benchmark return is prior close → month-end close.",
                                 "Survivorship: the universe is today's constituents, so past months are flattered. Market caps use current share counts. Current month is marked-to-market, not final."]})

    # ------------------------------------------------------------------ sectors
    @serialised
    def sectors(self, market: str) -> dict:
        p = self.panel(market); t = p.T - 1
        secs = sorted(set(p.sector))
        rows = []
        for s in secs:
            j = int(np.where(p.sector.values == s)[0][0])
            g = lambda name, **a: (lambda v: None if v != v else float(v))(p.get(name, **a).iat[t, j])
            rows.append({"sector": s, "n": int((p.sector == s).sum()), "r5": g("sector_ret", n=5, adj=True), "r10": g("sector_ret", n=10, adj=True),
                         "r20": g("sector_ret", n=20, adj=True), "r60": g("sector_ret", n=60, adj=True), "abs5": g("sector_ret", n=5, adj=False),
                         "rank20": g("sector_rank_pct", n=20), "accel": g("sector_accel"), "breadth": g("sector_breadth", n=20)})
        # history for heatmap: 20d adjusted return every 5 sessions over last year
        hist = p.get("sector_ret", n=20, adj=True)
        idx = list(range(max(0, p.T - 260), p.T, 5))
        cols = {s: int(np.where(p.sector.values == s)[0][0]) for s in secs}
        heat = {"dates": [p.dates[i].strftime("%Y-%m-%d") for i in idx], "sectors": secs,
                "z": [[None if hist.iat[i, cols[s]] != hist.iat[i, cols[s]] else float(hist.iat[i, cols[s]]) for i in idx] for s in secs]}
        return _clean({"date": str(p.dates[t].date()), "rows": rows, "heatmap": heat})


SVC = Service()
def r(v): return None if v != v else round(float(v), 4)
