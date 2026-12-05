"""Backtest orchestration: signals -> events -> trade simulation -> event & portfolio statistics.

Everything is computed from the same Panel/feature definitions used by live screening."""
from __future__ import annotations
import itertools, json, time
import numpy as np, pandas as pd

from ..config import HORIZONS, RESULTS_DIR, load_config
from ..indicators.panel import Panel, FEATURES
from ..indicators import kernels
from ..strategies import make, SPECS
from . import events as E, sim
from .costs import cost_params
from .metrics import trade_stats, portfolio_stats, curves

ACTIVE = {"momentum": ["QUALIFIED"], "vcp": ["READY", "BREAKOUT"], "pullback": ["READY", "CONFIRMED"],
          "sector": ["QUALIFIED"], "meanrev": ["OVERSOLD", "READY", "CONFIRMED"]}
NON_TRADEABLE = {"INVALIDATED"}
WARMUP = 260


def _clean(o):
    if isinstance(o, dict): return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)): return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, (np.bool_,)): return bool(o)
    if isinstance(o, pd.Timestamp): return str(o.date())
    return o


def jdump(obj, path):
    """JSON writer that maps NaN/inf -> null (browsers cannot parse NaN)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean(obj)))


def signal_codes(p: Panel, cfg: dict, params: dict[str, dict] | None = None, elig: pd.DataFrame | None = None) -> dict:
    """{strategy_id: (Strategy, codes DataFrame)} for every strategy."""
    elig = elig if elig is not None else p.eligibility(cfg["markets"][p.market]["eligibility"])
    out = {}
    for sid in SPECS:
        s = make(sid, (params or {}).get(sid))
        out[sid] = (s, s.evaluate(p, elig))
    return out


def strategy_events(p: Panel, sigs: dict, cfg: dict, lo=WARMUP, hi=None, states=None, with_horizons=True) -> pd.DataFrame:
    parts = []
    cd = cfg["backtest"]["cooldown_days"]
    for sid, (s, codes) in sigs.items():
        cv = codes.to_numpy()
        lv = s.spec["levels"]
        stop = p.get(lv["stop"]) if lv.get("stop") else None
        tgt = p.get(lv["target"]) if lv.get("target") else None
        for k, name in enumerate(s.state_names, start=1):
            if name in NON_TRADEABLE or (states and name not in states.get(sid, s.state_names)):
                continue
            ev = E.make_events(p, cv == k, sid, name, stop, tgt, cd, lo, hi)
            if len(ev):
                parts.append(ev)
    ev = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    return E.attach_horizons(p, ev, cfg["markets"][p.market]) if with_horizons and len(ev) else ev


def combo_events(p: Panel, sigs: dict, cfg: dict, lo=WARMUP, hi=None) -> pd.DataFrame:
    """Confluence signals: tickers where >=2 strategies are simultaneously in an active state. Treated as ONE
    event (not independent evidence) with its own historical statistics."""
    act = {}
    for sid, (s, codes) in sigs.items():
        ks = [i + 1 for i, n in enumerate(s.state_names) if n in ACTIVE[sid]]
        act[sid] = np.isin(codes.to_numpy(), ks)
        # mean-reversion (oversold) and momentum strategies are structurally opposed; kept anyway, n will be ~0
    cd = cfg["backtest"]["cooldown_days"]
    parts = []
    def lv(name_key):
        fr = []
        for sid in sigs:
            L = SPECS[sid]["levels"].get(name_key)
            fr.append(p.get(L).to_numpy() if L else np.full((p.T, p.N), np.nan, np.float32))
        return np.stack(fr)
    stops, tgts = lv("stop"), lv("target")
    sids = list(sigs)
    combos = [(a, b) for a, b in itertools.combinations(sids, 2)]
    for a, b in combos:
        m = act[a] & act[b]
        ia, ib = sids.index(a), sids.index(b)
        st = pd.DataFrame(np.fmax(stops[ia], stops[ib]), index=p.dates, columns=p.tickers)
        tg = pd.DataFrame(np.fmin(tgts[ia], tgts[ib]), index=p.dates, columns=p.tickers)
        ev = E.make_events(p, m, f"{a}+{b}", "ACTIVE", st, tg, cd, lo, hi)
        if len(ev): parts.append(ev)
    cnt = sum(act[s].astype(np.int8) for s in sids)
    st = pd.DataFrame(np.nanmax(stops, axis=0), index=p.dates, columns=p.tickers)
    ev = E.make_events(p, cnt >= 2, "confluence2", "ACTIVE", st, None, cd, lo, hi)
    if len(ev): parts.append(ev)
    ev = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    return E.attach_horizons(p, ev, cfg["markets"][p.market]) if len(ev) else ev


def baseline_events(p: Panel, cfg: dict, elig: pd.DataFrame, lo=WARMUP, hi=None, rand_like: pd.DataFrame | None = None,
                    draws: int = 5, with_horizons=True) -> pd.DataFrame:
    """Benchmarks of the same machinery: top-decile momentum (126d return), 52-week-high momentum (top decile of
    proximity to the 252d high), and random selection from the same eligible universe."""
    cd = cfg["backtest"]["cooldown_days"]
    parts = []
    e = elig.to_numpy()
    r126 = p.get("ret", n=126).to_numpy(np.float64)
    r126 = np.where(e, r126, np.nan)
    top = kernels.xs_pct_rank(r126) >= 90
    dh = np.where(e, p.get("dist_high", n=252).to_numpy(np.float64), np.nan)
    wh = kernels.xs_pct_rank(dh) >= 90
    for key, m in (("base_topdecile", top), ("base_52wh", wh)):
        ev = E.make_events(p, m, key, "ACTIVE", None, None, cd, lo, hi)
        if len(ev): parts.append(ev)
    if rand_like is not None and len(rand_like):
        rng = np.random.default_rng(cfg["backtest"]["seed"])
        for (sid, st), g in rand_like.groupby(["strategy", "state"]):
            counts = g.groupby("ti").size()
            rows = []
            for dr in range(draws):
                for ti, n in counts.items():
                    cand = np.flatnonzero(e[ti])
                    if len(cand) == 0: continue
                    pick = rng.choice(cand, size=min(n, len(cand)), replace=False)
                    rows.append(np.column_stack([np.full(len(pick), ti), pick, np.full(len(pick), dr)]))
            if not rows: continue
            arr = np.vstack(rows)
            t, j, dr_ = arr[:, 0], arr[:, 1], arr[:, 2]
            m2 = np.zeros((p.T, p.N), bool); m2[t, j] = True
            base = E.make_events(p, m2, f"random|{sid}", st, None, None, cd, lo, hi, dedupe_on=False)
            # draw index (events from draw 0 are the portfolio sample)
            keyed = {(a, b): d for a, b, d in zip(t, j, dr_) if True}
            base["draw"] = [keyed[(a, b)] if (a, b) in keyed else 0 for a, b in zip(base.ti, base.ji)]
            parts.append(base)
    ev = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if "draw" not in ev.columns and len(ev): ev["draw"] = 0
    if len(ev): ev["draw"] = ev["draw"].fillna(0)
    return E.attach_horizons(p, ev, cfg["markets"][p.market]) if with_horizons and len(ev) else ev


# ---------------------------------------------------------------------------------------------- portfolio
def portfolio_run(p: Panel, ev: pd.DataFrame, out: pd.DataFrame, rule: dict, cfg: dict, arrays: dict, lo: int, hi: int,
                  max_pos: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    bt = cfg["backtest"]
    mcfg = cfg["markets"][p.market]
    cp = cost_params(mcfg)
    max_pos = max_pos or bt["max_positions"]
    e = ev["ti"].to_numpy() + 1
    x = out["xi"].to_numpy()
    j = ev["ji"].to_numpy()
    rng = np.random.default_rng(bt["seed"])
    pri = rng.random(len(ev)) if bt["rank_by"] == "random" else np.nan_to_num(ev[bt["rank_by"]].to_numpy(float), nan=0.0)
    order = np.lexsort((-pri, e))
    acc = sim.accept_trades(e.astype(np.int64), x.astype(np.int64), j.astype(np.int64), order.astype(np.int64), p.T, p.N, max_pos)
    frac = bt["position_fraction"] or 1.0 / max_pos
    w = np.full(len(ev), frac)
    if bt["sizing"] == "risk" and rule.get("stop"):
        m, v = rule["stop"]
        ent = out["entry"].to_numpy()
        if m == "pct": dist = np.full(len(ev), v)
        elif m == "atr": dist = v * ev["atr"].to_numpy() / ent
        else: dist = (ent - ev["stop_lvl"].to_numpy()) / ent
        w = np.clip(bt["risk_per_trade"] / np.where(dist > 0.002, dist, np.nan), 0, bt["max_position_weight"])
        w = np.nan_to_num(w, nan=frac)
    dr, expo = sim.portfolio_daily(arrays["c"], e.astype(np.int64), x.astype(np.int64), j.astype(np.int64),
                                   np.nan_to_num(out["entry"].to_numpy()), np.nan_to_num(out["exit"].to_numpy()), w, acc,
                                   cp["fee_buy"], cp["fee_sell"], cp["tax"], p.T)
    return dr[lo:hi + 1], expo[lo:hi + 1], acc


def evaluate_set(p, ev, rule, H, cfg, arrays, lo, hi, want_curves=False, draw_stats=True) -> dict:
    """Event + portfolio statistics for one (signal set, exit rule, horizon)."""
    mcfg = cfg["markets"][p.market]
    ev = ev[(ev.ti >= lo) & (ev.ti <= hi)]
    if len(ev) == 0:
        return {"n_signals": 0}
    out = E.run_outcomes(p, ev, H, rule, mcfg, arrays)
    valid = out["xi"] >= 0
    st = trade_stats(out["net"], out["mfe"], out["mae"], out["bret"])
    res = {"n_signals": int(valid.sum()), **{f"ev_{k}": v for k, v in st.items()}}
    res["reason_mix"] = {sim.REASON[k]: int((out["reason"] == k).sum()) for k in range(5) if (out["reason"] == k).any()}
    pev = ev[ev["draw"] == 0] if "draw" in ev.columns else ev
    pout = out.loc[pev.index]
    pv = pev[pout["xi"] >= 0]; po = pout.loc[pv.index]
    dr, expo, acc = portfolio_run(p, pv, po, rule, cfg, arrays, lo, hi)
    ps = portfolio_stats(dr, expo, p.dates[lo:hi + 1], mcfg["risk_free"])
    res.update({f"pf_{k}": v for k, v in ps.items()})
    res["n_trades"] = int(acc.sum())
    if acc.any():
        tn = po["net"].to_numpy()[acc]
        wins, losses = tn[tn > 0].sum(), -tn[tn < 0].sum()
        res["pf_profit_factor"] = float(wins / losses) if losses > 0 else None
        res["pf_trade_win_rate"] = float((tn > 0).mean())
        res["pf_trade_mean"] = float(tn.mean())
    if want_curves:
        res["curves"] = curves(dr, p.dates[lo:hi + 1])
        res["returns_hist"] = np.histogram(np.clip(out["net"].dropna(), -0.5, 1.0), bins=40, range=(-0.5, 1.0))[0].tolist()
    return res


def benchmark_stats(p: Panel, lo: int, hi: int, mcfg: dict) -> dict:
    b = p.bench.iloc[lo:hi + 1].to_numpy()
    dr = np.r_[0.0, b[1:] / b[:-1] - 1]
    return {**portfolio_stats(dr, np.ones_like(dr), p.dates[lo:hi + 1], mcfg["risk_free"]), "curves": curves(dr, p.dates[lo:hi + 1])}


def run_backtest(market: str, cfg: dict | None = None, panel: Panel | None = None, out_dir=None, log=print) -> dict:
    cfg = cfg or load_config()
    t0 = time.time()
    p = panel or Panel.load(market, cfg)
    mcfg = cfg["markets"][market]
    elig = p.eligibility(mcfg["eligibility"])
    sigs = signal_codes(p, cfg, elig=elig)
    log(f"[{market}] panel {p.T}x{p.N}; signals computed in {time.time()-t0:.1f}s")
    ev_s = strategy_events(p, sigs, cfg)
    ev_c = combo_events(p, sigs, cfg)
    ev_b = baseline_events(p, cfg, elig, rand_like=ev_s[ev_s.state.isin(sum(ACTIVE.values(), []))] if len(ev_s) else None)
    ev_all = pd.concat([ev_s, ev_c, ev_b], ignore_index=True)
    if "draw" not in ev_all: ev_all["draw"] = 0
    ev_all["draw"] = ev_all["draw"].fillna(0).astype(int)
    log(f"[{market}] events: {len(ev_all)} ({ev_all.groupby(['strategy','state']).size().shape[0]} signal sets) in {time.time()-t0:.1f}s")
    lo, hi = WARMUP, p.T - 1
    split = lo + int((1 - cfg["optimize"]["test_fraction"]) * (hi - lo))
    windows = {"all": (lo, hi), "holdout": (split, hi)}
    arrays = {"o": p.np(p.open), "h": p.np(p.high), "l": p.np(p.low), "c": p.np(p.close)}
    rows, curve_store = [], {}
    sets = list(ev_all.groupby(["strategy", "state"], sort=False))
    for (sid, st), g in sets:
        for wname, (wl, wh) in windows.items():
            for rname, rule in cfg["backtest"]["exit_rules"].items():
                for H in HORIZONS:
                    # struct exit is meaningless for sets without levels / baselines — still evaluated (time exit applies)
                    r = evaluate_set(p, g, rule, H, cfg, arrays, wl, wh, want_curves=(wname == "all" and rname in ("fixed", "struct", "trail")))
                    if not r.get("n_signals"): continue
                    c = r.pop("curves", None)
                    hist = r.pop("returns_hist", None)
                    row = {"market": market, "strategy": sid, "state": st, "window": wname, "exit": rname, "H": H, **r}
                    rows.append(row)
                    if c is not None:
                        curve_store.setdefault(f"{sid}__{st}", {})[f"{rname}|{H}"] = {**c, "hist": hist}
        log(f"[{market}] {sid}/{st}: done ({time.time()-t0:.0f}s)")
    bench = {w: benchmark_stats(p, a, b, mcfg) for w, (a, b) in windows.items()}
    od = out_dir or RESULTS_DIR / market
    od.mkdir(parents=True, exist_ok=True)
    meta = {"market": market, "generated": pd.Timestamp.now().isoformat(timespec="seconds"),
            "first_date": str(p.dates[lo].date()), "last_date": str(p.dates[-1].date()),
            "holdout_start": str(p.dates[split].date()), "n_tickers": p.N, "cfg": {"backtest": cfg["backtest"], "costs": mcfg["costs"],
            "eligibility": mcfg["eligibility"]},
            "limitations": LIMITATIONS}
    jdump({"meta": meta, "rows": rows, "benchmark": {k: {kk: vv for kk, vv in v.items() if kk != "curves"} for k, v in bench.items()}}, od / "backtest.json")
    jdump({"benchmark": bench["all"]["curves"], "sets": curve_store}, od / "curves.json")
    ev_all.drop(columns=["close"]).to_parquet(od / "events.parquet")
    log(f"[{market}] backtest saved: {len(rows)} rows in {time.time()-t0:.0f}s")
    return {"rows": len(rows), "events": len(ev_all)}


LIMITATIONS = [
    "Universe = CURRENT index constituents (S&P 500/400/600, Nifty 500). Yahoo Finance supplies no point-in-time membership "
    "and no delisted securities, so results carry SURVIVORSHIP BIAS (upward) — treat absolute returns as optimistic.",
    "Market cap in history = current shares outstanding × historical price (point-in-time share counts unavailable).",
    "Sector = current classification; sector indices are equal-weight composites of current constituents.",
    "Prices are dividend-adjusted (total-return basis); liquidity/price floors use unadjusted closes.",
    "Costs are modelled estimates (fees + fixed slippage); real fills for large sizes or illiquid names can be worse.",
    "Portfolio equity assumes positions are held at constant fraction of current equity (daily-rebalanced approximation); idle cash earns 0.",
]
