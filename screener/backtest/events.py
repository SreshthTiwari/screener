"""Signal -> event extraction (de-duplicated), feature snapshots and trade outcomes."""
from __future__ import annotations
import numpy as np, pandas as pd, numba as nb

from ..config import HORIZONS
from ..indicators.panel import Panel
from . import sim
from .costs import cost_params, net_return

# features captured at signal time (used for conditional estimates, kNN comparables and the ML model)
EVENT_FEATURES = [("ret5", "ret", {"n": 5}), ("ret20", "ret", {"n": 20}), ("ret60", "ret", {"n": 60}),
                  ("rs_pct", "rs_pct", {}), ("rvol", "rvol", {"n": 20}), ("atr_pct", "atr_pct", {"n": 14}),
                  ("rsi14", "rsi", {"n": 14}), ("rsi2", "rsi", {"n": 2}), ("dist_high", "dist_high", {"n": 252}),
                  ("px_ema20", "px_ema", {"n": 20}), ("px_sma50", "px_sma", {"n": 50}), ("zscore", "zscore", {"n": 20}),
                  ("bb_bw_pct", "bb_bw_pct", {}), ("er20", "er", {"n": 20}), ("adx", "adx", {"n": 14}),
                  ("turnover_pct", "turnover_pct", {"n": 20}), ("range10", "range_pct", {"n": 10}),
                  ("bench_ret20", "bench_ret", {"n": 20}), ("bench_trend", "bench_trend", {})]
FEATURE_NAMES = [f[0] for f in EVENT_FEATURES]


@nb.njit(cache=True)
def dedupe(mask, cooldown):
    T, N = mask.shape
    out = np.zeros((T, N), np.bool_)
    for j in range(N):
        last = -10 ** 9
        for t in range(T):
            if mask[t, j] and t - last >= cooldown:
                out[t, j] = True
                last = t
    return out


def make_events(p: Panel, mask: np.ndarray, strategy: str, state: str, level_stop: pd.DataFrame | None,
                level_tgt: pd.DataFrame | None, cooldown: int, lo: int = 0, hi: int | None = None,
                dedupe_on: bool = True) -> pd.DataFrame:
    m = mask.copy()
    m[:lo] = False
    if hi is not None:
        m[hi + 1:] = False
    if dedupe_on:
        m = dedupe(m, cooldown)
    t, j = np.nonzero(m)
    ev = pd.DataFrame({"strategy": strategy, "state": state, "ti": t.astype(np.int64), "ji": j.astype(np.int64)})
    ev["market"] = p.market
    ev["ticker"] = p.tickers[j].to_numpy()
    ev["date"] = p.dates[t]
    ev["sector"] = p.sector.to_numpy()[j]
    atr = p.get("atr", n=14).to_numpy()
    ev["atr"] = atr[t, j].astype(float)
    ev["adv_value"] = p.get("adv_value", n=20).to_numpy()[t, j].astype(float)
    ev["close"] = p.close.to_numpy()[t, j].astype(float)
    ev["stop_lvl"] = level_stop.to_numpy()[t, j].astype(float) if level_stop is not None else np.nan
    ev["tgt_lvl"] = level_tgt.to_numpy()[t, j].astype(float) if level_tgt is not None else np.nan
    for name, f, args in EVENT_FEATURES:
        ev[name] = p.get(f, **args).to_numpy()[t, j].astype(float)
    return ev


MODE = {None: 0, "pct": 1, "atr": 2, "struct": 3}


def run_outcomes(p: Panel, ev: pd.DataFrame, H: int, rule: dict, mcfg: dict, arrays: dict | None = None) -> pd.DataFrame:
    """Simulate every event under an exit rule. Returns frame aligned to ev with net/gross returns etc."""
    a = arrays or {"o": p.np(p.open), "h": p.np(p.high), "l": p.np(p.low), "c": p.np(p.close)}
    cp = cost_params(mcfg)
    sm, sv = rule.get("stop") or (None, 0.0)
    tm, tv = rule.get("target") or (None, 0.0)
    trail = rule.get("trail_atr") or 0.0
    xi, ent, ex, rs, mfe, mae = sim.simulate(a["o"], a["h"], a["l"], a["c"], ev["ti"].to_numpy(), ev["ji"].to_numpy(),
                                             ev["stop_lvl"].to_numpy(float), ev["tgt_lvl"].to_numpy(float),
                                             ev["atr"].to_numpy(float), H, MODE[sm], float(sv), MODE[tm], float(tv),
                                             float(trail), cp["slip"], cp["stop_slip"])
    out = pd.DataFrame({"xi": xi, "entry": ent, "exit": ex, "reason": rs, "mfe": mfe, "mae": mae}, index=ev.index)
    valid = xi >= 0
    net = np.full(len(ev), np.nan)
    net[valid] = net_return(pd.Series(ent[valid]), pd.Series(ex[valid]), cp).to_numpy()
    out["net"] = net
    out["gross"] = ex / ent - 1
    b = p.bench.to_numpy()
    bx = np.where(valid, b[np.clip(xi, 0, len(b) - 1)], np.nan)
    out["bret"] = bx / b[ev["ti"].to_numpy()] - 1
    return out


def attach_horizons(p: Panel, ev: pd.DataFrame, mcfg: dict, horizons=HORIZONS) -> pd.DataFrame:
    """Fixed-duration, no-stop outcomes for each horizon (the basis of conditional-return estimates)."""
    a = {"o": p.np(p.open), "h": p.np(p.high), "l": p.np(p.low), "c": p.np(p.close)}
    ev = ev.copy()
    for H in horizons:
        o = run_outcomes(p, ev, H, {}, mcfg, a)
        ev[f"net_{H}"], ev[f"mfe_{H}"], ev[f"mae_{H}"], ev[f"bret_{H}"], ev[f"xi_{H}"] = o["net"], o["mfe"], o["mae"], o["bret"], o["xi"]
    return ev
