"""Technical entry/stop/target level features per strategy (registered in the shared feature registry so live
screening and backtests use identical levels). All use data up to and including the signal bar."""
from __future__ import annotations
import numpy as np, pandas as pd
from ..indicators.panel import feature


def _valid_stop(p, stop):
    """A long stop must sit below price; otherwise fall back to a 2-ATR stop."""
    fb = p.close - 2 * p.get("atr", n=14)
    return stop.where(stop < p.close, fb)


@feature("pb_support")
def f_pb_support(p, n=20, adv=10):
    """Structural support of a pullback = the higher of the swing low before the high and SMA50."""
    a, s = p.get("adv_low", n=n, adv=adv), p.get("sma", n=50)
    return pd.DataFrame(np.fmax(a.to_numpy(), s.to_numpy()), index=p.dates, columns=p.tickers)


@feature("lv_stop_momentum")
def f_lv_stop_mom(p, k=1.0):
    return _valid_stop(p, p.get("ema", n=20) - k * p.get("atr", n=14))


@feature("lv_stop_vcp")
def f_lv_stop_vcp(p, k=0.5):
    sl = p.get("swing_low", k=3)
    base = p.get("vcp_base_low")
    s = sl.where(sl.notna(), base) - k * p.get("atr", n=14)
    return _valid_stop(p, s)


@feature("lv_target_vcp")
def f_lv_target_vcp(p):
    """Measured move: resistance + (resistance - base low)."""
    res, bl = p.get("vcp_res"), p.get("vcp_base_low")
    t = res + (res - bl)
    return t.where(t > p.close)


@feature("lv_stop_pullback")
def f_lv_stop_pb(p, k=0.5):
    return _valid_stop(p, p.get("pb_support") - k * p.get("atr", n=14))


@feature("lv_target_pullback")
def f_lv_target_pb(p):
    """Retest of the prior (20-bar) high."""
    t = p.get("high_n", n=20)
    return t.where(t > p.close)


@feature("lv_stop_mr")
def f_lv_stop_mr(p):
    return _valid_stop(p, p.get("mr_stop"))


@feature("lv_target_mr")
def f_lv_target_mr(p):
    """Mean-reversion target: EMA20."""
    t = p.get("ema", n=20)
    return t.where(t > p.close)


@feature("bench_trend")
def f_bench_trend(p, n=200):
    """Benchmark close / its SMA_n - 1 (market-regime feature), broadcast to all tickers."""
    return p.bcast(p.bench / p.bench.rolling(n, min_periods=n).mean() - 1)
