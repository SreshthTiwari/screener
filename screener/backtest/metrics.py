from __future__ import annotations
import numpy as np, pandas as pd

THRESH_UP = (0.05, 0.10, 0.20, 0.30)
THRESH_DN = (0.05, 0.10, 0.20)


def trade_stats(net, mfe=None, mae=None, bret=None) -> dict:
    """Event-level statistics. `net` are net-of-cost(+tax) returns. Probabilities distinguish
    END-of-hold outcomes (p_end_*) from TOUCHED-during-trade outcomes (p_touch_*, from MFE/MAE)."""
    net = np.asarray(net, float)
    ok = ~np.isnan(net)
    n = int(ok.sum())
    out = {"n": n}
    if n == 0:
        return out
    x = net[ok]
    wins, losses = x[x > 0], x[x < 0]
    out.update(mean=float(x.mean()), median=float(np.median(x)), std=float(x.std(ddof=1)) if n > 1 else None,
               win_rate=float((x > 0).mean()),
               profit_factor=float(wins.sum() / -losses.sum()) if losses.sum() < 0 else None,
               p5=float(np.percentile(x, 5)), p25=float(np.percentile(x, 25)), p75=float(np.percentile(x, 75)),
               p95=float(np.percentile(x, 95)),
               es10=float(np.sort(x)[: max(1, int(0.1 * n))].mean()),
               avg_win=float(wins.mean()) if len(wins) else None, avg_loss=float(losses.mean()) if len(losses) else None)
    for t in THRESH_UP:
        out[f"p_end_up{int(t*100)}"] = float((x >= t).mean())
    for t in THRESH_DN:
        out[f"p_end_dn{int(t*100)}"] = float((x <= -t).mean())
    if mfe is not None:
        m = np.asarray(mfe, float)[ok]
        a = np.asarray(mae, float)[ok]
        out["avg_mfe"], out["avg_mae"] = float(np.nanmean(m)), float(np.nanmean(a))
        out["median_mfe"], out["median_mae"] = float(np.nanmedian(m)), float(np.nanmedian(a))
        for t in THRESH_UP:
            out[f"p_touch_up{int(t*100)}"] = float((m >= t).mean())
        for t in THRESH_DN:
            out[f"p_touch_dn{int(t*100)}"] = float((a <= -t).mean())
    if bret is not None:
        b = np.asarray(bret, float)[ok]
        ex = x - b
        out["bench_mean"] = float(np.nanmean(b))
        out["excess_mean"] = float(np.nanmean(ex))
        out["excess_win_rate"] = float((ex > 0).mean())
    return out


def portfolio_stats(dr: np.ndarray, expo: np.ndarray, dates: pd.DatetimeIndex, rf: float = 0.0) -> dict:
    """Annualised statistics from the daily portfolio return series (252 sessions per year)."""
    dr = np.asarray(dr, float)
    if len(dr) < 20:
        return {}
    eq = np.cumprod(1 + dr)
    yrs = len(dr) / 252.0
    cagr = eq[-1] ** (1 / yrs) - 1 if eq[-1] > 0 else -1.0
    ex = dr - rf / 252.0
    sd = dr.std(ddof=1)
    dd_dev = np.sqrt(np.mean(np.minimum(ex, 0) ** 2))
    peak = np.maximum.accumulate(eq)
    dd = eq / peak - 1
    return {"cagr": float(cagr), "total_return": float(eq[-1] - 1), "vol": float(sd * np.sqrt(252)),
            "sharpe": float(ex.mean() / sd * np.sqrt(252)) if sd > 0 else None,
            "sortino": float(ex.mean() / dd_dev * np.sqrt(252)) if dd_dev > 0 else None,
            "max_drawdown": float(dd.min()), "calmar": float(cagr / -dd.min()) if dd.min() < 0 else None,
            "exposure": float(np.mean(expo)), "years": float(yrs)}


def curves(dr: np.ndarray, dates: pd.DatetimeIndex, every: int = 5) -> dict:
    eq = np.cumprod(1 + np.asarray(dr, float))
    peak = np.maximum.accumulate(eq)
    s = pd.Series(eq, index=dates)
    roll_ret = (s / s.shift(252) - 1)
    d = pd.Series(dr, index=dates)
    roll_sh = d.rolling(252).mean() / d.rolling(252).std() * np.sqrt(252)
    idx = np.arange(0, len(dates), every)
    if idx[-1] != len(dates) - 1:
        idx = np.append(idx, len(dates) - 1)
    f = lambda a: [None if (v is None or not np.isfinite(v)) else round(float(v), 5) for v in np.asarray(a)[idx]]
    return {"dates": [dates[i].strftime("%Y-%m-%d") for i in idx], "equity": f(eq), "drawdown": f(eq / peak - 1),
            "roll_ret_1y": f(roll_ret.to_numpy()), "roll_sharpe_1y": f(roll_sh.to_numpy())}
