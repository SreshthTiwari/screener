"""Vectorised indicator definitions on wide frames (index = dates, columns = tickers).

Conventions (identical for live screening and backtests because both call these functions):
  * return_n      = close[t] / close[t-n] - 1
  * SMA_n         = mean(close[t-n+1..t]); NaN unless all n observations are valid (no gap filling)
  * EMA_n         = recursive, alpha = 2/(n+1), adjust=False, first valid value seeds, min_periods = n
  * Wilder smoothing (RSI/ATR/ADX) = recursive, alpha = 1/n, adjust=False, min_periods = n
  * TR            = max(H-L, |H-C[t-1]|, |L-C[t-1]|);  ATR_n = Wilder(TR, n)
  * RSI_n         = 100 - 100/(1+RS), RS = Wilder(gain)/Wilder(loss)
  * RVOL_n        = volume[t] / mean(volume[t-n .. t-1])   (today excluded from the baseline)
  * Bollinger     = SMA_n +/- k * std_n (population std, ddof=0); bandwidth = (upper-lower)/SMA_n
  * Z-score_n     = (close - SMA_n) / std_n (ddof=0)
  * Efficiency ratio (Kaufman) ER_n = |close[t]-close[t-n]| / sum_{i=t-n+1..t} |close[i]-close[i-1]|
"""
from __future__ import annotations
import numpy as np, pandas as pd


def sma(x: pd.DataFrame, n: int) -> pd.DataFrame:
    return x.rolling(n, min_periods=n).mean()


def ema(x: pd.DataFrame, n: int) -> pd.DataFrame:
    return x.ewm(span=n, adjust=False, min_periods=n).mean()


def wilder(x: pd.DataFrame, n: int) -> pd.DataFrame:
    return x.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def true_range(h, l, c) -> pd.DataFrame:
    pc = c.shift(1)
    a = (h - l).to_numpy(); b = (h - pc).abs().to_numpy(); d = (l - pc).abs().to_numpy()
    tr = np.fmax(a, np.fmax(b, d))
    tr[np.isnan(b) | np.isnan(d)] = np.nan
    return pd.DataFrame(tr, index=c.index, columns=c.columns)


def atr(h, l, c, n=14):
    return wilder(true_range(h, l, c), n)


def rsi(c: pd.DataFrame, n=14) -> pd.DataFrame:
    d = c.diff()
    up = wilder(d.clip(lower=0), n)
    dn = wilder((-d).clip(lower=0), n)
    out = 100.0 - 100.0 / (1.0 + up / dn.replace(0, np.nan))
    out = out.where(~((dn == 0) & (up > 0)), 100.0)     # all gains -> RSI 100
    return out.where(up.notna() & dn.notna())


def adx(h, l, c, n=14):
    up = h.diff(); dn = -l.diff()
    pdm = up.where((up > dn) & (up > 0), 0.0).where(up.notna())
    mdm = dn.where((dn > up) & (dn > 0), 0.0).where(dn.notna())
    a = atr(h, l, c, n)
    pdi = 100 * wilder(pdm, n) / a
    mdi = 100 * wilder(mdm, n) / a
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return wilder(dx, n), pdi, mdi


def macd(c, fast=12, slow=26, sig=9):
    line = ema(c, fast) - ema(c, slow)
    signal = line.ewm(span=sig, adjust=False, min_periods=sig).mean()
    return line, signal, line - signal


def bollinger(c, n=20, k=2.0):
    m = sma(c, n)
    s = c.rolling(n, min_periods=n).std(ddof=0)
    return m, m + k * s, m - k * s, s


def efficiency_ratio(c, n=20):
    net = (c - c.shift(n)).abs()
    path = c.diff().abs().rolling(n, min_periods=n).sum()
    return net / path.replace(0, np.nan)


def zscore(c, n=20):
    m = sma(c, n)
    s = c.rolling(n, min_periods=n).std(ddof=0)
    return (c - m) / s.replace(0, np.nan)
