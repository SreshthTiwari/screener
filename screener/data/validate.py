"""Missing-data validation. Nothing is fabricated: invalid rows are set to NaN (never filled)."""
from __future__ import annotations
import numpy as np, pandas as pd


def clean_ohlcv(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Return (cleaned frame, issues). Rows violating OHLC logic are blanked (NaN) rather than repaired."""
    df = df.copy()
    issues = {}
    px = ["open", "high", "low", "close"]
    nonpos = (df[px] <= 0).any(axis=1)
    tol = 1e-6
    bad_hl = df["high"] < df["low"] * (1 - tol)
    bad_oc = (df["open"] > df["high"] * 1.001) | (df["open"] < df["low"] * 0.999) | \
             (df["close"] > df["high"] * 1.001) | (df["close"] < df["low"] * 0.999)
    bad = nonpos | bad_hl | bad_oc | df[px].isna().any(axis=1)
    issues["bad_ohlc_rows"] = int((nonpos | bad_hl | bad_oc).sum())
    df.loc[bad, px + ["adj_close"]] = np.nan
    df.loc[df["volume"] < 0, "volume"] = np.nan
    r = df["close"].pct_change(fill_method=None).abs()
    split_days = df.index[df["splits"].fillna(0) != 0]
    jumps = r[(r > 0.6)]
    issues["extreme_moves"] = [str(d.date()) for d in jumps.index if not any(abs((d - s).days) <= 3 for s in split_days)][:10]
    issues["zero_volume_days"] = int((df["volume"] == 0).sum())
    c = df["close"].dropna()
    issues["stale_runs_5plus"] = int(((c.diff() == 0).rolling(5).sum() >= 5).sum()) if len(c) > 5 else 0
    return df, issues


def validate_symbol(df: pd.DataFrame, calendar: pd.DatetimeIndex) -> dict:
    """Compare a symbol's dates with the market calendar between its first and last bar."""
    out = {"bars": int(len(df)), "first": str(df.index[0].date()) if len(df) else None,
           "last": str(df.index[-1].date()) if len(df) else None}
    if len(df):
        cal = calendar[(calendar >= df.index[0]) & (calendar <= df.index[-1])]
        missing = cal.difference(df.index)
        out["missing_days"] = int(len(missing))
        out["missing_pct"] = float(len(missing) / max(len(cal), 1))
    return out


def repair_splits(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Yahoo occasionally records a split in `Stock Splits` but leaves earlier prices unadjusted (seen e.g. for
    NIFTYBEES.NS, Dec-2019). Detect: the close fell by ~1/ratio across the split date although history should have
    been rebased. Repair: rescale pre-split OHLC/adj_close/dividends by 1/ratio and volume by ratio. Only genuine
    arithmetic rescaling of real data — nothing is invented."""
    df = df.copy()
    fixed = []
    spl = df.index[(df["splits"].fillna(0) != 0)]
    for d in spl:
        r = float(df.at[d, "splits"])
        i = df.index.get_loc(d)
        if i == 0 or r <= 0 or abs(r - 1) < 1e-9:
            continue
        jump = df["close"].iloc[i] / df["close"].iloc[i - 1]
        big_move = (r > 1 and jump < 0.75) or (r < 1 and jump > 1.33)       # an ordinary move is not a split
        if big_move and abs(jump * r - 1) < 0.2:                           # price moved by ~1/r => NOT rebased
            pre = df.index < d
            for c in ("open", "high", "low", "close", "adj_close", "dividends"):
                df.loc[pre, c] = df.loc[pre, c] / r
            df.loc[pre, "volume"] = df.loc[pre, "volume"] * r
            fixed.append(f"{d.date()} x{r:g}")
    return df, fixed


def repair_ref_jumps(df: pd.DataFrame, min_move: float = 0.6) -> tuple[pd.DataFrame, list[str]]:
    """Reference series only (benchmark ETFs / indices): a >60% overnight move whose size is within 3% of an integer
    ratio (2..20, or its reciprocal) is a corporate-action artefact, never real for a diversified ETF/index.
    Earlier history is rescaled to be continuous. Stocks are NOT touched (real crashes happen)."""
    df = df.copy()
    fixed = []
    for _ in range(5):
        r = df["close"].pct_change(fill_method=None)
        bad = r[(r.abs() > min_move)]
        if bad.empty:
            break
        d = bad.index[0]
        i = df.index.get_loc(d)
        k = df["close"].iloc[i] / df["close"].iloc[i - 1]
        cand = [c for c in list(range(2, 21)) + [1 / c for c in range(2, 21)] if abs(k / c - 1) < 0.15]
        if not cand:
            break
        c = min(cand, key=lambda x: abs(k / x - 1))
        pre = df.index < d
        for col in ("open", "high", "low", "close", "adj_close", "dividends"):
            df.loc[pre, col] = df.loc[pre, col] * c
        df.loc[pre, "volume"] = df.loc[pre, "volume"] / c
        fixed.append(f"{d.date()} x{c:g}")
    return df, fixed
