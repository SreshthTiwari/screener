"""Panel = aligned wide frames for one market + a memoised, parameterised feature registry.

Feature functions are registered with @feature and called through Panel.get(name, **args). Strategies,
the backtester and the API all consume features only through this interface, so a feature has exactly one
definition for both live screening and historical simulation."""
from __future__ import annotations
import inspect
from collections import OrderedDict
import numpy as np, pandas as pd

from . import core, kernels
from ..config import load_config
from ..data import store, universe

FEATURES: dict = {}


def feature(name: str):
    def deco(fn):
        fn._defaults = {k: v.default for k, v in list(inspect.signature(fn).parameters.items())[1:]
                        if v.default is not inspect._empty}
        FEATURES[name] = fn
        return fn
    return deco


class Panel:
    def __init__(self, market: str, o, h, l, c, raw_close, volume, shares: pd.Series, sector: pd.Series,
                 bench: pd.Series, names: pd.Series | None = None, cfg: dict | None = None, max_cache: int = 90):
        self.market = market
        self.cfg = cfg or load_config()
        self.open, self.high, self.low, self.close, self.raw_close, self.volume = o, h, l, c, raw_close, volume
        self.dates, self.tickers = c.index, c.columns
        self.shares = shares.reindex(self.tickers)
        self.sector = sector.reindex(self.tickers).fillna("Unknown")
        self.names = (names if names is not None else pd.Series(self.tickers, self.tickers)).reindex(self.tickers)
        self.bench = bench.reindex(self.dates)
        self._cache: OrderedDict = OrderedDict()
        self._aux: dict = {}
        self.max_cache = max_cache
        self.T, self.N = c.shape

    # ---------------------------------------------------------------- construction
    @classmethod
    def load(cls, market: str, cfg: dict | None = None, start: str | None = None, end: str | None = None,
             last_bars: int | None = None, symbols: list[str] | None = None) -> "Panel":
        cfg = cfg or load_config()
        mc = cfg["markets"][market]
        uni = universe.read_universe(market)
        syms = symbols or uni.symbol.tolist()
        fr = store.load_frames(market, syms, start or cfg["history_start"], end)
        bfr = store.load_frames(market, [mc["benchmark"]], start or cfg["history_start"], end)
        bsym = mc["benchmark"]
        cal = bfr["adj_close"][bsym].dropna().index           # trading calendar = benchmark sessions
        if last_bars:
            cal = cal[-last_bars:]
        fr = {k: v.reindex(cal) for k, v in fr.items()}
        px = ["open", "high", "low", "close"]
        bad = (fr["close"] <= 0) | (fr["high"] < fr["low"] * (1 - 1e-6)) | \
              (fr["open"] > fr["high"] * 1.001) | (fr["open"] < fr["low"] * 0.999) | \
              (fr["close"] > fr["high"] * 1.001) | (fr["close"] < fr["low"] * 0.999) | fr["adj_close"].isna()
        f = (fr["adj_close"] / fr["close"]).where(~bad)                     # dividend adjustment factor
        o, h, l, c = [(fr[k] * f).where(~bad) for k in px]
        vol = fr["volume"].where(~bad)
        raw = fr["close"].where(~bad)
        cols = [s for s in c.columns if c[s].notna().any()]
        o, h, l, c, vol, raw = [x[cols] for x in (o, h, l, c, vol, raw)]
        ui = uni.set_index("symbol")
        bench = bfr["adj_close"][bsym].reindex(cal)
        return cls(market, o, h, l, c, raw, vol, ui["shares"], ui["sector"], bench, ui["name"], cfg)

    def slice_tail(self, n: int) -> "Panel":
        s = slice(-n, None)
        return Panel(self.market, self.open.iloc[s], self.high.iloc[s], self.low.iloc[s], self.close.iloc[s],
                     self.raw_close.iloc[s], self.volume.iloc[s], self.shares, self.sector, self.bench.iloc[s],
                     self.names, self.cfg)

    def fingerprint(self) -> str:
        return f"{self.market}:{self.dates[-1].date()}:{self.T}x{self.N}"

    # ---------------------------------------------------------------- feature access
    def get(self, name: str, **kw) -> pd.DataFrame:
        fn = FEATURES[name]
        args = {**fn._defaults, **kw}
        key = (name, tuple(sorted(args.items())))
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        out = fn(self, **args)
        if isinstance(out, pd.DataFrame) and out.dtypes.iloc[0] == np.float64:
            out = out.astype(np.float32)
        self._cache[key] = out
        if len(self._cache) > self.max_cache:
            self._cache.popitem(last=False)
        return out

    def bcast(self, s: pd.Series) -> pd.DataFrame:
        return pd.DataFrame(np.repeat(s.to_numpy(np.float64)[:, None], self.N, axis=1), index=self.dates, columns=self.tickers)

    def frame(self, arr) -> pd.DataFrame:
        return pd.DataFrame(arr, index=self.dates, columns=self.tickers)

    def np(self, df: pd.DataFrame) -> np.ndarray:
        return np.ascontiguousarray(df.to_numpy(np.float64))

    def aux(self, key, fn):
        if key not in self._aux:
            self._aux[key] = fn()
        return self._aux[key]

    # ---------------------------------------------------------------- eligibility
    def eligibility(self, elig: dict | None = None, require_shares: bool = True) -> pd.DataFrame:
        e = {**self.cfg["markets"][self.market]["eligibility"], **(elig or {})}
        mcap = self.get("mcap")
        ok = (self.raw_close >= e["min_price"])
        ok &= self.get("adv_value", n=20) >= e["min_adv_value"]
        a = self.get("atr_pct", n=14)
        ok &= (a >= e["atr_pct_min"]) & (a <= e["atr_pct_max"])
        ok &= self.get("bars") >= e["min_history"]
        if e["min_mcap"]:
            ok &= (mcap >= e["min_mcap"]) if require_shares else (mcap >= e["min_mcap"]) | mcap.isna()
        return ok.fillna(False)


# ======================================================================= features
def _num(p, df): return df


@feature("open")
def f_open(p): return p.open
@feature("high")
def f_high(p): return p.high
@feature("low")
def f_low(p): return p.low
@feature("close")
def f_close(p): return p.close
@feature("volume")
def f_volume(p): return p.volume
@feature("raw_close")
def f_raw(p): return p.raw_close


@feature("bars")
def f_bars(p): return p.close.notna().cumsum().where(p.close.notna())


@feature("mcap")
def f_mcap(p): return p.raw_close.mul(p.shares, axis=1)       # current shares x historical price (approximation)


@feature("adv_value")
def f_adv_value(p, n=20): return core.sma(p.raw_close * p.volume, n)


@feature("ret")
def f_ret(p, n=20): return p.close / p.close.shift(n) - 1


@feature("sma")
def f_sma(p, n=50): return core.sma(p.close, n)
@feature("ema")
def f_ema(p, n=20): return core.ema(p.close, n)
@feature("px_sma")
def f_px_sma(p, n=50): return p.close / p.get("sma", n=n) - 1
@feature("px_ema")
def f_px_ema(p, n=20): return p.close / p.get("ema", n=n) - 1
@feature("ema_sma")
def f_ema_sma(p, a=20, b=50): return p.get("ema", n=a) / p.get("sma", n=b) - 1
@feature("sma_sma")
def f_sma_sma(p, a=50, b=200): return p.get("sma", n=a) / p.get("sma", n=b) - 1
@feature("rsi")
def f_rsi(p, n=14): return core.rsi(p.close, n)
@feature("atr")
def f_atr(p, n=14): return core.atr(p.high, p.low, p.close, n)
@feature("atr_pct")
def f_atr_pct(p, n=14): return p.get("atr", n=n) / p.close
@feature("atr_ratio")
def f_atr_ratio(p, a=5, b=20): return p.get("atr", n=a) / p.get("atr", n=b)


@feature("adx")
def f_adx(p, n=14): return core.adx(p.high, p.low, p.close, n)[0]
@feature("macd")
def f_macd(p, fast=12, slow=26): return core.macd(p.close, fast, slow)[0]
@feature("macd_hist")
def f_macd_hist(p, fast=12, slow=26, sig=9): return core.macd(p.close, fast, slow, sig)[2]


@feature("vol_avg")
def f_vol_avg(p, n=20): return core.sma(p.volume, n)
@feature("rvol")
def f_rvol(p, n=20): return p.volume / core.sma(p.volume, n).shift(1)
@feature("vol_ratio")
def f_vol_ratio(p, a=5, b=50): return core.sma(p.volume, a) / core.sma(p.volume, b)


@feature("turnover")
def f_turnover(p, n=20):
    """Share turnover = average(volume, n) / shares outstanding (NOT raw volume)."""
    return core.sma(p.volume, n).div(p.shares, axis=1)


@feature("turnover_pct")
def f_turnover_pct(p, n=20):
    return p.frame(kernels.xs_pct_rank(p.np(p.get("turnover", n=n))))


@feature("bench_ret")
def f_bench_ret(p, n=20): return p.bcast(p.bench / p.bench.shift(n) - 1)


@feature("rs_score")
def f_rs_score(p, n1=20, n2=60, n3=120, w1=0.2, w2=0.5, w3=0.3):
    """Weighted benchmark-adjusted return: sum_i w_i * (ret_ni - bench_ret_ni)."""
    s = 0
    for n, w in ((n1, w1), (n2, w2), (n3, w3)):
        s = s + w * (p.get("ret", n=n) - p.get("bench_ret", n=n))
    return s


@feature("rs_pct")
def f_rs_pct(p, n1=20, n2=60, n3=120, w1=0.2, w2=0.5, w3=0.3):
    return p.frame(kernels.xs_pct_rank(p.np(p.get("rs_score", n1=n1, n2=n2, n3=n3, w1=w1, w2=w2, w3=w3))))


@feature("high_n")
def f_high_n(p, n=252): return p.high.rolling(n, min_periods=n).max()
@feature("low_n")
def f_low_n(p, n=252): return p.low.rolling(n, min_periods=n).min()
@feature("dist_high")
def f_dist_high(p, n=252): return p.close / p.get("high_n", n=n) - 1
@feature("dd_high")
def f_dd_high(p, n=20): return 1 - p.close / p.get("high_n", n=n)
@feature("range_pct")
def f_range_pct(p, n=10): return (p.get("high_n", n=n) - p.get("low_n", n=n)) / p.close


@feature("bb_lower")
def f_bb_lower(p, n=20, k=2.0): return core.bollinger(p.close, n, k)[2]
@feature("bb_upper")
def f_bb_upper(p, n=20, k=2.0): return core.bollinger(p.close, n, k)[1]
@feature("bb_bw")
def f_bb_bw(p, n=20, k=2.0):
    m, u, l, _ = core.bollinger(p.close, n, k)
    return (u - l) / m
@feature("px_bb_lower")
def f_px_bb_lower(p, n=20, k=2.0): return p.close / p.get("bb_lower", n=n, k=k) - 1


@feature("bb_bw_pct")
def f_bb_bw_pct(p, n=20, k=2.0, lookback=252):
    """Percentile of today's bandwidth among the previous `lookback` sessions (today excluded)."""
    return p.frame(kernels.rolling_prior_pctile(p.np(p.get("bb_bw", n=n, k=k)), lookback, int(lookback * 0.8)))


@feature("zscore")
def f_zscore(p, n=20): return core.zscore(p.close, n)
@feature("er")
def f_er(p, n=20): return core.efficiency_ratio(p.close, n)


def _pb(p, window, adv):
    return p.aux(("pb", window, adv), lambda: kernels.pullback_scan(p.np(p.high), p.np(p.low), p.np(p.volume), window, adv))


@feature("days_since_high")
def f_dsh(p, n=20, adv=10): return p.frame(_pb(p, n, adv)[0])
@feature("pb_vol_ratio")
def f_pbvr(p, n=20, adv=10): return p.frame(_pb(p, n, adv)[1])
@feature("adv_low")
def f_advlow(p, n=20, adv=10): return p.frame(_pb(p, n, adv)[2])
@feature("pb_low")
def f_pblow(p, n=20, adv=10): return p.frame(_pb(p, n, adv)[3])


@feature("er_pre")
def f_er_pre(p, n=20, er_n=20, adv=10):
    """Efficiency ratio of the advance, measured at the pullback's high (excludes the pullback itself)."""
    d = p.get("days_since_high", n=n, adv=adv)
    return p.frame(kernels.gather_lag(p.np(p.get("er", n=er_n)), p.np(d)))


def _sw(p, k): return p.aux(("sw", k), lambda: kernels.swing_levels(p.np(p.high), p.np(p.low), k))
@feature("swing_high")
def f_swh(p, k=3): return p.frame(_sw(p, k)[0])
@feature("swing_low")
def f_swl(p, k=3): return p.frame(_sw(p, k)[1])


def _vcp(p, k, lookback): return p.aux(("vcp", k, lookback), lambda: kernels.vcp_scan(p.np(p.high), p.np(p.low), k, lookback))
@feature("vcp_n")
def f_vcp_n(p, k=3, lookback=80): return p.frame(_vcp(p, k, lookback)[0])
@feature("vcp_depth_last")
def f_vcp_dl(p, k=3, lookback=80): return p.frame(_vcp(p, k, lookback)[1])
@feature("vcp_depth_first")
def f_vcp_df(p, k=3, lookback=80): return p.frame(_vcp(p, k, lookback)[2])
@feature("vcp_res")
def f_vcp_res(p, k=3, lookback=80): return p.frame(_vcp(p, k, lookback)[3])
@feature("vcp_base_low")
def f_vcp_bl(p, k=3, lookback=80): return p.frame(_vcp(p, k, lookback)[4])
@feature("vcp_base_len")
def f_vcp_len(p, k=3, lookback=80): return p.frame(_vcp(p, k, lookback)[5])
@feature("vcp_dist_res")
def f_vcp_dist(p, k=3, lookback=80): return p.close / p.get("vcp_res", k=k, lookback=lookback) - 1


@feature("mr_stop")
def f_mr_stop(p, n=5, atrk=0.5):
    return p.low.rolling(n, min_periods=n).min() - atrk * p.get("atr", n=14)


@feature("rolling_low")
def f_rolling_low(p, n=5): return p.low.rolling(n, min_periods=n).min()


# ------------------------------------------------------------------ sector features
def _sector_cols(p, df_sector: pd.DataFrame) -> pd.DataFrame:
    out = df_sector.reindex(columns=p.sector.values)
    out.columns = p.tickers
    return out


def _sector_index(p) -> pd.DataFrame:
    def build():
        r = p.close.pct_change().clip(-0.5, 0.5)
        g = r.T.groupby(p.sector.values).mean().T          # equal-weight daily return per sector
        cnt = r.notna().T.groupby(p.sector.values).sum().T
        g = g.where(cnt >= 3)
        idx = (1 + g.fillna(0)).cumprod().where(g.notna().cummax())
        return idx, cnt
    return p.aux("sector_idx", build)


@feature("sector_ret")
def f_sector_ret(p, n=20, adj=True):
    idx, _ = _sector_index(p)
    r = idx / idx.shift(n) - 1
    if adj:
        r = r.sub(p.bench / p.bench.shift(n) - 1, axis=0)
    return _sector_cols(p, r)


@feature("sector_rank_pct")
def f_sector_rank(p, n=20):
    idx, cnt = _sector_index(p)
    r = (idx / idx.shift(n) - 1).sub(p.bench / p.bench.shift(n) - 1, axis=0)
    r = r.where(cnt >= 5)
    return _sector_cols(p, r.rank(axis=1, pct=True) * 100)


@feature("sector_accel")
def f_sector_accel(p, a=5, b=10, c=20, d=60):
    """Acceleration = min(rate_a - rate_c, rate_b - rate_d) where rate_n = benchmark-adjusted n-day return / n.
    Positive <=> short-horizon daily rates exceed longer-horizon ones on both comparisons."""
    r = {n: p.get("sector_ret", n=n, adj=True) / n for n in (a, b, c, d)}
    return np.minimum(r[a] - r[c], r[b] - r[d])


@feature("sector_score")
def f_sector_score(p, w5=0.4, w10=0.3, w20=0.2, w60=0.1):
    return sum(w * p.get("sector_ret", n=n, adj=True) / n for n, w in ((5, w5), (10, w10), (20, w20), (60, w60)))


@feature("sector_breadth")
def f_sector_breadth(p, n=20):
    above = (p.close > p.get("sma", n=n)).where(p.get("sma", n=n).notna())
    b = above.astype(float).where(above.notna()).T.groupby(p.sector.values).mean().T
    return _sector_cols(p, b)


@feature("rs_pct_in_sector")
def f_rs_in_sector(p):
    rs = p.np(p.get("rs_score"))
    out = np.full(rs.shape, np.nan)
    sec = p.sector.values
    for s in np.unique(sec):
        cols = np.where(sec == s)[0]
        out[:, cols] = kernels.xs_pct_rank(np.ascontiguousarray(rs[:, cols]))
    return p.frame(out)
