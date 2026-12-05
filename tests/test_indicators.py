import numpy as np, pandas as pd
from screener.indicators import core, kernels


def ref_rsi(c, n):
    """Wilder RSI, textbook recursion seeded with the first n changes' simple average."""
    d = np.diff(c); out = np.full(len(c), np.nan)
    up = np.where(d > 0, d, 0.0); dn = np.where(d < 0, -d, 0.0)
    au, ad = up[:n].mean(), dn[:n].mean()
    out[n] = 100 - 100 / (1 + au / ad)
    for i in range(n, len(d)):
        au = (au * (n - 1) + up[i]) / n; ad = (ad * (n - 1) + dn[i]) / n
        out[i + 1] = 100 - 100 / (1 + au / ad)
    return out


def test_sma_ema(panel):
    c = panel.close
    assert np.allclose(core.sma(c, 20).iloc[50], c.iloc[31:51].mean())
    e = core.ema(c.iloc[:, :1], 10).iloc[:, 0].to_numpy()
    a = 2 / 11; ref = c.iloc[0, 0]
    for x in c.iloc[1:60, 0]: ref = a * x + (1 - a) * ref
    assert np.isclose(e[59], ref)


def test_rsi_matches_wilder_after_warmup(panel):
    c = panel.close.iloc[:, 0]
    mine = core.rsi(c.to_frame(), 14).iloc[:, 0].to_numpy()
    ref = ref_rsi(c.to_numpy(), 14)
    assert np.allclose(mine[300:], ref[300:], atol=1e-3)        # seed difference decays geometrically


def test_rsi_bounds(panel):
    r = core.rsi(panel.close, 2).stack().dropna()
    assert r.between(0, 100).all()


def test_atr_true_range(panel):
    h, l, c = panel.high.iloc[:, 0], panel.low.iloc[:, 0], panel.close.iloc[:, 0]
    tr = np.maximum(h - l, np.maximum((h - c.shift()).abs(), (l - c.shift()).abs()))
    got = core.true_range(panel.high.iloc[:, :1], panel.low.iloc[:, :1], panel.close.iloc[:, :1]).iloc[:, 0]
    assert np.allclose(got.iloc[1:], tr.iloc[1:])


def test_efficiency_ratio_extremes():
    up = pd.DataFrame({"a": np.arange(1.0, 40.0)})
    assert np.allclose(core.efficiency_ratio(up, 10).iloc[15, 0], 1.0)           # straight line
    zig = pd.DataFrame({"a": [10, 11] * 20}, dtype=float)
    assert core.efficiency_ratio(zig, 10).iloc[20, 0] < 0.2                      # pure noise


def test_zscore_and_bollinger(panel):
    c = panel.close
    z = core.zscore(c, 20).iloc[100, 0]
    w = c.iloc[81:101, 0]
    assert np.isclose(z, (w.iloc[-1] - w.mean()) / w.std(ddof=0))
    m, u, l, s = core.bollinger(c, 20, 2)
    assert np.allclose((u - m).iloc[100], 2 * s.iloc[100])


def test_adx_range(panel):
    a = core.adx(panel.high, panel.low, panel.close, 14)[0].stack().dropna()
    assert a.between(0, 100).all()


def test_returns_and_rvol(panel):
    r = panel.get("ret", n=20)
    assert np.isclose(r.iloc[100, 3], panel.close.iloc[100, 3] / panel.close.iloc[80, 3] - 1)
    rv = panel.get("rvol", n=20)
    assert np.isclose(rv.iloc[100, 3], panel.volume.iloc[100, 3] / panel.volume.iloc[80:100, 3].mean(), rtol=1e-4)   # today excluded


def test_xs_rank_and_prior_percentile():
    x = np.array([[1.0, 2.0, 3.0, np.nan], [5.0, 5.0, 1.0, 2.0]])
    r = kernels.xs_pct_rank(x)
    assert np.allclose(r[0, :3], [100 / 3, 200 / 3, 100]) and np.isnan(r[0, 3])
    assert np.isclose(r[1, 0], r[1, 1])                                         # ties share rank
    s = np.array([[1.0], [2.0], [3.0], [2.5]])
    p = kernels.rolling_prior_pctile(s, 10, 2)
    assert np.isclose(p[3, 0], 100 * 2 / 3)                                     # 2.5 beats 1,2 not 3; current excluded


def test_turnover_uses_shares_not_raw_volume(panel):
    t = panel.get("turnover", n=20)
    assert np.isclose(t.iloc[100, 0], panel.volume.iloc[81:101, 0].mean() / 1e8)
