"""Explicit look-ahead bias tests: any value at row t must be identical whether or not future rows exist."""
import numpy as np, pandas as pd
import pytest
from conftest import synth_panel
from screener.indicators.panel import Panel, FEATURES
from screener.strategies import make, SPECS

CUT = 520
FEATS = [("ret", {"n": 20}), ("ema", {"n": 20}), ("sma", {"n": 50}), ("rsi", {"n": 14}), ("rsi", {"n": 2}), ("atr", {"n": 14}),
         ("adx", {}), ("macd_hist", {}), ("rvol", {}), ("turnover_pct", {}), ("rs_pct", {}), ("rs_score", {}),
         ("bb_bw_pct", {}), ("zscore", {}), ("er", {}), ("days_since_high", {}), ("pb_vol_ratio", {}), ("adv_low", {}),
         ("er_pre", {}), ("swing_high", {}), ("swing_low", {}), ("vcp_n", {}), ("vcp_res", {}), ("vcp_base_low", {}),
         ("dist_high", {"n": 252}), ("range_pct", {}), ("sector_rank_pct", {}), ("sector_accel", {}), ("sector_breadth", {}),
         ("rs_pct_in_sector", {}), ("pb_support", {}), ("lv_stop_vcp", {}), ("lv_target_vcp", {}), ("mr_stop", {}), ("bench_trend", {"n": 100})]


def truncated(p: Panel, n: int) -> Panel:
    s = slice(0, n)
    return Panel(p.market, p.open.iloc[s], p.high.iloc[s], p.low.iloc[s], p.close.iloc[s], p.raw_close.iloc[s], p.volume.iloc[s],
                 p.shares, p.sector, p.bench.iloc[s], None, p.cfg)


@pytest.mark.parametrize("name,args", FEATS)
def test_feature_has_no_lookahead(panel, name, args):
    short = truncated(panel, CUT + 1)
    full = panel.get(name, **args).iloc[:CUT + 1].to_numpy(np.float64)
    part = short.get(name, **args).to_numpy(np.float64)
    both = np.isfinite(full) & np.isfinite(part)
    assert np.array_equal(np.isfinite(full), np.isfinite(part)), f"{name}: NaN pattern differs when future is removed"
    assert np.allclose(full[both], part[both], rtol=1e-4, atol=1e-5), name


@pytest.mark.parametrize("sid", list(SPECS))
def test_strategy_states_have_no_lookahead(panel, sid):
    short = truncated(panel, CUT + 1)
    a = make(sid).evaluate(panel).iloc[:CUT + 1].to_numpy()
    b = make(sid).evaluate(short).to_numpy()
    assert np.array_equal(a, b), f"{sid}: states change when future data is removed => look-ahead"


def test_future_shock_does_not_change_past_signals(panel):
    """Perturb ONLY the last 40 rows (a crash); every earlier row's signals must be unchanged."""
    shocked = synth_panel()
    for df in (shocked.open, shocked.high, shocked.low, shocked.close, shocked.raw_close):
        df.iloc[-40:] = df.iloc[-40:] * 0.5
    for sid in SPECS:
        a = make(sid).evaluate(panel).iloc[:-41].to_numpy()
        b = make(sid).evaluate(shocked).iloc[:-41].to_numpy()
        assert np.array_equal(a, b), sid


def test_pivot_is_confirmed_k_bars_late():
    from screener.indicators.kernels import swing_levels
    h = np.array([[1, 2, 3, 9, 3, 2, 1, 1, 1, 1.0]]).T; l = h - 0.5
    sh, _ = swing_levels(h, l, 3)
    assert np.isnan(sh[3:6]).all() and sh[6, 0] == 9      # pivot at index 3 visible only from index 6


def test_live_tail_matches_full_history(panel):
    """Live screening computes on a trailing window; last-row features must match the full-history value."""
    tail = panel.slice_tail(450)
    for name, args in [("rsi", {"n": 14}), ("ema", {"n": 20}), ("atr", {"n": 14}), ("rs_pct", {}), ("bb_bw_pct", {}), ("vcp_n", {})]:
        a = panel.get(name, **args).iloc[-1].to_numpy(np.float64); b = tail.get(name, **args).iloc[-1].to_numpy(np.float64)
        m = np.isfinite(a) & np.isfinite(b)
        assert m.sum() > 0 and np.allclose(a[m], b[m], rtol=1e-3, atol=1e-3), name
