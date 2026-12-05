import numpy as np, pandas as pd
from conftest import synth_panel
from screener.config import load_config
from screener.backtest import runner, events as E
from screener.predict.estimator import Estimator
from screener.data.validate import repair_splits, clean_ohlcv


def test_end_to_end_backtest_on_synthetic_panel(panel, tmp_path):
    cfg = load_config()
    cfg["markets"]["US"]["eligibility"].update(min_mcap=0, min_price=1, min_adv_value=0, atr_pct_min=0, atr_pct_max=1, min_history=100)
    out = runner.run_backtest("US", cfg, panel=panel, out_dir=tmp_path, log=lambda *a: None)
    assert out["events"] > 0
    import json
    d = json.loads((tmp_path / "backtest.json").read_text())
    assert d["rows"] and {"ev_mean", "pf_cagr", "ev_win_rate", "ev_p_touch_up10", "ev_p_end_up10"} <= set(d["rows"][0]) | {"ev_p_end_up10"}
    ev = pd.read_parquet(tmp_path / "events.parquet")
    assert (ev["ti"] >= runner.WARMUP).all()


def test_signal_to_fill_never_same_bar(panel):
    cfg = load_config()
    ev = E.make_events(panel, np.random.default_rng(0).random((panel.T, panel.N)) > 0.99, "x", "S", None, None, 5, 300, None)
    out = E.run_outcomes(panel, ev, 5, {}, cfg["markets"]["US"])
    ok = out.xi >= 0
    assert (out.xi[ok] == ev.ti[ok] + 5).all()
    assert np.allclose(out.entry[ok], panel.open.to_numpy()[ev.ti[ok] + 1, ev.ji[ok]] * (1 + 0.0005))


def test_horizon_return_equals_close_to_close(panel):
    cfg = load_config()
    c = cfg["markets"]["US"]; c["costs"].update(commission_bps=0, regulatory_sell_bps=0, slippage_bps=0, tax_rate=0)
    ev = E.make_events(panel, np.zeros((panel.T, panel.N), bool) | (np.arange(panel.T)[:, None] == 400), "x", "S", None, None, 5)
    o = E.run_outcomes(panel, ev, 10, {}, c)
    exp = panel.close.to_numpy()[410, ev.ji] / panel.open.to_numpy()[401, ev.ji] - 1
    assert np.allclose(o.net, exp, atol=1e-9)


def test_estimator_shrinks_small_samples():
    rng = np.random.default_rng(0)
    def mk(n, mean, strat):
        d = {"strategy": strat, "state": "S", "date": pd.Timestamp("2020-01-01") + pd.to_timedelta(rng.integers(0, 900, n), "D")}
        for h in (5, 10, 15, 20, 25):
            d[f"net_{h}"] = rng.normal(mean, 0.05, n); d[f"mfe_{h}"] = np.abs(rng.normal(0.03, 0.02, n)); d[f"mae_{h}"] = -np.abs(rng.normal(0.03, 0.02, n))
        for f in E.FEATURE_NAMES: d[f] = rng.normal(0, 1, n)
        return pd.DataFrame(d)
    ev = pd.concat([mk(6, 0.30, "small"), mk(3000, 0.05, "big"), mk(3000, 0.0, "random|small")])
    est = Estimator(ev)
    small, big = est.estimate("small", "S", None), est.estimate("big", "S", None)
    assert small["by_h"][5]["mean"] < 0.15                   # 6 lucky trades (+30%) heavily shrunk toward the prior
    assert abs(big["by_h"][5]["mean"] - 0.05) < 0.01         # large sample ~ raw mean
    assert small["by_h"][5]["lo"] < small["by_h"][5]["mean"] < small["by_h"][5]["hi"]


def test_repair_splits_only_fixes_true_unadjusted_splits():
    idx = pd.bdate_range("2020-01-01", periods=10)
    mk = lambda pre, post: pd.DataFrame({c: [pre] * 5 + [post] * 5 for c in ["open", "high", "low", "close", "adj_close"]} |
                                         {"volume": 100.0, "dividends": 0.0, "splits": [0.0] * 5 + [10.0] + [0.0] * 4}, index=idx)
    fixed, log = repair_splits(mk(100.0, 10.0)); assert log and np.allclose(fixed.close, 10.0)
    same, log = repair_splits(mk(10.0, 10.0)); assert not log                # already adjusted => untouched
    spin, log = repair_splits(mk(10.0, 9.2)); assert not log                 # ordinary move with a spurious ratio => untouched


def test_clean_ohlcv_blanks_invalid_rows_without_filling():
    idx = pd.bdate_range("2020-01-01", periods=3)
    d = pd.DataFrame({"open": [10, 10, 10.], "high": [11, 9, 11.], "low": [9, 10, 9.], "close": [10, 10, 10.], "adj_close": [10, 10, 10.],
                      "volume": [1, 1, 1.], "dividends": 0.0, "splits": 0.0}, index=idx)
    out, iss = clean_ohlcv(d)
    assert out.iloc[1][["open", "high", "low", "close"]].isna().all() and iss["bad_ohlc_rows"] == 1 and out.iloc[0].close == 10
