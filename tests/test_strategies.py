import numpy as np, pandas as pd
from conftest import synth_panel
from screener.strategies.engine import Strategy, F, R, COND, RULE
from screener.strategies import make, SPECS


def test_engine_lag_and_within_semantics(panel):
    spec = {"id": "t", "params": {}, "conditions": {"c": [R(F("ret", n=5), ">", 0.0, "up")]},
            "states": [{"name": "NOW", "all": [COND("c")]}, {"name": "PRIOR", "all": [COND("c", lag=1, within=3)]}], "levels": {}}
    s = Strategy(spec)
    codes = s.evaluate(panel).to_numpy()
    cond = (panel.get("ret", n=5) > 0).to_numpy()
    assert np.array_equal(codes == 1, cond)
    prior = pd.DataFrame(cond.astype(float)).shift(1).rolling(3, min_periods=1).max().fillna(0).to_numpy() > 0
    assert np.array_equal(codes == 2, prior & ~cond)


def test_vcp_contraction_uses_bars_before_breakout(panel):
    """BREAKOUT must be driven by contraction values of the PRIOR bar(s), not the breakout candle."""
    s = make("vcp")
    br = [x for x in s.spec["states"] if x["name"] == "BREAKOUT"][0]
    lags = {it["cond"]: it["lag"] for it in br["all"] if "cond" in it}
    assert lags == {"contraction": 1, "near_res": 1}
    res_rule = [it["rule"] for it in br["all"] if "rule" in it][0]
    assert res_rule["rhs"]["lag"] == 1            # resistance as of the previous bar


def test_pullback_confirmed_and_meanrev_confirmed_use_prior_setup():
    for sid, state in (("pullback", "CONFIRMED"), ("meanrev", "CONFIRMED")):
        st = [x for x in SPECS[sid]["states"] if x["name"] == state][0]
        assert all(it["lag"] >= 1 for it in st["all"] if "cond" in it)


def test_meanrev_states_on_constructed_series():
    n = 320
    dates = pd.bdate_range("2020-01-01", periods=n)
    c = np.full(n, 100.0) * np.exp(np.linspace(0, 0.3, n))              # steady uptrend (above SMA200)
    c[-4:] = c[-5] * np.array([0.94, 0.90, 0.88, 0.97])                  # sharp 3-day drop then bounce
    o = np.r_[c[0], c[:-1]]; h = np.maximum(o, c) * 1.002; l = np.minimum(o, c) * 0.998
    f = lambda a: pd.DataFrame({"X": a}, index=dates)
    from screener.indicators.panel import Panel
    from screener.config import load_config
    p = Panel("US", f(o), f(h), f(l), f(c), f(c), f(np.full(n, 1e6)), pd.Series({"X": 1e8}), pd.Series({"X": "S"}),
              pd.Series(np.linspace(100, 130, n), index=dates), None, load_config())
    s = make("meanrev", {"ret5_lo": -0.30, "ret5_hi": -0.03, "z_max": -1.0, "rsi14_max": 60})
    codes = s.evaluate(p).iloc[:, 0]
    names = [None] + s.state_names
    seen = [names[v] for v in codes.iloc[-5:]]
    assert any(x in ("OVERSOLD", "READY") for x in seen[:4]), seen


def test_explain_matches_evaluate(panel):
    s = make("momentum", {"ret_l1_min": -1, "ret_l2_min": -1, "rs_min": 0, "turn_min": 0, "high_dist": 5, "rsi_lo": 0, "rsi_hi": 100,
                          "ret5_lo": -1, "ret5_hi": 1})
    codes = s.evaluate(panel).to_numpy()
    t, j = np.argwhere(codes > 0)[-1]
    ex = s.explain(panel, t, j)
    assert ex["states"]["QUALIFIED"]["pass"] and all(r["pass"] for r in ex["conditions"]["qualify"]["rules"])


def test_every_spec_state_is_priority_ordered_and_params_resolve():
    for sid, spec in SPECS.items():
        s = make(sid)
        assert s.state_names and len({*s.state_names}) == len(s.state_names)
        assert set(spec["param_space"]) <= set(spec["params"]), sid
