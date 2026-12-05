"""Performance benchmarks:  python scripts/benchmark.py   (writes results/benchmark.json)"""
import json, time, pathlib
import numpy as np
from screener.indicators.panel import Panel
from screener.strategies import make, SPECS
from screener.backtest import runner, events as E
from screener.config import load_config
cfg = load_config(); out = {}
for m in ("US", "IN"):
    r = {}
    t = time.time(); p = Panel.load(m, cfg); r["load_full_history_s"] = round(time.time() - t, 2); r["shape"] = [p.T, p.N]
    t = time.time(); tail = p.slice_tail(cfg["data"]["live_bars"]); el = tail.eligibility()
    sig = {s: make(s).evaluate(tail, el) for s in SPECS}; r["live_screen_all_5_strategies_cold_s"] = round(time.time() - t, 2)
    t = time.time(); [make(s).evaluate(tail, el) for s in SPECS]; r["live_screen_warm_features_s"] = round(time.time() - t, 2)
    t = time.time(); el = p.eligibility(); sg = runner.signal_codes(p, cfg, elig=el); r["full_history_signals_all_strategies_s"] = round(time.time() - t, 2)
    t = time.time(); ev = runner.strategy_events(p, sg, cfg); r["event_extraction_and_5_horizon_outcomes_s"] = round(time.time() - t, 2); r["events"] = len(ev)
    a = {k: p.np(getattr(p, n)) for k, n in (("o", "open"), ("h", "high"), ("l", "low"), ("c", "close"))}
    g = ev[ev.strategy == "momentum"]
    t = time.time(); [runner.evaluate_set(p, g, {}, 10, cfg, a, 260, p.T - 1) for _ in range(5)]; r["one_backtest_cell_incl_portfolio_s"] = round((time.time() - t) / 5, 3)
    out[m] = r; print(m, r)
pathlib.Path("results/benchmark.json").write_text(json.dumps(out, indent=1))
