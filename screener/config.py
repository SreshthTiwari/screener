"""Central configuration. Every threshold here is overridable (config/user.json, API request, UI)."""
from __future__ import annotations
import copy, json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
META_DIR = DATA_DIR / "meta"
RESULTS_DIR = ROOT / "results"
CONFIG_DIR = ROOT / "config"

HORIZONS = [5, 10, 15, 20, 25]          # trading days == 1..5 weeks
WEEKS = {5: 1, 10: 2, 15: 3, 20: 4, 25: 5}

DEFAULTS: dict = {
    "history_start": "2011-01-01",
    "markets": {
        "US": {
            "label": "US (NASDAQ/NYSE)",
            "currency": "$",
            "benchmark": "SPY",          # total-return proxy (dividend-adjusted)
            "benchmark_index": "^GSPC",
            "universe": ["sp500", "sp400", "sp600"],
            "sector_etfs": {"Information Technology": "XLK", "Financials": "XLF", "Health Care": "XLV",
                            "Consumer Discretionary": "XLY", "Consumer Staples": "XLP", "Energy": "XLE",
                            "Industrials": "XLI", "Materials": "XLB", "Utilities": "XLU",
                            "Real Estate": "XLRE", "Communication Services": "XLC"},
            "eligibility": {"min_mcap": 100e6, "min_price": 3.0, "min_adv_value": 3e6,
                            "atr_pct_min": 0.02, "atr_pct_max": 0.10, "min_history": 252},
            # costs in basis points of notional, per side
            "costs": {"commission_bps": 0.5, "regulatory_buy_bps": 0.0, "regulatory_sell_bps": 0.3,
                      "slippage_bps": 5.0, "stop_extra_slippage_bps": 5.0, "tax_rate": 0.0},
            "risk_free": 0.0,
        },
        "IN": {
            "label": "India (NSE)",
            "currency": "₹",
            "benchmark": "NIFTYBEES.NS",
            "benchmark_index": "^NSEI",
            "universe": ["nifty500"],
            "sector_etfs": {},
            # Rs 500 Cr = 5e9 ; Rs 5 Cr = 5e7
            "eligibility": {"min_mcap": 5e9, "min_price": 50.0, "min_adv_value": 5e7,
                            "atr_pct_min": 0.02, "atr_pct_max": 0.10, "min_history": 252},
            # delivery trade: STT 10bps each side, stamp 1.5bps buy, exchange+SEBI ~0.35bps, brokerage 3bps, GST on fees
            "costs": {"commission_bps": 3.6, "regulatory_buy_bps": 12.0, "regulatory_sell_bps": 10.8,
                      "slippage_bps": 10.0, "stop_extra_slippage_bps": 10.0, "tax_rate": 0.20},
            "risk_free": 0.0,
        },
    },
    "data": {"batch_size": 40, "workers": 4, "max_retries": 4, "backoff_s": 2.0,
             "fundamentals_ttl_days": 7, "live_bars": 700},
    "backtest": {
        "cooldown_days": 10,           # de-duplicate consecutive signals of same ticker/strategy/state
        "max_positions": 10,
        "sizing": "equal",             # equal | risk
        "position_fraction": None,     # default 1/max_positions
        "risk_per_trade": 0.01, "max_position_weight": 0.2,
        "rank_by": "rs_pct",           # priority when more signals than slots
        "seed": 7,
        "exit_rules": {
            "fixed":   {"stop": None, "target": None, "trail_atr": None},
            "pct":     {"stop": ("pct", 0.08), "target": ("pct", 0.15), "trail_atr": None},
            "atr":     {"stop": ("atr", 2.0), "target": ("atr", 4.0), "trail_atr": None},
            "trail":   {"stop": ("atr", 3.0), "target": None, "trail_atr": 3.0},
            "struct":  {"stop": ("struct", 0), "target": ("struct", 0), "trail_atr": None},
        },
    },
    "optimize": {
        "test_fraction": 0.2, "train_years": 3.0, "val_years": 1.0, "step_years": 1.0,
        "embargo_days": 25, "min_trades": 60, "max_drawdown": 0.35, "stability_lambda": 0.5,
        "n_random": 120, "method": "random",   # random | grid
        "objective_horizon": 10,
    },
    "model": {"min_ic_gain": 0.01, "min_rmse_gain": 0.005},
}


def deep_merge(base: dict, over: dict | None) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(overrides: dict | None = None) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    user = CONFIG_DIR / "user.json"
    if user.exists():
        cfg = deep_merge(cfg, json.loads(user.read_text()))
    return deep_merge(cfg, overrides)


def market_cfg(market: str, overrides: dict | None = None) -> dict:
    return load_config(overrides)["markets"][market]
