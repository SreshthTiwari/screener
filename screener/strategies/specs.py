"""The five strategy definitions (pure data). Thresholds are the task's initial hypotheses; every one is a
parameter that the UI can override and the optimizer can search."""
from __future__ import annotations
from .engine import F, R, COND, RULE

# ------------------------------------------------------------------ 1. Relative-strength momentum
MOMENTUM = {
    "id": "momentum", "name": "Relative Strength Momentum", "short": "RS Momentum",
    "params": {"ret5_lo": 0.02, "ret5_hi": 0.15, "l1": 20, "ret_l1_min": 0.10, "l2": 60, "ret_l2_min": 0.20,
               "rs_min": 90, "rs_n1": 20, "rs_n2": 60, "rs_n3": 120, "turn_min": 80, "high_dist": 0.10,
               "rsi_lo": 55, "rsi_hi": 80},
    "conditions": {"qualify": [
        R(F("ret", n=5), "between", ["$ret5_lo", "$ret5_hi"], "5-day return between {ret5_lo:.0%} and {ret5_hi:.0%}"),
        R(F("ret", n="$l1"), ">", "$ret_l1_min", "{l1}-day return > {ret_l1_min:.0%}"),
        R(F("ret", n="$l2"), ">", "$ret_l2_min", "{l2}-day return > {ret_l2_min:.0%}"),
        R(F("rs_pct", n1="$rs_n1", n2="$rs_n2", n3="$rs_n3"), ">", "$rs_min", "Relative-strength percentile > {rs_min}"),
        R(F("turnover_pct", n=20), ">", "$turn_min", "Share-turnover percentile > {turn_min}"),
        R(F("dist_high", n=252), ">=", "-$high_dist", "within {high_dist:.0%} of 52-week high"),
        R(F("px_ema", n=20), ">", 0, "Price > EMA20"),
        R(F("ema_sma", a=20, b=50), ">", 0, "EMA20 > SMA50"),
        R(F("rsi", n=14), "between", ["$rsi_lo", "$rsi_hi"], "RSI(14) between {rsi_lo} and {rsi_hi}"),
    ]},
    "states": [{"name": "QUALIFIED", "all": [COND("qualify")]}],
    "levels": {"stop": "lv_stop_momentum", "target": None},
    "invalidation": "Daily close below EMA20 − 1×ATR14, or EMA20 crossing below SMA50, or RS percentile falling below 70.",
    "param_space": {"l1": [10, 15, 20, 25], "ret_l1_min": [0.05, 0.08, 0.10, 0.15], "l2": [40, 60, 90],
                    "ret_l2_min": [0.10, 0.20, 0.30], "rs_min": [70, 80, 90, 95], "turn_min": [0, 50, 80],
                    "high_dist": [0.05, 0.10, 0.20], "rsi_lo": [50, 55, 60], "rsi_hi": [75, 80, 90]},
}

# ------------------------------------------------------------------ 2. Volatility contraction pattern
_vcp_setup = lambda: [
    R(F("ret", n=60), ">", "$ret60_min", "60-day return > {ret60_min:.0%}"),
    R(F("rs_pct"), ">", "$rs_min", "Relative-strength percentile > {rs_min}"),
    R(F("range_pct", n=10), "<", "$range10_max", "10-day high-low range < {range10_max:.0%}"),
    R(F("atr_ratio", a=5, b=20), "<", "$atr_ratio_max", "ATR(5)/ATR(20) < {atr_ratio_max}"),
    R(F("vol_ratio", a=5, b=50), "<", "$vol_ratio_max", "Volume(5)/Volume(50) < {vol_ratio_max}"),
    R(F("bb_bw_pct"), "<", "$bw_pct_max", "Bollinger bandwidth percentile (252d) < {bw_pct_max}"),
    R(F("vcp_n", k="$pivot_k", lookback="$base_lookback"), ">=", "$min_contractions",
      "Progressive contractions with higher lows ≥ {min_contractions}"),
]
VCP = {
    "id": "vcp", "name": "Volatility Contraction Pattern", "short": "VCP",
    "params": {"ret60_min": 0.15, "rs_min": 80, "range10_max": 0.08, "atr_ratio_max": 0.75, "vol_ratio_max": 0.7,
               "bw_pct_max": 20, "min_contractions": 2, "pivot_k": 3, "base_lookback": 80, "res_prox": 0.03,
               "rvol_break": 1.5, "break_window": 3},
    "conditions": {
        "contraction": _vcp_setup(),
        "near_res": [R(F("vcp_dist_res", k="$pivot_k", lookback="$base_lookback"), "between", ["-$res_prox", 0.0],
                       "Price within {res_prox:.0%} below resistance")],
    },
    "states": [
        {"name": "BREAKOUT", "all": [
            # contraction + proximity measured on bars BEFORE the breakout candle
            {"cond": "contraction", "lag": 1, "within": "$break_window"},
            {"cond": "near_res", "lag": 1, "within": "$break_window"},
            RULE(R(F("close"), ">", F("vcp_res", lag=1, k="$pivot_k", lookback="$base_lookback"),
                   "Close above prior resistance (as of previous bar)")),
            RULE(R(F("rvol", n=20), ">", "$rvol_break", "Relative volume > {rvol_break}x"))]},
        {"name": "READY", "all": [COND("contraction"), COND("near_res")]},
        {"name": "FORMING", "all": [COND("contraction")]},
    ],
    "levels": {"stop": "lv_stop_vcp", "target": "lv_target_vcp"},
    "invalidation": "Close below the last higher swing low − 0.5×ATR14, or a failed breakout closing back under resistance within 3 sessions.",
    "param_space": {"ret60_min": [0.10, 0.15, 0.25], "rs_min": [60, 70, 80, 90], "range10_max": [0.06, 0.08, 0.12],
                    "atr_ratio_max": [0.6, 0.75, 0.9], "vol_ratio_max": [0.6, 0.7, 0.9], "bw_pct_max": [10, 20, 35],
                    "min_contractions": [1, 2, 3], "rvol_break": [1.2, 1.5, 2.0], "res_prox": [0.02, 0.03, 0.05]},
}

# ------------------------------------------------------------------ 3. Pullback continuation
PULLBACK = {
    "id": "pullback", "name": "Pullback Continuation", "short": "Pullback",
    "params": {"ret60_min": 0.20, "rs_min": 80, "dd_lo": 0.05, "dd_hi": 0.15, "dur_lo": 3, "dur_hi": 10,
               "ema_prox": 0.03, "rsi_lo": 40, "rsi_hi": 55, "pbvol_max": 0.8, "er_min": 0.0, "ready_prox": 0.015,
               "adv_len": 10, "setup_window": 3, "inval_window": 5},
    "conditions": {"setup": [
        R(F("ret", n=60), ">", "$ret60_min", "60-day return > {ret60_min:.0%}"),
        R(F("rs_pct"), ">", "$rs_min", "Relative-strength percentile > {rs_min}"),
        R(F("ema_sma", a=20, b=50), ">", 0, "EMA20 > SMA50"),
        R(F("sma_sma", a=50, b=200), ">", 0, "SMA50 > SMA200"),
        R(F("dd_high", n=20), "between", ["$dd_lo", "$dd_hi"], "Drawdown from 20-day high {dd_lo:.0%}–{dd_hi:.0%}"),
        R(F("days_since_high", n=20, adv="$adv_len"), "between", ["$dur_lo", "$dur_hi"], "Pullback lasting {dur_lo}–{dur_hi} sessions"),
        R(F("px_ema", n=20), "between", ["-$ema_prox", "$ema_prox"], "Price within {ema_prox:.0%} of EMA20"),
        R(F("px_sma", n=50), ">", 0, "Price > SMA50"),
        R(F("rsi", n=14), "between", ["$rsi_lo", "$rsi_hi"], "RSI(14) between {rsi_lo} and {rsi_hi}"),
        R(F("pb_vol_ratio", n=20, adv="$adv_len"), "<", "$pbvol_max", "Pullback volume / advance volume < {pbvol_max}"),
        R(F("er_pre", n=20, er_n=20, adv="$adv_len"), ">=", "$er_min", "Kaufman ER of preceding advance ≥ {er_min}"),
    ], "ready": [R(F("px_ema", n=20), "between", ["-$ready_prox", "$ready_prox"], "Price within {ready_prox:.1%} of EMA20 (support)")]},
    "states": [
        {"name": "INVALIDATED", "all": [
            {"cond": "setup", "lag": 1, "within": "$inval_window"},
            RULE(R(F("close"), "<", F("pb_support", lag=1, n=20, adv="$adv_len"), "Close below structural support (swing low / SMA50)"))]},
        {"name": "CONFIRMED", "all": [
            {"cond": "setup", "lag": 1, "within": "$setup_window"},
            RULE(R(F("close"), ">", F("high", lag=1), "Close above previous day's high"))]},
        {"name": "READY", "all": [COND("setup"), COND("ready")]},
        {"name": "PULLBACK", "all": [COND("setup")]},
    ],
    "levels": {"stop": "lv_stop_pullback", "target": "lv_target_pullback"},
    "invalidation": "Close below structural support (higher of the pre-advance swing low and SMA50) − 0.5×ATR14.",
    "param_space": {"ret60_min": [0.10, 0.20, 0.30], "rs_min": [60, 70, 80, 90], "dd_lo": [0.03, 0.05, 0.08],
                    "dd_hi": [0.12, 0.15, 0.20], "dur_lo": [2, 3, 5], "dur_hi": [8, 10, 15], "ema_prox": [0.02, 0.03, 0.05],
                    "rsi_lo": [35, 40, 45], "rsi_hi": [50, 55, 60], "pbvol_max": [0.6, 0.8, 1.0], "er_min": [0.0, 0.2, 0.35]},
}

# ------------------------------------------------------------------ 4. Sector momentum rotation
SECTOR = {
    "id": "sector", "name": "Sector Momentum Rotation", "short": "Sector Rotation",
    "params": {"sec_rank_min": 80, "sec_rank_n": 20, "breadth_min": 0.60, "breadth_n": 20, "stock_rs_in_sec": 90,
               "ret20_min": 0.08, "rvol_min": 1.2},
    "conditions": {
        "sector_ok": [
            R(F("sector_ret", n=5, adj=False), ">", 0.0, "Sector 5-day return positive"),
            R(F("sector_rank_pct", n="$sec_rank_n"), ">=", "$sec_rank_min", "Sector {sec_rank_n}d benchmark-adjusted return in top {sec_rank_min}th pct"),
            R(F("sector_accel"), ">", 0.0, "Sector momentum accelerating (5d/10d rates > 20d/60d rates)"),
            R(F("sector_breadth", n="$breadth_n"), ">", "$breadth_min", "Sector breadth (> SMA{breadth_n}) > {breadth_min:.0%}"),
        ],
        "stock_ok": [
            R(F("rs_pct_in_sector"), ">=", "$stock_rs_in_sec", "Stock RS percentile within sector ≥ {stock_rs_in_sec}"),
            R(F("ret", n=20), ">", "$ret20_min", "20-day return > {ret20_min:.0%}"),
            R(F("rvol", n=20), ">", "$rvol_min", "Relative volume > {rvol_min}x"),
            R(F("px_ema", n=20), ">", 0, "Price > EMA20"),
            R(F("px_sma", n=50), ">", 0, "Price > SMA50"),
        ]},
    "states": [{"name": "QUALIFIED", "all": [COND("sector_ok"), COND("stock_ok")]}],
    "levels": {"stop": "lv_stop_momentum", "target": None},
    "invalidation": "Sector falls out of the top quintile or breadth < 50%; stock closes below EMA20 − 1×ATR14.",
    "param_space": {"sec_rank_min": [60, 70, 80, 90], "sec_rank_n": [10, 20, 40], "breadth_min": [0.5, 0.6, 0.7],
                    "stock_rs_in_sec": [70, 80, 90], "ret20_min": [0.05, 0.08, 0.12], "rvol_min": [1.0, 1.2, 1.5]},
}

# ------------------------------------------------------------------ 5. Short-term mean reversion
MEAN_REV = {
    "id": "meanrev", "name": "Short-Term Mean Reversion", "short": "Mean Reversion",
    "params": {"ret5_lo": -0.20, "ret5_hi": -0.08, "rsi2_max": 10, "rsi14_max": 35, "z_max": -2.0,
               "setup_window": 3, "inval_window": 5, "stop_n": 5, "stop_atr": 0.5},
    "conditions": {"oversold": [
        R(F("ret", n=5), "between", ["$ret5_lo", "$ret5_hi"], "5-day return between {ret5_lo:.0%} and {ret5_hi:.0%}"),
        R(F("rsi", n=2), "<", "$rsi2_max", "RSI(2) < {rsi2_max}"),
        R(F("rsi", n=14), "<", "$rsi14_max", "RSI(14) < {rsi14_max}"),
        R(F("zscore", n=20), "<", "$z_max", "20-day price Z-score < {z_max}"),
        R(F("px_bb_lower", n=20, k=2.0), "<", 0.0, "Price below lower Bollinger Band (20, 2σ)"),
        R(F("px_sma", n=200), ">", 0.0, "Price > SMA200"),
    ]},
    "states": [
        {"name": "INVALIDATED", "any": [
            [{"cond": "oversold", "lag": 1, "within": "$inval_window"},
             RULE(R(F("close"), "<", F("mr_stop", lag=1, n="$stop_n", atrk="$stop_atr"), "Close below structural stop (5-day low − 0.5×ATR)"))],
            [{"cond": "oversold", "lag": 1, "within": "$inval_window"},
             RULE(R(F("px_sma", n=200), "<=", 0.0, "Close below SMA200 (long-term downtrend)"))]]},
        {"name": "CONFIRMED", "all": [
            {"cond": "oversold", "lag": 1, "within": "$setup_window"},
            RULE(R(F("px_bb_lower", n=20, k=2.0), ">", 0.0, "Close back inside the lower Bollinger Band"))]},
        {"name": "READY", "all": [
            {"cond": "oversold", "lag": 0, "within": "$setup_window"},
            RULE(R(F("low"), ">=", F("low", lag=1), "No new low (low ≥ previous low): selling stabilising")),
            RULE(R(F("px_bb_lower", n=20, k=2.0), "<=", 0.0, "Still at/below lower band"))]},
        {"name": "OVERSOLD", "all": [COND("oversold")]},
    ],
    "levels": {"stop": "lv_stop_mr", "target": "lv_target_mr"},
    "invalidation": "Close below the 5-day low − 0.5×ATR14 (structural stop) or below SMA200.",
    "param_space": {"ret5_lo": [-0.25, -0.20, -0.15], "ret5_hi": [-0.12, -0.08, -0.05], "rsi2_max": [5, 10, 15],
                    "rsi14_max": [30, 35, 40], "z_max": [-2.5, -2.0, -1.5], "stop_atr": [0.25, 0.5, 1.0]},
}

SPECS = {s["id"]: s for s in (MOMENTUM, VCP, PULLBACK, SECTOR, MEAN_REV)}
