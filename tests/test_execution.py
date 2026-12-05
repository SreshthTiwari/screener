"""Execution-timing tests: next-open entry, gaps, conservative intra-bar ordering, costs."""
import numpy as np
from screener.backtest import sim


def bars(rows):
    a = np.array(rows, float)       # columns: open, high, low, close
    return [a[:, i:i + 1].copy() for i in range(4)]


def run(rows, t=0, H=3, **kw):
    o, h, l, c = bars(rows)
    z = np.array([np.nan])
    args = dict(stop_mode=0, stop_val=0.0, tgt_mode=0, tgt_val=0.0, trail_k=0.0, slip=0.0, stop_slip=0.0)
    args.update(kw)
    st = np.array([kw.pop("stop_lvl", np.nan)]); tg = np.array([np.nan])
    return sim.simulate(o, h, l, c, np.array([t]), np.array([0]), st, tg, np.array([2.0]), H, args["stop_mode"], args["stop_val"],
                        args["tgt_mode"], args["tgt_val"], args["trail_k"], args["slip"], args["stop_slip"])


BASE = [[100, 101, 99, 100], [105, 106, 104, 105], [106, 108, 105, 107], [107, 109, 106, 108], [108, 110, 107, 109], [109, 111, 108, 110]]


def test_entry_is_next_session_open_not_signal_close():
    xi, ent, ex, rs, mfe, mae = run(BASE, t=0, H=3)
    assert ent[0] == 105.0                     # open of row 1; the signal close (100) is never used
    assert xi[0] == 3 and ex[0] == 108.0       # exit = close of row t+H


def test_signal_on_last_bars_is_unusable():
    xi, *_ = run(BASE, t=4, H=3)
    assert xi[0] == -1


def test_gap_through_stop_fills_at_open():
    rows = [[100, 101, 99, 100], [105, 106, 104, 105], [90, 91, 88, 89], [89, 90, 88, 89]]
    xi, ent, ex, rs, *_ = run(rows, t=0, H=3, stop_mode=1, stop_val=0.05)     # stop = 105*0.95 = 99.75; next open 90
    assert xi[0] == 2 and ex[0] == 90.0 and rs[0] == 3


def test_stop_and_target_same_bar_assumes_stop_first():
    rows = [[100, 101, 99, 100], [100, 101, 99, 100], [100, 120, 90, 100], [100, 100, 100, 100]]
    xi, ent, ex, rs, *_ = run(rows, t=0, H=3, stop_mode=1, stop_val=0.05, tgt_mode=1, tgt_val=0.10)
    assert rs[0] == 1 and np.isclose(ex[0], 95.0)


def test_target_gap_fills_at_open_better_price():
    rows = [[100, 101, 99, 100], [100, 101, 99, 100], [115, 118, 114, 116], [100, 100, 100, 100]]
    xi, ent, ex, rs, *_ = run(rows, t=0, H=3, tgt_mode=1, tgt_val=0.10)
    assert rs[0] == 4 and ex[0] == 115.0


def test_structural_stop_above_open_exits_immediately_at_open():
    xi, ent, ex, rs, *_ = run([[100, 101, 99, 100], [95, 96, 94, 95], [95, 96, 94, 95], [95, 96, 94, 95]], H=3, stop_mode=3, stop_lvl=97.0)
    assert xi[0] == 1 and ex[0] == 95.0


def test_trailing_stop_uses_prior_highs_only():
    rows = [[100, 100, 100, 100], [100, 110, 100, 108], [108, 109, 104, 105], [105, 106, 104, 105]]
    xi, ent, ex, rs, *_ = run(rows, t=0, H=3, trail_k=2.0, stop_mode=0)          # ATR 2 => trail = 110 - 4 = 106 after bar 1
    assert xi[0] == 2 and rs[0] == 1 and np.isclose(ex[0], 106.0)


def test_slippage_hurts_both_sides():
    _, ent, ex, *_ = run(BASE, t=0, H=3, slip=0.001)
    assert ent[0] > 105.0 and ex[0] < 108.0


def test_mfe_mae_tracked():
    _, ent, ex, rs, mfe, mae = run(BASE, t=0, H=3)
    assert np.isclose(mfe[0], 109 / 105 - 1) and mae[0] <= 0


def test_accept_trades_respects_max_positions_and_ticker_overlap():
    e = np.array([1, 1, 1, 2], np.int64); x = np.array([5, 5, 5, 6], np.int64); j = np.array([0, 1, 2, 0], np.int64)
    acc = sim.accept_trades(e, x, j, np.arange(4, dtype=np.int64), 10, 3, 2)
    assert acc.tolist() == [True, True, False, False]        # cap 2; ticker 0 already held on day 2


def test_costs_and_tax():
    import pandas as pd
    from screener.backtest.costs import net_return, cost_params
    from screener.config import load_config
    cp = cost_params(load_config()["markets"]["IN"])
    r = net_return(pd.Series([100.0]), pd.Series([110.0]), cp)[0]
    gross_fees = 110 * (1 - cp["fee_sell"]) / (100 * (1 + cp["fee_buy"])) - 1
    assert np.isclose(r, gross_fees - 0.2 * gross_fees) and r < 0.10
    assert net_return(pd.Series([100.0]), pd.Series([90.0]), cp)[0] < -0.10     # losses are not tax-shielded, fees add
