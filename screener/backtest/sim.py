"""Trade simulator (numba). Execution model — deliberately conservative:

  * Signal is computed from the close of row t. Entry = OPEN of row t+1 (never earlier), plus slippage.
  * Time exit = CLOSE of row t+H (H sessions after the signal, entry session included).
  * Stops are checked before targets on every bar (if a bar's range spans both, the stop wins).
  * Overnight gaps: a bar opening beyond a stop fills at the OPEN (worse than the stop); a bar opening beyond a
    target fills at the open (better, as in reality).
  * Trailing stop = highest high of PRIOR bars - k*ATR, so it only tightens after a bar completes.
  * Stop fills incur extra slippage.
Modes: 0 none | 1 percent | 2 ATR multiple | 3 structural level supplied per event."""
from __future__ import annotations
import numpy as np
import numba as nb

REASON = {0: "time", 1: "stop", 2: "target", 3: "gap_stop", 4: "gap_target", 5: "no_data"}


@nb.njit(cache=True)
def _one(o, h, l, c, t, j, H, stop_mode, stop_val, stop_lvl, tgt_mode, tgt_val, tgt_lvl, trail_k, atr,
         slip, stop_slip):
    T = o.shape[0]
    e = t + 1
    last = t + H
    if last >= T or e >= T or np.isnan(o[e, j]):
        return -1, np.nan, np.nan, 5, np.nan, np.nan
    entry = o[e, j] * (1.0 + slip)
    stop = np.nan
    if stop_mode == 1:
        stop = entry * (1.0 - stop_val)
    elif stop_mode == 2 and not np.isnan(atr):
        stop = entry - stop_val * atr
    elif stop_mode == 3:
        stop = stop_lvl
    tgt = np.nan
    if tgt_mode == 1:
        tgt = entry * (1.0 + tgt_val)
    elif tgt_mode == 2 and not np.isnan(atr):
        tgt = entry + tgt_val * atr
    elif tgt_mode == 3:
        tgt = tgt_lvl
    run_hi = -1e300
    mfe_hi = entry
    mae_lo = entry
    last_c = entry
    for d in range(e, last + 1):
        od, hd, ld, cd = o[d, j], h[d, j], l[d, j], c[d, j]
        if np.isnan(cd) or np.isnan(od):
            if d == last:
                return last, last_c * (1.0 - slip), 0.0, 0, mfe_hi / entry - 1.0, mae_lo / entry - 1.0
            continue
        eff = stop
        if trail_k > 0.0 and run_hi > -1e299 and not np.isnan(atr):
            tr = run_hi - trail_k * atr
            if np.isnan(eff) or tr > eff:
                eff = tr
        if not np.isnan(eff):
            if od <= eff:                                    # gap through stop
                px = od * (1.0 - stop_slip) * (1.0 - slip)
                return d, px, 0.0, 3, max(mfe_hi, od) / entry - 1.0, min(mae_lo, od) / entry - 1.0
            if ld <= eff:
                px = eff * (1.0 - stop_slip) * (1.0 - slip)
                return d, px, 0.0, 1, max(mfe_hi, od) / entry - 1.0, min(mae_lo, ld) / entry - 1.0
        if not np.isnan(tgt):
            if od >= tgt:
                return d, od * (1.0 - slip), 0.0, 4, max(mfe_hi, od) / entry - 1.0, min(mae_lo, od) / entry - 1.0
            if hd >= tgt:
                return d, tgt * (1.0 - slip), 0.0, 2, max(mfe_hi, hd) / entry - 1.0, min(mae_lo, od) / entry - 1.0
        mfe_hi = max(mfe_hi, hd)
        mae_lo = min(mae_lo, ld)
        run_hi = max(run_hi, hd)
        last_c = cd
        if d == last:
            return d, cd * (1.0 - slip), 0.0, 0, mfe_hi / entry - 1.0, mae_lo / entry - 1.0
    return last, last_c * (1.0 - slip), 0.0, 0, mfe_hi / entry - 1.0, mae_lo / entry - 1.0


@nb.njit(parallel=True, cache=True)
def simulate(o, h, l, c, ev_t, ev_j, ev_stop, ev_tgt, ev_atr, H, stop_mode, stop_val, tgt_mode, tgt_val,
             trail_k, slip, stop_slip):
    """Returns exit_idx (-1 = unusable), entry_px, exit_px, reason, mfe, mae for each event."""
    n = ev_t.shape[0]
    xi = np.empty(n, np.int64)
    ent = np.full(n, np.nan)
    ex = np.full(n, np.nan)
    rs = np.zeros(n, np.int64)
    mfe = np.full(n, np.nan)
    mae = np.full(n, np.nan)
    for i in nb.prange(n):
        t, j = ev_t[i], ev_j[i]
        r = _one(o, h, l, c, t, j, H, stop_mode, stop_val, ev_stop[i], tgt_mode, tgt_val, ev_tgt[i], trail_k,
                 ev_atr[i], slip, stop_slip)
        xi[i] = r[0]
        if r[0] >= 0:
            ent[i] = o[t + 1, j] * (1.0 + slip)
            ex[i] = r[1]
            rs[i] = r[3]
            mfe[i] = r[4]
            mae[i] = r[5]
        else:
            rs[i] = 5
    return xi, ent, ex, rs, mfe, mae


@nb.njit(cache=True)
def accept_trades(ev_e, ev_x, ev_j, order, n_days, n_cols, max_pos):
    """Greedy capital allocation in `order` (priority within the same entry day is the caller's sort):
    accept if every day of the holding span has a free slot and the ticker is not already held."""
    occ = np.zeros(n_days, np.int64)
    busy = np.full(n_cols, -1, np.int64)
    acc = np.zeros(ev_e.shape[0], np.bool_)
    for k in range(order.shape[0]):
        i = order[k]
        e, x, j = ev_e[i], ev_x[i], ev_j[i]
        if x < 0 or e <= busy[j]:
            continue
        ok = True
        for d in range(e, x + 1):
            if occ[d] >= max_pos:
                ok = False
                break
        if ok:
            for d in range(e, x + 1):
                occ[d] += 1
            busy[j] = x
            acc[i] = True
    return acc


@nb.njit(cache=True)
def portfolio_daily(c, ev_e, ev_x, ev_j, entry, exitp, w, acc, fee_buy, fee_sell, tax, T):
    """Daily portfolio return = sum_i w_i * daily return of position i (positions rebalanced to weight w_i of
    current equity each day; idle cash earns 0). Fees on entry/exit day, tax on realised gains at exit."""
    dr = np.zeros(T)
    expo = np.zeros(T)
    for i in range(ev_e.shape[0]):
        if not acc[i]:
            continue
        e, x, j = ev_e[i], ev_x[i], ev_j[i]
        cost = entry[i] * (1.0 + fee_buy)
        net_exit = exitp[i] * (1.0 - fee_sell)
        total = net_exit / cost - 1.0
        taxr = tax * max(total, 0.0)
        prev = cost
        for d in range(e, x + 1):
            if d == x:
                px = net_exit
                r = px / prev - 1.0 - taxr * cost / prev
            else:
                cd = c[d, j]
                if np.isnan(cd):
                    expo[d] += w[i]
                    continue
                px = cd
                r = px / prev - 1.0
            dr[d] += w[i] * r
            expo[d] += w[i]
            prev = px
    return dr, expo
