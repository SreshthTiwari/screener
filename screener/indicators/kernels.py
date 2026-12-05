"""Numba kernels. All operate on (T dates x N tickers) float64 arrays and use ONLY data at or before row t
for the value reported at row t (pivot detection is confirmed `k` bars late => no look-ahead)."""
from __future__ import annotations
import numpy as np
import numba as nb


@nb.njit(parallel=True, cache=True)
def rolling_prior_pctile(x, window, min_obs):
    """Percentile (0-100) of x[t] within the `window` observations strictly BEFORE t (ties count half)."""
    T, N = x.shape
    out = np.full((T, N), np.nan)
    for j in nb.prange(N):
        for t in range(1, T):
            v = x[t, j]
            if np.isnan(v):
                continue
            lo = max(0, t - window)
            cnt = 0
            less = 0.0
            for i in range(lo, t):
                u = x[i, j]
                if not np.isnan(u):
                    cnt += 1
                    if u < v:
                        less += 1.0
                    elif u == v:
                        less += 0.5
            if cnt >= min_obs:
                out[t, j] = 100.0 * less / cnt
    return out


@nb.njit(cache=True)
def _rank_row(row, out_row):
    n = row.shape[0]
    idx = np.empty(n, np.int64)
    m = 0
    for i in range(n):
        if not np.isnan(row[i]):
            idx[m] = i
            m += 1
    if m == 0:
        return
    vals = np.empty(m)
    for a in range(m):
        vals[a] = row[idx[a]]
    order = np.argsort(vals)
    a = 0
    while a < m:
        b = a
        while b + 1 < m and vals[order[b + 1]] == vals[order[a]]:
            b += 1
        avg = 0.5 * (a + b) + 1.0
        for c in range(a, b + 1):
            out_row[idx[order[c]]] = 100.0 * avg / m
        a = b + 1


@nb.njit(parallel=True, cache=True)
def xs_pct_rank(x):
    """Cross-sectional percentile rank (0-100, average ties) per row, NaN-aware. Top value -> 100."""
    T, N = x.shape
    out = np.full((T, N), np.nan)
    for t in nb.prange(T):
        _rank_row(x[t], out[t])
    return out


@nb.njit(parallel=True, cache=True)
def pullback_scan(high, low, vol, window, adv):
    """For each t: d = bars since the highest high of the last `window` bars (0 = today).
    Returns d, pullback volume ratio, advance low (low before the high), pullback low."""
    T, N = high.shape
    d_o = np.full((T, N), np.nan)
    vr = np.full((T, N), np.nan)
    advlow = np.full((T, N), np.nan)
    pblow = np.full((T, N), np.nan)
    for j in nb.prange(N):
        for t in range(window - 1 + adv, T):
            best = -1e300
            bi = -1
            bad = False
            for i in range(t - window + 1, t + 1):
                v = high[i, j]
                if np.isnan(v):
                    bad = True
                    break
                if v >= best:
                    best = v
                    bi = i
            if bad:
                continue
            d = t - bi
            d_o[t, j] = d
            a = np.inf
            ok = True
            s_adv = 0.0
            for i in range(bi - adv + 1, bi + 1):
                if i < 0 or np.isnan(low[i, j]) or np.isnan(vol[i, j]):
                    ok = False
                    break
                a = min(a, low[i, j])
                s_adv += vol[i, j]
            if ok:
                advlow[t, j] = a
            pl = np.inf
            s_pb = 0.0
            okp = True
            for i in range(bi + (1 if d > 0 else 0), t + 1):
                if np.isnan(low[i, j]) or np.isnan(vol[i, j]):
                    okp = False
                    break
                pl = min(pl, low[i, j])
                s_pb += vol[i, j]
            if okp:
                pblow[t, j] = pl
            if ok and okp and d > 0 and s_adv > 0:
                vr[t, j] = (s_pb / d) / (s_adv / adv)
    return d_o, vr, advlow, pblow


@nb.njit(parallel=True, cache=True)
def gather_lag(x, lag):
    """out[t,j] = x[t - lag[t,j], j]"""
    T, N = x.shape
    out = np.full((T, N), np.nan)
    for j in nb.prange(N):
        for t in range(T):
            L = lag[t, j]
            if not np.isnan(L):
                i = t - int(L)
                if i >= 0:
                    out[t, j] = x[i, j]
    return out


@nb.njit(parallel=True, cache=True)
def swing_levels(high, low, k):
    """Last *confirmed* swing high / low price as of each row. A pivot at i needs k bars on each side, so it is
    only reported from row i+k onward (no look-ahead). Left side strict, right side non-strict."""
    T, N = high.shape
    sh_o = np.full((T, N), np.nan)
    sl_o = np.full((T, N), np.nan)
    for j in nb.prange(N):
        cur_h = np.nan
        cur_l = np.nan
        for t in range(2 * k, T):
            i = t - k
            v = high[i, j]
            if not np.isnan(v):
                ok = True
                for m in range(1, k + 1):
                    if not (v > high[i - m, j]) or not (v >= high[i + m, j]):
                        ok = False
                        break
                if ok:
                    cur_h = v
            w = low[i, j]
            if not np.isnan(w):
                ok = True
                for m in range(1, k + 1):
                    if not (w < low[i - m, j]) or not (w <= low[i + m, j]):
                        ok = False
                        break
                if ok:
                    cur_l = w
            sh_o[t, j] = cur_h
            sl_o[t, j] = cur_l
    return sh_o, sl_o


@nb.njit(parallel=True, cache=True)
def vcp_scan(high, low, k, lookback):
    """Volatility-contraction structure as of each row t using only confirmed pivots (index <= t-k).

    Segments are anchored on swing highs: segment s runs from pivot-high s to the next pivot-high (or t).
    depth_s = (pivot high - lowest low in segment) / pivot high.   A *progressive chain* is the longest run
    of most-recent segments with strictly decreasing depth AND strictly rising segment lows.
    Outputs: n (chain length), last/first depth, resistance (highest confirmed pivot high in lookback),
    base low (lowest segment low in chain), base length (bars since chain start)."""
    T, N = high.shape
    CAP = 12
    n_o = np.full((T, N), np.nan)
    dl_o = np.full((T, N), np.nan)
    df_o = np.full((T, N), np.nan)
    res_o = np.full((T, N), np.nan)
    bl_o = np.full((T, N), np.nan)
    len_o = np.full((T, N), np.nan)
    for j in nb.prange(N):
        sh = np.zeros(T, np.bool_)
        for i in range(k, T - k):
            v = high[i, j]
            if np.isnan(v):
                continue
            ok = True
            for m in range(1, k + 1):
                if not (v > high[i - m, j]) or not (v >= high[i + m, j]):
                    ok = False
                    break
            sh[i] = ok
        piv = np.empty(CAP, np.int64)
        depth = np.empty(CAP)
        lowv = np.empty(CAP)
        for t in range(lookback + k, T):
            cnt = 0
            for i in range(t - lookback, t - k + 1):
                if sh[i]:
                    if cnt == CAP:
                        for q in range(CAP - 1):
                            piv[q] = piv[q + 1]
                        cnt = CAP - 1
                    piv[cnt] = i
                    cnt += 1
            if cnt == 0:
                continue
            res = -1e300
            valid = True
            for s in range(cnt):
                st = piv[s]
                en = piv[s + 1] - 1 if s < cnt - 1 else t
                mn = np.inf
                for i in range(st, en + 1):
                    if np.isnan(low[i, j]):
                        valid = False
                        break
                    mn = min(mn, low[i, j])
                if not valid:
                    break
                depth[s] = (high[st, j] - mn) / high[st, j]
                lowv[s] = mn
                res = max(res, high[st, j])
            if not valid:
                continue
            n = 1
            s = cnt - 1
            while s > 0 and depth[s] < depth[s - 1] and lowv[s] > lowv[s - 1]:
                n += 1
                s -= 1
            n_o[t, j] = n
            dl_o[t, j] = depth[cnt - 1]
            df_o[t, j] = depth[s]
            res_o[t, j] = res
            b = np.inf
            for q in range(s, cnt):
                b = min(b, lowv[q])
            bl_o[t, j] = b
            len_o[t, j] = t - piv[s]
    return n_o, dl_o, df_o, res_o, bl_o, len_o
